import math

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy
from unitree_go.msg import LowCmd, LowState

from .t2_collision import Go1Collision
from .t2_node import SafetyNode, to_lowcmd
from .t2_safety import Motor, SERVO_MODE
from .t3_policy import Actor, yaw_of


class WalkingNode(Node):
    def __init__(self):
        super().__init__("go1_t3_policy", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.actor = Actor()
        self.state = None
        self.speed = 0.0
        self.initial_yaw = None
        self.previous = np.zeros(12, dtype=np.float32)
        latest = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(LowState, "/lowstate", self.on_state, latest)
        self.create_subscription(Twist, "/cmd_vel", self.on_speed, latest)
        self.output = self.create_publisher(LowCmd, "/lowcmd_bare", 1)
        self.create_timer(1.0 / self.actor.hz, self.tick)

    def on_speed(self, msg):
        speed = msg.linear.x
        self.speed = min(0.6, max(0.0, speed)) if math.isfinite(speed) else 0.0

    def on_state(self, msg):
        self.state = msg, self.get_clock().now().nanoseconds

    def tick(self):
        if self.state is None:
            return
        msg, received = self.state
        # Если датчики пропали, Т2 продолжит безопасное удержание.
        if not 0 <= self.get_clock().now().nanoseconds - received < 150_000_000:
            return
        q = np.array([motor.q for motor in msg.motor_state[:12]])
        dq = np.array([motor.dq for motor in msg.motor_state[:12]])
        quat = np.asarray(msg.imu_state.quaternion)
        gyro = np.asarray(msg.imu_state.gyroscope)
        if not np.all(np.isfinite(np.concatenate((q, dq, quat, gyro)))) or np.linalg.norm(quat) < 0.5:
            return
        if self.initial_yaw is None:
            self.initial_yaw = yaw_of(quat)
        if self.speed > 0:
            self.previous = self.actor.action(q, dq, quat, gyro, self.initial_yaw, self.speed, self.previous)
        else:
            self.previous.fill(0)
        target = self.actor.home + self.actor.scale * self.previous
        self.output.publish(to_lowcmd(tuple(Motor(SERVO_MODE, float(angle), 0.0,
                                                  self.actor.kp, self.actor.kd, 0.0) for angle in target)))


def main():
    rclpy.init()
    executor = SingleThreadedExecutor()
    safety = SafetyNode(Go1Collision())
    policy = WalkingNode()
    for node in (safety, policy):
        executor.add_node(node)
    try:
        executor.spin()
    finally:
        executor.shutdown()
        policy.destroy_node()
        safety.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

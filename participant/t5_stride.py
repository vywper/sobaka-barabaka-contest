import math

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Imu, JointState


def clamp(value, limit):
    return max(-limit, min(limit, value))


def ramp(previous, target, step):
    if target * previous < 0:
        return 0.0
    return math.copysign(min(abs(target), abs(previous) + step), target)


class SupportFeedback:
    """Оценивает фазу задних ног и курс по публичным датчикам."""

    rear_joints = ("RR_calf_joint", "RL_calf_joint")

    def __init__(self, node):
        self.reset()
        samples = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        node.create_subscription(JointState, "/joint_states", self.on_joints, samples)
        node.create_subscription(Imu, "/imu/data", self.on_imu, samples)

    def reset(self):
        self.knee = {}
        self.support_start = {}
        self.joint_stamp = None
        self.imu_stamp = None
        self.yaw = 0.0
        self.roll = 0.0
        self.roll_rate = 0.0
        self.heading = None
        self.turn_started = None

    def on_joints(self, msg):
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self.joint_stamp is not None and stamp <= self.joint_stamp:
            return
        positions = dict(zip(msg.name, msg.position))
        if not all(math.isfinite(positions.get(name, math.nan)) for name in self.rear_joints):
            self.joint_stamp = None
            self.knee.clear()
            self.support_start.clear()
            return
        if self.joint_stamp is None or stamp - self.joint_stamp > 0.12:
            self.knee.clear()
            self.support_start.clear()
        self.joint_stamp = stamp
        for name in self.rear_joints:
            angle = positions[name]
            # разгибание колена служит меткой перед нагрузкой на заднюю стопу
            if self.knee.get(name, angle) < -1.80 <= angle and stamp - self.support_start.get(name, -math.inf) > 0.30:
                self.support_start[name] = stamp
            self.knee[name] = angle

    def on_imu(self, msg):
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self.imu_stamp is not None and stamp <= self.imu_stamp:
            return
        q = msg.orientation
        norm = math.hypot(q.x, q.y, q.z, q.w)
        roll_rate = msg.angular_velocity.x
        if (msg.orientation_covariance[0] < 0.0 or not math.isfinite(norm)
                or norm < 1e-6 or not math.isfinite(roll_rate)):
            self.imu_stamp = None
            self.heading = None
            return
        x, y, z, w = q.x / norm, q.y / norm, q.z / norm, q.w / norm
        self.yaw = math.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
        self.roll = math.atan2(2 * (w*x + y*z), 1 - 2 * (x*x + y*y))
        self.roll_rate = roll_rate
        self.imu_stamp = stamp

    @staticmethod
    def fresh(now, stamp):
        return stamp is not None and -0.02 <= now - stamp <= 0.12

    def adjust(self, command, v, w, now, dt):
        curvature = abs(w) / max(0.025, abs(v))
        if abs(v) >= 0.06 or curvature < 3.0:
            self.turn_started = None
        elif curvature > 4.0 and self.turn_started is None:
            self.turn_started = now
        if self.turn_started is not None:
            # на тесном повороте возвращаем опору на четыре лапы между командами
            self.heading = None
            if (now - self.turn_started) % 0.50 >= 0.21:
                return Twist()
            divisor = max(1.0, abs(v) / 0.10, abs(w) / 0.38)
            command.linear.x, command.angular.z = v / divisor, w / divisor
            return command

        if self.fresh(now, self.imu_stamp):
            if v > 0.04 and abs(w) < 0.055:
                # запоминаем курс только на прямой, чтобы не бороться с поворотом nav2
                if self.heading is None:
                    self.heading = self.yaw
                self.heading += w * dt
                error = math.remainder(self.heading - self.yaw, math.tau)
                command.angular.z += clamp(1.35 * error, 0.16)
            else:
                self.heading = None
            # поперечная скорость смещает следующую опору против развития крена
            lateral = -0.8 * (self.roll + 0.07 * self.roll_rate)
            command.linear.y = clamp(lateral, 0.09) * min(1.0, abs(v) / 0.10)
        else:
            self.heading = None

        # плавное окно вокруг нагрузки сохраняет ненулевую команду в течение шага
        start = max(self.support_start.values(), default=-math.inf)
        phase = (now - start - 0.103) / 0.12
        if self.fresh(now, self.joint_stamp) and abs(phase) < 1:
            depth = 0.85 if curvature >= 0.8 else 0.72
            scale = 1 - 0.5 * depth * (1 + math.cos(phase * math.pi))
            command.linear.x *= scale
            if curvature >= 0.8:
                command.angular.z *= scale
        return command


class StrideCommands(Node):
    def __init__(self):
        super().__init__("go1_stride_commands")
        self.output = self.create_publisher(Twist, "/cmd_vel", 5)
        self.create_subscription(Twist, "/t5/nav_cmd_vel", self.receive, 1)
        self.request = Twist()
        self.updated = None
        self.previous = Twist()
        self.last_tick = self.get_clock().now().nanoseconds
        self.declare_parameter("adaptive_gait", False)
        self.feedback = SupportFeedback(self) if self.get_parameter("adaptive_gait").value else None
        self.create_timer(0.01, self.tick)

    def receive(self, msg):
        self.request = msg
        self.updated = self.get_clock().now().nanoseconds

    def tick(self):
        now = self.get_clock().now().nanoseconds
        msg = Twist()
        v, w = self.request.linear.x, self.request.angular.z
        fresh = self.updated is not None and 0 <= now-self.updated <= 350_000_000
        elapsed = (now - self.last_tick) * 1e-9
        self.last_tick = now
        if elapsed < 0:
            self.updated = None
            if self.feedback:
                self.feedback.reset()
        if fresh and elapsed > 0 and math.isfinite(v) and math.isfinite(w) and (v or w):
            # после задержки таймера не выдаём накопленный разгон за один такт
            dt = min(elapsed, 0.03)
            # общий делитель сохраняет заданную кривизну при ограничении скорости
            if self.feedback:
                speed_limit = 0.19 if self.feedback.fresh(now * 1e-9, self.feedback.joint_stamp) else 0.12
                divisor = max(1.0, abs(v) / speed_limit, abs(w) / 0.45)
                v, w = v / divisor, w / divisor
                msg.linear.x = self.previous.linear.x + clamp(v - self.previous.linear.x, 0.45 * dt)
                msg.angular.z = self.previous.angular.z + clamp(w - self.previous.angular.z, dt)
            else:
                divisor = max(1.0, abs(v) / 0.12, abs(w) / 0.35)
                # мелкая коррекция руля через ноль не должна останавливать шаг по прямой
                msg.linear.x = ramp(self.previous.linear.x, v / divisor, 0.18 * dt)
                msg.angular.z = ramp(self.previous.angular.z, w / divisor, 0.65 * dt)
        else:
            v, w = 0.0, 0.0
        self.previous.linear.x = msg.linear.x
        self.previous.angular.z = msg.angular.z
        if self.feedback:
            msg = self.feedback.adjust(msg, v, w, now * 1e-9, min(max(0.0, elapsed), 0.03))
        self.output.publish(msg)


def main():
    rclpy.init()
    node = StrideCommands()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

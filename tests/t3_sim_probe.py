"""Внешний наблюдатель в публичном симуляторе. Истинная поза доступна только тесту."""
import math
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data


class Probe(Node):
    def __init__(self):
        super().__init__("t3_local_probe")
        self.publisher = self.create_publisher(Twist, "/cmd_vel", 1)
        self.create_subscription(Odometry, "/odom/ground_truth", self.measure, qos_profile_sensor_data)
        self.start = self.origin = None
        self.bad_since = [None] * 3
        self.result = None

    def measure(self, msg):
        if not self.publisher.get_subscription_count():
            return
        command = Twist()
        command.linear.x = 0.3
        self.publisher.publish(command)
        stamp = msg.header.stamp
        now = stamp.sec + stamp.nanosec * 1e-9
        pose = msg.pose.pose
        q = pose.orientation
        roll = math.atan2(2*(q.w*q.x+q.y*q.z), 1-2*(q.x*q.x+q.y*q.y))
        pitch = math.asin(max(-1, min(1, 2*(q.w*q.y-q.z*q.x))))
        if self.start is None:
            self.start = now
            yaw = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
            self.direction = math.cos(yaw), math.sin(yaw)
        p = pose.position
        for i, bad in enumerate((p.z < 0.16, abs(roll) > math.radians(50), abs(pitch) > math.radians(50))):
            if not bad:
                self.bad_since[i] = None
            elif self.bad_since[i] is None:
                self.bad_since[i] = now
            elif now - self.bad_since[i] > 0.5:
                raise AssertionError("Fall in ROS episode")
        elapsed = now - self.start - 1.5
        if elapsed < 0:
            return
        if self.origin is None:
            self.origin = p.x, p.y
        dist = (p.x-self.origin[0])*self.direction[0] + (p.y-self.origin[1])*self.direction[1]
        if dist >= 3.0 and elapsed <= 90:
            self.result = f"PASS: {dist:.3f} m in {elapsed:.2f} sim s"
        if elapsed > 90:
            raise AssertionError(f"Timeout at {dist:.3f} m")


if __name__ == "__main__":
    rclpy.init()
    probe = Probe()
    deadline = time.monotonic() + 150
    while probe.result is None:
        if time.monotonic() > deadline:
            raise TimeoutError("No completed ROS episode")
        rclpy.spin_once(probe, timeout_sec=0.1)
    print(probe.result, flush=True)
    probe.destroy_node()
    rclpy.shutdown()

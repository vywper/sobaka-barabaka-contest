import math

import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped, TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from tf2_ros import TransformBroadcaster


def yaw(q):
    return math.atan2(2 * (q.w*q.z + q.x*q.y), 1 - 2 * (q.y*q.y + q.z*q.z))


class MapAnchor(Node):
    def __init__(self):
        super().__init__("go1_map_anchor")
        self.tf = TransformBroadcaster(self)
        self.pending = None
        self.offset = (0.0, 0.0, 0.0)
        self.create_subscription(PoseWithCovarianceStamped, "/initialpose", self.initial, 10)
        self.create_subscription(Odometry, "/odom", self.update, 10)

    def initial(self, msg):
        if msg.header.frame_id.lstrip("/") == "map":
            self.pending = msg.pose.pose

    def update(self, odom):
        if self.pending is not None:
            # привязываем текущую позу одометрии к присланной позе в map
            origin = odom.pose.pose
            angle = yaw(self.pending.orientation) - yaw(origin.orientation)
            c, s = math.cos(angle), math.sin(angle)
            x, y = origin.position.x, origin.position.y
            self.offset = (self.pending.position.x - c*x + s*y,
                           self.pending.position.y - s*x - c*y, angle)
            self.pending = None
        x, y, angle = self.offset
        tf = TransformStamped()
        tf.header.frame_id = "map"
        tf.header.stamp = odom.header.stamp
        tf.child_frame_id = "odom"
        tf.transform.translation.x, tf.transform.translation.y = x, y
        tf.transform.rotation.z = math.sin(angle / 2)
        tf.transform.rotation.w = math.cos(angle / 2)
        self.tf.sendTransform(tf)


def main():
    rclpy.init()
    node = MapAnchor()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

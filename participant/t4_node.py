import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu, LaserScan
from tf2_ros import TransformBroadcaster

from .t4_estimator import ImuHistory, LidarOdometry, scan_features

# публикует /odom и TF odom → trunk для Gazebo Highlevel.

def stamp_seconds(stamp):
    return stamp.sec + 1e-9 * stamp.nanosec


class OdometryNode(Node):
    def make_lidar(self):
        return LidarOdometry()

    # инициализирует узел, подписки и публикации.
    def __init__(self):
        super().__init__("go1_t4_odometry", parameter_overrides=[
            Parameter("use_sim_time", value=True),
        ])
        self.imu = ImuHistory()
        self.lidar = self.make_lidar()
        self.pending_scan = None
        self.last_tick = 0.0
        self.orientation = None
        self.odom = self.create_publisher(Odometry, "/odom", 10)
        self.tf = TransformBroadcaster(self)
        self.create_subscription(Imu, "/imu/data", self.on_imu, qos_profile_sensor_data)
        self.create_subscription(LaserScan, "/scan", self.on_scan, qos_profile_sensor_data)
        self.create_timer(0.02, self.publish)
    # обновляет историю IMU на основе новых сообщений.
    def on_imu(self, message):
        if message.orientation_covariance[0] == -1.0:
            return
        if message.header.frame_id.rsplit("/", 1)[-1] != "imu_link":
            return
        q, gyro = message.orientation, message.angular_velocity
        self.imu.push(stamp_seconds(message.header.stamp), (q.x, q.y, q.z, q.w),
                      (gyro.x, gyro.y, gyro.z))
    # обновляет историю лидарных сканов на основе новых сообщений.
    def on_scan(self, message):
        if message.header.frame_id.rsplit("/", 1)[-1] != "base_scan" or len(message.ranges) < 7:
            return
        self.pending_scan = message
    # обновляет оценку позиции и скорости на основе нового скана лидаром, если он доступен.
    def update_scan(self, now):
        scan = self.pending_scan
        if scan is None:
            return
        stamp = stamp_seconds(scan.header.stamp)
        if stamp > now:
            return
        # К скану берём ориентацию, измеренную в момент его съёмки.
        imu_sample = self.imu.sample(stamp)
        if imu_sample is None:
            return
        self.pending_scan = None
        orientation, _ = imu_sample
        feature = scan_features(scan.ranges, scan.angle_min, scan.angle_increment,
                                scan.range_min, scan.range_max, orientation)
        self.lidar.update(feature, stamp)
    # публикует /odom и TF odom в trunk на основе оценки позиции и скорости.
    def publish(self):
        ros_now = self.get_clock().now()
        now = ros_now.nanoseconds * 1e-9
        if now <= 0 or now == self.last_tick:
            return
        if now < self.last_tick:
            # новый прогон с нулевого времени.
            self.imu = ImuHistory()
            self.lidar = self.make_lidar()
            self.orientation = None
            self.pending_scan = None
        self.last_tick = now
        self.update_scan(now)
        if self.lidar.stamp is None:
            return

        imu_sample = self.imu.sample(now, tolerance=0.1)
        if imu_sample is not None:
            self.orientation, gyro = imu_sample
        elif self.orientation is not None:
            gyro = np.zeros(3)
        else:
            return

        # предсказываем позу и скорость к текущему времени. скорость обнуляется, если прошло слишком много времени.
        xy, velocity = self.lidar.predict(now)
        quaternion = self.orientation.as_quat()
        body_velocity = self.orientation.inv().apply([velocity[0], velocity[1], 0.0])
        odom = Odometry()
        odom.header.stamp = ros_now.to_msg()
        odom.header.frame_id = "odom"
        odom.child_frame_id = "trunk"
        odom.pose.pose.position.x, odom.pose.pose.position.y = map(float, xy)
        orientation = odom.pose.pose.orientation
        orientation.x, orientation.y, orientation.z, orientation.w = map(float, quaternion)
        # /odom хранит позу в odom, а скорости выражаются в системе trunk.
        linear, angular = odom.twist.twist.linear, odom.twist.twist.angular
        linear.x, linear.y, linear.z = map(float, body_velocity)
        angular.x, angular.y, angular.z = map(float, gyro)
        for axis, variance in enumerate((0.0025, 0.0025, 0.1, 0.0025, 0.0025, 0.0025)):
            odom.pose.covariance[7 * axis] = variance
        for axis, variance in enumerate((0.05, 0.05, 0.1, 0.01, 0.01, 0.01)):
            odom.twist.covariance[7 * axis] = variance

        # публикуем /odom и TF odom → trunk. ориентация в world, скорость в trunk.
        transform = TransformStamped()
        transform.header = odom.header
        transform.child_frame_id = odom.child_frame_id
        position = odom.pose.pose.position
        transform.transform.translation.x = position.x
        transform.transform.translation.y = position.y
        transform.transform.translation.z = position.z
        transform.transform.rotation = orientation
        self.odom.publish(odom)
        self.tf.sendTransform(transform)

# запускает узел одометрии.
def main(node_type=OdometryNode):
    rclpy.init()
    node = None
    try:
        node = node_type()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

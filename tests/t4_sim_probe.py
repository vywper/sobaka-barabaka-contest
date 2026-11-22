import argparse
import math
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from scipy.spatial.transform import Rotation
from std_msgs.msg import Bool
from tf2_msgs.msg import TFMessage

# водила за рулем собаки

def seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def stamp_key(stamp):
    return stamp.sec, stamp.nanosec


def vector(position, orientation):
    return (position.x, position.y, position.z, orientation.x, orientation.y, orientation.z, orientation.w)


def yaw(quaternion):
    heading = Rotation.from_quat(quaternion).as_matrix()[:, 0]
    return math.atan2(heading[1], heading[0])


class Trial(Node):
    def __init__(self):
        # инициализирует узел, подписки и публикации.
        super().__init__("go1_t4_trial")
        self.time = 0.0
        self.ready = False
        self.truth = {}
        self.estimate = {}
        self.transforms = {}
        self.create_subscription(Clock, "/clock", self.on_clock, qos_profile_sensor_data)
        self.create_subscription(Bool, "/go1_ready", self.on_ready,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_subscription(Odometry, "/odom/ground_truth", self.on_truth, qos_profile_sensor_data)
        self.create_subscription(Odometry, "/odom", self.on_estimate, 50)
        self.create_subscription(TFMessage, "/tf", self.on_tf, 100)
        self.drive = self.create_publisher(Twist, "/cmd_vel", 10)

    def on_clock(self, message):
        # обновляет внутреннее время симуляции на основе сообщений /clock.
        self.time = seconds(message.clock)

    def on_ready(self, message):
        # обновляет флаг готовности участника на основе сообщений /go1_ready.
        self.ready = message.data

    def on_truth(self, message):
        # обновляет эталонную позу и скорость на основе сообщений /odom/ground_truth.
        self.truth[stamp_key(message.header.stamp)] = vector(message.pose.pose.position, message.pose.pose.orientation)

    def on_estimate(self, message):
        # обновляет оценку позы и скорости на основе сообщений /odom.
        assert (message.header.frame_id, message.child_frame_id) == ("odom", "trunk")

        pose = vector(message.pose.pose.position, message.pose.pose.orientation)
        twist = message.twist.twist

        assert all(math.isfinite(x) for x in (*pose, twist.linear.x, twist.linear.y, twist.linear.z,
                                             twist.angular.x, twist.angular.y, twist.angular.z))
        assert abs(np.linalg.norm(pose[3:]) - 1.0) < 1e-6

        key = stamp_key(message.header.stamp)

        assert not self.estimate or key > next(reversed(self.estimate)), "Non-increasing odometry stamp"
        self.estimate[key] = pose

    def on_tf(self, message):
        # обновляет оценку позы и скорости на основе сообщений /tf.
        for transform in message.transforms:
            if (transform.header.frame_id, transform.child_frame_id) == ("odom", "trunk"):
                self.transforms[stamp_key(transform.header.stamp)] = vector(
                    transform.transform.translation, transform.transform.rotation
                )

    def until(self, predicate, timeout=120):
        # ждёт, пока predicate() не вернёт True, или пока не истечёт timeout секунд.
        deadline = time.monotonic() + timeout
        while not predicate():
            if time.monotonic() > deadline:
                raise TimeoutError("Gazebo or participant stopped responding")
            rclpy.spin_once(self, timeout_sec=0.02)

    def command(self, duration, *, vx=0.0, vy=0.0, wz=0.0, stop_at_yaw=None):
        # отправляет команды движения на duration секунд, затем останавливает собаку.
        end = self.time + duration
        next_send = self.time
        twist = Twist()
        twist.linear.x, twist.linear.y, twist.angular.z = vx, vy, wz
        start_heading = yaw(self.truth[next(reversed(self.truth))][3:])

        def complete():
            nonlocal next_send
            if stop_at_yaw is not None:
                heading = yaw(self.truth[next(reversed(self.truth))][3:])
                change = (heading - start_heading + math.pi) % (2 * math.pi) - math.pi
                if change * math.copysign(1.0, wz) >= stop_at_yaw:
                    return True
            if self.time >= end:
                return True
            if self.time >= next_send:
                self.drive.publish(twist)
                next_send = self.time + 0.04
            return False

        self.until(complete, timeout=max(45, duration * 18))


def series(messages):
    # возвращает два массива: времени и значений, отсортированных по времени.
    items = sorted(messages.items())
    return np.array([s + ns * 1e-9 for (s, ns), _ in items]), np.array([value for _, value in items])


def relative_errors(truth_times, truth, est_times, estimate, start, stop):
    # выравниваем начальный курс, затем режем фактически пройденный путь на метровые участки.
    motion = (truth_times >= start) & (truth_times <= stop)
    times, actual = truth_times[motion], truth[motion, :3]
    gt_heading = yaw(truth[motion][0, 3:])
    initial_est = np.argmin(np.abs(est_times - times[0]))

    alignment = Rotation.from_rotvec([0, 0, gt_heading - yaw(estimate[initial_est, 3:])])

    predicted = np.column_stack([np.interp(times, est_times, estimate[:, axis]) for axis in range(3)])
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(actual[:, :2], axis=0), axis=1))]
    boundaries = np.arange(0.0, arc[-1], 1.0)

    assert len(boundaries) >= 3, f"Actual path too short to score: {arc[-1]:.3f} m"

    intervals = np.diff(boundaries)

    gt_positions = np.column_stack([np.interp(boundaries, arc, actual[:, axis]) for axis in range(3)])
    odom_positions = np.column_stack([np.interp(boundaries, arc, predicted[:, axis]) for axis in range(3)])

    error = alignment.apply(np.diff(odom_positions, axis=0)) - np.diff(gt_positions, axis=0)

    return np.linalg.norm(error, axis=1) / intervals, float(arc[-1])


def audit(trial, movement_start, movement_end, drift_start, trace=None):
    # проверяет частоту сообщений /odom и TF, сравнивает их, вычисляет RPE и дрейф.
    end = drift_start + 10.0
    keys = [key for key in trial.estimate if movement_start <= key[0] + key[1] * 1e-9 <= end]
    rate = len(keys) / (end - movement_start)
    tf_rate = sum(key in trial.transforms for key in keys) / (end - movement_start)
    assert rate >= 20.0 and tf_rate >= 20.0, (rate, tf_rate)
    assert all(trial.estimate[key] == trial.transforms.get(key) for key in keys), "TF and /odom differ"
    estimates_t, estimates = series(trial.estimate)
    truth_t, truth = series(trial.truth)
    errors, path = relative_errors(truth_t, truth, estimates_t, estimates, movement_start, movement_end)
    drift_a, drift_b = (np.argmin(np.abs(estimates_t - x)) for x in (drift_start, end))
    position_drift = np.linalg.norm(estimates[drift_b, :3] - estimates[drift_a, :3])
    orientation_drift = math.degrees((Rotation.from_quat(estimates[drift_a, 3:]).inv()
                                      * Rotation.from_quat(estimates[drift_b, 3:])).magnitude())

    print(f"/odom {rate:.2f} Гц, TF {tf_rate:.2f} Гц, совпали {len(keys)} пар сообщений")
    print(f"Фактический путь {path:.2f} м; RPE {100 * errors.mean():.2f}% по {len(errors)} отрезкам")
    print("RPE по отрезкам, %:", np.round(100 * errors, 2).tolist())
    print(f"Дрейф за 10 с: {position_drift:.4f} м, {orientation_drift:.3f}°")

    assert errors.mean() <= 0.20, "RPE exceeds 20%"
    assert position_drift <= 0.10 and orientation_drift <= 5.0, "Stop drift too high"
    if trace is not None:
        np.savez_compressed(trace, estimate_times=estimates_t, estimate=estimates,
                            truth_times=truth_t, truth=truth, errors=errors, path=path,
                            movement_start=movement_start, movement_end=movement_end,
                            drift_start=drift_start, rate=rate, tf_rate=tf_rate, pairs=len(keys),
                            position_drift=position_drift, orientation_drift=orientation_drift)


def main():
    # запускает узел одометрии.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--route", choices=("square", "mixed"), default="square")
    parser.add_argument("--trace", help="Файл NPZ с позами из тестового прогона")
    options = parser.parse_args()
    rclpy.init()
    trial = Trial()
    try:
        trial.until(lambda: trial.ready and trial.truth and trial.estimate and trial.time > 0.0)
        trial.command(2.0)
        start = trial.time
        if options.route == "square":
            for side in range(4):
                trial.command(5.0, vx=0.2)
                trial.command(8.0, wz=0.3, stop_at_yaw=math.pi / 2)
                print(f"Участок квадрата {side + 1}/4 завершён при t={trial.time:.2f}")
        else:
            trial.command(5.0, vx=0.24, wz=0.18)
            trial.command(5.0, vx=-0.17, wz=-0.16)
            trial.command(5.0, vx=0.15, vy=0.10)
            trial.command(5.0, vx=0.22, vy=-0.12, wz=-0.24)
        movement_end = trial.time
        trial.command(3.0)
        drift_start = trial.time
        trial.command(10.12)
        audit(trial, start, movement_end, drift_start, trace=options.trace)
    finally:
        trial.drive.publish(Twist())
        trial.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

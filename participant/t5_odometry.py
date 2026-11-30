from collections import deque

import numpy as np
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState

from .t4_estimator import KEYFRAME_DISTANCE, MIN_FEATURES, LidarOdometry, LocalMap
from .t4_node import OdometryNode, main, stamp_seconds


LEGS = ("FR", "FL", "RR", "RL")
JOINTS = tuple(f"{leg}_{joint}_joint" for leg in LEGS for joint in ("hip", "thigh", "calf"))
SIDE = np.array([-1., 1., -1., 1.])
HIP_X = np.array([0.1881, 0.1881, -0.1881, -0.1881])


def feet_in_trunk(joints):
    # геометрия публичной urdf, от оси тазобедренного сустава до центра стопы
    hip, thigh, calf = np.reshape(joints, (4, 3)).T
    x = HIP_X - 0.213 * (np.sin(thigh) + np.sin(thigh + calf))
    z = -0.213 * (np.cos(thigh) + np.cos(thigh + calf))
    y = SIDE * 0.08
    return np.column_stack((
        x,
        SIDE * 0.04675 + y * np.cos(hip) - z * np.sin(hip),
        y * np.sin(hip) + z * np.cos(hip),
    ))


class FootMotion:
    def __init__(self):
        self.previous = None
        self.travel = np.zeros(2)
        self.velocity = np.zeros(2)
        self.history = deque(maxlen=160)

    def update(self, stamp, joints, orientation):
        feet = orientation.apply(feet_in_trunk(joints))
        if self.previous is not None:
            before, old = self.previous
            dt = stamp - before
            if dt < 0.012:
                return
            speed = np.zeros(2)
            if dt <= 0.12:
                displacement = old - feet
                # нижняя пара лап вероятнее всего в опоре; быстрый перенос по высоте исключаем
                support = ((old[:, 2] - old[:, 2].min() < 0.02)
                           & (feet[:, 2] - feet[:, 2].min() < 0.02)
                           & (np.abs(displacement[:, 2]) < 0.25 * dt))
                estimates = displacement[support, :2] / dt
                if len(estimates):
                    candidate = np.median(estimates, axis=0)
                    if np.linalg.norm(candidate) <= 0.42:
                        speed = candidate
                self.velocity += min(dt / 0.09, 1.0) * (speed - self.velocity)
                self.travel += self.velocity * dt
            else:
                self.velocity.fill(0.0)
        self.previous = stamp, feet
        self.history.append((stamp, self.travel.copy()))

    def position_at(self, stamp):
        if not self.history or stamp < self.history[0][0]:
            return None
        after = None
        for before in reversed(self.history):
            if before[0] <= stamp:
                break
            after = before
        if after is None:
            return before[1] + self.velocity * min(stamp - before[0], 0.08)
        fraction = (stamp - before[0]) / (after[0] - before[0])
        return before[1] + fraction * (after[1] - before[1])

    def delta(self, start, end):
        before, after = self.position_at(start), self.position_at(end)
        if before is None or after is None:
            return None
        return after - before


class CourseLidarOdometry(LidarOdometry):
    def __init__(self):
        super().__init__()
        self.motion = FootMotion()
        self.last_match = None

    def update(self, features, stamp):
        if self.stamp is None:
            if super().update(features, stamp):
                self.last_match = stamp
                return True
            return False
        dt = stamp - self.stamp
        if dt <= 0:
            return False
        delta = self.motion.delta(self.stamp, stamp)
        prior = self.position + (delta if delta is not None else self.velocity * min(dt, 0.08))
        estimate = None
        if len(features.points) >= MIN_FEATURES:
            estimate = self.map.match(features, prior, radius=min(0.40, 0.18 + dt))
        if estimate is not None and np.linalg.norm(estimate - prior) <= 0.12:
            self.last_match = stamp
        else:
            # сохраняем движение по опорным лапам и пересоздаём локальную карту после потери совпадений
            estimate = self.position if delta is None else prior
            if (delta is not None and stamp - self.last_match > 0.35
                    and len(features.points) >= MIN_FEATURES):
                self.map = LocalMap()
                self.map.add(features, estimate)
                self.last_match = stamp
        self.velocity = (0.5 * self.velocity + 0.5 * (estimate - self.position) / dt
                         if dt < 0.20 else np.zeros(2))
        self.position = estimate
        self.stamp = stamp
        if len(features.points) >= MIN_FEATURES and self.last_match == stamp:
            if np.linalg.norm(estimate - self.map.last_origin) >= KEYFRAME_DISTANCE:
                self.map.add(features, estimate)
        return True

    def predict(self, stamp):
        delta = self.motion.delta(self.stamp, stamp)
        if delta is not None and self.stamp < stamp:
            speed = self.motion.velocity if stamp - self.motion.history[-1][0] <= 0.15 else np.zeros(2)
            return self.position + delta, speed
        return super().predict(stamp)


class CourseOdometryNode(OdometryNode):
    def __init__(self):
        super().__init__()
        self.create_subscription(JointState, "/joint_states", self.joints, qos_profile_sensor_data)

    def make_lidar(self):
        return CourseLidarOdometry()

    def joints(self, message):
        stamp = stamp_seconds(message.header.stamp)
        sample = self.imu.sample(stamp)
        if sample is None:
            return
        values = dict(zip(message.name, message.position))
        joints = [values.get(name, np.nan) for name in JOINTS]
        if np.isfinite(joints).all():
            self.lidar.motion.update(stamp, joints, sample[0])


if __name__ == "__main__":
    main(CourseOdometryNode)

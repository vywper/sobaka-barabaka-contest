import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from participant.t4_estimator import ImuHistory, LIDAR_OFFSET, LidarOdometry, scan_features


ANGLES = np.linspace(-np.pi, np.pi, 720)
BEARINGS = np.column_stack((np.cos(ANGLES), np.sin(ANGLES), np.zeros(len(ANGLES))))


def room_scan(position, orientation, noise):
    # имитируем стены и пол; лидар вращается вместе с корпусом.
    rays = orientation.apply(BEARINGS)
    origin = position + orientation.apply(LIDAR_OFFSET)
    lower, upper = np.array([-3.0, -2.5, 0.0]), np.array([5.0, 4.0, 3.0])
    walls = np.where(rays > 0, upper, lower)
    distances = (walls - origin) / np.where(rays != 0, rays, 1e-12)
    distances[distances <= 0] = np.inf
    return np.min(distances, axis=1) + noise.normal(0.0, 0.01, len(ANGLES))


class EstimatorTests(unittest.TestCase):
    def test_timestamp_interpolation_and_relative_yaw(self):
        imu = ImuHistory()
        a = Rotation.from_euler("z", 1.2).as_quat()
        b = Rotation.from_euler("z", 1.3).as_quat()
        imu.push(1.0, a, (0.0, 0.0, 0.2))
        imu.push(1.05, -b, (0.0, 0.0, 0.2))
        rotation, gyro = imu.sample(1.025)
        self.assertAlmostEqual(rotation.as_rotvec()[2], 0.05, places=6)
        np.testing.assert_allclose(gyro, (0.0, 0.0, 0.2))
        self.assertIsNone(imu.sample(1.2))

    def test_tracks_turning_and_lateral_translation_then_stops(self):
        noise = np.random.default_rng(42)
        odom = LidarOdometry()
        for step in range(280):
            progress = min(80, step)
            position = np.array([0.016 * progress, -0.006 * progress, 0.3])
            roll = 0.05 * np.sin(step) if step < 80 else 0.0
            orientation = Rotation.from_euler("xyz", [roll, -roll, 0.013 * progress])
            ranges = room_scan(position, orientation, noise)
            # пропуски и неверные дальности регулярно встречаются в реальном скане.
            ranges[7::89] = np.inf
            features = scan_features(ranges, ANGLES[0], ANGLES[1] - ANGLES[0], 0.12, 20.0, orientation)
            odom.update(features, 0.05 * step)
            if step == 80:
                self.assertLess(np.linalg.norm(odom.position - position[:2]), 0.025)
                stop = odom.position.copy()
        self.assertLess(np.linalg.norm(odom.position - stop), 0.02)


if __name__ == "__main__":
    unittest.main()

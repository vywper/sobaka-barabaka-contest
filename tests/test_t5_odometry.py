import math
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from participant.t4_estimator import Features
from participant.t5_odometry import CourseLidarOdometry, HIP_X, feet_in_trunk


class FootOdometryTests(unittest.TestCase):
    def test_moves_during_lidar_loss_and_stops_extrapolating_when_joints_are_stale(self):
        estimator = CourseLidarOdometry()
        orientation = Rotation.identity()
        for index in range(41):
            # неподвижные стопы в мире смещаются назад относительно корпуса
            elapsed = 0.02 * index
            distance = 0.16 * elapsed
            calf = -2 * math.acos(math.hypot(distance, 0.28) / 0.426)
            thigh = math.atan2(distance, 0.28) - calf / 2
            joints = np.tile([0.0, thigh, calf], 4)
            np.testing.assert_allclose(feet_in_trunk(joints)[:, 0], HIP_X - distance, atol=1e-9)
            estimator.motion.update(1.0 + elapsed, joints, orientation)

        # кадр с одной стеной задаёт начало отсчёта, следующего скана нет
        wall = np.column_stack((np.linspace(-2, 2, 60), np.zeros(60)))
        self.assertTrue(estimator.update(Features(wall, np.tile([0.0, 1.0], (60, 1))), 1.0))
        empty = np.empty((0, 2))
        self.assertTrue(estimator.update(Features(empty, empty), 1.8))
        self.assertAlmostEqual(estimator.position[0], 0.128, delta=0.015)
        position, velocity = estimator.predict(2.4)
        np.testing.assert_allclose(velocity, [0.0, 0.0])
        np.testing.assert_allclose(position, estimator.predict(3.0)[0])

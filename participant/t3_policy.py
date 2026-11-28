"""Детерминированная часть PPO. Для инференса в контейнере достаточно NumPy."""
from pathlib import Path
import math
import numpy as np


def yaw_of(quaternion):
    w, x, y, z = quaternion
    return math.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))


class Actor:
    def __init__(self):
        with np.load(Path(__file__).with_name("t3_actor.npz"), allow_pickle=False) as weights:
            self.layers = [(weights[f"w{i}"], weights[f"b{i}"]) for i in range(3)]
            self.home = weights["home"]
            self.scale = weights["scale"]
            self.kp, self.kd, self.hz = map(float, weights["control"])

    def predict(self, observation):
        values = observation
        for weight, bias in self.layers[:-1]:
            values = np.tanh(weight @ values + bias)
        weight, bias = self.layers[-1]
        return np.clip(weight @ values + bias, -1, 1)

    def action(self, q, dq, quat, gyro, initial_yaw, speed, previous):
        w, x, y, z = quat
        gravity = (2*(w*y-x*z), -2*(w*x+y*z), -1+2*(x*x+y*y))
        yaw = yaw_of(quat) - initial_yaw
        obs = np.concatenate((gravity, np.asarray(gyro)*0.25,
                              [math.sin(yaw), math.cos(yaw), speed/0.6],
                              q-self.home, dq*0.05, previous)).astype(np.float32)
        return self.predict(np.clip(obs, -10, 10))

"""MuJoCo Lowlevel без ROS для сбора траекторий и локальной оценки PPO."""

import math

import gymnasium as gym
import mujoco
import numpy as np

from participant.t2_collision import Go1Collision
from participant.t2_safety import (
    JOINT_NAMES, Motor, SERVO_MODE, command_pose, hold_command, limited_command, safe_motion,
)


JOINT_COUNT = len(JOINT_NAMES)
TORQUE_LIMIT = np.array([23.7, 23.7, 35.55] * 4)
WARMUP_S = 1.5
GOAL_M = 3.0
JUDGE_TIMEOUT_S = 90.0
ANGLE_LIMIT = math.radians(50)


def imu_angles(quaternion):
    # LowState передаёт кватернион в порядке w, x, y, z.
    w, x, y, z = quaternion
    return (
        math.atan2(2 * (w*x + y*z), 1 - 2 * (x*x + y*y)),
        math.asin(float(np.clip(2 * (w*y - z*x), -1.0, 1.0))),
        math.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z)),
    )


def observation(q, dq, quaternion, gyro, initial_yaw, speed, last_action, home):
    # Только публичные датчики, команда скорости и память о предыдущем действии.
    w, x, y, z = quaternion
    gravity = (2 * (w*y - x*z), -2 * (w*x + y*z), -1 + 2 * (x*x + y*y))
    heading = imu_angles(quaternion)[2] - initial_yaw
    values = np.concatenate((
        gravity, np.asarray(gyro) * 0.25,
        [math.sin(heading), math.cos(heading), speed / 0.6],
        np.asarray(q) - home, np.asarray(dq) * 0.05, last_action,
    )).astype(np.float32)
    if not np.isfinite(values).all():
        raise FloatingPointError("Non-finite Go1 observation")
    return np.clip(values, -10.0, 10.0)


def ticks_for(seconds, time_step):
    ticks = round(seconds / time_step)
    if ticks < 1 or not math.isclose(ticks * time_step, seconds, abs_tol=1e-9):
        raise ValueError(f"{seconds} s must be a positive multiple of {time_step} s")
    return ticks


class FallMonitor:
    def __init__(self, time_step):
        self.limit = ticks_for(0.5, time_step)
        self.ticks = [0, 0, 0]

    def update(self, height, roll, pitch):
        # Свой таймер для каждого нарушения, краткий выход за порог обнуляется.
        violations = height < 0.16, abs(roll) > ANGLE_LIMIT, abs(pitch) > ANGLE_LIMIT
        self.ticks = [count + 1 if bad else 0 for count, bad in zip(self.ticks, violations)]
        return max(self.ticks) > self.limit


class Go1Env(gym.Env):
    def __init__(self, model_dir, config, *, evaluation=False, timeout_s=None):
        super().__init__()
        self.config = config
        self.evaluation = evaluation
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(JOINT_COUNT,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-10.0, 10.0, shape=(45,), dtype=np.float32)
        self.collision = Go1Collision(model_dir)
        self.model = mujoco.MjModel.from_xml_path(str(model_dir / "scene.xml"))
        self.data = mujoco.MjData(self.model)
        self.qadr = np.array([self.model.joint(name).qposadr[0] for name in JOINT_NAMES])
        self.dadr = np.array([self.model.joint(name).dofadr[0] for name in JOINT_NAMES])
        self.home = np.asarray(self.collision.home)
        self.scale = np.tile(config["action_scale_rad"], 4)
        self.floor = self.model.geom("floor").id
        self.feet = [self.model.geom(leg).id for leg in ("FR", "FL", "RR", "RL")]
        self.friction = self.model.geom_friction[self.feet, 0].copy()

        # публичный Lowlevel отключает позиционные приводы MJCF и прикладывает PD-момент.
        self.model.actuator_gainprm[:, 0] = 0.0
        self.model.actuator_biasprm[:, :] = 0.0
        self.physics_dt = self.model.opt.timestep
        self.dt = 1.0 / config["policy_hz"]
        self.substeps = ticks_for(self.dt, self.physics_dt)
        self.warmup = ticks_for(WARMUP_S, self.physics_dt)
        self.deadline = self.warmup + ticks_for(
            timeout_s if timeout_s is not None else config["train_motion_s"], self.physics_dt
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("home").id)
        # Небольшой разброс стартовой позы проверяет чувствительность к начальным условиям.
        noise = self.config["reset_joint_noise_rad"]
        self.data.qpos[self.qadr] += self.np_random.uniform(-noise, noise, JOINT_COUNT)
        self.target = command_pose(self.data.qpos[self.qadr])
        if not self.collision.is_safe(self.target):
            self.data.qpos[self.qadr] = self.home
            self.target = tuple(self.home)
        self.initial_yaw = imu_angles(self.data.qpos[3:7])[2]
        c, s = math.cos(self.initial_yaw), math.sin(self.initial_yaw)
        self.forward, self.left = np.array([c, s]), np.array([-s, c])
        if self.evaluation:
            self.speed = self.config["evaluation_speed_mps"]
            self.model.geom_friction[self.feet, 0] = self.friction
            self.motor_strength = 1.0
        else:
            self.speed = self.np_random.uniform(*self.config["train_speed_mps"])
            self.model.geom_friction[self.feet, 0] = (
                self.friction * self.np_random.uniform(*self.config["friction_scale"])
            )
            self.motor_strength = self.np_random.uniform(*self.config["motor_strength_scale"])

        mujoco.mj_forward(self.model, self.data)
        self.last_action = np.zeros(JOINT_COUNT)
        self.origin = self.data.qpos[:2].copy()
        self.fall = FallMonitor(self.physics_dt)
        self.air_time = np.zeros(4)
        self.ticks = self.rejections = self.commands = 0
        return self._observe(), {}

    def _observe(self):
        return observation(
            self.data.qpos[self.qadr], self.data.qvel[self.dadr],
            self.data.qpos[3:7], self.data.qvel[3:6], self.initial_yaw,
            self.speed, self.last_action, self.home,
        )

    def _apply_safety(self, action):
        # Как в Т2: ограничение цели и шага 5°, проверка всего перехода.
        motors = tuple(
            Motor(SERVO_MODE, q, 0.0, self.config["kp"], self.config["kd"], 0.0)
            for q in self.home + self.scale * action
        )
        candidate = limited_command(motors, self.target)
        end = tuple(motor.q for motor in candidate)
        self.commands += 1
        if self.target != end and not safe_motion(self.target, end, self.collision.is_safe):
            self.rejections += 1
            held = hold_command(self.target)[0]
            return held.kp, held.kd
        self.target = end
        return candidate[0].kp, candidate[0].kd

    def _air_reward(self):
        contact = np.zeros(4, dtype=bool)
        for a, b in self.data.contact.geom:
            if b == self.floor:
                a, b = b, a
            if a == self.floor and b in self.feet:
                contact[self.feet.index(b)] = True
        # Поощряем короткий перенос лапы с последующим касанием пола.
        landed = contact & (self.air_time > 0.0)
        reward = np.sum(np.clip(self.air_time[landed], 0.0, 0.3) - 0.12)
        self.air_time = np.where(contact, 0.0, self.air_time + self.dt)
        return reward

    def step(self, action):
        action = np.asarray(action)
        if action.shape != (JOINT_COUNT,) or not np.isfinite(action).all():
            raise ValueError("Expected 12 finite PPO actions")
        action = np.clip(action, -1.0, 1.0)
        kp, kd = self._apply_safety(action)
        effort = 0.0
        fallen = False
        for _ in range(self.substeps):
            q, dq = self.data.qpos[self.qadr], self.data.qvel[self.dadr]
            torque = np.clip(
                self.motor_strength * (kp * (self.target - q) - kd * dq),
                -TORQUE_LIMIT, TORQUE_LIMIT,
            )
            self.data.qfrc_applied[self.dadr] = torque
            mujoco.mj_step(self.model, self.data)
            effort += np.mean((torque / TORQUE_LIMIT) ** 2)
            self.ticks += 1
            if self.ticks == self.warmup:
                self.origin = self.data.qpos[:2].copy()
            roll, pitch, yaw = imu_angles(self.data.qpos[3:7])
            fallen = self.fall.update(self.data.qpos[2], roll, pitch)
            if fallen or self.ticks == self.deadline:
                break

        vx, vy, vz = self.data.qvel[:3]
        forward_speed = np.dot(self.forward, [vx, vy])
        lateral_speed = np.dot(self.left, [vx, vy])
        delta_xy = self.data.qpos[:2] - self.origin
        distance = float(self.forward @ delta_xy) if self.ticks > self.warmup else 0.0
        success = self.evaluation and distance >= GOAL_M and not fallen
        reward = (
            2.0 * math.exp(-((forward_speed - self.speed) / 0.22) ** 2)
            + 0.9 * np.clip(forward_speed, -0.4, 0.6)
            - 1.5 * lateral_speed**2 - 0.25 * vz**2
            - 1.0 * (roll**2 + pitch**2) - 1.2 * (1 - math.cos(yaw - self.initial_yaw))
            - 0.15 * (self.data.qpos[2] - 0.25)**2 / 0.05**2
            - 0.12 * effort / self.substeps - 0.18 * np.mean((action - self.last_action)**2)
            + 0.4 * self._air_reward() - 15.0 * fallen
        )
        self.last_action = action
        if not math.isfinite(reward):
            raise FloatingPointError("Non-finite Go1 reward")
        info = {
            "distance_m": distance,
            "lateral_m": float(self.left @ delta_xy) if self.ticks > self.warmup else 0.0,
            "speed_mps": float(self.speed),
            "motion_s": max(0, self.ticks - self.warmup) * self.physics_dt,
            "fallen": fallen,
            "success": success,
            "safety_rejections": self.rejections,
            "commands": self.commands,
        }
        return self._observe(), float(reward), fallen or success, self.ticks >= self.deadline, info

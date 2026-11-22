from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

# лидар одометрия Go1 с ориентацией от IMU.
# неподвижное крепление base_scan относительно trunk в URDF симулятора.
LIDAR_OFFSET = np.array([0.22, 0.0, 0.11])
MIN_FEATURES = 45
KEYFRAME_DISTANCE = 0.22
STILL_DISTANCE = 0.0025

# класс для хранения истории IMU и интерполяции к нужному времени. вращение в world, скорость в odom.
class ImuHistory:
    def __init__(self):
        self.samples = deque(maxlen=400)
        self.world_to_odom = None

    # добавляет измерение IMU в историю. stamp в секундах, quaternion в world, gyro в odom.
    def push(self, stamp, quaternion, gyro):
        q = np.asarray(quaternion, dtype=float)
        norm = np.linalg.norm(q)
        if not np.isfinite(norm) or norm < 0.5 or not np.isfinite(gyro).all():
            return
        if self.samples and stamp <= self.samples[-1][0]:
            return
        q /= norm
        if self.world_to_odom is None:
            forward = Rotation.from_quat(q).as_matrix()[:, 0]
            yaw = np.arctan2(forward[1], forward[0])
            # начальный курс становится нулём. Вертикаль остаётся направлена вверх.
            self.world_to_odom = Rotation.from_rotvec([0.0, 0.0, -yaw])
        self.samples.append((stamp, q, np.asarray(gyro, dtype=float)))
    # возвращает интерполированное измерение IMU в world и odom к stamp. None, если нет подходящих данных.
    def sample(self, stamp, tolerance=0.04):
        if not self.samples:
            return None
        after = None
        for before in reversed(self.samples):
            if before[0] <= stamp:
                break
            after = before
        else:
            before = None

        if before is not None and after is not None and after[0] - before[0] <= 2 * tolerance:
            fraction = (stamp - before[0]) / (after[0] - before[0])
            a, b = before[1], after[1]
            if a @ b < 0:
                b = -b  # q и −q задают один поворот. Интерполируем по короткой дуге.
            q = (1 - fraction) * a + fraction * b
            gyro = (1 - fraction) * before[2] + fraction * after[2]
        else:
            nearest = min((sample for sample in (before, after) if sample is not None),
                          key=lambda sample: abs(stamp - sample[0]))
            if abs(nearest[0] - stamp) > tolerance:
                return None
            _, q, gyro = nearest
        return self.world_to_odom * Rotation.from_quat(q), gyro

# датакласс для хранения точек и нормалей, полученных из сканирования лидаром.
@dataclass(frozen=True)
class Features:
    points: np.ndarray
    normals: np.ndarray

# функция для извлечения признаков из сканирования лидаром. возвращает точки и нормали в odom.
def scan_features(ranges, angle_min, angle_increment, range_min, range_max, orientation):
    ranges = np.asarray(ranges, dtype=float)
    valid = np.isfinite(ranges) & (ranges > max(range_min, 0.3)) & (ranges < range_max - 0.03)
    radii = np.where(valid, ranges, 0.0)
    angles = angle_min + angle_increment * np.arange(len(ranges))
    rays = np.column_stack((radii * np.cos(angles), radii * np.sin(angles), np.zeros(len(ranges))))
    endpoints = orientation.apply(rays + LIDAR_OFFSET)
    # Крен и тангаж переводим в odom по IMU. Отсекаем лучи, ушедшие вниз в пол.
    valid &= endpoints[:, 2] > -0.22
    planar = endpoints[:, :2]

    # соседние лучи дают касательную к стене. на скачках дальности ребро пропускаем.
    center = planar[3:-3]
    tangent = planar[6:] - planar[:-6]
    length = np.linalg.norm(tangent, axis=1)
    keep = valid[3:-3] & valid[:-6] & valid[6:]
    if len(center) == 0:
        return Features(center, center)
    keep &= (length > 0.035) & (length < 0.70)
    normals = np.column_stack((-tangent[:, 1], tangent[:, 0])) / np.maximum(length[:, None], 1e-9)
    chord_error = np.abs(np.sum(normals * (center - planar[:-6]), axis=1))
    keep &= chord_error < 0.04
    return Features(center[keep], normals[keep])

# класс для хранения локальной карты и сопоставления новых признаков с ней
class LocalMap:
    def __init__(self):
        self.frames = deque(maxlen=7)
        self.tree = None
        self.normals = None
        self.last_origin = None
    # добавляет новые признаки в локальную карту. origin в odom.
    def add(self, features, origin):
        self.frames.append(Features(features.points + origin, features.normals))
        self.tree = cKDTree(np.concatenate([frame.points for frame in self.frames]))
        self.normals = np.concatenate([frame.normals for frame in self.frames])
        self.last_origin = origin.copy()
    # сопоставляет новые признаки с локальной картой. prior в odom, radius в метрах. возвращает оценку позиции в odom или None.
    def match(self, features, prior, radius):
        estimate = prior.copy()
        for _ in range(7):
            moved = features.points + estimate
            distance, index = self.tree.query(moved, distance_upper_bound=radius)
            use = np.isfinite(distance)
            moved, index = moved[use], index[use]
            normals = self.normals[index]
            residual = np.sum(normals * (moved - self.tree.data[index]), axis=1)
            alignment = np.abs(np.sum(normals * features.normals[use], axis=1))
            keep = (alignment >= 0.80) & (np.abs(residual) < min(radius, 0.14))
            normals, residual = normals[keep], residual[keep]
            if len(residual) < max(MIN_FEATURES, len(features.points) * 0.28):
                return None

            # точка сопоставляется с поверхностью, поэтому ошибка считается вдоль нормали.
            # вес Хьюбера уменьшает вклад новых препятствий и шумных отражений на краях.
            weights = np.minimum(1.0, 0.022 / np.maximum(np.abs(residual), 1e-9))
            weighted = normals.T * weights
            information = weighted @ normals
            eigvals = np.linalg.eigvalsh(information)
            if eigvals[0] < 0.07 * eigvals[1] or eigvals[0] < 1.0:
                return None  # по одной стене вдоль неё смещение определить нельзя.
            delta = np.linalg.solve(information, -(weighted @ residual))
            estimate += delta
            if np.linalg.norm(delta) < 0.00025:
                break
        if np.median(np.abs(residual)) > 0.045:
            return None
        return estimate

# класс для одометрии на основе лидарных признаков и IMU. ориентация в world, скорость в odom.
class LidarOdometry:
    def __init__(self):
        self.map = LocalMap()
        self.position = np.zeros(2)
        self.velocity = np.zeros(2)
        self.stamp = None
    # обновляет оценку позиции и скорости на основе новых признаков. возвращает True, если оценка обновлена.
    def update(self, features, stamp):
        if len(features.points) < MIN_FEATURES or (self.stamp is not None and stamp <= self.stamp):
            return False
        if self.stamp is None:
            self.map.add(features, self.position)
            self.stamp = stamp
            return True

        dt = stamp - self.stamp
        prior = self.position + self.velocity * min(dt, 0.08)
        estimate = self.map.match(features, prior, radius=min(0.55, 0.24 + dt))
        if estimate is None or np.linalg.norm(estimate - self.position) > min(0.50, 0.045 + dt):
            return False

        displacement = estimate - self.position
        if np.linalg.norm(displacement) <= STILL_DISTANCE:
            # небольшие шумовые колебания не накапливаем в неподвижной фазе.
            self.velocity.fill(0.0)
        else:
            self.velocity = 0.5 * self.velocity + 0.5 * displacement / dt if dt < 0.20 else np.zeros(2)
            self.position = estimate
        self.stamp = stamp
        if np.linalg.norm(self.position - self.map.last_origin) >= KEYFRAME_DISTANCE:
            self.map.add(features, self.position)
        return True
    # возвращает предсказанную позицию и скорость к stamp. скорость обнуляется, если прошло слишком много времени.
    def predict(self, stamp):
        dt = np.clip(stamp - self.stamp, 0.0, 0.06)
        position = self.position + self.velocity * dt
        velocity = self.velocity if stamp - self.stamp <= 0.15 else np.zeros(2)
        return position, velocity

import math
from typing import List, Optional

import numpy as np


class RealStaticObstacle:
    def __init__(self, x: float, y: float, width: float, height: float, radius: float, is_wall: bool = False):
        self.center = np.array([x, y], dtype=np.float32)
        self.width = float(width)
        self.height = float(height)
        self._radius = float(radius)
        self.is_wall = is_wall

    @property
    def radius(self) -> float:
        return self._radius


class RealGoal:
    def __init__(self, x: float, y: float, radius: float):
        self.state = np.array([x, y], dtype=np.float32)
        self.radius = float(radius)


class RealRobot:
    def __init__(self, x: float, y: float, theta: float, radius: float, linear_speed: float = 0.0):
        self.state = np.array([x, y, theta], dtype=np.float32)
        self.measured_state = self.state.copy()
        self.radius = float(radius)
        self.trajectory = [self.state.copy()]
        self.measured_trajectory = [self.measured_state.copy()]
        self.v = float(linear_speed)


class RealDynamicObstacle:
    def __init__(self, x: float, y: float, yaw: float, velocity: float, radius: float, predictor_module, const_module):
        self.true_state = np.array([x, y, yaw], dtype=np.float32)
        self.measured_state = self.true_state.copy()
        self.velocity = float(velocity)
        self.radius = float(radius)
        self.turn_rate = 0.0
        self.predictor = predictor_module
        self.const = const_module
        self.cov = np.diag([1e-4, 1e-4]).astype(np.float32)
        self.predicted_path = np.zeros((2, self.const.N + 1), dtype=np.float32)
        self.predicted_cov = [np.eye(2, dtype=np.float32) * 1e-4 for _ in range(self.const.N + 1)]
        self.sigma_bounds = np.full(self.const.N + 1, self.const.SIGMA_BOUND_LOWER, dtype=np.float32)
        self.true_trajectory = [self.true_state.copy()]
        self.measured_trajectory = [self.measured_state.copy()]
        self.history_buffer: List[List[float]] = []

    def update_from_measurement(self, x: float, y: float, yaw: float, vx: float, vy: float) -> None:
        self.true_state = np.array([x, y, yaw], dtype=np.float32)
        self.measured_state = self.true_state.copy()
        self.velocity = float(math.sqrt(vx * vx + vy * vy))
        self.true_trajectory.append(self.true_state.copy())
        self.measured_trajectory.append(self.measured_state.copy())

    def refresh_history(self, env_utils, static_obstacles, x_lim: float, y_lim: float, other_dynamic_obstacles: Optional[List['RealDynamicObstacle']] = None) -> None:
        static_vec = env_utils.get_nearest_static_vector(self.true_state[0], self.true_state[1], static_obstacles, x_lim, y_lim)
        nearest_feat = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        if other_dynamic_obstacles:
            min_dist = float('inf')
            for other in other_dynamic_obstacles:
                if other is self:
                    continue
                dx = other.measured_state[0] - self.measured_state[0]
                dy = other.measured_state[1] - self.measured_state[1]
                dist = np.sqrt(dx * dx + dy * dy)
                if dist < min_dist:
                    min_dist = dist
                    nvx = other.velocity * np.cos(other.measured_state[2])
                    nvy = other.velocity * np.sin(other.measured_state[2])
                    nearest_feat = np.array([dx, dy, nvx, nvy], dtype=np.float32)
        eff_vx = self.velocity * np.cos(self.true_state[2])
        eff_vy = self.velocity * np.sin(self.true_state[2])
        current_feat = [
            float(self.true_state[0]),
            float(self.true_state[1]),
            float(eff_vx),
            float(eff_vy),
            float(static_vec[0]),
            float(static_vec[1]),
            float(nearest_feat[0]),
            float(nearest_feat[1]),
            float(nearest_feat[2]),
            float(nearest_feat[3]),
        ]
        self.history_buffer.append(current_feat)
        max_len = int(self.const.LSTM_SEQ_LEN) + 1
        if len(self.history_buffer) > max_len:
            self.history_buffer = self.history_buffer[-max_len:]

    def predict_future_path(self, sigma_vals=None, static_obstacles=None, dynamic_obstacles=None):
        current_state_aug = [self.measured_state[0], self.measured_state[1], self.measured_state[2], self.velocity]
        means, covs = self.predictor.predict(
            self.history_buffer,
            current_state_aug,
            static_obstacles,
            dynamic_obstacles,
            self_obs=self,
        )
        means = np.asarray(means, dtype=np.float32)
        covs = [np.asarray(cov, dtype=np.float32) for cov in covs]
        predictor_divisor = float(getattr(self.const, 'PREDICTOR_OUTPUT_DIVISOR', 1.0))
        if np.isfinite(predictor_divisor) and predictor_divisor > 1.0:
            current_xy = self.measured_state[:2].astype(np.float32).reshape(2, 1)
            means = current_xy + (means - current_xy) / predictor_divisor
            if means.shape[1] > 0:
                means[:, 0] = current_xy[:, 0]
            cov_scale = predictor_divisor * predictor_divisor
            covs = [cov / cov_scale for cov in covs]
        self.predicted_path = means
        self.predicted_cov = covs
        if sigma_vals is not None:
            sigma_vals = np.clip(np.asarray(sigma_vals, dtype=np.float32), self.const.SIGMA_BOUND_LOWER, self.const.SIGMA_BOUND_UPPER)
            if sigma_vals.ndim == 0:
                sigma_vals = np.full(self.const.N, float(sigma_vals), dtype=np.float32)
            if len(sigma_vals) < self.const.N:
                padded = np.full(self.const.N, float(sigma_vals[-1]), dtype=np.float32)
                padded[:len(sigma_vals)] = sigma_vals
                sigma_vals = padded
            self.sigma_bounds[1:] = sigma_vals[:self.const.N]
            self.sigma_bounds[0] = self.sigma_bounds[1]
        else:
            self.sigma_bounds[:] = self.const.SIGMA_BOUND_LOWER

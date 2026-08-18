"""Numpy 5-state EKF: [x, y, theta, v, omega].

Python port of ``src/state_estimation/ekf.cpp`` so the live stack can run
without compiling. The C++ version stays as the hot-path / Eigen reference.
"""

from __future__ import annotations

import math

import numpy as np

from amr.math2d import wrap_to_pi

STATE_DIM = 5


class ExtendedKalmanFilter:
    def __init__(self) -> None:
        self.x = np.zeros(STATE_DIM, dtype=np.float64)
        self.P = np.eye(STATE_DIM, dtype=np.float64) * 0.1
        self.P[2, 2] = 0.05
        self.Q = np.diag([1e-4, 1e-4, 5e-5, 2e-3, 2e-3])
        self.R_wheel = np.diag([0.05**2, 0.08**2])
        self.R_gyro = np.array([[0.02**2]], dtype=np.float64)
        self.max_dt_s = 0.2
        self.enable_gating = True
        self.chi2_2 = 5.991
        self.chi2_1 = 3.841
        self.min_variance = 1e-12
        self.last_nis = 0.0
        self.update_count = 0
        self.reject_count = 0

    def reset(self, x: float, y: float, theta: float, v: float = 0.0, omega: float = 0.0) -> None:
        self.x[:] = [x, y, wrap_to_pi(theta), v, omega]
        self.P = np.eye(STATE_DIM) * 0.05

    @property
    def pose(self) -> tuple[float, float, float]:
        return float(self.x[0]), float(self.x[1]), float(self.x[2])

    def is_healthy(self) -> bool:
        if not np.all(np.isfinite(self.x)) or not np.all(np.isfinite(self.P)):
            return False
        return bool(np.all(np.diag(self.P) >= 0.0))

    def predict(self, dt: float) -> None:
        if not math.isfinite(dt) or not (0.0 < dt <= self.max_dt_s):
            raise ValueError(f"dt must be in (0, max_dt]; got {dt}")
        px, py, th, v, w = self.x
        c, s = math.cos(th), math.sin(th)
        xp = np.array(
            [px + v * c * dt, py + v * s * dt, wrap_to_pi(th + w * dt), v, w],
            dtype=np.float64,
        )
        F = np.eye(STATE_DIM)
        F[0, 2] = -v * s * dt
        F[0, 3] = c * dt
        F[1, 2] = v * c * dt
        F[1, 3] = s * dt
        F[2, 4] = dt
        self.x = xp
        self.P = F @ self.P @ F.T + self.Q * dt
        self._symmetrize()

    def update_wheel_odometry(self, v: float, omega: float) -> bool:
        if not math.isfinite(v) or not math.isfinite(omega):
            self.reject_count += 1
            return False
        z = np.array([v, omega], dtype=np.float64)
        zhat = np.array([self.x[3], self.x[4]])
        H = np.zeros((2, STATE_DIM))
        H[0, 3] = 1.0
        H[1, 4] = 1.0
        return self._update(z, zhat, H, self.R_wheel, wrap_mask=0, chi2=self.chi2_2)

    def update_imu_gyro(self, omega: float) -> bool:
        if not math.isfinite(omega):
            self.reject_count += 1
            return False
        z = np.array([omega], dtype=np.float64)
        zhat = np.array([self.x[4]])
        H = np.zeros((1, STATE_DIM))
        H[0, 4] = 1.0
        return self._update(z, zhat, H, self.R_gyro, wrap_mask=0, chi2=self.chi2_1)

    def _update(
        self,
        z: np.ndarray,
        zhat: np.ndarray,
        H: np.ndarray,
        R: np.ndarray,
        wrap_mask: int,
        chi2: float,
    ) -> bool:
        y = z - zhat
        for i in range(y.size):
            if wrap_mask & (1 << i):
                y[i] = wrap_to_pi(float(y[i]))
        S = H @ self.P @ H.T + R
        try:
            Sinv = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            self.reject_count += 1
            return False
        nis = float(y.T @ Sinv @ y)
        self.last_nis = nis
        if self.enable_gating and nis > chi2:
            self.reject_count += 1
            return False
        K = self.P @ H.T @ Sinv
        self.x = self.x + K @ y
        self.x[2] = wrap_to_pi(float(self.x[2]))
        i_kh = np.eye(STATE_DIM) - K @ H
        self.P = i_kh @ self.P @ i_kh.T + K @ R @ K.T
        self._symmetrize()
        self.update_count += 1
        return True

    def _symmetrize(self) -> None:
        self.P = 0.5 * (self.P + self.P.T)
        for i in range(STATE_DIM):
            if self.P[i, i] < self.min_variance:
                self.P[i, i] = self.min_variance

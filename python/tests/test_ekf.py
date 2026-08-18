"""Numpy EKF tests (Python port of the C++ filter)."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

_PYTHON_ROOT = Path(__file__).resolve().parents[1]
if str(_PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(_PYTHON_ROOT))

from amr.ekf import ExtendedKalmanFilter
from amr.math2d import gaussian, integrate_unicycle
import numpy as np


class EkfTests(unittest.TestCase):
    def test_predict_along_heading(self) -> None:
        ekf = ExtendedKalmanFilter()
        ekf.reset(0.0, 0.0, 0.0, v=1.0, omega=0.0)
        ekf.predict(0.1)
        x, y, th = ekf.pose
        self.assertAlmostEqual(x, 0.1, places=9)
        self.assertAlmostEqual(y, 0.0, places=9)
        self.assertAlmostEqual(th, 0.0, places=9)

    def test_gating_rejects_outlier(self) -> None:
        ekf = ExtendedKalmanFilter()
        ekf.reset(0.0, 0.0, 0.0, v=0.5)
        ekf.predict(0.02)
        self.assertFalse(ekf.update_wheel_odometry(80.0, 40.0))
        self.assertGreater(ekf.reject_count, 0)

    def test_circle_stays_bounded(self) -> None:
        ekf = ExtendedKalmanFilter()
        x = y = th = 0.0
        v, w = 0.7, 0.35
        ekf.reset(x, y, th, v, w)
        rng = np.random.default_rng(1)
        sse = 0.0
        n = 400
        dt = 0.02
        for _ in range(n):
            x, y, th = integrate_unicycle(x, y, th, v, w, dt)
            ekf.predict(dt)
            ekf.update_wheel_odometry(v + gaussian(rng, 0.03), w + gaussian(rng, 0.04))
            ekf.update_imu_gyro(w + gaussian(rng, 0.01))
            px, py, _ = ekf.pose
            sse += (px - x) ** 2 + (py - y) ** 2
        rmse = math.sqrt(sse / n)
        self.assertLess(rmse, 0.3)
        self.assertTrue(ekf.is_healthy())


if __name__ == "__main__":
    unittest.main()

"""LiDAR + body-frame goal features for the local RL policy."""

from __future__ import annotations

import math

import numpy as np

from amr.control.diffdrive import RobotState
from amr.lidar import HitType, LidarScan

N_BEAMS = 24
OBS_DIM = N_BEAMS + 4  #lidar + goal_x, goal_y, v_norm, w_norm
RANGE_MAX = 8.0
V_MAX = 1.05
W_MAX = 1.7


def downsample_ranges(ranges: np.ndarray, n: int = N_BEAMS, range_max: float = RANGE_MAX) -> np.ndarray:
    filled = np.nan_to_num(np.asarray(ranges, dtype=np.float64), nan=range_max)
    idx = np.linspace(0, filled.size - 1, n).astype(np.int32)
    return np.clip(filled[idx] / range_max, 0.0, 1.0).astype(np.float32)


def goal_body(x: float, y: float, theta: float, gx: float, gy: float) -> tuple[float, float]:
    dx, dy = gx - x, gy - y
    c, s = math.cos(-theta), math.sin(-theta)
    bx = c * dx - s * dy
    by = s * dx + c * dy
    n = math.hypot(bx, by) + 1e-6
    return bx / n, by / n


def observe(
    scan: LidarScan,
    state: RobotState,
    goal_xy: tuple[float, float],
) -> np.ndarray:
    gx, gy = goal_body(state.x, state.y, state.theta, goal_xy[0], goal_xy[1])
    lidar = downsample_ranges(scan.ranges)
    return np.concatenate(
        [
            lidar,
            np.array(
                [gx, gy, state.v / V_MAX, state.omega / W_MAX],
                dtype=np.float32,
            ),
        ]
    )


def crowd_score(scan: LidarScan) -> float:
    """0 = empty, 1 = dense dynamic traffic in front of the robot."""
    finite = np.nan_to_num(scan.ranges, nan=scan.range_max)
    n = max(int(finite.size), 1)
    #sensor frame: 0 rad is forward, so the middle of a 360-deg scan
    lo, hi = (3 * n) // 8, (5 * n) // 8
    front = finite[lo:hi] if hi > lo else finite
    dyn_front = scan.hit_type[lo:hi] if hi > lo else scan.hit_type
    dyn = float(np.mean(dyn_front == HitType.DYNAMIC)) if dyn_front.size else 0.0
    close = float(np.mean(front < 2.4)) if front.size else 0.0
    return float(np.clip(1.8 * dyn + 0.55 * close, 0.0, 1.0))

"""Dynamic Window Approach local planner.

This is the reactive layer Amazon drive units need in a pick aisle: A* gives
a global rail, DWA samples reachable (v, omega) pairs under accel limits,
rolls them forward ~1 s, and rejects any arc that clips a pod or an
associate. Scoring is safety-heavy (clearance) so the robot slows or yaws
instead of threading a human.

Fox, Burgard, Thrun, "The Dynamic Window Approach to Collision Avoidance"
(1997), plus a path-tracking term so the robot stays on the A* rail.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from amr.control.diffdrive import RobotState
from amr.costmap import SemanticCostmap
from amr.lidar import DynamicObstacle
from amr.math2d import angle_delta
from amr.planning.astar import Path2D


@dataclass
class DwaConfig:
    v_max: float = 1.05
    omega_max: float = 1.7
    acc_lin: float = 1.4
    acc_ang: float = 2.8
    horizon_s: float = 1.15
    sim_dt: float = 0.10
    n_v: int = 8
    n_omega: int = 15
    robot_radius_m: float = 0.28
    #extra buffer around associates / forklifts (FC pedestrian rule of thumb)
    safety_margin_m: float = 0.18
    lookahead_m: float = 1.35
    w_heading: float = 0.20
    w_clearance: float = 0.46
    w_velocity: float = 0.12
    w_path: float = 0.22
    stop_distance_m: float = 0.45


@dataclass
class DwaResult:
    v: float
    omega: float
    score: float
    n_valid: int
    n_sampled: int
    braking: bool
    best_traj: np.ndarray  #(T, 2)
    candidates: list[np.ndarray] = field(default_factory=list)


def path_lookahead(
    x: float, y: float, waypoints: list[tuple[float, float]], lookahead_m: float
) -> tuple[float, float, bool]:
    """Look ahead along the path from the nearest waypoint, not behind the robot."""
    if not waypoints:
        return x, y, True
    gx, gy = waypoints[-1]
    arrived = math.hypot(gx - x, gy - y) < 0.45
    nearest = min(range(len(waypoints)), key=lambda i: math.hypot(waypoints[i][0] - x, waypoints[i][1] - y))
    acc = 0.0
    j = nearest
    while j < len(waypoints) - 1 and acc < lookahead_m:
        ax, ay = waypoints[j]
        bx, by = waypoints[j + 1]
        acc += math.hypot(bx - ax, by - ay)
        j += 1
    tx, ty = waypoints[j]
    return tx, ty, arrived


def _cross_track(x: float, y: float, waypoints: list[tuple[float, float]]) -> float:
    if len(waypoints) < 2:
        return 0.0
    best = 1e9
    for (ax, ay), (bx, by) in zip(waypoints, waypoints[1:], strict=False):
        dx, dy = bx - ax, by - ay
        L2 = dx * dx + dy * dy
        if L2 < 1e-9:
            d = math.hypot(x - ax, y - ay)
        else:
            t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / L2))
            d = math.hypot(x - (ax + t * dx), y - (ay + t * dy))
        if d < best:
            best = d
    return best


class DwaPlanner:
    def __init__(self, config: DwaConfig | None = None) -> None:
        self.config = config or DwaConfig()

    def compute(
        self,
        state: RobotState,
        path: Path2D,
        costmap: SemanticCostmap,
        obstacles: list[DynamicObstacle],
    ) -> DwaResult:
        cfg = self.config
        lx, ly, arrived = path_lookahead(state.x, state.y, path.waypoints, cfg.lookahead_m)
        if arrived or path.empty():
            return DwaResult(
                v=0.0,
                omega=0.0,
                score=0.0,
                n_valid=0,
                n_sampled=0,
                braking=True,
                best_traj=np.zeros((1, 2)),
            )

        v_lo = max(0.0, state.v - cfg.acc_lin * cfg.sim_dt)
        v_hi = min(cfg.v_max, state.v + cfg.acc_lin * cfg.sim_dt)
        w_lo = max(-cfg.omega_max, state.omega - cfg.acc_ang * cfg.sim_dt)
        w_hi = min(cfg.omega_max, state.omega + cfg.acc_ang * cfg.sim_dt)
        vs = np.linspace(v_lo, v_hi, cfg.n_v, dtype=np.float64)
        ws = np.linspace(w_lo, w_hi, cfg.n_omega, dtype=np.float64)
        V, W = np.meshgrid(vs, ws, indexing="ij")
        V = V.ravel()
        W = W.ravel()
        n = int(V.size)
        steps = max(2, int(round(cfg.horizon_s / cfg.sim_dt)))
        dt = cfg.sim_dt

        px = np.full(n, state.x, dtype=np.float64)
        py = np.full(n, state.y, dtype=np.float64)
        th = np.full(n, state.theta, dtype=np.float64)
        traj = np.zeros((n, steps, 2), dtype=np.float64)
        valid = np.ones(n, dtype=bool)
        min_clear = np.full(n, 8.0, dtype=np.float64)
        mean_cost = np.zeros(n, dtype=np.float64)
        grid = costmap.grid
        origin_x = grid.config.origin_x
        origin_y = grid.config.origin_y
        res = grid.resolution
        lethal = costmap.lethal
        h, w = lethal.shape
        thresh = cfg.robot_radius_m + cfg.safety_margin_m

        for k in range(steps):
            t = (k + 1) * dt
            straight = np.abs(W) < 1e-9
            th_next = np.arctan2(np.sin(th + W * dt), np.cos(th + W * dt))
            px_arc = px + (V / np.where(straight, 1.0, W)) * (np.sin(th_next) - np.sin(th))
            py_arc = py - (V / np.where(straight, 1.0, W)) * (np.cos(th_next) - np.cos(th))
            px_lin = px + V * np.cos(th) * dt
            py_lin = py + V * np.sin(th) * dt
            px = np.where(straight, px_lin, px_arc)
            py = np.where(straight, py_lin, py_arc)
            th = th_next
            traj[:, k, 0] = px
            traj[:, k, 1] = py

            cols = np.floor((px - origin_x) / res).astype(np.int32)
            rows = np.floor((py - origin_y) / res).astype(np.int32)
            inb = (cols >= 0) & (cols < w) & (rows >= 0) & (rows < h)
            hit = np.ones(n, dtype=bool)
            hit[inb] = lethal[rows[inb], cols[inb]]
            valid &= inb & ~hit
            if inb.any():
                mean_cost[inb] += costmap.cost[rows[inb], cols[inb]]

            for obs in obstacles:
                ax = obs.x + obs.vx * t
                ay = obs.y + obs.vy * t
                gap = np.hypot(px - ax, py - ay) - obs.radius
                min_clear = np.minimum(min_clear, gap)

        valid &= min_clear >= thresh
        mean_cost /= float(steps)

        if not np.any(valid):
            stop = np.array([[state.x, state.y]], dtype=np.float64)
            return DwaResult(
                v=0.0,
                omega=0.0,
                score=0.0,
                n_valid=0,
                n_sampled=n,
                braking=True,
                best_traj=stop,
                candidates=[],
            )

        heading_err = np.abs(
            np.array(
                [angle_delta(float(th[i]), math.atan2(ly - py[i], lx - px[i])) for i in range(n)],
                dtype=np.float64,
            )
        )
        heading_s = 1.0 - heading_err / math.pi
        clear_s = np.clip(min_clear / 1.6, 0.0, 1.0)
        vel_s = V / max(cfg.v_max, 1e-6)
        path_s = 1.0 - np.clip(
            np.array([_cross_track(float(px[i]), float(py[i]), path.waypoints) for i in range(n)])
            / 1.2,
            0.0,
            1.0,
        )
        #penalize hugging inflated pods even if not lethal
        cost_s = 1.0 - np.clip(mean_cost, 0.0, 1.0)
        score = (
            cfg.w_heading * heading_s
            + cfg.w_clearance * clear_s
            + cfg.w_velocity * vel_s
            + cfg.w_path * path_s
            + 0.12 * cost_s
        )
        score = np.where(valid, score, -1e9)
        best = int(np.argmax(score))

        cand_idx = np.linspace(0, n - 1, num=min(18, n), dtype=int)
        candidates = [traj[i] for i in cand_idx if valid[i]]
        return DwaResult(
            v=float(V[best]),
            omega=float(W[best]),
            score=float(score[best]),
            n_valid=int(np.sum(valid)),
            n_sampled=n,
            braking=False,
            best_traj=traj[best],
            candidates=candidates,
        )

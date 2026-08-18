"""Hybrid local planner: DWA on open floor, RL in dense associate traffic.

Amazon-style safety gate: the learned policy may only command a twist whose
short rollout stays clear of pods and people. Otherwise DWA (or full stop).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from amr.control.diffdrive import RobotState
from amr.costmap import SemanticCostmap
from amr.lidar import DynamicObstacle, LidarScan
from amr.math2d import integrate_unicycle
from amr.planning.astar import Path2D
from amr.planning.dwa import DwaPlanner, DwaResult, path_lookahead
from amr.rl.actor import ActorCritic, default_weights_path
from amr.rl.features import crowd_score, observe


@dataclass
class HybridResult:
    v: float
    omega: float
    mode: str  #DWA | RL | BRAKE
    crowd: float
    confidence: float
    dwa: DwaResult


class HybridLocalPlanner:
    def __init__(self, weights: Path | None = None, crowd_threshold: float = 0.12) -> None:
        self.dwa = DwaPlanner()
        self.crowd_threshold = crowd_threshold
        path = weights if weights is not None else default_weights_path()
        self.policy: ActorCritic | None
        if path.exists():
            self.policy = ActorCritic.load(path)
        else:
            self.policy = None

    def compute(
        self,
        state: RobotState,
        path: Path2D,
        costmap: SemanticCostmap,
        obstacles: list[DynamicObstacle],
        scan: LidarScan,
        goal_xy: tuple[float, float],
    ) -> HybridResult:
        dwa = self.dwa.compute(state, path, costmap, obstacles)
        lx, ly, arrived = path_lookahead(state.x, state.y, path.waypoints, 1.35)
        crowd = crowd_score(scan)
        if arrived:
            return HybridResult(0.0, 0.0, "BRAKE", crowd, 1.0, dwa)

        use_rl = self.policy is not None and (crowd >= self.crowd_threshold or dwa.braking)
        if use_rl:
            obs = observe(scan, state, (lx, ly))
            conf = self.policy.confidence(obs)
            _, v_rl, w_rl, _ = self.policy.act(obs, greedy=True)
            if conf >= 0.20 and _rollout_clear(state, v_rl, w_rl, costmap, obstacles):
                return HybridResult(v_rl, w_rl, "RL", crowd, conf, dwa)

        if dwa.braking:
            return HybridResult(0.0, 0.0, "BRAKE", crowd, 0.0, dwa)
        return HybridResult(dwa.v, dwa.omega, "DWA", crowd, 1.0 - crowd, dwa)


def _rollout_clear(
    state: RobotState,
    v: float,
    omega: float,
    costmap: SemanticCostmap,
    obstacles: list[DynamicObstacle],
    horizon_s: float = 0.55,
    dt: float = 0.1,
) -> bool:
    x, y, th = state.x, state.y, state.theta
    t = 0.0
    r_bot = 0.30
    while t < horizon_s:
        t += dt
        x, y, th = integrate_unicycle(x, y, th, v, omega, dt)
        idx = costmap.grid.world_to_grid(x, y)
        if idx is None:
            return False
        col, row = idx
        if costmap.grid.occupied[row, col]:
            return False
        for obs in obstacles:
            ax = obs.x + obs.vx * t
            ay = obs.y + obs.vy * t
            if math.hypot(x - ax, y - ay) < r_bot + obs.radius:
                return False
    return True

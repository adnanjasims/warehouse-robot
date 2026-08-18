"""Fast aisle-crowd env for A2C. No Gymnasium required."""

from __future__ import annotations

import math

import numpy as np

from amr.control.diffdrive import DiffDrive, DriveConfig, RobotState
from amr.costmap import CostmapConfig, SemanticCostmap
from amr.lidar import DynamicObstacle, LidarConfig, LidarSimulator
from amr.occupancy_grid import CellType, GridConfig, OccupancyGrid
from amr.rl.actor import ACTIONS
from amr.rl.features import observe


def _box(size_m: float = 10.0, res: float = 0.10) -> OccupancyGrid:
    grid = OccupancyGrid(
        GridConfig(
            width=int(round(size_m / res)),
            height=int(round(size_m / res)),
            resolution_m=res,
            default_cell=CellType.AISLE,
        )
    )
    w, h = grid.width, grid.height
    grid.fill_rect_cells(0, 0, w - 1, 1, CellType.OCCUPIED)
    grid.fill_rect_cells(0, h - 2, w - 1, h - 1, CellType.OCCUPIED)
    grid.fill_rect_cells(0, 0, 1, h - 1, CellType.OCCUPIED)
    grid.fill_rect_cells(w - 2, 0, w - 1, h - 1, CellType.OCCUPIED)
    return grid


class CrowdNavEnv:
    """Unicycle + LiDAR + moving humans. Action index into ACTIONS primitives."""

    def __init__(self, n_humans: int = 3, dt: float = 0.12, seed: int = 0) -> None:
        self.dt = dt
        self.n_humans = n_humans
        self.grid = _box()
        self.costmap = SemanticCostmap(self.grid, CostmapConfig(inscribed_radius_m=0.18, inflation_radius_m=0.35))
        self.lidar = LidarSimulator(LidarConfig(beams=36, dropout_probability=0.0, range_std_m=0.0, range_std_per_meter=0.0, seed=seed))
        self.drive = DiffDrive(DriveConfig())
        self.rng = np.random.default_rng(seed)
        self.state = RobotState()
        self.goal = (8.0, 8.0)
        self.humans: list[DynamicObstacle] = []
        self._prev_dist = 0.0
        self.t = 0

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.t = 0
        self.state = RobotState(x=1.6, y=1.6, theta=0.3, v=0.3, omega=0.0)
        self.goal = (
            float(self.rng.uniform(6.5, 8.6)),
            float(self.rng.uniform(6.5, 8.6)),
        )
        self.humans = []
        for _ in range(self.n_humans):
            self.humans.append(
                DynamicObstacle(
                    x=float(self.rng.uniform(2.5, 8.0)),
                    y=float(self.rng.uniform(2.5, 8.0)),
                    vx=float(self.rng.uniform(-0.55, 0.55)),
                    vy=float(self.rng.uniform(-0.55, 0.55)),
                    radius=0.30,
                    kind="human",
                )
            )
        self._prev_dist = self._dist()
        return self._obs()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict]:
        v, w = ACTIONS[int(action)]
        self.state = self.drive.apply(self.state, v, w, self.dt)
        for h in self.humans:
            h.step(self.dt, self.grid.width_m, self.grid.height_m)
        self.t += 1
        dist = self._dist()
        progress = self._prev_dist - dist
        self._prev_dist = dist
        collided = self._collided()
        reached = dist < 0.55
        reward = 2.4 * progress - 0.03 - 0.15 * self._proximity()
        if collided:
            reward -= 8.0
        if reached:
            reward += 12.0
        done = collided or reached or self.t >= 90
        return self._obs(), float(reward), done, {"dist": dist, "collided": collided, "reached": reached}

    def _dist(self) -> float:
        return math.hypot(self.goal[0] - self.state.x, self.goal[1] - self.state.y)

    def _proximity(self) -> float:
        p = 0.0
        for h in self.humans:
            gap = math.hypot(self.state.x - h.x, self.state.y - h.y) - h.radius - 0.28
            if gap < 0.6:
                p += 0.6 - max(gap, 0.0)
        return p

    def _collided(self) -> bool:
        if self.costmap.is_lethal_world(self.state.x, self.state.y):
            return True
        for h in self.humans:
            if math.hypot(self.state.x - h.x, self.state.y - h.y) < 0.28 + h.radius:
                return True
        return False

    def _obs(self) -> np.ndarray:
        self.costmap.apply_dynamic(self.humans)
        scan = self.lidar.scan(
            self.grid, self.state.x, self.state.y, self.state.theta, self.humans, add_noise=False
        )
        return observe(scan, self.state, self.goal)

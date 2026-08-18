"""Semantic costmap: exponential inflation around pods/walls plus dynamic disks.

Cost is in [0, 1]. Cells inside the robot inscribed radius are lethal (1.0).
A* treats lethal cells as blocked and uses remaining cost as extra edge weight
so the robot prefers aisle centers.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from amr.lidar import DynamicObstacle
from amr.occupancy_grid import OccupancyGrid


@dataclass
class CostmapConfig:
    inscribed_radius_m: float = 0.22
    inflation_radius_m: float = 0.50
    decay_lambda: float = 4.0
    lethal_cost: float = 1.0
    horizon_s: float = 1.2


class SemanticCostmap:
    def __init__(self, grid: OccupancyGrid, config: CostmapConfig | None = None) -> None:
        self.grid = grid
        self.config = config or CostmapConfig()
        self.cost = np.zeros((grid.height, grid.width), dtype=np.float32)
        self._static = np.zeros_like(self.cost)
        self.update_static()

    def update_static(self) -> None:
        self._static = self._inflate(self.grid.occupied)
        self.cost = self._static.copy()

    def apply_dynamic(self, obstacles: list[DynamicObstacle]) -> None:
        """Overlay predicted agent footprints on the cached static layer."""
        dyn = np.zeros_like(self.grid.occupied)
        cfg = self.config
        steps = max(1, int(round(cfg.horizon_s / 0.25)))
        for obs in obstacles:
            for k in range(steps + 1):
                t = k * 0.25
                self._stamp_disk(dyn, obs.x + obs.vx * t, obs.y + obs.vy * t, obs.radius)
        extra = self._inflate(dyn)
        self.cost = np.maximum(self._static, extra)

    @property
    def lethal(self) -> np.ndarray:
        return self.cost >= (self.config.lethal_cost - 1e-6)

    def cost_world(self, x: float, y: float) -> float:
        idx = self.grid.world_to_grid(x, y)
        if idx is None:
            return self.config.lethal_cost
        col, row = idx
        return float(self.cost[row, col])

    def is_lethal_world(self, x: float, y: float) -> bool:
        idx = self.grid.world_to_grid(x, y)
        if idx is None:
            return True
        col, row = idx
        return bool(self.lethal[row, col])

    def _stamp_disk(self, mask: np.ndarray, x: float, y: float, radius_m: float) -> None:
        idx = self.grid.world_to_grid(x, y)
        if idx is None or radius_m <= 0:
            return
        col, row = idx
        rad = int(np.ceil(radius_m / self.grid.resolution))
        r2 = radius_m * radius_m
        h, w = mask.shape
        r0, r1 = max(0, row - rad), min(h, row + rad + 1)
        c0, c1 = max(0, col - rad), min(w, col + rad + 1)
        for r in range(r0, r1):
            for c in range(c0, c1):
                wx, wy = self.grid.grid_to_world(c, r)
                if (wx - x) ** 2 + (wy - y) ** 2 <= r2:
                    mask[r, c] = True

    def _inflate(self, occupied: np.ndarray) -> np.ndarray:
        dist_cells = _distance_transform_4(occupied)
        dist_m = dist_cells * self.grid.resolution
        cfg = self.config
        cost = np.zeros_like(dist_m, dtype=np.float32)
        lethal = dist_m <= cfg.inscribed_radius_m
        horizon = cfg.inscribed_radius_m + cfg.inflation_radius_m
        band = (~lethal) & (dist_m < horizon)
        gap = dist_m[band] - cfg.inscribed_radius_m
        cost[lethal] = cfg.lethal_cost
        cost[band] = np.exp(-cfg.decay_lambda * gap).astype(np.float32)
        cost[occupied] = cfg.lethal_cost
        return cost


def _distance_transform_4(occupied: np.ndarray) -> np.ndarray:
    """Multi-source 4-connected distance in cells. Occupied cells are 0."""
    h, w = occupied.shape
    inf = float(h + w + 4)
    dist = np.full((h, w), inf, dtype=np.float32)
    q: deque[tuple[int, int]] = deque()
    ys, xs = np.nonzero(occupied)
    for r, c in zip(ys.tolist(), xs.tolist(), strict=False):
        dist[r, c] = 0.0
        q.append((r, c))
    while q:
        r, c = q.popleft()
        d = dist[r, c] + 1.0
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and dist[nr, nc] > d:
                dist[nr, nc] = d
                q.append((nr, nc))
    return dist

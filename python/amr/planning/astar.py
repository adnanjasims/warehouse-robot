"""Grid A* with 8-connected moves, selectable heuristic, and string pulling."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from enum import Enum
from itertools import count

import numpy as np

from amr.costmap import SemanticCostmap
from amr.occupancy_grid import OccupancyGrid


class Heuristic(str, Enum):
    EUCLIDEAN = "euclidean"
    CHEBYSHEV = "chebyshev"
    MANHATTAN = "manhattan"


@dataclass
class PlannerConfig:
    heuristic: Heuristic = Heuristic.EUCLIDEAN
    allow_diagonal: bool = True
    smooth: bool = True
    cost_weight: float = 1.5


@dataclass
class Path2D:
    cells: list[tuple[int, int]] = field(default_factory=list)
    waypoints: list[tuple[float, float]] = field(default_factory=list)
    length_m: float = 0.0
    nodes_expanded: int = 0

    def empty(self) -> bool:
        return len(self.waypoints) < 2


class GlobalPlanner:
    _ORTH = ((1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0))
    _DIAG = (
        (1, 1, math.sqrt(2.0)),
        (1, -1, math.sqrt(2.0)),
        (-1, 1, math.sqrt(2.0)),
        (-1, -1, math.sqrt(2.0)),
    )

    def __init__(self, config: PlannerConfig | None = None) -> None:
        self.config = config or PlannerConfig()

    def plan(
        self,
        grid: OccupancyGrid,
        start_xy: tuple[float, float],
        goal_xy: tuple[float, float],
        costmap: SemanticCostmap | None = None,
    ) -> Path2D:
        lethal = costmap.lethal if costmap is not None else grid.occupied
        traversal = costmap.cost if costmap is not None else lethal.astype(np.float32)
        start = grid.nearest_free(start_xy[0], start_xy[1], lethal)
        goal = grid.nearest_free(goal_xy[0], goal_xy[1], lethal)
        if start is None or goal is None:
            return Path2D()
        sc, sr = start
        gc, gr = goal
        if lethal[sr, sc] or lethal[gr, gc]:
            return Path2D()

        h, w = lethal.shape
        neighbors = list(self._ORTH)
        if self.config.allow_diagonal:
            neighbors.extend(self._DIAG)

        g_score = np.full((h, w), np.inf, dtype=np.float64)
        parent = np.full((h, w), -1, dtype=np.int32)
        g_score[sr, sc] = 0.0
        heap: list[tuple[float, int, float, int, int]] = []
        tie = count()
        heapq.heappush(heap, (self._h(sc, sr, gc, gr), next(tie), 0.0, sc, sr))
        expanded = 0
        found = False

        while heap:
            _, _, g_pop, c, r = heapq.heappop(heap)
            if g_pop > g_score[r, c] + 1e-12:
                continue
            g_here = g_score[r, c]
            if c == gc and r == gr:
                found = True
                break
            expanded += 1
            for dc, dr, step in neighbors:
                nc, nr = c + dc, r + dr
                if nc < 0 or nr < 0 or nc >= w or nr >= h:
                    continue
                if lethal[nr, nc]:
                    continue
                if abs(dc) + abs(dr) == 2:
                    if lethal[r, nc] or lethal[nr, c]:
                        continue
                tentative = g_here + step * (1.0 + self.config.cost_weight * float(traversal[nr, nc]))
                if tentative + 1e-12 >= g_score[nr, nc]:
                    continue
                g_score[nr, nc] = tentative
                parent[nr, nc] = r * w + c
                f = tentative + self._h(nc, nr, gc, gr)
                heapq.heappush(heap, (f, next(tie), tentative, nc, nr))

        if not found:
            return Path2D(nodes_expanded=expanded)

        cells: list[tuple[int, int]] = []
        c, r = gc, gr
        while True:
            cells.append((c, r))
            p = int(parent[r, c])
            if p < 0:
                break
            r, c = p // w, p % w
            if (c, r) == (sc, sr):
                cells.append((c, r))
                break
        cells.reverse()
        waypoints = [grid.grid_to_world(c, r) for c, r in cells]
        if self.config.smooth and len(waypoints) >= 3:
            waypoints = self._string_pull(grid, waypoints, lethal)
        length = 0.0
        for a, b in zip(waypoints, waypoints[1:], strict=False):
            length += math.hypot(b[0] - a[0], b[1] - a[1])
        return Path2D(cells=cells, waypoints=waypoints, length_m=length, nodes_expanded=expanded)

    def _h(self, c: int, r: int, gc: int, gr: int) -> float:
        dx = abs(c - gc)
        dy = abs(r - gr)
        kind = self.config.heuristic
        if kind is Heuristic.MANHATTAN:
            return float(dx + dy)
        if kind is Heuristic.CHEBYSHEV:
            return float(max(dx, dy))
        return math.hypot(dx, dy)

    def _string_pull(
        self,
        grid: OccupancyGrid,
        pts: list[tuple[float, float]],
        lethal: np.ndarray,
    ) -> list[tuple[float, float]]:
        if len(pts) < 3:
            return pts
        out = [pts[0]]
        i = 0
        while i < len(pts) - 1:
            j = len(pts) - 1
            while j > i + 1:
                if _clear(grid, lethal, pts[i], pts[j]):
                    break
                j -= 1
            out.append(pts[j])
            i = j
        return out


def _clear(
    grid: OccupancyGrid, lethal: np.ndarray, a: tuple[float, float], b: tuple[float, float]
) -> bool:
    x0, y0 = a
    x1, y1 = b
    dx, dy = x1 - x0, y1 - y0
    dist = math.hypot(dx, dy)
    n = max(2, int(math.ceil(dist / (grid.resolution * 0.5))))
    for k in range(1, n):
        t = k / n
        idx = grid.world_to_grid(x0 + t * dx, y0 + t * dy)
        if idx is None:
            return False
        col, row = idx
        if lethal[row, col]:
            return False
    return True

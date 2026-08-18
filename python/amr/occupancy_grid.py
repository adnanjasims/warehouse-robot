"""Minimal 2-D occupancy grid used by the Python LiDAR simulator.

Coordinate convention matches the C++ engine:
cell (0, 0) is lower-left; ``grid_to_world`` returns the cell center.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import IntEnum

import numpy as np


class CellType(IntEnum):
    UNKNOWN = 0
    FREE = 1
    OCCUPIED = 2
    AISLE = 3
    POD = 4
    CHARGING_PAD = 5
    PICK_STATION = 6
    RESTRICTED = 7


SOLID = frozenset({CellType.OCCUPIED, CellType.POD, CellType.RESTRICTED})


@dataclass(frozen=True)
class GridConfig:
    width: int
    height: int
    resolution_m: float = 0.05
    origin_x: float = 0.0
    origin_y: float = 0.0
    default_cell: CellType = CellType.AISLE


class OccupancyGrid:
    """Row-major semantic map. ``cells[row, col]`` with row 0 at y = origin."""

    def __init__(self, config: GridConfig) -> None:
        if config.width <= 0 or config.height <= 0:
            raise ValueError("width and height must be > 0")
        if not np.isfinite(config.resolution_m) or config.resolution_m <= 0:
            raise ValueError("resolution_m must be finite and > 0")
        self.config = config
        self.cells = np.full(
            (config.height, config.width), int(config.default_cell), dtype=np.uint8
        )
        self._refresh_occupied()

    def _refresh_occupied(self) -> None:
        self.occupied = (
            (self.cells == int(CellType.OCCUPIED))
            | (self.cells == int(CellType.POD))
            | (self.cells == int(CellType.RESTRICTED))
        )

    @property
    def width(self) -> int:
        return self.config.width

    @property
    def height(self) -> int:
        return self.config.height

    @property
    def resolution(self) -> float:
        return self.config.resolution_m

    @property
    def width_m(self) -> float:
        return self.width * self.resolution

    @property
    def height_m(self) -> float:
        return self.height * self.resolution

    def in_bounds(self, col: int, row: int) -> bool:
        return 0 <= col < self.width and 0 <= row < self.height

    def world_to_grid(self, x: float, y: float) -> tuple[int, int] | None:
        col = int(np.floor((x - self.config.origin_x) / self.resolution))
        row = int(np.floor((y - self.config.origin_y) / self.resolution))
        if not self.in_bounds(col, row):
            return None
        return col, row

    def grid_to_world(self, col: int, row: int) -> tuple[float, float]:
        if not self.in_bounds(col, row):
            raise IndexError(f"grid index ({col}, {row}) out of bounds")
        half = self.resolution * 0.5
        return (
            self.config.origin_x + col * self.resolution + half,
            self.config.origin_y + row * self.resolution + half,
        )

    def fill_rect_cells(
        self, col0: int, row0: int, col1: int, row1: int, cell: CellType
    ) -> None:
        c_lo, c_hi = sorted((col0, col1))
        r_lo, r_hi = sorted((row0, row1))
        c_lo = max(0, c_lo)
        r_lo = max(0, r_lo)
        c_hi = min(self.width - 1, c_hi)
        r_hi = min(self.height - 1, r_hi)
        self.cells[r_lo : r_hi + 1, c_lo : c_hi + 1] = int(cell)
        self._refresh_occupied()

    def stamp_disk(self, x: float, y: float, radius_m: float, cell: CellType) -> None:
        if radius_m <= 0:
            return
        idx = self.world_to_grid(x, y)
        if idx is None:
            return
        rad_cells = int(np.ceil(radius_m / self.resolution))
        col, row = idx
        r2 = radius_m * radius_m
        for r in range(max(0, row - rad_cells), min(self.height, row + rad_cells + 1)):
            for c in range(max(0, col - rad_cells), min(self.width, col + rad_cells + 1)):
                wx, wy = self.grid_to_world(c, r)
                if (wx - x) ** 2 + (wy - y) ** 2 <= r2:
                    self.cells[r, c] = int(cell)
        self._refresh_occupied()

    @classmethod
    def make_warehouse_demo(
        cls,
        width_m: float = 20.0,
        height_m: float = 16.0,
        resolution_m: float = 0.05,
        aisle_count: int = 5,
    ) -> OccupancyGrid:
        if width_m <= 1.0 or height_m <= 1.0:
            raise ValueError("map extent must be > 1 m")
        if aisle_count < 1:
            raise ValueError("aisle_count must be >= 1")
        cfg = GridConfig(
            width=int(round(width_m / resolution_m)),
            height=int(round(height_m / resolution_m)),
            resolution_m=resolution_m,
            default_cell=CellType.AISLE,
        )
        grid = cls(cfg)
        w, h = grid.width, grid.height
        grid.fill_rect_cells(0, 0, w - 1, 1, CellType.OCCUPIED)
        grid.fill_rect_cells(0, h - 2, w - 1, h - 1, CellType.OCCUPIED)
        grid.fill_rect_cells(0, 0, 1, h - 1, CellType.OCCUPIED)
        grid.fill_rect_cells(w - 2, 0, w - 1, h - 1, CellType.OCCUPIED)

        pad_h = max(2, int(round(0.8 / resolution_m)))
        grid.fill_rect_cells(4, 2, w // 3, 2 + pad_h, CellType.CHARGING_PAD)
        station_w = max(2, int(round(1.0 / resolution_m)))
        grid.fill_rect_cells(w - 2 - station_w, h // 4, w - 3, (3 * h) // 4, CellType.PICK_STATION)

        margin = max(6, int(round(1.2 / resolution_m)))
        usable_w = w - 2 * margin
        aisle_w = max(3, int(round(1.1 / resolution_m)))
        block_h = max(4, int(round(2.4 / resolution_m)))
        gap_h = max(3, int(round(1.0 / resolution_m)))
        remaining = usable_w - aisle_w * (aisle_count + 1)
        pod_w = max(3, remaining // max(1, aisle_count))
        cursor = margin + aisle_w
        for _ in range(aisle_count):
            y = margin
            while y + block_h < h - margin:
                grid.fill_rect_cells(
                    cursor, y, cursor + pod_w - 1, y + block_h - 1, CellType.POD
                )
                y += block_h + gap_h
            cursor += pod_w + aisle_w
        return grid

    def first_aisle_x(self) -> float:
        """World x of the center of the western-most north-south aisle."""
        res = self.resolution
        margin = max(6, int(round(1.2 / res)))
        aisle_w = max(3, int(round(1.1 / res)))
        col = margin + aisle_w // 2
        return self.grid_to_world(col, 0)[0]

    def pick_station_xy(self) -> tuple[float, float]:
        ys, xs = np.nonzero(self.cells == int(CellType.PICK_STATION))
        if ys.size == 0:
            return self.width_m - 1.5, self.height_m * 0.5
        return self.grid_to_world(int(xs.mean()), int(ys.mean()))

    def line_of_sight(self, x0: float, y0: float, x1: float, y1: float) -> bool:
        dx = x1 - x0
        dy = y1 - y0
        dist = float(np.hypot(dx, dy))
        if dist < self.resolution * 0.5:
            return True
        n = max(2, int(np.ceil(dist / (self.resolution * 0.5))))
        for i in range(1, n):
            t = i / n
            idx = self.world_to_grid(x0 + t * dx, y0 + t * dy)
            if idx is None:
                return False
            col, row = idx
            if self.occupied[row, col]:
                return False
        return True

    def nearest_free(
        self, x: float, y: float, blocked: np.ndarray | None = None
    ) -> tuple[int, int] | None:
        """BFS snap to the closest cell that is in-bounds and not blocked."""
        mask = self.occupied if blocked is None else blocked
        start = self.world_to_grid(x, y)
        if start is None:
            x = min(max(x, self.config.origin_x + self.resolution), self.width_m - self.resolution)
            y = min(max(y, self.config.origin_y + self.resolution), self.height_m - self.resolution)
            start = self.world_to_grid(x, y)
            if start is None:
                return None
        sc, sr = start
        if not mask[sr, sc]:
            return sc, sr
        seen = np.zeros_like(mask, dtype=bool)
        q: deque[tuple[int, int]] = deque([(sr, sc)])
        seen[sr, sc] = True
        while q:
            r, c = q.popleft()
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nr, nc = r + dr, c + dc
                if not self.in_bounds(nc, nr) or seen[nr, nc]:
                    continue
                if not mask[nr, nc]:
                    return nc, nr
                seen[nr, nc] = True
                q.append((nr, nc))
        return None

"""Shared warehouse grids for unit tests."""

from __future__ import annotations

from amr.occupancy_grid import CellType, GridConfig, OccupancyGrid


def empty_box(size_m: float = 10.0, res: float = 0.05) -> OccupancyGrid:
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

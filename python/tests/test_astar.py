"""Tests for A* global planner and string-pull smoothing."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

_PYTHON_ROOT = Path(__file__).resolve().parents[1]
if str(_PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(_PYTHON_ROOT))

from amr.costmap import SemanticCostmap
from amr.occupancy_grid import CellType, OccupancyGrid
from amr.planning import GlobalPlanner, Heuristic, PlannerConfig
from tests.helpers import empty_box


class AStarTests(unittest.TestCase):
    def test_straight_line_in_empty_box(self) -> None:
        grid = empty_box(8.0, 0.1)
        planner = GlobalPlanner(PlannerConfig(smooth=True, allow_diagonal=True))
        path = planner.plan(grid, (1.5, 1.5), (6.5, 1.5))
        self.assertFalse(path.empty())
        self.assertGreater(path.length_m, 4.5)
        self.assertLess(path.length_m, 6.0)
        for x, y in path.waypoints:
            idx = grid.world_to_grid(x, y)
            self.assertIsNotNone(idx)
            col, row = idx  # type: ignore[misc]
            self.assertFalse(grid.occupied[row, col])

    def test_goes_around_wall(self) -> None:
        grid = empty_box(10.0, 0.1)
        #Vertical wall with a gap at the top.
        grid.fill_rect_cells(50, 2, 51, 70, CellType.OCCUPIED)
        planner = GlobalPlanner(PlannerConfig(heuristic=Heuristic.EUCLIDEAN))
        path = planner.plan(grid, (2.0, 2.0), (8.0, 2.0))
        self.assertFalse(path.empty())
        xs = [p[0] for p in path.waypoints]
        self.assertGreater(max(xs), 5.0)
        for c, r in path.cells:
            self.assertFalse(grid.occupied[r, c])

    def test_unreachable_returns_empty(self) -> None:
        grid = empty_box(6.0, 0.1)
        grid.fill_rect_cells(2, 2, grid.width - 3, grid.height - 3, CellType.OCCUPIED)
        planner = GlobalPlanner()
        path = planner.plan(grid, (0.3, 0.3), (5.5, 5.5))
        self.assertTrue(path.empty())

    def test_smoothing_does_not_cut_corners(self) -> None:
        grid = empty_box(8.0, 0.1)
        grid.fill_rect_cells(30, 10, 50, 50, CellType.POD)
        planner = GlobalPlanner(PlannerConfig(smooth=True))
        path = planner.plan(grid, (1.2, 1.2), (6.5, 6.5))
        self.assertFalse(path.empty())
        for a, b in zip(path.waypoints, path.waypoints[1:], strict=False):
            self.assertTrue(grid.line_of_sight(a[0], a[1], b[0], b[1]))

    def test_warehouse_aisle_to_pick_station(self) -> None:
        grid = OccupancyGrid.make_warehouse_demo(12.0, 10.0, 0.1, 3)
        cmap = SemanticCostmap(grid)
        planner = GlobalPlanner()
        start = (grid.first_aisle_x(), 2.5)
        goal = grid.pick_station_xy()
        path = planner.plan(grid, start, goal, cmap)
        self.assertFalse(path.empty(), "expected a path through warehouse aisles")
        self.assertGreater(path.length_m, 5.0)
        self.assertGreater(path.nodes_expanded, 0)
        #Last waypoint should be near the pick station.
        gx, gy = path.waypoints[-1]
        self.assertLess(math.hypot(gx - goal[0], gy - goal[1]), 1.2)


if __name__ == "__main__":
    unittest.main()

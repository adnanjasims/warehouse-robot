"""Tests for semantic costmap inflation."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_PYTHON_ROOT = Path(__file__).resolve().parents[1]
if str(_PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(_PYTHON_ROOT))

from amr.costmap import CostmapConfig, SemanticCostmap
from amr.lidar import DynamicObstacle
from amr.occupancy_grid import CellType
from tests.helpers import empty_box


class CostmapTests(unittest.TestCase):
    def test_occupied_is_lethal(self) -> None:
        grid = empty_box()
        cmap = SemanticCostmap(grid, CostmapConfig(inscribed_radius_m=0.2, inflation_radius_m=0.4))
        self.assertTrue(cmap.lethal[0, 0])
        self.assertGreaterEqual(float(cmap.cost[0, 0]), 1.0 - 1e-6)

    def test_decay_falls_off_with_distance(self) -> None:
        grid = empty_box(8.0, 0.05)
        cmap = SemanticCostmap(grid, CostmapConfig(inscribed_radius_m=0.15, inflation_radius_m=0.6))
        #Center of an empty box should be cheaper than a cell next to the wall.
        mid = grid.world_to_grid(4.0, 4.0)
        near = grid.world_to_grid(0.35, 4.0)
        assert mid is not None and near is not None
        self.assertLess(float(cmap.cost[mid[1], mid[0]]), float(cmap.cost[near[1], near[0]]))
        self.assertLess(float(cmap.cost[mid[1], mid[0]]), 0.2)

    def test_dynamic_obstacle_raises_cost(self) -> None:
        grid = empty_box(8.0, 0.05)
        cmap = SemanticCostmap(grid)
        mid = grid.world_to_grid(4.0, 4.0)
        assert mid is not None
        before = float(cmap.cost[mid[1], mid[0]])
        cmap.apply_dynamic([DynamicObstacle(x=4.0, y=4.0, vx=0.0, vy=0.0, radius=0.4)])
        after = float(cmap.cost[mid[1], mid[0]])
        self.assertGreater(after, before)
        self.assertTrue(cmap.is_lethal_world(4.0, 4.0))

    def test_aisle_stays_open_in_warehouse(self) -> None:
        from amr.occupancy_grid import OccupancyGrid

        grid = OccupancyGrid.make_warehouse_demo(12.0, 10.0, 0.1, 3)
        cmap = SemanticCostmap(grid)
        x = grid.first_aisle_x()
        idx = grid.world_to_grid(x, 5.0)
        assert idx is not None
        self.assertFalse(cmap.lethal[idx[1], idx[0]], "aisle should remain passable")
        self.assertTrue(grid.cells[idx[1], idx[0]] in (int(CellType.AISLE), int(CellType.FREE)))


if __name__ == "__main__":
    unittest.main()

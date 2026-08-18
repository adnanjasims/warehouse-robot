"""Unit tests for the Python 2-D LiDAR simulator. Run from repo root:

    PYTHONPATH=python python -m unittest tests.test_lidar
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

_PYTHON_ROOT = Path(__file__).resolve().parents[1]
if str(_PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(_PYTHON_ROOT))

import numpy as np

from amr.lidar import DynamicObstacle, HitType, LidarConfig, LidarSimulator
from amr.occupancy_grid import CellType, OccupancyGrid
from tests.helpers import empty_box


class OccupancyGridTests(unittest.TestCase):
    def test_world_grid_roundtrip(self) -> None:
        grid = empty_box()
        col, row = 12, 7
        x, y = grid.grid_to_world(col, row)
        back = grid.world_to_grid(x, y)
        self.assertEqual(back, (col, row))

    def test_warehouse_has_pods_and_walls(self) -> None:
        grid = OccupancyGrid.make_warehouse_demo(12.0, 10.0, 0.1, 3)
        self.assertGreater(int(grid.occupied.sum()), 0)
        self.assertTrue(np.any(grid.cells == int(CellType.POD)))


class LidarTests(unittest.TestCase):
    def test_east_beam_hits_wall(self) -> None:
        grid = empty_box(10.0, 0.05)
        lidar = LidarSimulator(
            LidarConfig(beams=1, fov_rad=1e-9, angle_min_rad=0.0, range_std_m=0.0,
                        range_std_per_meter=0.0, dropout_probability=0.0, seed=0)
        )
        scan = lidar.scan(grid, x=5.0, y=5.0, heading=0.0, add_noise=False)
        self.assertEqual(scan.beams, 1)
        self.assertEqual(int(scan.hit_type[0]), HitType.STATIC)
        #Inner face of the 2-cell east wall is at x ~ 9.90 m.
        self.assertAlmostEqual(float(scan.ranges[0]), 4.90, delta=0.12)

    def test_dynamic_obstacle_beats_wall(self) -> None:
        grid = empty_box(10.0, 0.05)
        lidar = LidarSimulator(
            LidarConfig(beams=1, fov_rad=1e-9, angle_min_rad=0.0, range_std_m=0.0,
                        range_std_per_meter=0.0, dropout_probability=0.0, seed=1)
        )
        agent = DynamicObstacle(x=6.5, y=5.0, vx=0.0, vy=0.0, radius=0.3, kind="human")
        scan = lidar.scan(grid, 5.0, 5.0, 0.0, obstacles=[agent], add_noise=False)
        self.assertEqual(int(scan.hit_type[0]), HitType.DYNAMIC)
        self.assertLess(float(scan.ranges[0]), 1.4)

    def test_dropout_rate(self) -> None:
        grid = empty_box()
        lidar = LidarSimulator(
            LidarConfig(beams=360, dropout_probability=0.2, range_std_m=0.0,
                        range_std_per_meter=0.0, seed=3)
        )
        scan = lidar.scan(grid, 5.0, 5.0, 0.0)
        rate = scan.counts()["dropout"] / scan.beams
        self.assertGreater(rate, 0.08)
        self.assertLess(rate, 0.35)
        self.assertTrue(np.isnan(scan.ranges[scan.hit_type == HitType.DROPOUT]).all())

    def test_full_scan_size_and_finite_static(self) -> None:
        grid = OccupancyGrid.make_warehouse_demo()
        lidar = LidarSimulator(LidarConfig(beams=120, dropout_probability=0.0, seed=4))
        x = grid.first_aisle_x()
        scan = lidar.scan(grid, x, 3.0, math.pi / 2, add_noise=False)
        self.assertEqual(scan.beams, 120)
        self.assertGreater(scan.counts()["static"], 80)
        self.assertEqual(scan.endpoints(x, 3.0).shape, (120, 2))

    def test_rejects_bad_config(self) -> None:
        with self.assertRaises(ValueError):
            LidarSimulator(LidarConfig(beams=0))
        with self.assertRaises(ValueError):
            LidarSimulator(LidarConfig(range_min_m=5.0, range_max_m=1.0))


if __name__ == "__main__":
    unittest.main()

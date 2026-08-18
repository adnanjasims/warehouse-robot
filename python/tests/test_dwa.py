"""Tests for DWA local planner and accel-limited drive."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_PYTHON_ROOT = Path(__file__).resolve().parents[1]
if str(_PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(_PYTHON_ROOT))

from amr.control.diffdrive import DiffDrive, DriveConfig, RobotState
from amr.costmap import SemanticCostmap
from amr.lidar import DynamicObstacle
from amr.planning.astar import GlobalPlanner, Path2D
from amr.planning.dwa import DwaPlanner, path_lookahead
from tests.helpers import empty_box


class DriveTests(unittest.TestCase):
    def test_accel_limit_caps_step(self) -> None:
        drive = DiffDrive(DriveConfig(acc_lin=1.0, acc_ang=2.0, v_max=1.2))
        s0 = RobotState(x=0.0, y=0.0, theta=0.0, v=0.0, omega=0.0)
        s1 = drive.apply(s0, v_cmd=1.2, omega_cmd=0.0, dt=0.05)
        self.assertLess(s1.v, 0.12)
        self.assertGreater(s1.v, 0.0)
        self.assertGreater(s1.x, 0.0)


class DwaTests(unittest.TestCase):
    def test_open_aisle_drives_forward(self) -> None:
        grid = empty_box(10.0, 0.1)
        cmap = SemanticCostmap(grid)
        path = GlobalPlanner().plan(grid, (1.5, 5.0), (8.5, 5.0), cmap)
        self.assertFalse(path.empty())
        dwa = DwaPlanner()
        state = RobotState(x=1.5, y=5.0, theta=0.0, v=0.4, omega=0.0)
        result = dwa.compute(state, path, cmap, obstacles=[])
        self.assertGreater(result.n_valid, 0)
        self.assertFalse(result.braking)
        self.assertGreater(result.v, 0.15)
        self.assertLess(abs(result.omega), 1.2)

    def test_rejects_arc_through_associate(self) -> None:
        grid = empty_box(10.0, 0.1)
        cmap = SemanticCostmap(grid)
        path = Path2D(waypoints=[(1.5, 5.0), (8.5, 5.0)], length_m=7.0, nodes_expanded=1)
        human = DynamicObstacle(x=3.2, y=5.0, vx=0.0, vy=0.0, radius=0.35, kind="human")
        dwa = DwaPlanner()
        state = RobotState(x=1.5, y=5.0, theta=0.0, v=0.6, omega=0.0)
        blocked = dwa.compute(state, path, cmap, obstacles=[human])
        clear = dwa.compute(state, path, cmap, obstacles=[])
        self.assertGreater(clear.n_valid, 0)
        #either yaw away, slow down, or fully brake - never ignore the person
        if blocked.braking:
            self.assertEqual(blocked.v, 0.0)
        else:
            self.assertGreater(blocked.n_valid, 0)
            self.assertTrue(abs(blocked.omega) > 0.15 or blocked.v < clear.v - 0.05)

    def test_lookahead_arrived(self) -> None:
        lx, ly, arrived = path_lookahead(8.8, 5.0, [(1.0, 5.0), (9.0, 5.0)], 1.0)
        self.assertTrue(arrived)
        self.assertAlmostEqual(lx, 9.0, places=3)


if __name__ == "__main__":
    unittest.main()

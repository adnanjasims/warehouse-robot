"""Tests for the numpy A2C policy and DWA/RL hybrid gate."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

_PYTHON_ROOT = Path(__file__).resolve().parents[1]
if str(_PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(_PYTHON_ROOT))

import numpy as np

from amr.control.diffdrive import RobotState
from amr.costmap import SemanticCostmap
from amr.lidar import LidarConfig, LidarSimulator
from amr.planning.astar import Path2D
from amr.rl.actor import ActorCritic, N_ACTIONS
from amr.rl.env import CrowdNavEnv
from amr.rl.features import OBS_DIM, crowd_score, observe
from amr.rl.hybrid import HybridLocalPlanner
from tests.helpers import empty_box


class FeatureTests(unittest.TestCase):
    def test_observe_shape(self) -> None:
        grid = empty_box(8.0, 0.1)
        lidar = LidarSimulator(LidarConfig(beams=36, dropout_probability=0.0, range_std_m=0.0, range_std_per_meter=0.0))
        scan = lidar.scan(grid, 4.0, 4.0, 0.0, add_noise=False)
        obs = observe(scan, RobotState(x=4.0, y=4.0, theta=0.0, v=0.4), (7.0, 4.0))
        self.assertEqual(obs.shape, (OBS_DIM,))
        self.assertTrue(np.all(np.isfinite(obs)))
        self.assertGreater(crowd_score(scan), -0.01)


class ActorTests(unittest.TestCase):
    def test_act_and_roundtrip(self) -> None:
        rng = np.random.default_rng(0)
        net = ActorCritic(rng)
        obs = rng.random(OBS_DIM).astype(np.float32)
        a, v, w, value = net.act(obs, greedy=True)
        self.assertTrue(0 <= a < N_ACTIONS)
        self.assertGreaterEqual(v, 0.0)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "rl.npz"
            net.save(path)
            loaded = ActorCritic.load(path)
            a2, _, _, _ = loaded.act(obs, greedy=True)
            self.assertEqual(a, a2)

    def test_update_changes_logits(self) -> None:
        rng = np.random.default_rng(1)
        net = ActorCritic(rng)
        obs = rng.random(OBS_DIM).astype(np.float32)
        pi0, _, _, _ = net.forward(obs)
        net.update(obs, action=1, advantage=1.5, value_target=2.0, lr=1e-2)
        pi1, _, _, _ = net.forward(obs)
        self.assertFalse(np.allclose(pi0, pi1))


class EnvTests(unittest.TestCase):
    def test_env_step(self) -> None:
        env = CrowdNavEnv(n_humans=2, seed=3)
        obs = env.reset(seed=3)
        self.assertEqual(obs.shape, (OBS_DIM,))
        nxt, reward, done, info = env.step(1)
        self.assertEqual(nxt.shape, (OBS_DIM,))
        self.assertTrue(np.isfinite(reward))
        self.assertIn("collided", info)


class HybridTests(unittest.TestCase):
    def test_open_space_uses_dwa_without_weights(self) -> None:
        grid = empty_box(8.0, 0.1)
        cmap = SemanticCostmap(grid)
        lidar = LidarSimulator(LidarConfig(beams=36, dropout_probability=0.0, range_std_m=0.0, range_std_per_meter=0.0))
        scan = lidar.scan(grid, 2.0, 4.0, 0.0, add_noise=False)
        path = Path2D(waypoints=[(2.0, 4.0), (6.5, 4.0)], length_m=4.5, nodes_expanded=1)
        planner = HybridLocalPlanner(weights=Path("/no/such/rl.npz"))
        self.assertIsNone(planner.policy)
        out = planner.compute(
            RobotState(x=2.0, y=4.0, theta=0.0, v=0.4),
            path,
            cmap,
            [],
            scan,
            (6.5, 4.0),
        )
        self.assertEqual(out.mode, "DWA")
        self.assertGreater(out.v, 0.05)


if __name__ == "__main__":
    unittest.main()

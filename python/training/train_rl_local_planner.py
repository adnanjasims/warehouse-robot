"""Train a discrete A2C local policy on LiDAR + goal, then save weights.

  python python/training/train_rl_local_planner.py --episodes 120
  python python/training/train_rl_local_planner.py --smoke
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_PYTHON_ROOT = Path(__file__).resolve().parents[1]
if str(_PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(_PYTHON_ROOT))

import numpy as np

from amr.rl.actor import ActorCritic, default_weights_path
from amr.rl.env import CrowdNavEnv


def train(episodes: int, seed: int, out: Path) -> ActorCritic:
    rng = np.random.default_rng(seed)
    env = CrowdNavEnv(seed=seed)
    net = ActorCritic(rng)
    gamma = 0.97
    returns_hist: list[float] = []
    for ep in range(episodes):
        obs = env.reset(seed=seed + ep)
        traj: list[tuple[np.ndarray, int, float, float]] = []
        done = False
        while not done:
            a, _, _, value = net.act(obs, greedy=False, rng=rng)
            nxt, reward, done, _ = env.step(a)
            traj.append((obs, a, reward, value))
            obs = nxt
        #bootstrap last value
        _, last_v, _, _ = net.forward(obs)
        g = 0.0 if done else last_v
        ep_ret = 0.0
        for obs_t, a_t, r_t, v_t in reversed(traj):
            g = r_t + gamma * g
            adv = g - v_t
            net.update(obs_t, a_t, advantage=float(np.clip(adv, -8.0, 8.0)), value_target=g, lr=2.5e-4)
            ep_ret += r_t
        returns_hist.append(ep_ret)
        if (ep + 1) % 20 == 0 or ep == 0:
            mean_r = float(np.mean(returns_hist[-20:]))
            print(f"ep {ep+1:4d}/{episodes}  return={ep_ret:7.2f}  mean20={mean_r:7.2f}")
    net.save(out)
    print(f"saved {out}")
    return net


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=80)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=default_weights_path())
    parser.add_argument("--smoke", action="store_true", help="2 short episodes then save")
    args = parser.parse_args()
    n = 2 if args.smoke else args.episodes
    train(n, args.seed, args.out)


if __name__ == "__main__":
    main()

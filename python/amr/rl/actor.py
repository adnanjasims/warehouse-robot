"""Discrete actor-critic (numpy) for local warehouse navigation.

Actions are kinematic primitives. A2C updates run in the training script;
inference is greedy argmax with softmax confidence for the DWA hybrid gate.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from amr.rl.features import OBS_DIM

#stop, cruise, left, right, hard left, hard right
ACTIONS: tuple[tuple[float, float], ...] = (
    (0.0, 0.0),
    (0.95, 0.0),
    (0.70, 0.85),
    (0.70, -0.85),
    (0.35, 1.35),
    (0.35, -1.35),
)
N_ACTIONS = len(ACTIONS)
HIDDEN = 64


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - np.max(z)
    e = np.exp(np.clip(z, -30.0, 30.0))
    return e / (np.sum(e) + 1e-9)


class ActorCritic:
    def __init__(self, rng: np.random.Generator | None = None) -> None:
        rng = rng or np.random.default_rng(0)
        self.W1 = rng.normal(0.0, np.sqrt(2.0 / OBS_DIM), (HIDDEN, OBS_DIM)).astype(np.float32)
        self.b1 = np.zeros(HIDDEN, dtype=np.float32)
        self.W2 = rng.normal(0.0, np.sqrt(2.0 / HIDDEN), (HIDDEN, HIDDEN)).astype(np.float32)
        self.b2 = np.zeros(HIDDEN, dtype=np.float32)
        self.Wa = rng.normal(0.0, 0.05, (N_ACTIONS, HIDDEN)).astype(np.float32)
        self.ba = np.zeros(N_ACTIONS, dtype=np.float32)
        self.Wv = rng.normal(0.0, 0.05, (1, HIDDEN)).astype(np.float32)
        self.bv = np.zeros(1, dtype=np.float32)

    def forward(self, obs: np.ndarray) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
        x = obs.astype(np.float32).reshape(-1)
        h1 = _relu(self.W1 @ x + self.b1)
        h2 = _relu(self.W2 @ h1 + self.b2)
        pi = _softmax(self.Wa @ h2 + self.ba)
        value = float((self.Wv @ h2 + self.bv)[0])
        return pi, value, h1, h2

    def act(self, obs: np.ndarray, greedy: bool = True, rng: np.random.Generator | None = None) -> tuple[int, float, float, float]:
        pi, value, _, _ = self.forward(obs)
        if greedy:
            a = int(np.argmax(pi))
        else:
            rng = rng or np.random.default_rng()
            a = int(rng.choice(N_ACTIONS, p=pi / (pi.sum() + 1e-9)))
        v, w = ACTIONS[a]
        return a, float(v), float(w), value

    def confidence(self, obs: np.ndarray) -> float:
        pi, _, _, _ = self.forward(obs)
        return float(np.max(pi))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            W1=self.W1,
            b1=self.b1,
            W2=self.W2,
            b2=self.b2,
            Wa=self.Wa,
            ba=self.ba,
            Wv=self.Wv,
            bv=self.bv,
        )

    @classmethod
    def load(cls, path: Path) -> ActorCritic:
        data = np.load(path)
        net = cls()
        for name in ("W1", "b1", "W2", "b2", "Wa", "ba", "Wv", "bv"):
            setattr(net, name, np.array(data[name], dtype=np.float32))
        return net

    def update(self, obs: np.ndarray, action: int, advantage: float, value_target: float, lr: float = 3e-4) -> None:
        """One A2C step: policy gradient on sampled action + squared-error critic."""
        x = obs.astype(np.float32).reshape(-1)
        z1 = self.W1 @ x + self.b1
        h1 = _relu(z1)
        z2 = self.W2 @ h1 + self.b2
        h2 = _relu(z2)
        logits = self.Wa @ h2 + self.ba
        pi = _softmax(logits)
        value = float((self.Wv @ h2 + self.bv)[0])

        dlogits = pi.copy()
        dlogits[action] -= 1.0
        dlogits *= float(advantage)
        dval = np.array([value - value_target], dtype=np.float32)

        dWa = np.outer(dlogits, h2)
        dba = dlogits.astype(np.float32)
        dWv = np.outer(dval, h2)
        dbv = dval

        dh2 = self.Wa.T @ dlogits + self.Wv.T @ dval
        dh2 = dh2 * (z2 > 0)
        dW2 = np.outer(dh2, h1)
        db2 = dh2
        dh1 = self.W2.T @ dh2
        dh1 = dh1 * (z1 > 0)
        dW1 = np.outer(dh1, x)
        db1 = dh1

        self.Wa -= lr * dWa.astype(np.float32)
        self.ba -= lr * dba
        self.Wv -= lr * dWv.astype(np.float32)
        self.bv -= lr * dbv
        self.W2 -= lr * dW2.astype(np.float32)
        self.b2 -= lr * db2.astype(np.float32)
        self.W1 -= lr * dW1.astype(np.float32)
        self.b1 -= lr * db1.astype(np.float32)


def default_weights_path() -> Path:
    return Path(__file__).resolve().parents[3] / "models" / "rl_local.npz"

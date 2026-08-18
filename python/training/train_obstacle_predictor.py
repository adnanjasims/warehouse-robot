"""Time-series trajectory forecaster for humans / forklifts (1-3 s horizon).

Trains a tiny GRU on synthetic constant-velocity + turn trajectories and
exports `models/obstacle_predictor.onnx` for the C++ semantic costmap.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def synthetic_batch(n: int = 256, hist: int = 8, horizon: int = 6, dt: float = 0.2):
    """Each sample: [hist, 4] = (x, y, vx, vy); target: [horizon, 2] future (x, y)."""
    rng = np.random.default_rng(0)
    x0 = rng.uniform(0, 20, size=(n, 1))
    y0 = rng.uniform(0, 16, size=(n, 1))
    speed = rng.uniform(0.2, 1.4, size=(n, 1))
    heading = rng.uniform(-np.pi, np.pi, size=(n, 1))
    yaw_rate = rng.normal(0.0, 0.15, size=(n, 1))

    hist_xy = np.zeros((n, hist, 4), dtype=np.float32)
    future = np.zeros((n, horizon, 2), dtype=np.float32)
    x, y, th = x0, y0, heading
    for t in range(hist + horizon):
        vx = speed * np.cos(th)
        vy = speed * np.sin(th)
        if t < hist:
            hist_xy[:, t, 0] = x[:, 0]
            hist_xy[:, t, 1] = y[:, 0]
            hist_xy[:, t, 2] = vx[:, 0]
            hist_xy[:, t, 3] = vy[:, 0]
        else:
            future[:, t - hist, 0] = x[:, 0]
            future[:, t - hist, 1] = y[:, 0]
        x = x + vx * dt
        y = y + vy * dt
        th = th + yaw_rate * dt
    return hist_xy, future


def export_predictor(path: Path, hist: int = 8, horizon: int = 6) -> None:
    import torch
    import torch.nn as nn

    class Forecaster(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gru = nn.GRU(input_size=4, hidden_size=32, batch_first=True)
            self.head = nn.Linear(32, horizon * 2)
            self.horizon = horizon

        def forward(self, seq: torch.Tensor) -> torch.Tensor:
            _, h = self.gru(seq)
            return self.head(h.squeeze(0)).reshape(-1, self.horizon, 2)

    model = Forecaster()
    x, y = synthetic_batch(n=128, hist=hist, horizon=horizon)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    xt = torch.from_numpy(x)
    yt = torch.from_numpy(y)
    model.train()
    for _ in range(40):
        pred = model(xt)
        loss = torch.mean((pred - yt) ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    dummy = torch.zeros(1, hist, 4)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(path),
        input_names=["history"],
        output_names=["future_xy"],
        opset_version=17,
        dynamo=False,
    )
    print(f"exported obstacle predictor -> {path}  last_mse={float(loss):.4f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("models/obstacle_predictor.onnx"))
    args = parser.parse_args()
    export_predictor(args.out)


if __name__ == "__main__":
    main()

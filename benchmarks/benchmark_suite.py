"""Headless scenario sweeps for path latency, clearance, EKF error, RL vs DWA.

Phase 1 shells out to `amr_engine` and records EKF RMSE / tick time from stdout.
Later scenarios will drive the C++ library through a JSON IPC socket.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path


RMSE_RE = re.compile(r"position RMSE:\s*([0-9.]+)")
TICK_RE = re.compile(r"\(([0-9.]+)\s*ms/tick\)")


def run_engine(binary: Path, ticks: int) -> dict[str, float]:
    proc = subprocess.run(
        [str(binary), "--ticks", str(ticks), "--no-ascii"],
        check=True,
        capture_output=True,
        text=True,
    )
    out = proc.stdout
    rmse = RMSE_RE.search(out)
    tick = TICK_RE.search(out)
    return {
        "rmse_m": float(rmse.group(1)) if rmse else float("nan"),
        "ms_per_tick": float(tick.group(1)) if tick else float("nan"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", type=Path, default=Path("build/src/amr_engine"))
    parser.add_argument("--ticks", type=int, default=400)
    args = parser.parse_args()
    if not args.engine.exists():
        print(f"engine binary not found: {args.engine}", file=sys.stderr)
        print("Build first: cmake -S . -B build && cmake --build build", file=sys.stderr)
        sys.exit(1)

    metrics = run_engine(args.engine, args.ticks)
    print("scenario=circle_noisy_odom")
    for key, value in metrics.items():
        print(f"  {key}={value}")
    if metrics["rmse_m"] > 0.35:
        print("FAIL: EKF RMSE exceeded 0.35 m", file=sys.stderr)
        sys.exit(2)
    print("PASS")


if __name__ == "__main__":
    main()

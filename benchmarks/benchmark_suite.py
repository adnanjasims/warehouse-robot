"""Headless C++20 benchmark suite for EKF estimation, DWA control, and multi-AMR fleets."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path


RMSE_RE = re.compile(r"position RMSE:\s*([0-9.]+)")
TICK_RE = re.compile(r"\(([0-9.]+)\s*ms/tick\)")
KV_RE = re.compile(r"^([a-z0-9_]+):\s*(.+)$", re.MULTILINE)


def run_ekf_scenario(binary: Path, ticks: int) -> dict[str, float]:
    proc = subprocess.run(
        [str(binary), "--mode", "ekf", "--ticks", str(ticks), "--no-ascii"],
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


def run_fleet_scenario(binary: Path, robots: int, missions: int, blockages: int) -> dict[str, str]:
    proc = subprocess.run(
        [
            str(binary),
            "--mode",
            "fleet",
            "--robots",
            str(robots),
            "--missions",
            str(missions),
            "--blockages",
            str(blockages),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return {m.group(1): m.group(2).strip() for m in KV_RE.finditer(proc.stdout)}


def run_dwa_scenario(binary: Path) -> str:
    proc = subprocess.run(
        [str(binary), "--mode", "dwa"],
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", type=Path, default=Path("build/src/amr_engine"))
    parser.add_argument("--ticks", type=int, default=400)
    parser.add_argument("--robots", type=int, default=12)
    parser.add_argument("--missions", type=int, default=60)
    parser.add_argument("--blockages", type=int, default=4)
    args = parser.parse_args()

    if not args.engine.exists():
        print(f"engine binary not found: {args.engine}", file=sys.stderr)
        print("Build first: cmake -S . -B build && cmake --build build", file=sys.stderr)
        sys.exit(1)

    #1. Single-robot EKF noisy odometry accuracy and latency
    ekf = run_ekf_scenario(args.engine, args.ticks)
    print("====================================================================")
    print("Warehouse AMR Engine - C++20 Verification & Fleet Benchmark Suite")
    print("====================================================================")
    print("[1] EKF Sensor Fusion (Noisy Wheel Odometry + IMU Gyro)")
    print(f"    position_rmse_m:             {ekf['rmse_m']:.4f} m")
    print(f"    ekf_ms_per_tick:             {ekf['ms_per_tick']:.4f} ms/tick")
    if ekf["rmse_m"] > 0.35:
        print("FAIL: EKF RMSE exceeded 0.35 m", file=sys.stderr)
        sys.exit(2)

    #2. Closed-loop C++20 A* + DWA local obstacle navigation
    print("--------------------------------------------------------------------")
    print("[2] Closed-Loop A* + C++20 DWA Local Navigation")
    for line in run_dwa_scenario(args.engine).splitlines():
        print(f"    {line}")

    #3. Multi-AMR conflict-free fleet with Hungarian assignment + aisle blockages
    fleet=run_fleet_scenario(args.engine, args.robots, args.missions, args.blockages)
    print("--------------------------------------------------------------------")
    print(f"[3] Multi-AMR Fleet Chaos ({args.robots} Robots, {args.missions} Missions, {args.blockages} Dynamic Blockages)")
    for key in (
        "missions_completed",
        "throughput_missions_per_min",
        "vertex_collisions",
        "edge_swap_collisions",
        "p50_plan_ms",
        "p99_plan_ms",
        "blockages_injected",
        "reroutes_completed",
        "max_reroute_ms",
        "optimal_assign_distance_m",
        "greedy_assign_distance_m",
        "assign_distance_savings_pct",
        "wall_elapsed_ms",
    ):
        if key in fleet:
            print(f"    {key:<30} {fleet[key]}")
    print("====================================================================")

    if int(fleet.get("vertex_collisions", "1")) != 0 or int(fleet.get("edge_swap_collisions", "1")) != 0:
        print("FAIL: Inter-robot collision detected", file=sys.stderr)
        sys.exit(3)
    print("PASS")


if __name__ == "__main__":
    main()

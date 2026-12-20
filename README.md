# Warehouse AMR Engine

C++20 and Python autonomous warehouse mobile robot engine combining EKF sensor fusion, occupancy-grid perception, Space-Time A* multi-robot routing, Hungarian min-cost mission dispatching, Dynamic Window Approach (DWA) local control, and RL crowded-aisle avoidance.

## Architecture

### C++20 Core (`src/`)
- **State Estimation (`src/state_estimation/ekf.*`)**: 5-state `[x, y, theta, v, omega]` Extended Kalman Filter fusing noisy wheel odometry and IMU gyro measurements with Mahalanobis/NIS outlier gating.
- **Perception (`src/perception/occupancy_grid.*`)**: Semantic fulfillment-center occupancy grid (aisles, pods, charging bays, pick stations) with Amanatides & Woo LiDAR raycasting and line-of-sight queries.
- **Global & Space-Time Planning (`src/planning/global_planner.*`)**: 8-connected A* with anti-corner-cutting clearance margins and string-pull smoothing, plus a conflict-free **Space-Time A*** planner backed by a shared vertex and edge-swap `ReservationTable`.
- **Local Control (`src/planning/local_planner.*`)**: C++20 **Dynamic Window Approach (DWA)** velocity-window rollout scorer balancing heading alignment, obstacle clearance, and forward velocity.
- **Multi-AMR Fleet Orchestration (`src/fleet/mission_dispatcher.*`)**: Priority-weighted `MissionDispatcher` using exact **Hungarian (Kuhn-Munkres) O(n^3)** min-cost bipartite assignment paired with `FleetSimulator` (closed-loop multi-robot routing, idle pick-station staging, runtime safety interlock, and dynamic aisle-blockage rerouting).
- **Distributed MPI Monte Carlo Sweep (`src/app/mpi_fleet_sweep.cpp`)**: Optional OpenMPI target (`amr_mpi_sweep`, auto-detected via CMake) using `MPI_Bcast`, `MPI_Scatterv`, `MPI_Reduce`, and `MPI_Gatherv` to evaluate 128+ seeded blockage scenarios in parallel across distributed ranks.

### Python Simulator, RL Policy & Visualizer (`python/`)
- Interactive 2D visualizer (`python/visualizer.py`), LiDAR/costmap simulation, and RL local-planner training (`python/training/train_rl_local_planner.py`).

## Verified Benchmarks & Test Results

Built with Clang C++20 (`-O3 -Wall -Wextra -Werror`) and verified across **56 automated tests** (`28` C++20 GoogleTests + `28` Python `unittest` tests):

| Suite | Metric | Verified Result |
|---|---|---|
| **EKF Sensor Fusion** | Position RMSE / tick latency (400 ticks, noisy wheel + IMU) | **0.0096 m** / **0.0006 ms/tick** |
| **A\* + C++20 DWA Control** | 26.9 m warehouse traversal min clearance / step latency | **0.36 m** clearance / **0.66 ms/step** |
| **12-AMR Fleet (60 Missions)** | Missions completed / simulated throughput | **60/60 (100%)** / **42.9 missions/min** |
| **12-AMR Fleet Safety** | Vertex collisions / head-on edge-swap collisions | **0** / **0** |
| **Space-Time A\* Latency** | p50 / p99 conflict-free planning latency | **0.007 ms** / **0.034 ms** |
| **Dynamic Aisle Blockages** | Dropped-pod blockages rerouted / max reroute recovery | **4/4 rerouted** / **0.033 ms** |
| **Task Assignment Optimization** | Hungarian O(n^3) vs. greedy deadhead pickup travel | **22.3% lower travel** (`63.85 m` vs. `82.17 m`) |
| **OpenMPI Sweep (128 Scenarios)** | `7,649/7,680` missions, `711` reroutes, collisions | **0** vertex / **0** edge-swap (**26.5%** avg savings) |
| **OpenMPI Scaling (1 vs 4 Ranks)** | Wall-clock time across 128 Monte Carlo scenarios | **1.81s -> 0.71s (2.56x speedup)** |

## Build, Test & Benchmark

### C++20 Engine & GoogleTests
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure

#run full EKF + DWA + 12-AMR fleet chaos benchmark suite
python3 benchmarks/benchmark_suite.py

#or invoke modes directly
./build/src/amr_engine --mode fleet --robots 12 --missions 60 --blockages 4
./build/src/amr_engine --mode dwa
./build/src/amr_engine --mode ekf --ticks 400

#run distributed 128-scenario Monte Carlo fleet chaos sweep (requires OpenMPI)
mpirun -np 4 ./build/src/amr_mpi_sweep --scenarios 128 --robots 12 --missions 60 --blockages 4
```

### Python Tests & Interactive Visualizer
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r python/requirements.txt

#run all 28 Python unit tests
python -m unittest discover -s python/tests -t python

#launch interactive warehouse visualizer (Esc or Q to quit)
python python/visualizer.py
```

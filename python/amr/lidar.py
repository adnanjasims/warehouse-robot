"""2-D LiDAR raycaster for a warehouse AMR.

Scans a numpy occupancy grid with vectorized ray-marching, then overlays
dynamic circular agents (humans / forklifts) via ray-circle intersection.

Sensor model (matches a typical 2-D safety lidar on a drive unit):
  * Gaussian range noise, including a range-dependent term
  * Bernoulli beam dropouts (``NaN`` returns)
  * Clipped to ``[range_min, range_max]``
  * Hit labels: miss / static / dynamic / dropout

This is the live implementation; the C++ header in
``src/perception/lidar_simulator.hpp`` is a later binding stub.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

_PYTHON_ROOT = Path(__file__).resolve().parent.parent
if str(_PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(_PYTHON_ROOT))
from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from amr.occupancy_grid import OccupancyGrid


class HitType(IntEnum):
    MISS = 0
    STATIC = 1
    DYNAMIC = 2
    DROPOUT = 3


@dataclass
class LidarConfig:
    beams: int = 360
    fov_rad: float = 2.0 * math.pi
    angle_min_rad: float | None = None  #sensor frame; default -fov/2
    range_min_m: float = 0.12
    range_max_m: float = 20.0
    range_std_m: float = 0.02
    range_std_per_meter: float = 0.004
    dropout_probability: float = 0.01
    march_step_m: float | None = None  #default = grid resolution
    seed: int = 7


@dataclass
class DynamicObstacle:
    """Disk-shaped mover in world frame (human ~0.3 m, forklift ~0.6 m)."""

    x: float
    y: float
    vx: float
    vy: float
    radius: float = 0.35
    kind: str = "human"

    def step(self, dt: float, width_m: float, height_m: float) -> None:
        self.x += self.vx * dt
        self.y += self.vy * dt
        pad = self.radius + 0.4
        if self.x < pad or self.x > width_m - pad:
            self.vx *= -1.0
            self.x = min(max(self.x, pad), width_m - pad)
        if self.y < pad or self.y > height_m - pad:
            self.vy *= -1.0
            self.y = min(max(self.y, pad), height_m - pad)


@dataclass
class LidarScan:
    stamp_s: float
    angle_min: float
    angle_increment: float
    range_min: float
    range_max: float
    ranges: np.ndarray  #(beams,) metres; NaN = dropout
    hit_type: np.ndarray  #(beams,) HitType
    angles_world: np.ndarray  #(beams,) world-frame yaw of each beam

    @property
    def beams(self) -> int:
        return int(self.ranges.shape[0])

    def endpoints(self, x: float, y: float) -> np.ndarray:
        """(N, 2) hit / max-range points. Dropouts are omitted as NaN rows."""
        valid = np.isfinite(self.ranges)
        pts = np.full((self.beams, 2), np.nan, dtype=np.float64)
        pts[valid, 0] = x + self.ranges[valid] * np.cos(self.angles_world[valid])
        pts[valid, 1] = y + self.ranges[valid] * np.sin(self.angles_world[valid])
        return pts

    def counts(self) -> dict[str, int]:
        return {
            "static": int(np.sum(self.hit_type == HitType.STATIC)),
            "dynamic": int(np.sum(self.hit_type == HitType.DYNAMIC)),
            "miss": int(np.sum(self.hit_type == HitType.MISS)),
            "dropout": int(np.sum(self.hit_type == HitType.DROPOUT)),
        }


class LidarSimulator:
    def __init__(self, config: LidarConfig | None = None) -> None:
        self.config = config or LidarConfig()
        if self.config.beams < 1:
            raise ValueError("beams must be >= 1")
        if not (0.0 <= self.config.dropout_probability <= 1.0):
            raise ValueError("dropout_probability must be in [0, 1]")
        if not (self.config.range_max_m > self.config.range_min_m > 0.0):
            raise ValueError("require range_max > range_min > 0")
        self._rng = np.random.default_rng(self.config.seed)

    def reset_seed(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)

    def scan(
        self,
        grid: OccupancyGrid,
        x: float,
        y: float,
        heading: float,
        obstacles: list[DynamicObstacle] | None = None,
        stamp_s: float | None = None,
        add_noise: bool = True,
    ) -> LidarScan:
        cfg = self.config
        angle_min = cfg.angle_min_rad if cfg.angle_min_rad is not None else -0.5 * cfg.fov_rad
        increment = cfg.fov_rad / cfg.beams
        #Endpoint-exclusive spacing so a 360 degree scan does not duplicate heading.
        sensor_angles = angle_min + increment * np.arange(cfg.beams, dtype=np.float64)
        angles_world = heading + sensor_angles

        grid_ranges, grid_hits = self._march_grid(grid, x, y, angles_world)
        dyn_ranges, dyn_hits = self._intersect_obstacles(
            x, y, angles_world, obstacles or []
        )

        ranges = np.minimum(grid_ranges, dyn_ranges)
        hit_type = np.where(
            dyn_hits & (dyn_ranges <= grid_ranges + 1e-9),
            int(HitType.DYNAMIC),
            np.where(grid_hits, int(HitType.STATIC), int(HitType.MISS)),
        ).astype(np.int8)

        if add_noise:
            ranges, hit_type = self._apply_sensor_model(ranges, hit_type)

        return LidarScan(
            stamp_s=time.monotonic() if stamp_s is None else stamp_s,
            angle_min=float(angle_min),
            angle_increment=float(increment),
            range_min=cfg.range_min_m,
            range_max=cfg.range_max_m,
            ranges=ranges,
            hit_type=hit_type,
            angles_world=angles_world,
        )

    def _march_grid(
        self, grid: OccupancyGrid, x: float, y: float, angles: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized ray-march through the occupancy grid.

        Samples each beam at ``march_step`` and takes the first occupied cell
        beyond ``range_min`` (skips the robot's own footprint).
        """
        cfg = self.config
        step = cfg.march_step_m if cfg.march_step_m is not None else grid.resolution
        step = max(float(step), grid.resolution * 0.5)
        n_steps = int(math.ceil(cfg.range_max_m / step)) + 1
        t = np.arange(n_steps, dtype=np.float64) * step  #(S,)
        dx = np.cos(angles)[:, None]
        dy = np.sin(angles)[:, None]
        xs = x + dx * t[None, :]
        ys = y + dy * t[None, :]

        cols = np.floor((xs - grid.config.origin_x) / grid.resolution).astype(np.int32)
        rows = np.floor((ys - grid.config.origin_y) / grid.resolution).astype(np.int32)
        valid = (cols >= 0) & (cols < grid.width) & (rows >= 0) & (rows < grid.height)
        occupied = np.zeros(xs.shape, dtype=bool)
        occupied[valid] = grid.occupied[rows[valid], cols[valid]]
        occupied &= t[None, :] >= cfg.range_min_m

        any_hit = occupied.any(axis=1)
        #First occupied sample index; n_steps if none (then range = max).
        first = np.where(any_hit, occupied.argmax(axis=1), n_steps - 1)
        ranges = np.clip(t[first], cfg.range_min_m, cfg.range_max_m)
        ranges = np.where(any_hit, ranges, cfg.range_max_m)
        return ranges, any_hit

    def _intersect_obstacles(
        self,
        x: float,
        y: float,
        angles: np.ndarray,
        obstacles: list[DynamicObstacle],
    ) -> tuple[np.ndarray, np.ndarray]:
        cfg = self.config
        n = angles.shape[0]
        best = np.full(n, cfg.range_max_m, dtype=np.float64)
        if not obstacles:
            return best, np.zeros(n, dtype=bool)

        dx = np.cos(angles)
        dy = np.sin(angles)
        for obs in obstacles:
            fx = x - obs.x
            fy = y - obs.y
            b = 2.0 * (fx * dx + fy * dy)
            c = fx * fx + fy * fy - obs.radius * obs.radius
            disc = b * b - 4.0 * c
            hit = disc >= 0.0
            if not np.any(hit):
                continue
            sqrt_disc = np.sqrt(np.maximum(disc, 0.0))
            t = (-b - sqrt_disc) * 0.5
            ok = hit & (t >= cfg.range_min_m) & (t <= cfg.range_max_m)
            best = np.where(ok & (t < best), t, best)

        return best, best < cfg.range_max_m

    def _apply_sensor_model(
        self, ranges: np.ndarray, hit_type: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        cfg = self.config
        std = cfg.range_std_m + cfg.range_std_per_meter * ranges
        noisy = ranges + self._rng.normal(0.0, std)
        noisy = np.clip(noisy, cfg.range_min_m, cfg.range_max_m)

        drop = self._rng.random(ranges.shape[0]) < cfg.dropout_probability
        out = noisy.astype(np.float64)
        out[drop] = np.nan
        labels = hit_type.copy()
        labels[drop] = int(HitType.DROPOUT)
        #Noise can push a near-max static hit past range_max; keep the label.
        return out, labels


def default_crowd(grid: OccupancyGrid, n_humans: int = 4, n_forklifts: int = 1) -> list[DynamicObstacle]:
    rng = np.random.default_rng(21)
    agents: list[DynamicObstacle] = []
    for _ in range(n_humans):
        agents.append(
            DynamicObstacle(
                x=float(rng.uniform(3.0, grid.width_m - 3.0)),
                y=float(rng.uniform(3.0, grid.height_m - 3.0)),
                vx=float(rng.uniform(-0.7, 0.7)),
                vy=float(rng.uniform(-0.7, 0.7)),
                radius=0.28,
                kind="human",
            )
        )
    for _ in range(n_forklifts):
        agents.append(
            DynamicObstacle(
                x=float(rng.uniform(4.0, grid.width_m - 4.0)),
                y=float(rng.uniform(4.0, grid.height_m - 4.0)),
                vx=float(rng.uniform(-0.9, 0.9)),
                vy=float(rng.choice([-0.4, 0.4])),
                radius=0.55,
                kind="forklift",
            )
        )
    return agents


def aisle_associates(grid: OccupancyGrid, n: int = 2) -> list[DynamicObstacle]:
    """Humans walking the western aisle - the FC associate-safety case for DWA."""
    x = grid.first_aisle_x()
    ys = np.linspace(7.0, min(13.5, grid.height_m - 2.5), num=max(1, n))
    speeds = (-0.42, -0.55, -0.33)
    out: list[DynamicObstacle] = []
    for i, y in enumerate(ys):
        out.append(
            DynamicObstacle(
                x=x + 0.04 * ((i % 2) * 2 - 1),
                y=float(y),
                vx=0.0,
                vy=float(speeds[i % len(speeds)]),
                radius=0.28,
                kind="human",
            )
        )
    return out


def smoke(beams: int = 180) -> LidarScan:
    grid = OccupancyGrid.make_warehouse_demo()
    lidar = LidarSimulator(LidarConfig(beams=beams, dropout_probability=0.02, seed=0))
    x = grid.first_aisle_x()
    obstacles = default_crowd(grid)
    obstacles.append(DynamicObstacle(x=x, y=4.2, vx=0.0, vy=0.4, radius=0.3, kind="human"))
    scan = lidar.scan(grid, x=x, y=2.5, heading=math.pi / 2, obstacles=obstacles)
    counts = scan.counts()
    finite = scan.ranges[np.isfinite(scan.ranges)]
    print(
        f"LiDAR smoke: beams={scan.beams}  "
        f"static={counts['static']} dynamic={counts['dynamic']} "
        f"miss={counts['miss']} dropout={counts['dropout']}  "
        f"median_range={float(np.median(finite)):.2f} m"
    )
    return scan


def main() -> None:
    parser = argparse.ArgumentParser(description="Warehouse AMR 2-D LiDAR simulator")
    parser.add_argument("--smoke", action="store_true", help="print one scan and exit")
    parser.add_argument("--beams", type=int, default=180)
    args = parser.parse_args()
    if args.smoke:
        smoke(beams=args.beams)
        return
    smoke(beams=args.beams)


if __name__ == "__main__":
    main()

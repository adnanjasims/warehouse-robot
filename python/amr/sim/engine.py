"""Headless warehouse sim: A* + hybrid DWA/RL local + EKF + LiDAR."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from amr.control.diffdrive import DiffDrive, DriveConfig, RobotState
from amr.costmap import SemanticCostmap
from amr.ekf import ExtendedKalmanFilter
from amr.lidar import DynamicObstacle, LidarConfig, LidarScan, LidarSimulator, aisle_associates, default_crowd
from amr.math2d import gaussian
from amr.occupancy_grid import OccupancyGrid
from amr.planning.astar import GlobalPlanner, Path2D
from amr.planning.dwa import DwaResult, path_lookahead
from amr.rl.hybrid import HybridLocalPlanner, HybridResult


@dataclass
class SimSnapshot:
    state: RobotState
    ekf_xy: tuple[float, float]
    path: Path2D
    scan: LidarScan
    obstacles: list[DynamicObstacle]
    goal_xy: tuple[float, float]
    dwa: DwaResult
    going_to_goal: bool
    local_mode: str
    crowd: float


@dataclass
class WarehouseSim:
    grid: OccupancyGrid
    costmap: SemanticCostmap
    lidar: LidarSimulator
    obstacles: list[DynamicObstacle]
    global_planner: GlobalPlanner = field(default_factory=GlobalPlanner)
    hybrid: HybridLocalPlanner = field(default_factory=HybridLocalPlanner)
    drive: DiffDrive = field(default_factory=lambda: DiffDrive(DriveConfig()))
    state: RobotState = field(default_factory=RobotState)
    ekf: ExtendedKalmanFilter = field(default_factory=ExtendedKalmanFilter)
    path: Path2D = field(default_factory=Path2D)
    start_xy: tuple[float, float] = (2.0, 2.8)
    goal_xy: tuple[float, float] = (18.0, 8.0)
    going_to_goal: bool = True
    replan_in: float = 0.0
    _rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(9))
    last_dwa: DwaResult | None = None
    last_scan: LidarScan | None = None
    last_hybrid: HybridResult | None = None

    @classmethod
    def demo(cls, beams: int = 120, n_humans: int = 2, n_forklifts: int = 1) -> WarehouseSim:
        grid = OccupancyGrid.make_warehouse_demo()
        start = (grid.first_aisle_x(), 2.8)
        goal = grid.pick_station_xy()
        obstacles = aisle_associates(grid, n=2)
        obstacles.extend(default_crowd(grid, n_humans=n_humans, n_forklifts=n_forklifts))
        sim = cls(
            grid=grid,
            costmap=SemanticCostmap(grid),
            lidar=LidarSimulator(LidarConfig(beams=beams, dropout_probability=0.01, seed=7)),
            obstacles=obstacles,
            start_xy=start,
            goal_xy=goal,
            state=RobotState(x=start[0], y=start[1], theta=0.5 * np.pi, v=0.0, omega=0.0),
        )
        sim.ekf.reset(start[0], start[1], 0.5 * np.pi, 0.0, 0.0)
        sim.costmap.apply_dynamic(sim.obstacles)
        sim.path = sim.global_planner.plan(grid, start, goal, sim.costmap)
        return sim

    def step(self, dt: float) -> SimSnapshot:
        dt = min(max(dt, 1e-3), 0.05)
        for obs in self.obstacles:
            obs.step(dt, self.grid.width_m, self.grid.height_m)
        self.costmap.apply_dynamic(self.obstacles)

        dst = self.goal_xy if self.going_to_goal else self.start_xy
        _, _, arrived = path_lookahead(self.state.x, self.state.y, self.path.waypoints, 0.5)
        drifted = _cross_track_simple(self.state.x, self.state.y, self.path.waypoints) > 2.2
        if self.path.empty() or arrived or drifted or self.replan_in <= 0.0:
            if arrived:
                self.going_to_goal = not self.going_to_goal
                dst = self.goal_xy if self.going_to_goal else self.start_xy
            self.path = self.global_planner.plan(
                self.grid, (self.state.x, self.state.y), dst, self.costmap
            )
            self.replan_in = 2.8
        self.replan_in -= dt

        scan = self.lidar.scan(
            self.grid, self.state.x, self.state.y, self.state.theta, self.obstacles
        )
        self.last_scan = scan
        hybrid = self.hybrid.compute(
            self.state, self.path, self.costmap, self.obstacles, scan, dst
        )
        self.last_hybrid = hybrid
        self.last_dwa = hybrid.dwa
        self.state = self.drive.apply(self.state, hybrid.v, hybrid.omega, dt)

        self.ekf.predict(dt)
        self.ekf.update_wheel_odometry(
            self.state.v + gaussian(self._rng, 0.035),
            self.state.omega + gaussian(self._rng, 0.045),
        )
        self.ekf.update_imu_gyro(self.state.omega + gaussian(self._rng, 0.012))

        ex, ey, _ = self.ekf.pose
        return SimSnapshot(
            state=self.state,
            ekf_xy=(ex, ey),
            path=self.path,
            scan=scan,
            obstacles=self.obstacles,
            goal_xy=dst,
            dwa=hybrid.dwa,
            going_to_goal=self.going_to_goal,
            local_mode=hybrid.mode,
            crowd=hybrid.crowd,
        )


def _cross_track_simple(x: float, y: float, waypoints: list[tuple[float, float]]) -> float:
    if not waypoints:
        return 0.0
    return min(float(np.hypot(wx - x, wy - y)) for wx, wy in waypoints)

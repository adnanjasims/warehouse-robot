#include "core/logging.hpp"
#include "core/math.hpp"
#include "fleet/mission_dispatcher.hpp"
#include "perception/occupancy_grid.hpp"
#include "planning/global_planner.hpp"
#include "planning/local_planner.hpp"
#include "state_estimation/ekf.hpp"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <string_view>

namespace {

struct Cli {
  std::string mode{"ekf"};
  int ticks{400};
  int robots{12};
  int missions{60};
  int blockages{4};
  bool quiet{false};
  bool ascii{true};
  amr::Scalar dt{0.02};
};

void printHelp() {
  std::cout
      << "amr_engine - warehouse AMR navigation, estimation, and fleet orchestration\n"
      << "Usage: amr_engine [--mode ekf|fleet|dwa] [--ticks N] [--dt SEC]\n"
      << "                  [--robots N] [--missions N] [--blockages N] [--quiet] [--no-ascii]\n";
}

Cli parseCli(int argc, char** argv) {
  Cli cli;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg{argv[i]};
    if (arg == "--help" || arg == "-h") {
      printHelp();
      std::exit(0);
    } else if (arg == "--quiet") {
      cli.quiet = true;
    } else if (arg == "--no-ascii") {
      cli.ascii = false;
    } else if (arg == "--mode" && i + 1 < argc) {
      cli.mode = argv[++i];
    } else if (arg == "--ticks" && i + 1 < argc) {
      cli.ticks = std::atoi(argv[++i]);
    } else if (arg == "--robots" && i + 1 < argc) {
      cli.robots = std::atoi(argv[++i]);
    } else if (arg == "--missions" && i + 1 < argc) {
      cli.missions = std::atoi(argv[++i]);
    } else if (arg == "--blockages" && i + 1 < argc) {
      cli.blockages = std::atoi(argv[++i]);
    } else if (arg == "--dt" && i + 1 < argc) {
      cli.dt = std::atof(argv[++i]);
    } else {
      std::cerr << "Unknown argument: " << arg << '\n';
      printHelp();
      std::exit(2);
    }
  }
  if (cli.ticks < 1) {
    cli.ticks = 1;
  }
  if (!(cli.dt > 0) || cli.dt > 0.2) {
    cli.dt = 0.02;
  }
  return cli;
}

int runEkfMode(const Cli& cli) {
  auto grid = amr::OccupancyGrid::makeWarehouseDemo();
  if (cli.ascii && !cli.quiet) {
    std::cout << "Warehouse occupancy grid (" << grid.width() << "x" << grid.height()
              << " @ " << grid.resolution() << " m/cell)\n";
    std::cout << grid.toAscii(8);
  }

  amr::ExtendedKalmanFilter ekf;
  amr::RobotState truth;
  truth.x = 2.5;
  truth.y = 2.0;
  truth.theta = 0.15;
  truth.v = 0.55;
  truth.omega = 0.18;

  amr::StateCovariance P0 = amr::StateCovariance::Identity() * 0.05;
  ekf.reset(truth, P0);

  amr::GaussianNoise n_v(7, 0.04);
  amr::GaussianNoise n_w(11, 0.05);
  amr::GaussianNoise n_gyro(13, 0.015);

  amr::Scalar sse = 0;
  int accepted = 0;

  const auto t0 = std::chrono::steady_clock::now();
  for (int k = 0; k < cli.ticks; ++k) {
    truth = amr::integrateUnicycle(truth, cli.dt);
    ekf.predict(cli.dt);
    if (ekf.updateWheelOdometry(truth.v + n_v(), truth.omega + n_w())) {
      ++accepted;
    }
    (void)ekf.updateImuGyro(truth.omega + n_gyro());
    const amr::Pose2D est = ekf.pose();
    const amr::Scalar dx = est.x - truth.x;
    const amr::Scalar dy = est.y - truth.y;
    sse += dx * dx + dy * dy;
  }
  const auto t1 = std::chrono::steady_clock::now();
  const double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  const amr::Scalar rmse = std::sqrt(sse / static_cast<amr::Scalar>(cli.ticks));
  const auto hit = grid.raycast(truth.pose().position(), truth.theta, 8.0);

  if (!cli.quiet) {
    std::cout << std::fixed << std::setprecision(4);
    std::cout << "truth pose: " << amr::toString(truth.pose()) << '\n';
    std::cout << "ekf  pose:  " << amr::toString(ekf.pose()) << '\n';
    std::cout << "position RMSE: " << rmse << " m over " << cli.ticks << " ticks\n";
    std::cout << "EKF updates accepted (wheel): " << accepted << '/' << cli.ticks
              << "  NIS=" << ekf.diagnostics().last_nis << '\n';
    std::cout << "LiDAR ray hit=" << (hit.hit ? "true" : "false")
              << " range=" << hit.range_m << " m\n";
    std::cout << "elapsed: " << elapsed_ms << " ms ("
              << (elapsed_ms / static_cast<double>(cli.ticks)) << " ms/tick)\n";
  }
  return 0;
}

int runFleetMode(const Cli& cli) {
  amr::FleetSimConfig cfg;
  cfg.robot_count = cli.robots;
  cfg.mission_count = cli.missions;
  cfg.aisle_blockages = cli.blockages;

  const auto t0 = std::chrono::steady_clock::now();
  const amr::FleetMetrics m = amr::FleetSimulator::run(cfg);
  const auto t1 = std::chrono::steady_clock::now();
  const double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

  if (!cli.quiet) {
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "fleet_robots: " << m.robot_count << '\n';
    std::cout << "missions_completed: " << m.missions_completed << '/' << m.missions_requested << '\n';
    std::cout << "total_ticks: " << m.total_ticks << '\n';
    std::cout << "throughput_missions_per_min: " << m.throughput_missions_per_min << '\n';
    std::cout << "vertex_collisions: " << m.vertex_collisions << '\n';
    std::cout << "edge_swap_collisions: " << m.edge_swap_collisions << '\n';
    std::cout << "p50_plan_ms: " << m.p50_plan_ms << '\n';
    std::cout << "p99_plan_ms: " << m.p99_plan_ms << '\n';
    std::cout << "blockages_injected: " << m.blockages_injected << '\n';
    std::cout << "reroutes_completed: " << m.reroutes_completed << '\n';
    std::cout << "max_reroute_ms: " << m.max_reroute_ms << '\n';
    std::cout << "optimal_assign_distance_m: " << m.optimal_assign_distance_m << '\n';
    std::cout << "greedy_assign_distance_m: " << m.greedy_assign_distance_m << '\n';
    std::cout << "assign_distance_savings_pct: " << m.assign_distance_savings_pct << '\n';
    std::cout << "wall_elapsed_ms: " << wall_ms << '\n';
  }
  return (m.vertex_collisions == 0 && m.edge_swap_collisions == 0) ? 0 : 3;
}

int runDwaMode(const Cli& cli) {
  auto grid = amr::OccupancyGrid::makeWarehouseDemo(20.0, 16.0, 0.25, 5);
  amr::GlobalPlanner::Config gcfg;
  gcfg.clearance_cells = 2;  // keep A* centerline >=0.50m from pod corners for DWA
  gcfg.smooth = false;
  amr::GlobalPlanner gplanner(gcfg);
  const amr::Vec2 start{2.0, 2.0};
  const amr::Vec2 goal{18.0, 14.0};
  const auto path = gplanner.plan(grid, start, goal);

  amr::LocalPlanner dwa;
  amr::RobotState state;
  state.x = start.x;
  state.y = start.y;
  state.theta = 0.0;

  std::size_t wp_idx = 1;
  amr::Scalar min_clearance = 10.0;
  int steps = 0;

  const auto t0 = std::chrono::steady_clock::now();
  for (int k = 0; k < 500; ++k) {
    while (wp_idx + 1 < path.waypoints.size() && (path.waypoints[wp_idx] - state.pose().position()).norm() < 0.85) {
      ++wp_idx;
    }
    const amr::Vec2 target = (wp_idx < path.waypoints.size()) ? path.waypoints[wp_idx] : goal;
    const amr::Twist2D cmd = dwa.compute(state, target, grid);
    state.v = cmd.v;
    state.omega = cmd.omega;
    state = amr::integrateUnicycle(state, 0.1);
    const amr::Scalar clr = dwa.pointClearance(grid, state.pose().position(), 1.5);
    if (clr < min_clearance) {
      min_clearance = clr;
    }
    ++steps;
    if ((goal - state.pose().position()).norm() < 0.45) {
      break;
    }
  }
  const auto t1 = std::chrono::steady_clock::now();
  const double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  const amr::Scalar final_dist = (goal - state.pose().position()).norm();

  if (!cli.quiet) {
    std::cout << std::fixed << std::setprecision(4);
    std::cout << "astar_waypoints: " << path.waypoints.size() << " length_m: " << path.length_m << '\n';
    std::cout << "dwa_steps: " << steps << " final_goal_dist_m: " << final_dist << '\n';
    std::cout << "min_obstacle_clearance_m: " << min_clearance << '\n';
    std::cout << "dwa_ms_per_step: " << (elapsed_ms / static_cast<double>(steps)) << '\n';
  }
  return (final_dist < 0.6 && min_clearance > 0.25) ? 0 : 4;
}

}  // namespace

int main(int argc, char** argv) {
  const Cli cli = parseCli(argc, argv);
  if (cli.quiet) {
    amr::setLogLevel(amr::LogLevel::kError);
  }
  if (cli.mode == "fleet") {
    return runFleetMode(cli);
  }
  if (cli.mode == "dwa") {
    return runDwaMode(cli);
  }
  return runEkfMode(cli);
}

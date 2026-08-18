#include "core/logging.hpp"
#include "core/math.hpp"
#include "perception/occupancy_grid.hpp"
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
  int ticks{400};
  bool quiet{false};
  bool ascii{true};
  amr::Scalar dt{0.02};
};

void printHelp() {
  std::cout
      << "amr_engine - warehouse AMR navigation / estimation demo\n"
      << "Usage: amr_engine [--ticks N] [--dt SEC] [--quiet] [--no-ascii] [--help]\n";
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
    } else if (arg == "--ticks" && i + 1 < argc) {
      cli.ticks = std::atoi(argv[++i]);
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

}  // namespace

int main(int argc, char** argv) {
  const Cli cli = parseCli(argc, argv);
  if (cli.quiet) {
    amr::setLogLevel(amr::LogLevel::kError);
  }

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
  const double elapsed_ms =
      std::chrono::duration<double, std::milli>(t1 - t0).count();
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
    std::cout << "loop " << elapsed_ms << " ms ("
              << (elapsed_ms / static_cast<double>(cli.ticks)) << " ms/tick)\n";
  }

  return ekf.isHealthy() ? 0 : 1;
}

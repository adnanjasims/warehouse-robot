#pragma once

// C++ binding stub. The live 2-D LiDAR simulator is Python:
//   python/amr/lidar.py
//   PYTHONPATH=python python -m amr.lidar --smoke
//   PYTHONPATH=python python python/visualizer.py

#include "perception/occupancy_grid.hpp"

#include <stdexcept>
#include <utility>
#include <vector>

namespace amr {

struct LidarScan {
  Scalar stamp_s{0};
  Scalar angle_min{0};
  Scalar angle_increment{0};
  Scalar range_max{0};
  std::vector<Scalar> ranges;
};

class LidarSimulator {
 public:
  struct Config {
    int beams{360};
    Scalar range_max_m{20.0};
    Scalar range_std_m{0.02};
    Scalar dropout_probability{0.01};
  };

  explicit LidarSimulator(Config config) : config_(std::move(config)) {}

  [[nodiscard]] LidarScan scan(const OccupancyGrid& /*grid*/, const Pose2D& /*pose*/) const {
    throw std::logic_error(
        "LidarSimulator C++ scan is not implemented; use python/amr/lidar.py");
  }

 private:
  Config config_{};
};

}  // namespace amr

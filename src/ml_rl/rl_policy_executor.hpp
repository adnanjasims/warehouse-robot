#pragma once

// Canonical implementation: python/amr/rl/ (numpy A2C + hybrid DWA gate).
// Weights: models/rl_local.npz

#include "core/types.hpp"

#include <stdexcept>
#include <utility>
#include <string>
#include <vector>

namespace amr {

class RlPolicyExecutor {
 public:
  struct Config {
    std::string onnx_path{"models/rl_local.npz"};
    double confidence_floor{0.28};
    double max_inference_ms{2.0};
  };

  struct Observation {
    std::vector<float> laser_ranges;
    float goal_x{0};
    float goal_y{0};
  };

  explicit RlPolicyExecutor(Config config) : config_(std::move(config)) {}

  [[nodiscard]] Twist2D infer(const Observation& /*obs*/) {
    throw std::logic_error("RlPolicyExecutor lives in python/amr/rl/");
  }

 private:
  Config config_{};
};

}  // namespace amr

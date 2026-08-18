#pragma once

// Canonical implementation: python/amr/planning/dwa.py
// Dynamic Window Approach local planner (accel window, rollout, associate clearance).

#include "core/types.hpp"

#include <stdexcept>

namespace amr {

enum class LocalPlannerMode { kDwa, kRlPolicy, kHybrid };

class LocalPlanner {
 public:
  struct Config {
    LocalPlannerMode mode{LocalPlannerMode::kDwa};
    Scalar complexity_threshold{0.55};
    Scalar max_v{1.2};
    Scalar max_omega{1.8};
  };

  explicit LocalPlanner(Config config) : config_(config) {}

  [[nodiscard]] Twist2D compute(const RobotState& /*state*/, const Vec2& /*goal*/) {
    throw std::logic_error("LocalPlanner lives in python/amr/planning/dwa.py");
  }

 private:
  Config config_{};
};

}  // namespace amr

#pragma once

// Phase 2 - kinematic differential-drive controller: PID wheel rates,
// acceleration limits, and slip-aware tracking.

#include "core/types.hpp"

#include <stdexcept>

namespace amr {

class DifferentialDriveController {
 public:
  struct Config {
    Scalar wheel_radius_m{0.076};
    Scalar wheel_base_m{0.58};
    Scalar kp_v{2.4};
    Scalar ki_v{0.05};
    Scalar kd_v{0.02};
    Scalar max_linear_accel_mps2{1.5};
  };

  explicit DifferentialDriveController(Config config) : config_(config) {}

  [[nodiscard]] WheelSpeeds compute(const Twist2D& /*cmd*/, const Twist2D& /*measured*/,
                                    Scalar /*dt*/) {
    throw std::logic_error("DifferentialDriveController::compute is scheduled for phase 2");
  }

 private:
  Config config_{};
};

}  // namespace amr

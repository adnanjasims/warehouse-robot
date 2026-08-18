#pragma once

// Phase 2 - pod dock / lift finite-state machine with weight and stall
// interlocks.

#include <cstdint>
#include <stdexcept>
#include <string_view>

namespace amr {

enum class LiftState : std::uint8_t {
  kIdle = 0,
  kSeekingPod,
  kDocking,
  kVerifyingCenter,
  kLifting,
  kCarrying,
  kLowering,
  kEStop
};

class ManipulationFsm {
 public:
  struct Telemetry {
    double measured_weight_kg{0};
    double motor_current_a{0};
    bool stall_detected{false};
  };

  [[nodiscard]] LiftState state() const noexcept { return state_; }

  void tick(const Telemetry& /*telemetry*/) {
    throw std::logic_error("ManipulationFsm::tick is scheduled for phase 2");
  }

  static constexpr std::string_view name(LiftState s) noexcept {
    switch (s) {
      case LiftState::kIdle:
        return "idle";
      case LiftState::kSeekingPod:
        return "seeking_pod";
      case LiftState::kDocking:
        return "docking";
      case LiftState::kVerifyingCenter:
        return "verifying_center";
      case LiftState::kLifting:
        return "lifting";
      case LiftState::kCarrying:
        return "carrying";
      case LiftState::kLowering:
        return "lowering";
      case LiftState::kEStop:
        return "estop";
    }
    return "unknown";
  }

 private:
  LiftState state_{LiftState::kIdle};
};

}  // namespace amr

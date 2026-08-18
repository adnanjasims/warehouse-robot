#pragma once

// Phase 2 - classifier for anomalous wheel slip under varying pod payloads.

#include "core/types.hpp"

#include <stdexcept>
#include <string>
#include <utility>

namespace amr {

class LearnedSlipDetector {
 public:
  struct Config {
    std::string onnx_path{"models/slip_detector.onnx"};
    float slip_probability_threshold{0.7F};
  };

  struct Features {
    float commanded_v{0};
    float measured_v{0};
    float commanded_omega{0};
    float measured_omega{0};
    float payload_kg{0};
    float imu_ax{0};
  };

  explicit LearnedSlipDetector(Config config) : config_(std::move(config)) {}

  [[nodiscard]] float slipProbability(const Features& /*features*/) const {
    throw std::logic_error("LearnedSlipDetector::slipProbability is scheduled for phase 2");
  }

 private:
  Config config_{};
};

}  // namespace amr

#pragma once

// Canonical implementation: python/amr/costmap.py
// Exponential inflation around semantic obstacles and predicted dynamic disks.

#include "perception/occupancy_grid.hpp"

#include <stdexcept>
#include <utility>

namespace amr {

class SemanticCostmap {
 public:
  struct Config {
    Scalar inflation_radius_m{0.6};
    Scalar decay_lambda{3.5};
    Scalar lethal_cost{1.0};
    Scalar inscribed_radius_m{0.45};
  };

  explicit SemanticCostmap(Config config) : config_(std::move(config)) {}

  void updateFrom(const OccupancyGrid& /*grid*/) {
    throw std::logic_error("SemanticCostmap lives in python/amr/costmap.py");
  }

  [[nodiscard]] const Config& config() const noexcept { return config_; }

 private:
  Config config_{};
};

}  // namespace amr

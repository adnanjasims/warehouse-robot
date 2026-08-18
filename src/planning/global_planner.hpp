#pragma once

// Canonical implementation: python/amr/planning/astar.py
// 8-connected A*, Euclidean/Chebyshev/Manhattan, string-pull smoothing.

#include "core/types.hpp"
#include "perception/occupancy_grid.hpp"

#include <stdexcept>
#include <vector>

namespace amr {

struct Path2D {
  std::vector<Vec2> waypoints;
  Scalar length_m{0};
};

class GlobalPlanner {
 public:
  enum class Heuristic { kEuclidean, kChebyshev, kManhattan };

  struct Config {
    Heuristic heuristic{Heuristic::kEuclidean};
    bool allow_diagonal{true};
    bool smooth{true};
  };

  explicit GlobalPlanner(Config config) : config_(config) {}

  [[nodiscard]] Path2D plan(const OccupancyGrid& /*grid*/, const Vec2& /*start*/,
                            const Vec2& /*goal*/) const {
    throw std::logic_error("GlobalPlanner lives in python/amr/planning/astar.py");
  }

 private:
  Config config_{};
};

}  // namespace amr

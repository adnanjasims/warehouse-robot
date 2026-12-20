#pragma once

#include "core/types.hpp"
#include "perception/occupancy_grid.hpp"

namespace amr {

enum class LocalPlannerMode { kDwa, kRlPolicy, kHybrid };

/**
 * Dynamic Window Approach (DWA) local trajectory planner in C++20.
 *
 * Samples kinematically reachable (v, omega) commands inside the acceleration
 * window, rolls out unicycle trajectories over the prediction horizon, rejects
 * colliding trajectories against the OccupancyGrid, and maximizes a weighted
 * heading + obstacle-clearance + forward-velocity objective.
 */
class LocalPlanner {
 public:
  struct Config {
    LocalPlannerMode mode{LocalPlannerMode::kDwa};
    Scalar complexity_threshold{0.55};
    Scalar max_v{1.2};
    Scalar min_v{0.0};
    Scalar max_omega{1.8};
    Scalar max_accel{1.0};
    Scalar max_alpha{2.4};
    Scalar dt{0.1};
    Scalar horizon_s{1.2};
    Scalar robot_radius_m{0.32};
    int v_samples{7};
    int omega_samples{11};
    Scalar heading_weight{1.6};
    Scalar clearance_weight{1.1};
    Scalar velocity_weight{0.6};
  };

  LocalPlanner() = default;
  explicit LocalPlanner(Config config) : config_(config) {}

  /// Obstacle-free fallback overload preserving the Phase 1 method signature.
  [[nodiscard]] Twist2D compute(const RobotState& state, const Vec2& goal) const;

  /// Full obstacle-aware DWA evaluation against an OccupancyGrid.
  [[nodiscard]] Twist2D compute(const RobotState& state, const Vec2& goal,
                                const OccupancyGrid& grid) const;

  /// Computes minimum Euclidean clearance (capped at search_radius_m) around a point.
  [[nodiscard]] Scalar pointClearance(const OccupancyGrid& grid, const Vec2& pos,
                                      Scalar search_radius_m = 1.5) const;

 private:
  Config config_{};
};

}  // namespace amr

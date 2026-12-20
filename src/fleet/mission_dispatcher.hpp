#pragma once

#include "core/types.hpp"
#include "perception/occupancy_grid.hpp"
#include "planning/global_planner.hpp"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace amr {

enum class MissionPriority : std::uint8_t { kLow = 0, kNormal = 1, kHigh = 2, kEmergency = 3 };

struct Mission {
  std::uint64_t id{0};
  MissionPriority priority{MissionPriority::kNormal};
  Vec2 pickup{};
  Vec2 dropoff{};
  std::string pod_id;
};

struct IdleRobot {
  int robot_id{0};
  Vec2 position{};
};

struct MissionAssignment {
  int robot_id{0};
  Mission mission{};
  Scalar travel_to_pickup_m{0};
};

struct FleetSimConfig {
  int robot_count{12};
  int mission_count{60};
  int aisle_blockages{4};
  int max_sim_ticks{1200};
  std::uint32_t seed{20261219U};
  Scalar tick_duration_s{0.5};
};

struct FleetMetrics {
  int robot_count{0};
  int missions_requested{0};
  int missions_completed{0};
  int total_ticks{0};
  int vertex_collisions{0};
  int edge_swap_collisions{0};
  int blockages_injected{0};
  int reroutes_completed{0};
  double p50_plan_ms{0.0};
  double p99_plan_ms{0.0};
  double max_reroute_ms{0.0};
  double throughput_missions_per_min{0.0};
  double optimal_assign_distance_m{0.0};
  double greedy_assign_distance_m{0.0};
  double assign_distance_savings_pct{0.0};
};

/**
 * Priority-aware multi-AMR mission dispatcher using exact Hungarian (Kuhn-Munkres)
 * O(n^3) min-cost bipartite matching to minimize fleet deadhead travel distance.
 */
class MissionDispatcher {
 public:
  void enqueue(Mission mission);
  [[nodiscard]] bool empty() const noexcept { return pending_.empty(); }
  [[nodiscard]] std::size_t pendingCount() const noexcept { return pending_.size(); }

  /// Solves rectangular min-cost bipartite assignment; returns (row, col) pairs.
  [[nodiscard]] static std::vector<std::pair<int, int>> solveMinCostAssignment(
      const std::vector<std::vector<double>>& cost_matrix);

  /// Assigns top-priority pending missions to idle robots minimizing total travel cost.
  [[nodiscard]] std::vector<MissionAssignment> assignOptimal(const std::vector<IdleRobot>& idle_robots);

  /// Baseline nearest-robot greedy assignment (used to benchmark Hungarian savings).
  [[nodiscard]] std::vector<MissionAssignment> assignGreedy(const std::vector<IdleRobot>& idle_robots);

 private:
  void sortPendingByPriority();

  std::vector<Mission> pending_;
};

/**
 * Closed-loop multi-AMR fulfillment floor simulator combining Hungarian task
 * allocation, conflict-free Space-Time A* routing, and dynamic aisle-blockage rerouting.
 */
class FleetSimulator {
 public:
  /// Builds a coarse 1.0 m/cell warehouse routing floor with pod blocks and cross-aisles.
  [[nodiscard]] static OccupancyGrid makeFleetRoutingGrid(int width = 26, int height = 18);

  [[nodiscard]] static FleetMetrics run(const FleetSimConfig& config);
};

}  // namespace amr

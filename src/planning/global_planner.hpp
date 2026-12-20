#pragma once

#include "core/types.hpp"
#include "perception/occupancy_grid.hpp"

#include <cstdint>
#include <optional>
#include <unordered_map>
#include <vector>

namespace amr {

struct Path2D {
  std::vector<Vec2> waypoints;
  Scalar length_m{0};
};

struct TimedWaypoint {
  GridIndex cell{};
  int timestep{0};
};

struct SpaceTimePath {
  std::vector<TimedWaypoint> steps;
  double planning_ms{0.0};
  int nodes_expanded{0};
};

/**
 * 8-connected spatial A* global planner with optional line-of-sight string-pull
 * smoothing and anti-corner-cutting diagonal checks.
 */
class GlobalPlanner {
 public:
  enum class Heuristic { kEuclidean, kChebyshev, kManhattan };

  struct Config {
    Heuristic heuristic{Heuristic::kEuclidean};
    bool allow_diagonal{true};
    bool smooth{true};
    int clearance_cells{0};
  };

  GlobalPlanner() = default;
  explicit GlobalPlanner(Config config) : config_(config) {}

  [[nodiscard]] Path2D plan(const OccupancyGrid& grid, const Vec2& start,
                            const Vec2& goal) const;

  [[nodiscard]] std::vector<GridIndex> planCells(const OccupancyGrid& grid,
                                                 const GridIndex& start,
                                                 const GridIndex& goal) const;

 private:
  [[nodiscard]] Scalar heuristicCost(const GridIndex& a, const GridIndex& b) const noexcept;
  [[nodiscard]] std::vector<Vec2> smoothWaypoints(const OccupancyGrid& grid,
                                                  const std::vector<Vec2>& raw) const;

  Config config_{};
};

/**
 * Shared vertex and edge-swap reservation table for conflict-free multi-AMR
 * routing across narrow fulfillment aisles.
 */
class ReservationTable {
 public:
  void reserveVertex(const GridIndex& cell, int t, int robot_id);
  void reserveEdge(const GridIndex& from, const GridIndex& to, int t_from, int robot_id);
  void reservePath(const std::vector<TimedWaypoint>& path, int robot_id, int hold_tail_steps = 4);
  void clearRobot(int robot_id);

  [[nodiscard]] bool isVertexReserved(const GridIndex& cell, int t, int ignore_robot_id) const noexcept;
  [[nodiscard]] bool isEdgeSwapConflict(const GridIndex& from, const GridIndex& to, int t_from,
                                        int ignore_robot_id) const noexcept;
  [[nodiscard]] bool isTransitionSafe(const GridIndex& from, const GridIndex& to, int t_from,
                                      int robot_id) const noexcept;

  [[nodiscard]] std::size_t vertexReservationCount() const noexcept { return vertex_res_.size(); }

 private:
  struct VertexKey {
    int col{0};
    int row{0};
    int t{0};
    bool operator==(const VertexKey&) const noexcept = default;
  };

  struct EdgeKey {
    int c0{0};
    int r0{0};
    int c1{0};
    int r1{0};
    int t{0};
    bool operator==(const EdgeKey&) const noexcept = default;
  };

  struct VertexKeyHash {
    std::size_t operator()(const VertexKey& k) const noexcept {
      std::uint64_t h = static_cast<std::uint64_t>(static_cast<std::uint32_t>(k.col));
      h = (h * 0x9E3779B97F4A7C15ULL) ^ static_cast<std::uint64_t>(static_cast<std::uint32_t>(k.row));
      h = (h * 0x9E3779B97F4A7C15ULL) ^ static_cast<std::uint64_t>(static_cast<std::uint32_t>(k.t));
      return static_cast<std::size_t>(h ^ (h >> 30));
    }
  };

  struct EdgeKeyHash {
    std::size_t operator()(const EdgeKey& k) const noexcept {
      std::uint64_t h = static_cast<std::uint64_t>(static_cast<std::uint32_t>(k.c0));
      h = (h * 1315423911ULL) ^ static_cast<std::uint64_t>(static_cast<std::uint32_t>(k.r0));
      h = (h * 1315423911ULL) ^ static_cast<std::uint64_t>(static_cast<std::uint32_t>(k.c1));
      h = (h * 1315423911ULL) ^ static_cast<std::uint64_t>(static_cast<std::uint32_t>(k.r1));
      h = (h * 1315423911ULL) ^ static_cast<std::uint64_t>(static_cast<std::uint32_t>(k.t));
      return static_cast<std::size_t>(h ^ (h >> 27));
    }
  };

  std::unordered_map<VertexKey, int, VertexKeyHash> vertex_res_;
  std::unordered_map<EdgeKey, int, EdgeKeyHash> edge_res_;
};

/**
 * 4-connected + wait-action Space-Time A* planner that plans collision-free
 * trajectories against an active ReservationTable.
 */
class SpaceTimePlanner {
 public:
  struct Config {
    int max_horizon_steps{240};
    int max_expansions{45000};
    int goal_hold_steps{2};
  };

  SpaceTimePlanner() = default;
  explicit SpaceTimePlanner(Config config) : config_(config) {}

  [[nodiscard]] std::optional<SpaceTimePath> plan(const OccupancyGrid& grid,
                                                  const ReservationTable& reservations,
                                                  int robot_id,
                                                  const GridIndex& start,
                                                  const GridIndex& goal,
                                                  int start_time = 0) const;

 private:
  Config config_{};
};

}  // namespace amr

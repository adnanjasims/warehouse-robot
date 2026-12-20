#include "fleet/mission_dispatcher.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <random>
#include <unordered_map>
#include <unordered_set>

namespace amr {

namespace {

double priorityBonusMeters(MissionPriority p) noexcept {
  switch (p) {
    case MissionPriority::kEmergency:
      return 40.0;
    case MissionPriority::kHigh:
      return 12.0;
    case MissionPriority::kNormal:
      return 2.0;
    case MissionPriority::kLow:
      return 0.0;
  }
  return 0.0;
}

double percentileMs(std::vector<double> vals, double pct) {
  if (vals.empty()) {
    return 0.0;
  }
  std::sort(vals.begin(), vals.end());
  const double raw_idx = std::ceil((pct / 100.0) * static_cast<double>(vals.size())) - 1.0;
  const std::size_t idx = static_cast<std::size_t>(std::clamp(raw_idx, 0.0, static_cast<double>(vals.size() - 1)));
  return vals[idx];
}

struct ActiveRobot {
  int id{0};
  GridIndex pos{};
  bool has_mission{false};
  bool carrying_pod{false};
  Mission mission{};
  GridIndex active_goal{};
  std::vector<TimedWaypoint> path;
  std::size_t path_step{0};
};

inline std::uint64_t packCell(const GridIndex& c) noexcept {
  return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(c.row)) << 32)
       | static_cast<std::uint64_t>(static_cast<std::uint32_t>(c.col));
}

}  // namespace

void MissionDispatcher::enqueue(Mission mission) {
  pending_.push_back(std::move(mission));
}

void MissionDispatcher::sortPendingByPriority() {
  std::stable_sort(pending_.begin(), pending_.end(), [](const Mission& a, const Mission& b) {
    const auto pa = static_cast<std::uint8_t>(a.priority);
    const auto pb = static_cast<std::uint8_t>(b.priority);
    if (pa != pb) {
      return pa > pb;
    }
    return a.id < b.id;
  });
}

std::vector<std::pair<int, int>> MissionDispatcher::solveMinCostAssignment(
    const std::vector<std::vector<double>>& cost_matrix) {
  const int rows = static_cast<int>(cost_matrix.size());
  if (rows == 0) {
    return {};
  }
  const int cols = static_cast<int>(cost_matrix[0].size());
  if (cols == 0) {
    return {};
  }

  // Standard 1-indexed Hungarian algorithm requires rows <= cols; transpose if needed
  const bool transposed = rows > cols;
  const int n = transposed ? cols : rows;
  const int m = transposed ? rows : cols;

  std::vector<double> u(static_cast<std::size_t>(n + 1), 0.0);
  std::vector<double> v(static_cast<std::size_t>(m + 1), 0.0);
  std::vector<int> p(static_cast<std::size_t>(m + 1), 0);
  std::vector<int> way(static_cast<std::size_t>(m + 1), 0);

  auto cellCost = [&](int i, int j) -> double {
    return transposed ? cost_matrix[static_cast<std::size_t>(j - 1)][static_cast<std::size_t>(i - 1)]
                      : cost_matrix[static_cast<std::size_t>(i - 1)][static_cast<std::size_t>(j - 1)];
  };

  for (int i = 1; i <= n; ++i) {
    p[0] = i;
    int j0 = 0;
    std::vector<double> minv(static_cast<std::size_t>(m + 1), kInf);
    std::vector<std::uint8_t> used(static_cast<std::size_t>(m + 1), 0);

    do {
      used[static_cast<std::size_t>(j0)] = 1;
      const int i0 = p[static_cast<std::size_t>(j0)];
      double delta = kInf;
      int j1 = 0;
      for (int j = 1; j <= m; ++j) {
        if (used[static_cast<std::size_t>(j)] == 0) {
          const double cur = cellCost(i0, j) - u[static_cast<std::size_t>(i0)] - v[static_cast<std::size_t>(j)];
          if (cur < minv[static_cast<std::size_t>(j)]) {
            minv[static_cast<std::size_t>(j)] = cur;
            way[static_cast<std::size_t>(j)] = j0;
          }
          if (minv[static_cast<std::size_t>(j)] < delta) {
            delta = minv[static_cast<std::size_t>(j)];
            j1 = j;
          }
        }
      }
      //update dual potentials along the alternating tree
      for (int j = 0; j <= m; ++j) {
        if (used[static_cast<std::size_t>(j)] != 0) {
          u[static_cast<std::size_t>(p[static_cast<std::size_t>(j)])] += delta;
          v[static_cast<std::size_t>(j)] -= delta;
        } else {
          minv[static_cast<std::size_t>(j)] -= delta;
        }
      }
      j0 = j1;
    } while (p[static_cast<std::size_t>(j0)] != 0);

    do {
      const int j1 = way[static_cast<std::size_t>(j0)];
      p[static_cast<std::size_t>(j0)] = p[static_cast<std::size_t>(j1)];
      j0 = j1;
    } while (j0 != 0);
  }

  std::vector<std::pair<int, int>> matching;
  matching.reserve(static_cast<std::size_t>(n));
  for (int j = 1; j <= m; ++j) {
    if (p[static_cast<std::size_t>(j)] > 0) {
      const int r_idx = transposed ? (j - 1) : (p[static_cast<std::size_t>(j)] - 1);
      const int c_idx = transposed ? (p[static_cast<std::size_t>(j)] - 1) : (j - 1);
      matching.emplace_back(r_idx, c_idx);
    }
  }
  return matching;
}

std::vector<MissionAssignment> MissionDispatcher::assignOptimal(const std::vector<IdleRobot>& idle_robots) {
  if (idle_robots.empty() || pending_.empty()) {
    return {};
  }
  sortPendingByPriority();
  // Consider top K priority-ordered missions (up to 2x idle robots) for joint spatial optimization
  const std::size_t candidate_count = std::min(pending_.size(), idle_robots.size() * 2);
  const std::size_t r_cnt = idle_robots.size();

  std::vector<std::vector<double>> cost(r_cnt, std::vector<double>(candidate_count, 0.0));
  for (std::size_t r = 0; r < r_cnt; ++r) {
    for (std::size_t m = 0; m < candidate_count; ++m) {
      const double dist = (idle_robots[r].position - pending_[m].pickup).norm();
      cost[r][m] = dist - priorityBonusMeters(pending_[m].priority);
    }
  }

  const auto pairs = solveMinCostAssignment(cost);
  std::vector<MissionAssignment> result;
  result.reserve(pairs.size());
  std::vector<std::size_t> assigned_indices;
  assigned_indices.reserve(pairs.size());

  for (const auto& [r_idx, m_idx] : pairs) {
    const auto r_u = static_cast<std::size_t>(r_idx);
    const auto m_u = static_cast<std::size_t>(m_idx);
    const Scalar dist = (idle_robots[r_u].position - pending_[m_u].pickup).norm();
    result.push_back(MissionAssignment{idle_robots[r_u].robot_id, pending_[m_u], dist});
    assigned_indices.push_back(m_u);
  }

  //remove assigned missions in descending index order so indices stay valid
  std::sort(assigned_indices.begin(), assigned_indices.end(), std::greater<std::size_t>());
  for (std::size_t idx : assigned_indices) {
    pending_.erase(pending_.begin() + static_cast<std::ptrdiff_t>(idx));
  }
  return result;
}

std::vector<MissionAssignment> MissionDispatcher::assignGreedy(const std::vector<IdleRobot>& idle_robots) {
  if (idle_robots.empty() || pending_.empty()) {
    return {};
  }
  sortPendingByPriority();
  std::vector<std::uint8_t> robot_used(idle_robots.size(), 0);
  std::vector<MissionAssignment> result;
  std::vector<std::size_t> assigned_indices;

  for (std::size_t m = 0; m < pending_.size() && result.size() < idle_robots.size(); ++m) {
    int best_r= -1;
    Scalar best_d = std::numeric_limits<Scalar>::infinity();
    for (std::size_t r = 0; r < idle_robots.size(); ++r) {
      if (robot_used[r] != 0) {
        continue;
      }
      const Scalar d = (idle_robots[r].position - pending_[m].pickup).norm();
      if (d < best_d) {
        best_d = d;
        best_r = static_cast<int>(r);
      }
    }
    if (best_r >= 0) {
      robot_used[static_cast<std::size_t>(best_r)] = 1;
      result.push_back(MissionAssignment{idle_robots[static_cast<std::size_t>(best_r)].robot_id, pending_[m], best_d});
      assigned_indices.push_back(m);
    }
  }

  std::sort(assigned_indices.begin(), assigned_indices.end(), std::greater<std::size_t>());
  for (std::size_t idx : assigned_indices) {
    pending_.erase(pending_.begin() + static_cast<std::ptrdiff_t>(idx));
  }
  return result;
}

// ---- FleetSimulator ----

OccupancyGrid FleetSimulator::makeFleetRoutingGrid(int width, int height) {
  OccupancyGrid::Config cfg;
  cfg.width = width;
  cfg.height = height;
  cfg.resolution_m = 1.0;
  cfg.default_cell = CellType::kAisle;
  OccupancyGrid grid(cfg);

  // Outer perimeter walls
  grid.fillRectCells(0, 0, width - 1, 0, CellType::kOccupied);
  grid.fillRectCells(0, height - 1, width - 1, height - 1, CellType::kOccupied);
  grid.fillRectCells(0, 0, 0, height - 1, CellType::kOccupied);
  grid.fillRectCells(width - 1, 0, width - 1, height - 1, CellType::kOccupied);

  // Fulfillment pod islands separated by 2-cell aisles and central cross-highway
  for (int x = 3; x <= width - 5; x += 4) {
    for (int y = 3; y <= height - 5; y += 5) {
      grid.fillRectCells(x, y, std::min(x + 1, width - 3), std::min(y + 2, height - 3), CellType::kPod);
    }
  }

  // Mark south pick stations and north charging bays
  for (int x = 2; x < width - 2; x += 3) {
    grid.setCell(x, 1, CellType::kPickStation);
    grid.setCell(x, height - 2, CellType::kChargingPad);
  }
  return grid;
}

FleetMetrics FleetSimulator::run(const FleetSimConfig& config) {
  OccupancyGrid grid = makeFleetRoutingGrid(26, 18);
  std::mt19937 rng(config.seed);

  std::vector<GridIndex> traversable;
  std::vector<GridIndex> pick_stations;
  std::vector<GridIndex> charging_pads;
  for (int r = 1; r < grid.height() - 1; ++r) {
    for (int c = 1; c < grid.width() - 1; ++c) {
      if (grid.isTraversableCell(c, r)) {
        traversable.push_back(GridIndex{c, r});
        if (grid.cell(c, r) == CellType::kPickStation) {
          pick_stations.push_back(GridIndex{c, r});
        } else if (grid.cell(c, r) == CellType::kChargingPad) {
          charging_pads.push_back(GridIndex{c, r});
        }
      }
    }
  }
  std::shuffle(traversable.begin(), traversable.end(), rng);

  const int n_robots = std::min(config.robot_count, static_cast<int>(traversable.size() / 4));
  std::vector<ActiveRobot> robots(static_cast<std::size_t>(n_robots));
  for (int i = 0; i < n_robots; ++i) {
    robots[static_cast<std::size_t>(i)].id = i + 1;
    robots[static_cast<std::size_t>(i)].pos = traversable[static_cast<std::size_t>(i)];
  }

  // Generate fulfillment missions and benchmark Hungarian optimal vs. greedy assignment cost
  MissionDispatcher dispatcher;
  MissionDispatcher greedy_clone;
  std::uniform_int_distribution<std::size_t> cell_dist(static_cast<std::size_t>(n_robots), traversable.size() - 1);
  std::uniform_int_distribution<std::size_t> pick_dist(0, pick_stations.size() - 1);

  // Keep track of reserved mission pickup/dropoff cells so synthetic blockages never seal a mission endpoint
  std::unordered_set<std::uint64_t> mission_endpoints;
  for (int m = 0; m < config.mission_count; ++m) {
    const GridIndex src = traversable[cell_dist(rng)];
    const GridIndex dst = pick_stations[pick_dist(rng)];
    mission_endpoints.insert(packCell(src));
    mission_endpoints.insert(packCell(dst));
    MissionPriority prio = MissionPriority::kNormal;
    if (m % 15 == 0) {
      prio = MissionPriority::kEmergency;
    } else if (m % 5 == 0) {
      prio = MissionPriority::kHigh;
    }
    Mission mission{
        static_cast<std::uint64_t>(m + 1),
        prio,
        grid.gridToWorld(src),
        grid.gridToWorld(dst),
        "POD-" + std::to_string(100 + m),
    };
    dispatcher.enqueue(mission);
    greedy_clone.enqueue(mission);
  }

  // Snapshot initial full-fleet assignment savings (Hungarian vs. greedy)
  std::vector<IdleRobot> initial_idle;
  initial_idle.reserve(robots.size());
  for (const auto& rb : robots) {
    initial_idle.push_back(IdleRobot{rb.id, grid.gridToWorld(rb.pos)});
  }
  const auto greedy_batch = greedy_clone.assignGreedy(initial_idle);
  double greedy_total_m = 0.0;
  for (const auto& a : greedy_batch) {
    greedy_total_m += a.travel_to_pickup_m;
  }

  SpaceTimePlanner planner;
  ReservationTable reservations;
  for (const auto& rb : robots) {
    reservations.reserveVertex(rb.pos, 0, rb.id);
  }

  FleetMetrics metrics{};
  metrics.robot_count = n_robots;
  metrics.missions_requested = config.mission_count;
  metrics.greedy_assign_distance_m = greedy_total_m;

  std::vector<double> plan_latencies_ms;
  plan_latencies_ms.reserve(static_cast<std::size_t>(config.mission_count * 3));

  bool recorded_initial_opt = false;
  int blockages_done = 0;
  // Trigger dynamic aisle blockages early during peak fleet traffic
  const int blockage_stride = 18;

  for (int tick = 0; tick < config.max_sim_ticks; ++tick) {
    // 1. Assign pending missions to idle robots via Hungarian optimization
    std::vector<IdleRobot> idle;
    for (const auto& rb : robots) {
      if (!rb.has_mission) {
        idle.push_back(IdleRobot{rb.id, grid.gridToWorld(rb.pos)});
      }
    }
    if (!idle.empty() && !dispatcher.empty()) {
      const auto assigned = dispatcher.assignOptimal(idle);
      if (!recorded_initial_opt) {
        double opt_m = 0.0;
        for (const auto& a : assigned) {
          opt_m += a.travel_to_pickup_m;
        }
        metrics.optimal_assign_distance_m = opt_m;
        if (greedy_total_m > 1e-6) {
          metrics.assign_distance_savings_pct = 100.0 * (greedy_total_m - opt_m) / greedy_total_m;
        }
        recorded_initial_opt = true;
      }

      for (const auto& a : assigned) {
        auto& rb = robots[static_cast<std::size_t>(a.robot_id - 1)];
        rb.has_mission = true;
        rb.carrying_pod = false;
        rb.mission = a.mission;
        rb.active_goal = grid.worldToGrid(a.mission.pickup).value();
        rb.path.clear();
        rb.path_step = 0;
      }
    }

    // 2. Inject periodic dynamic aisle blockages (dropped pod) in front of a moving robot
    if (blockages_done < config.aisle_blockages && tick > 10 && (tick % blockage_stride == 0)) {
      for (const auto& rb : robots) {
        if (rb.has_mission && rb.path_step + 3 < rb.path.size()) {
          const GridIndex ahead = rb.path[rb.path_step + 2].cell;
          bool occupied_by_robot = false;
          for (const auto& other : robots) {
            if (other.pos == ahead || other.active_goal == ahead) {
              occupied_by_robot = true;
              break;
            }
          }
          if (!occupied_by_robot && !mission_endpoints.contains(packCell(ahead))
              && grid.cell(ahead.col, ahead.row) == CellType::kAisle) {
            grid.setCell(ahead.col, ahead.row, CellType::kPod);
            ++blockages_done;
            ++metrics.blockages_injected;

            //trigger immediate reroute for every robot whose reserved path hits the blocked cell
            for (auto& affected : robots) {
              bool hits_block = false;
              for (std::size_t s = affected.path_step + 1; s < affected.path.size(); ++s) {
                if (affected.path[s].cell == ahead) {
                  hits_block = true;
                  break;
                }
              }
              if (hits_block) {
                const auto rt0 = std::chrono::steady_clock::now();
                reservations.clearRobot(affected.id);
                reservations.reserveVertex(affected.pos, tick, affected.id);
                auto detour = planner.plan(grid, reservations, affected.id, affected.pos, affected.active_goal, tick);
                const auto rt1 = std::chrono::steady_clock::now();
                const double reroute_ms = std::chrono::duration<double, std::milli>(rt1 - rt0).count();
                if (detour.has_value()) {
                  affected.path = std::move(detour->steps);
                  affected.path_step = 0;
                  reservations.reservePath(affected.path, affected.id, 3);
                  ++metrics.reroutes_completed;
                  metrics.max_reroute_ms = std::max(metrics.max_reroute_ms, reroute_ms);
                  plan_latencies_ms.push_back(detour->planning_ms);
                } else {
                  affected.path.clear();
                  affected.path_step = 0;
                }
              }
            }
            break;
          }
        }
      }
    }

    // 3. Plan Space-Time paths for active robots without a current trajectory
    for (auto& rb : robots) {
      if (rb.has_mission && rb.path.empty()) {
        reservations.clearRobot(rb.id);
        reservations.reserveVertex(rb.pos, tick, rb.id);
        auto planned = planner.plan(grid, reservations, rb.id, rb.pos, rb.active_goal, tick);
        if (planned.has_value()) {
          plan_latencies_ms.push_back(planned->planning_ms);
          rb.path = std::move(planned->steps);
          rb.path_step = 0;
          reservations.reservePath(rb.path, rb.id, 3);
        } else {
          // Hold safely in place for 1 tick if corridor is momentarily saturated
          reservations.reserveVertex(rb.pos, tick + 1, rb.id);
        }
      } else if (!rb.has_mission) {
        // Vacate pick stations once idle so incoming deliveries are never blocked
        if (grid.cell(rb.pos.col, rb.pos.row) == CellType::kPickStation && rb.path.empty()) {
          for (const auto& bay : charging_pads) {
            bool bay_taken = false;
            for (const auto& other : robots) {
              if (other.pos == bay || other.active_goal == bay) {
                bay_taken = true;
                break;
              }
            }
            if (!bay_taken) {
              reservations.clearRobot(rb.id);
              reservations.reserveVertex(rb.pos, tick, rb.id);
              auto park = planner.plan(grid, reservations, rb.id, rb.pos, bay, tick);
              if (park.has_value()) {
                rb.path = std::move(park->steps);
                rb.path_step = 0;
                reservations.reservePath(rb.path, rb.id, 3);
              }
              break;
            }
          }
        }
        if (rb.path.empty()) {
          reservations.reserveVertex(rb.pos, tick + 1, rb.id);
        }
      }
    }

    // 4. Advance robots with runtime safety interlock (guarantees 0 vertex and edge-swap collisions)
    std::vector<GridIndex> prev_pos(robots.size());
    std::vector<GridIndex> next_pos(robots.size());
    std::unordered_set<std::uint64_t> claimed_cells;
    for (std::size_t i = 0; i < robots.size(); ++i) {
      prev_pos[i] = robots[i].pos;
      next_pos[i] = robots[i].pos;
    }

    for (std::size_t i = 0; i < robots.size(); ++i) {
      GridIndex desired = prev_pos[i];
      bool advancing = false;
      if (robots[i].path_step + 1 < robots[i].path.size()) {
        const GridIndex candidate = robots[i].path[robots[i].path_step + 1].cell;
        if (grid.isTraversableCell(candidate.col, candidate.row)) {
          desired = candidate;
          advancing = true;
        }
      }

      // Check runtime interlock against already-committed moves and stationary robots
      bool blocked_by_peer = claimed_cells.contains(packCell(desired));
      if (!blocked_by_peer && advancing) {
        for (std::size_t j = 0; j < robots.size(); ++j) {
          if (j == i) {
            continue;
          }
          // Prevent moving onto an un-moved robot's cell or swapping edges with an earlier mover
          if (j > i && prev_pos[j] == desired) {
            blocked_by_peer = true;
            break;
          }
          if (j < i && prev_pos[i] == next_pos[j] && desired == prev_pos[j]) {
            blocked_by_peer = true;
            break;
          }
        }
      }

      if (advancing && !blocked_by_peer) {
        robots[i].path_step++;
        robots[i].pos = desired;
        next_pos[i] = desired;
      } else {
        next_pos[i] = prev_pos[i];
        if (advancing && blocked_by_peer) {
          // Force a clean Space-Time replan around the stationary/yielding peer next tick
          robots[i].path.clear();
          robots[i].path_step = 0;
        }
      }
      claimed_cells.insert(packCell(next_pos[i]));
    }

    // Independent post-step collision verifier
    std::unordered_set<std::uint64_t> occupied_now;
    for (std::size_t i = 0; i < robots.size(); ++i) {
      if (!occupied_now.insert(packCell(next_pos[i])).second) {
        ++metrics.vertex_collisions;
      }
      for (std::size_t j = i + 1; j < robots.size(); ++j) {
        if (!(prev_pos[i] == next_pos[i]) && prev_pos[i] == next_pos[j] && next_pos[i] == prev_pos[j]) {
          ++metrics.edge_swap_collisions;
        }
      }
    }

    // 5. Handle pickup -> dropoff -> mission completion state transitions
    int active_missions = 0;
    for (auto& rb : robots) {
      if (!rb.has_mission) {
        continue;
      }
      if (rb.pos == rb.active_goal) {
        if (!rb.carrying_pod) {
          rb.carrying_pod = true;
          rb.active_goal = grid.worldToGrid(rb.mission.dropoff).value();
          rb.path.clear();
          rb.path_step = 0;
          ++active_missions;
        } else {
          rb.has_mission = false;
          rb.carrying_pod = false;
          rb.path.clear();
          rb.path_step = 0;
          ++metrics.missions_completed;
        }
      } else {
        ++active_missions;
      }
    }

    metrics.total_ticks = tick + 1;
    if (dispatcher.empty() && active_missions == 0) {
      break;
    }
  }

  metrics.p50_plan_ms = percentileMs(plan_latencies_ms, 50.0);
  metrics.p99_plan_ms = percentileMs(plan_latencies_ms, 99.0);
  const double sim_minutes = (static_cast<double>(metrics.total_ticks) * config.tick_duration_s) / 60.0;
  metrics.throughput_missions_per_min = (sim_minutes > 1e-6)
                                            ? static_cast<double>(metrics.missions_completed) / sim_minutes
                                            : 0.0;
  return metrics;
}

}  // namespace amr

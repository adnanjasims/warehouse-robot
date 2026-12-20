#include "planning/global_planner.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <queue>

namespace amr {

namespace {

struct OpenNode {
  int col{0};
  int row{0};
  Scalar g{0};
  Scalar f{0};
};

struct OpenNodeCmp {
  bool operator()(const OpenNode& a, const OpenNode& b) const noexcept {
    if (a.f != b.f) {
      return a.f > b.f;
    }
    return a.g < b.g;  // prefer deeper g on ties to reach goals with fewer expansions
  }
};

struct StNode {
  int col{0};
  int row{0};
  int t{0};
  int g{0};
  int f{0};
};

struct StNodeCmp {
  bool operator()(const StNode& a, const StNode& b) const noexcept {
    if (a.f != b.f) {
      return a.f > b.f;
    }
    return a.g < b.g;
  }
};

inline std::uint64_t packStKey(int col, int row, int t) noexcept {
  const std::uint64_t c = static_cast<std::uint64_t>(static_cast<std::uint32_t>(col) & 0xFFFFFU);
  const std::uint64_t r = static_cast<std::uint64_t>(static_cast<std::uint32_t>(row) & 0xFFFFFU);
  const std::uint64_t ts = static_cast<std::uint64_t>(static_cast<std::uint32_t>(t) & 0xFFFFFFU);
  return (ts << 40) | (r << 20) | c;
}

}  // namespace

Scalar GlobalPlanner::heuristicCost(const GridIndex& a, const GridIndex& b) const noexcept {
  const Scalar dx = static_cast<Scalar>(std::abs(a.col - b.col));
  const Scalar dy = static_cast<Scalar>(std::abs(a.row - b.row));
  switch (config_.heuristic) {
    case Heuristic::kManhattan:
      return dx + dy;
    case Heuristic::kChebyshev:
      return std::max(dx, dy);
    case Heuristic::kEuclidean:
      return std::hypot(dx, dy);
  }
  return std::hypot(dx, dy);
}

std::vector<GridIndex> GlobalPlanner::planCells(const OccupancyGrid& grid,
                                                const GridIndex& start,
                                                const GridIndex& goal) const {
  if (!grid.inBounds(start) || !grid.inBounds(goal)) {
    return {};
  }
  if (!grid.isTraversableCell(start.col, start.row) || !grid.isTraversableCell(goal.col, goal.row)) {
    return {};
  }
  if (start == goal) {
    return {start};
  }

  const int w = grid.width();
  const int h = grid.height();
  const std::size_t total = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
  auto flatIdx = [w](int col, int row) noexcept -> std::size_t {
    return static_cast<std::size_t>(row) * static_cast<std::size_t>(w) + static_cast<std::size_t>(col);
  };

  std::vector<Scalar> g_score(total, kInf);
  std::vector<int> parent(total, -1);
  std::vector<std::uint8_t> closed(total, 0);

  std::priority_queue<OpenNode, std::vector<OpenNode>, OpenNodeCmp> open;
  const std::size_t start_idx = flatIdx(start.col, start.row);
  g_score[start_idx] = 0.0;
  open.push(OpenNode{start.col, start.row, 0.0, heuristicCost(start, goal)});

  constexpr std::array<int, 8> kDc{1, -1, 0, 0, 1, 1, -1, -1};
  constexpr std::array<int, 8> kDr{0, 0, 1, -1, 1, -1, 1, -1};
  constexpr Scalar kSqrt2 = 1.4142135623730951;
  const int dir_count = config_.allow_diagonal ? 8 : 4;

  auto cellHasClearance = [&](int col, int row) -> bool {
    if (!grid.inBounds(col, row) || !grid.isTraversableCell(col, row)) {
      return false;
    }
    if (config_.clearance_cells <= 0) {
      return true;
    }
    //allow start and goal themselves even if close to walls/stations
    if ((col == start.col && row == start.row) || (col == goal.col && row == goal.row)) {
      return true;
    }
    for (int dr = -config_.clearance_cells; dr <= config_.clearance_cells; ++dr) {
      for (int dc = -config_.clearance_cells; dc <= config_.clearance_cells; ++dc) {
        if (!grid.inBounds(col + dc, row + dr) || !grid.isTraversableCell(col + dc, row + dr)) {
          return false;
        }
      }
    }
    return true;
  };

  while (!open.empty()) {
    const OpenNode cur = open.top();
    open.pop();
    const std::size_t cur_idx = flatIdx(cur.col, cur.row);
    if (closed[cur_idx] != 0) {
      continue;
    }
    closed[cur_idx] = 1;

    if (cur.col == goal.col && cur.row == goal.row) {
      std::vector<GridIndex> rev;
      int trace=static_cast<int>(cur_idx);
      while (trace != -1) {
        rev.push_back(GridIndex{trace % w, trace / w});
        trace = parent[static_cast<std::size_t>(trace)];
      }
      std::reverse(rev.begin(), rev.end());
      return rev;
    }

    for (int d = 0; d < dir_count; ++d) {
      const int nc = cur.col + kDc[static_cast<std::size_t>(d)];
      const int nr = cur.row + kDr[static_cast<std::size_t>(d)];
      if (!cellHasClearance(nc, nr)) {
        continue;
      }
      //prevent diagonal corner cutting across solid pod edges
      if (d >= 4) {
        if (!cellHasClearance(cur.col + kDc[static_cast<std::size_t>(d)], cur.row) ||
            !cellHasClearance(cur.col, cur.row + kDr[static_cast<std::size_t>(d)])) {
          continue;
        }
      }
      const std::size_t n_idx = flatIdx(nc, nr);
      if (closed[n_idx] != 0) {
        continue;
      }
      const Scalar step = (d >= 4) ? kSqrt2 : 1.0;
      const Scalar tentative = cur.g + step;
      if (tentative < g_score[n_idx]) {
        g_score[n_idx] = tentative;
        parent[n_idx] = static_cast<int>(cur_idx);
        const Scalar h_val = heuristicCost(GridIndex{nc, nr}, goal);
        open.push(OpenNode{nc, nr, tentative, tentative + h_val});
      }
    }
  }
  return {};
}

std::vector<Vec2> GlobalPlanner::smoothWaypoints(const OccupancyGrid& grid,
                                                 const std::vector<Vec2>& raw) const {
  if (raw.size() <= 2) {
    return raw;
  }
  std::vector<Vec2> smoothed;
  smoothed.push_back(raw.front());
  std::size_t anchor = 0;

  while (anchor + 1 < raw.size()) {
    std::size_t farthest = anchor + 1;
    //greedy string-pull keeps the longest unobstructed line-of-sight chord
    for (std::size_t probe = raw.size() - 1; probe > anchor + 1; --probe) {
      if (grid.lineOfSight(raw[anchor], raw[probe])) {
        farthest = probe;
        break;
      }
    }
    smoothed.push_back(raw[farthest]);
    anchor = farthest;
  }
  return smoothed;
}

Path2D GlobalPlanner::plan(const OccupancyGrid& grid, const Vec2& start, const Vec2& goal) const {
  const auto s_cell = grid.worldToGrid(start);
  const auto g_cell = grid.worldToGrid(goal);
  if (!s_cell.hasValue() || !g_cell.hasValue()) {
    return {};
  }
  const auto cells = planCells(grid, s_cell.value(), g_cell.value());
  if (cells.empty()) {
    return {};
  }
  std::vector<Vec2> pts;
  pts.reserve(cells.size());
  for (const auto& c : cells) {
    pts.push_back(grid.gridToWorld(c));
  }
  pts.front() = start;
  pts.back() = goal;

  if (config_.smooth) {
    pts = smoothWaypoints(grid, pts);
  }
  Scalar total_len = 0.0;
  for (std::size_t i = 1; i < pts.size(); ++i) {
    total_len += (pts[i] - pts[i - 1]).norm();
  }
  return Path2D{std::move(pts), total_len};
}

// ---- ReservationTable ----

void ReservationTable::reserveVertex(const GridIndex& cell, int t, int robot_id) {
  vertex_res_[VertexKey{cell.col, cell.row, t}] = robot_id;
}

void ReservationTable::reserveEdge(const GridIndex& from, const GridIndex& to, int t_from, int robot_id) {
  edge_res_[EdgeKey{from.col, from.row, to.col, to.row, t_from}] = robot_id;
}

void ReservationTable::reservePath(const std::vector<TimedWaypoint>& path, int robot_id, int hold_tail_steps) {
  if (path.empty()) {
    return;
  }
  for (std::size_t i = 0; i < path.size(); ++i) {
    reserveVertex(path[i].cell, path[i].timestep, robot_id);
    if (i > 0) {
      reserveEdge(path[i - 1].cell, path[i].cell, path[i - 1].timestep, robot_id);
    }
  }
  // Reserve short dwell at the goal cell so other robots do not clip a stopping AMR
  const auto& last = path.back();
  for (int dt = 1; dt <= hold_tail_steps; ++dt) {
    reserveVertex(last.cell, last.timestep + dt, robot_id);
  }
}

void ReservationTable::clearRobot(int robot_id) {
  for (auto it = vertex_res_.begin(); it != vertex_res_.end();) {
    if (it->second == robot_id) {
      it = vertex_res_.erase(it);
    } else {
      ++it;
    }
  }
  for (auto it = edge_res_.begin(); it != edge_res_.end();) {
    if (it->second == robot_id) {
      it = edge_res_.erase(it);
    } else {
      ++it;
    }
  }
}

bool ReservationTable::isVertexReserved(const GridIndex& cell, int t, int ignore_robot_id) const noexcept {
  const auto it = vertex_res_.find(VertexKey{cell.col, cell.row, t});
  return it != vertex_res_.end() && it->second != ignore_robot_id;
}

bool ReservationTable::isEdgeSwapConflict(const GridIndex& from, const GridIndex& to, int t_from,
                                          int ignore_robot_id) const noexcept {
  if (from == to) {
    return false;
  }
  // If another robot traverses to -> from at the exact same tick, the two robots collide head-on
  const auto it = edge_res_.find(EdgeKey{to.col, to.row, from.col, from.row, t_from});
  return it != edge_res_.end() && it->second != ignore_robot_id;
}

bool ReservationTable::isTransitionSafe(const GridIndex& from, const GridIndex& to, int t_from,
                                        int robot_id) const noexcept {
  return !isVertexReserved(to, t_from + 1, robot_id) && !isEdgeSwapConflict(from, to, t_from, robot_id);
}

// ---- SpaceTimePlanner ----

std::optional<SpaceTimePath> SpaceTimePlanner::plan(const OccupancyGrid& grid,
                                                    const ReservationTable& reservations,
                                                    int robot_id,
                                                    const GridIndex& start,
                                                    const GridIndex& goal,
                                                    int start_time) const {
  if (!grid.inBounds(start) || !grid.inBounds(goal)) {
    return std::nullopt;
  }
  if (!grid.isTraversableCell(start.col, start.row) || !grid.isTraversableCell(goal.col, goal.row)) {
    return std::nullopt;
  }

  const auto t0 = std::chrono::steady_clock::now();
  auto manhattan = [](const GridIndex& a, const GridIndex& b) noexcept -> int {
    return std::abs(a.col - b.col) + std::abs(a.row - b.row);
  };

  std::priority_queue<StNode, std::vector<StNode>, StNodeCmp> open;
  std::unordered_map<std::uint64_t, int> best_g;
  std::unordered_map<std::uint64_t, std::uint64_t> came_from;
  best_g.reserve(1024);
  came_from.reserve(1024);

  const std::uint64_t start_key = packStKey(start.col, start.row, start_time);
  best_g[start_key] = 0;
  open.push(StNode{start.col, start.row, start_time, 0, manhattan(start, goal)});

  // 4 cardinal moves plus index 4 = wait-in-place action for yield bays
  constexpr std::array<int, 5> kDc{1, -1, 0, 0, 0};
  constexpr std::array<int, 5> kDr{0, 0, 1, -1, 0};

  int expansions = 0;
  const int max_t = start_time + config_.max_horizon_steps;

  while (!open.empty() && expansions < config_.max_expansions) {
    const StNode cur = open.top();
    open.pop();
    const std::uint64_t cur_key = packStKey(cur.col, cur.row, cur.t);
    const auto g_it = best_g.find(cur_key);
    if (g_it != best_g.end() && cur.g > g_it->second) {
      continue;
    }
    ++expansions;

    if (cur.col == goal.col && cur.row == goal.row) {
      // Ensure goal cell stays conflict-free for goal_hold_steps so robot can brake safely
      bool hold_clear = true;
      for (int dt = 1; dt <= config_.goal_hold_steps; ++dt) {
        if (reservations.isVertexReserved(goal, cur.t + dt, robot_id)) {
          hold_clear = false;
          break;
        }
      }
      if (hold_clear) {
        std::vector<TimedWaypoint> rev;
        std::uint64_t trace = cur_key;
        while (true) {
          const int c = static_cast<int>(trace & 0xFFFFFU);
          const int r = static_cast<int>((trace >> 20) & 0xFFFFFU);
          const int ts = static_cast<int>((trace >> 40) & 0xFFFFFFU);
          rev.push_back(TimedWaypoint{GridIndex{c, r}, ts});
          if (trace == start_key) {
            break;
          }
          trace = came_from.at(trace);
        }
        std::reverse(rev.begin(), rev.end());
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return SpaceTimePath{std::move(rev), ms, expansions};
      }
    }

    if (cur.t >= max_t) {
      continue;
    }

    const GridIndex cur_cell{cur.col, cur.row};
    for (int d = 0; d < 5; ++d) {
      const int nc = cur.col + kDc[static_cast<std::size_t>(d)];
      const int nr = cur.row + kDr[static_cast<std::size_t>(d)];
      if (!grid.inBounds(nc, nr) || !grid.isTraversableCell(nc, nr)) {
        continue;
      }
      const GridIndex next_cell{nc, nr};
      if (!reservations.isTransitionSafe(cur_cell, next_cell, cur.t, robot_id)) {
        continue;
      }
      const int nt = cur.t + 1;
      const int ng = cur.g + 1;
      const std::uint64_t next_key = packStKey(nc, nr, nt);
      const auto existing = best_g.find(next_key);
      if (existing == best_g.end() || ng < existing->second) {
        best_g[next_key] = ng;
        came_from[next_key] = cur_key;
        const int nf = ng + manhattan(next_cell, goal);
        open.push(StNode{nc, nr, nt, ng, nf});
      }
    }
  }
  return std::nullopt;
}

}  // namespace amr

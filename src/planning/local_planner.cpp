#include "planning/local_planner.hpp"

#include "core/math.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace amr {

Scalar LocalPlanner::pointClearance(const OccupancyGrid& grid, const Vec2& pos,
                                    Scalar search_radius_m) const {
  const auto center = grid.worldToGrid(pos);
  if (!center.hasValue()) {
    return 0.0;
  }
  if (!grid.isTraversableCell(center.value().col, center.value().row)) {
    return 0.0;
  }
  const int cell_rad = std::max(1, static_cast<int>(std::ceil(search_radius_m / grid.resolution())));
  Scalar min_dist = search_radius_m;

  for (int dr = -cell_rad; dr <= cell_rad; ++dr) {
    for (int dc = -cell_rad; dc <= cell_rad; ++dc) {
      const int c = center.value().col + dc;
      const int r = center.value().row + dr;
      if (!grid.inBounds(c, r) || !grid.isTraversableCell(c, r)) {
        const Vec2 obs = grid.inBounds(c, r)
                             ? grid.gridToWorld(c, r)
                             : Vec2{grid.origin().x + (static_cast<Scalar>(c) + 0.5) * grid.resolution(),
                                    grid.origin().y + (static_cast<Scalar>(r) + 0.5) * grid.resolution()};
        const Scalar d = (obs - pos).norm();
        if (d < min_dist) {
          min_dist = d;
        }
      }
    }
  }
  return min_dist;
}

Twist2D LocalPlanner::compute(const RobotState& state, const Vec2& goal) const {
  const Vec2 delta = goal - state.pose().position();
  const Scalar dist = delta.norm();
  if (dist < 0.05) {
    return Twist2D{0.0, 0.0};
  }
  const Scalar desired_heading = std::atan2(delta.y, delta.x);
  const Scalar err = wrapToPi(desired_heading - state.theta);
  const Scalar omega = std::clamp(2.0 * err, -config_.max_omega, config_.max_omega);
  const Scalar heading_scale = std::max(0.0, std::cos(err));
  const Scalar v = std::clamp(dist * heading_scale, config_.min_v, config_.max_v);
  return Twist2D{v, omega};
}

Twist2D LocalPlanner::compute(const RobotState& state, const Vec2& goal,
                              const OccupancyGrid& grid) const {
  const Scalar dist_to_goal = (goal - state.pose().position()).norm();
  if (dist_to_goal < 0.12) {
    return Twist2D{0.0, 0.0};
  }

  // Dynamic acceleration window reachable in one control interval dt
  const Scalar v_lo = std::max(config_.min_v, state.v - config_.max_accel * config_.dt);
  const Scalar v_hi = std::min(config_.max_v, state.v + config_.max_accel * config_.dt);
  const Scalar w_lo = std::max(-config_.max_omega, state.omega - config_.max_alpha * config_.dt);
  const Scalar w_hi = std::min(config_.max_omega, state.omega + config_.max_alpha * config_.dt);

  const int steps = std::max(1, static_cast<int>(std::round(config_.horizon_s / config_.dt)));
  const int nv = std::max(2, config_.v_samples);
  const int nw = std::max(3, config_.omega_samples);

  Scalar best_score = -std::numeric_limits<Scalar>::infinity();
  Twist2D best_cmd{0.0, 0.0};
  bool found_safe = false;

  for (int iv = 0; iv < nv; ++iv) {
    const Scalar v = v_lo + (v_hi - v_lo) * (static_cast<Scalar>(iv) / static_cast<Scalar>(nv - 1));
    for (int iw = 0; iw < nw; ++iw) {
      const Scalar w = w_lo + (w_hi - w_lo) * (static_cast<Scalar>(iw) / static_cast<Scalar>(nw - 1));

      RobotState sim = state;
      sim.v = v;
      sim.omega = w;

      Scalar min_clearance = 1.5;
      bool collided = false;
      for (int s = 0; s < steps; ++s) {
        sim = integrateUnicycle(sim, config_.dt);
        const Scalar clr = pointClearance(grid, sim.pose().position(), 1.5);
        if (clr <= config_.robot_radius_m) {
          collided = true;
          break;
        }
        if (clr < min_clearance) {
          min_clearance = clr;
        }
      }
      if (collided) {
        continue;
      }

      //score trajectory: lower goal distance + aligned heading + safe clearance + steady speed
      const Vec2 end_delta = goal - sim.pose().position();
      const Scalar goal_heading = std::atan2(end_delta.y, end_delta.x);
      const Scalar heading_score = 1.0 - (std::abs(wrapToPi(goal_heading - sim.theta)) / kPi);
      const Scalar progress_score = std::clamp((dist_to_goal - end_delta.norm()) / std::max(0.25, config_.max_v * config_.horizon_s), -1.0, 1.5);
      const Scalar clr_score = std::min(min_clearance, 1.5) / 1.5;
      const Scalar vel_score = v / std::max(0.1, config_.max_v);

      const Scalar score = config_.heading_weight * (0.55 * heading_score + 0.45 * progress_score)
                         + config_.clearance_weight * clr_score
                         + config_.velocity_weight * vel_score;

      if (score > best_score) {
        best_score=score;
        best_cmd = Twist2D{v, w};
        found_safe = true;
      }
    }
  }

  if (!found_safe) {
    // Recovery maneuver: rotate in place away from tightest obstacle toward goal bearing
    const Vec2 delta = goal - state.pose().position();
    const Scalar err = wrapToPi(std::atan2(delta.y, delta.x) - state.theta);
    return Twist2D{0.0, (err >= 0.0) ? config_.max_omega * 0.6 : -config_.max_omega * 0.6};
  }
  return best_cmd;
}

}  // namespace amr

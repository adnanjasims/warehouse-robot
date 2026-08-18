#pragma once

#include "core/types.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

namespace amr {

/// Wrap an angle to (-π, π].
[[nodiscard]] Scalar wrapToPi(Scalar angle) noexcept;

/// Wrap an angle to [0, 2π).
[[nodiscard]] Scalar wrapTo2Pi(Scalar angle) noexcept;

/// Shortest signed angular difference b - a, wrapped to (-π, π].
[[nodiscard]] Scalar angleDelta(Scalar a, Scalar b) noexcept;

[[nodiscard]] constexpr Scalar clamp(Scalar value, Scalar lo, Scalar hi) {
  return value < lo ? lo : (value > hi ? hi : value);
}

[[nodiscard]] constexpr Scalar lerp(Scalar a, Scalar b, Scalar t) noexcept {
  return a + (b - a) * t;
}

/// Interpolate headings through the shorter arc.
[[nodiscard]] inline Scalar lerpAngle(Scalar a, Scalar b, Scalar t) noexcept {
  return wrapToPi(a + angleDelta(a, b) * t);
}

[[nodiscard]] inline bool nearlyEqual(Scalar a, Scalar b, Scalar abs_tol = Scalar{1e-9},
                                      Scalar rel_tol = Scalar{1e-9}) noexcept {
  const Scalar diff = std::abs(a - b);
  if (diff <= abs_tol) {
    return true;
  }
  return diff <= rel_tol * std::max(std::abs(a), std::abs(b));
}

[[nodiscard]] inline bool nearlyEqual(const Vec2& a, const Vec2& b,
                                      Scalar abs_tol = Scalar{1e-9}) noexcept {
  return nearlyEqual(a.x, b.x, abs_tol) && nearlyEqual(a.y, b.y, abs_tol);
}

[[nodiscard]] inline Scalar dot(const Vec2& a, const Vec2& b) noexcept {
  return a.x * b.x + a.y * b.y;
}

[[nodiscard]] inline Scalar cross(const Vec2& a, const Vec2& b) noexcept {
  return a.x * b.y - a.y * b.x;
}

[[nodiscard]] inline Vec2 rotate(const Vec2& v, Scalar theta) noexcept {
  const Scalar c = std::cos(theta);
  const Scalar s = std::sin(theta);
  return {c * v.x - s * v.y, s * v.x + c * v.y};
}

/// Compose T_ab * T_bc (apply bc then ab).
[[nodiscard]] Pose2D compose(const Pose2D& ab, const Pose2D& bc) noexcept;

/// Inverse of an SE(2) pose.
[[nodiscard]] Pose2D inverse(const Pose2D& pose) noexcept;

/// Pose of `world` expressed in the `origin` frame.
[[nodiscard]] Pose2D relativePose(const Pose2D& origin, const Pose2D& world) noexcept;

/// Unicycle / differential-drive exact integration over dt (constant v, ω).
/// Uses the closed-form arc model when |ω| is non-negligible to avoid the
/// first-order drift of Euler integration on curved paths.
[[nodiscard]] RobotState integrateUnicycle(const RobotState& state, Scalar dt);

/// Convert body-frame wheel rates to unicycle twist.
[[nodiscard]] Twist2D wheelSpeedsToTwist(const WheelSpeeds& wheels, Scalar wheel_radius_m,
                                         Scalar wheel_base_m);

[[nodiscard]] WheelSpeeds twistToWheelSpeeds(const Twist2D& twist, Scalar wheel_radius_m,
                                             Scalar wheel_base_m);

/// Seeded Gaussian sampler used by the demo and unit tests. Not for crypto.
class GaussianNoise {
 public:
  GaussianNoise(unsigned seed, Scalar stddev)
      : rng_(seed), dist_(Scalar{0}, stddev < Scalar{0} ? Scalar{0} : stddev) {
    if (stddev < Scalar{0}) {
      throw std::invalid_argument("GaussianNoise stddev must be >= 0");
    }
  }

  Scalar operator()() { return dist_(rng_); }

 private:
  std::mt19937 rng_;
  std::normal_distribution<Scalar> dist_;
};

}  // namespace amr

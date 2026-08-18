#include "core/math.hpp"

#include <cmath>

namespace amr {

Scalar wrapToPi(Scalar angle) noexcept {
  // remainder() returns the 2pi-periodic value of smallest magnitude, in
  // [-pi, pi]. Map -pi to +pi so the canonical interval is (-pi, pi].
  angle = std::remainder(angle, kTwoPi);
  if (angle <= -kPi) {
    return kPi;
  }
  return angle;
}

Scalar wrapTo2Pi(Scalar angle) noexcept {
  angle = std::fmod(angle, kTwoPi);
  if (angle < Scalar{0}) {
    angle += kTwoPi;
  }
  return angle;
}

Scalar angleDelta(Scalar a, Scalar b) noexcept { return wrapToPi(b - a); }

Pose2D compose(const Pose2D& ab, const Pose2D& bc) noexcept {
  const Vec2 translated = rotate({bc.x, bc.y}, ab.theta);
  return {ab.x + translated.x, ab.y + translated.y, wrapToPi(ab.theta + bc.theta)};
}

Pose2D inverse(const Pose2D& pose) noexcept {
  const Vec2 p = rotate({pose.x, pose.y}, -pose.theta);
  return {-p.x, -p.y, wrapToPi(-pose.theta)};
}

Pose2D relativePose(const Pose2D& origin, const Pose2D& world) noexcept {
  return compose(inverse(origin), world);
}

RobotState integrateUnicycle(const RobotState& state, Scalar dt) {
  if (!std::isfinite(dt) || dt < Scalar{0}) {
    throw std::invalid_argument("integrateUnicycle: dt must be finite and >= 0");
  }
  RobotState next = state;
  const Scalar theta = wrapToPi(state.theta);
  const Scalar v = state.v;
  const Scalar omega = state.omega;

  if (std::abs(omega) < Scalar{1e-9}) {
    next.x = state.x + v * std::cos(theta) * dt;
    next.y = state.y + v * std::sin(theta) * dt;
    next.theta = theta;
  } else {
    // Exact integration of ẋ = v cos θ, ẏ = v sin θ, θ̇ = ω with constant v, ω.
    const Scalar dtheta = omega * dt;
    const Scalar new_theta = wrapToPi(theta + dtheta);
    const Scalar r = v / omega;
    next.x = state.x + r * (std::sin(new_theta) - std::sin(theta));
    next.y = state.y - r * (std::cos(new_theta) - std::cos(theta));
    next.theta = new_theta;
  }
  next.v = v;
  next.omega = omega;
  return next;
}

Twist2D wheelSpeedsToTwist(const WheelSpeeds& wheels, Scalar wheel_radius_m,
                           Scalar wheel_base_m) {
  if (!(wheel_radius_m > Scalar{0}) || !(wheel_base_m > Scalar{0})) {
    throw std::invalid_argument("wheel radius and base must be > 0");
  }
  const Scalar v_l = wheels.left_rad_s * wheel_radius_m;
  const Scalar v_r = wheels.right_rad_s * wheel_radius_m;
  return {(v_r + v_l) / Scalar{2}, (v_r - v_l) / wheel_base_m};
}

WheelSpeeds twistToWheelSpeeds(const Twist2D& twist, Scalar wheel_radius_m,
                               Scalar wheel_base_m) {
  if (!(wheel_radius_m > Scalar{0}) || !(wheel_base_m > Scalar{0})) {
    throw std::invalid_argument("wheel radius and base must be > 0");
  }
  const Scalar v_r = twist.v + twist.omega * wheel_base_m / Scalar{2};
  const Scalar v_l = twist.v - twist.omega * wheel_base_m / Scalar{2};
  return {v_l / wheel_radius_m, v_r / wheel_radius_m};
}

}  // namespace amr

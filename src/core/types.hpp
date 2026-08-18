#pragma once

#include "core/constants.hpp"

#include <Eigen/Dense>
#include <cmath>
#include <string>

namespace amr {

using StateVector = Eigen::Matrix<Scalar, kStateDim, 1>;
using StateCovariance = Eigen::Matrix<Scalar, kStateDim, kStateDim>;
using Matrix2 = Eigen::Matrix<Scalar, 2, 2>;
using Vector2 = Eigen::Matrix<Scalar, 2, 1>;

/// Lightweight 2-D Euclidean vector (world / body frame). Independent of Eigen
/// so Python/JSON bindings stay trivial.
struct Vec2 {
  Scalar x{0};
  Scalar y{0};

  [[nodiscard]] constexpr Scalar squaredNorm() const noexcept {
    return x * x + y * y;
  }

  [[nodiscard]] Scalar norm() const noexcept { return std::hypot(x, y); }

  [[nodiscard]] Vec2 operator+(const Vec2& rhs) const noexcept {
    return {x + rhs.x, y + rhs.y};
  }

  [[nodiscard]] Vec2 operator-(const Vec2& rhs) const noexcept {
    return {x - rhs.x, y - rhs.y};
  }

  [[nodiscard]] Vec2 operator*(Scalar s) const noexcept { return {x * s, y * s}; }

  Vec2& operator+=(const Vec2& rhs) noexcept {
    x += rhs.x;
    y += rhs.y;
    return *this;
  }

  [[nodiscard]] constexpr bool operator==(const Vec2& rhs) const noexcept {
    return x == rhs.x && y == rhs.y;
  }

  [[nodiscard]] Vector2 toEigen() const { return Vector2{x, y}; }

  static Vec2 fromEigen(const Vector2& v) { return {v.x(), v.y()}; }
};

[[nodiscard]] inline Vec2 operator*(Scalar s, const Vec2& v) noexcept { return v * s; }

/// SE(2) pose: planar position + yaw (radians, wrapped to (-π, π]).
struct Pose2D {
  Scalar x{0};
  Scalar y{0};
  Scalar theta{0};

  [[nodiscard]] Vec2 position() const noexcept { return {x, y}; }
};

/// Unicycle twist: body-frame linear speed and yaw rate.
struct Twist2D {
  Scalar v{0};
  Scalar omega{0};
};

/// Full kinematic state matching the EKF vector.
struct RobotState {
  Scalar x{0};
  Scalar y{0};
  Scalar theta{0};
  Scalar v{0};
  Scalar omega{0};

  [[nodiscard]] Pose2D pose() const noexcept { return {x, y, theta}; }
  [[nodiscard]] Twist2D twist() const noexcept { return {v, omega}; }

  [[nodiscard]] StateVector toVector() const {
    StateVector out;
    out << x, y, theta, v, omega;
    return out;
  }

  static RobotState fromVector(const StateVector& vec) {
    RobotState s;
    s.x = vec(static_cast<int>(StateIndex::kX));
    s.y = vec(static_cast<int>(StateIndex::kY));
    s.theta = vec(static_cast<int>(StateIndex::kTheta));
    s.v = vec(static_cast<int>(StateIndex::kV));
    s.omega = vec(static_cast<int>(StateIndex::kOmega));
    return s;
  }
};

struct WheelSpeeds {
  Scalar left_rad_s{0};
  Scalar right_rad_s{0};
};

struct ImuSample {
  Scalar stamp_s{0};
  Scalar gyro_z_rad_s{0};
  Scalar accel_x_mps2{0};
  Scalar accel_y_mps2{0};
};

struct WheelOdometrySample {
  Scalar stamp_s{0};
  Scalar v_mps{0};
  Scalar omega_rad_s{0};
};

struct GridIndex {
  int col{0};
  int row{0};

  [[nodiscard]] constexpr bool operator==(const GridIndex& rhs) const noexcept {
    return col == rhs.col && row == rhs.row;
  }
};

/// Semantic labels for fulfillment-center cells. Stored as uint8_t so the
/// occupancy grid stays cache-friendly at warehouse scale (10^5-10^6 cells).
enum class CellType : std::uint8_t {
  kUnknown = 0,
  kFree = 1,
  kOccupied = 2,
  kAisle = 3,
  kPod = 4,
  kChargingPad = 5,
  kPickStation = 6,
  kRestricted = 7
};

[[nodiscard]] inline const char* toString(CellType type) noexcept {
  switch (type) {
    case CellType::kUnknown:
      return "unknown";
    case CellType::kFree:
      return "free";
    case CellType::kOccupied:
      return "occupied";
    case CellType::kAisle:
      return "aisle";
    case CellType::kPod:
      return "pod";
    case CellType::kChargingPad:
      return "charging_pad";
    case CellType::kPickStation:
      return "pick_station";
    case CellType::kRestricted:
      return "restricted";
  }
  return "invalid";
}

[[nodiscard]] inline bool isTraversable(CellType type) noexcept {
  switch (type) {
    case CellType::kFree:
    case CellType::kAisle:
    case CellType::kChargingPad:
    case CellType::kPickStation:
      return true;
    default:
      return false;
  }
}

[[nodiscard]] inline bool isSolid(CellType type) noexcept {
  switch (type) {
    case CellType::kOccupied:
    case CellType::kPod:
    case CellType::kRestricted:
      return true;
    default:
      return false;
  }
}

[[nodiscard]] inline float defaultOccupancy(CellType type) noexcept {
  switch (type) {
    case CellType::kFree:
    case CellType::kAisle:
    case CellType::kChargingPad:
    case CellType::kPickStation:
      return 0.0F;
    case CellType::kOccupied:
    case CellType::kPod:
    case CellType::kRestricted:
      return 1.0F;
    case CellType::kUnknown:
      return 0.5F;
  }
  return 0.5F;
}

[[nodiscard]] inline std::string toString(const Pose2D& pose) {
  return "Pose2D(x=" + std::to_string(pose.x) + ", y=" + std::to_string(pose.y) +
         ", theta=" + std::to_string(pose.theta) + ")";
}

}  // namespace amr

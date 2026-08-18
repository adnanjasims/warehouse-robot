#pragma once

#include <cmath>
#include <cstdint>
#include <limits>

namespace amr {

/// Scalar used by every kinematics / estimation routine. Double is required for
/// EKF Jacobians; mixed-precision would silently degrade covariance quality.
using Scalar = double;

inline constexpr int kStateDim = 5;

/// Indices into the EKF state vector [x, y, θ, v, ω]^T.
enum class StateIndex : int {
  kX = 0,
  kY = 1,
  kTheta = 2,
  kV = 3,
  kOmega = 4
};

inline constexpr Scalar kPi = Scalar{3.141592653589793238462643383279502884};
inline constexpr Scalar kTwoPi = Scalar{2} * kPi;
inline constexpr Scalar kHalfPi = kPi / Scalar{2};
inline constexpr Scalar kEps = std::numeric_limits<Scalar>::epsilon();
inline constexpr Scalar kInf = std::numeric_limits<Scalar>::infinity();

/// Default occupancy-grid cell size (5 cm) matching typical warehouse AMRs.
inline constexpr Scalar kDefaultGridResolutionM = Scalar{0.05};

/// Occupancy probability treated as occupied for planning / raycasting.
inline constexpr float kOccupiedThreshold = 0.65F;

/// Occupancy probability treated as free.
inline constexpr float kFreeThreshold = 0.25F;

}  // namespace amr

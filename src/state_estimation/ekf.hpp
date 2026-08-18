#pragma once

#include "core/math.hpp"
#include "core/types.hpp"

#include <Eigen/Dense>
#include <cstdint>

namespace amr {

/// Extended Kalman Filter for a differential-drive warehouse AMR.
///
/// State
/// -----
///     x = [p_x, p_y, θ, v, ω]^T
///
/// Process model (constant-velocity unicycle, Euler + wrap)
/// --------------------------------------------------------
///     p_x' = p_x + v cos(θ) Δt
///     p_y' = p_y + v sin(θ) Δt
///     θ'   = wrap(θ + ω Δt)
///     v'   = v
///     ω'   = ω
///
/// Jacobian F = ∂f/∂x is evaluated at the pre-update state. Process noise Q is
/// specified as a continuous-time spectral density and discretized to first
/// order as Q_d = Q Δt.
///
/// Measurements
/// ------------
/// * Wheel odometry: z = [v, ω], H selects the twist states.
/// * IMU gyro:       z = [ω].
/// * IMU accel:      z = [a_x, a_y] in the body frame, with the kinematic
///                   prediction ĥ = [0, v ω] (no long. accel, centripetal ay).
/// * Absolute pose:  z = [x, y, θ] (fiducial / motion-capture, tests).
///
/// Numerical hygiene
/// -----------------
/// Joseph-form covariance update, explicit symmetrization, eigenvalue floor,
/// NaN rejection, and optional χ² innovation gating (Mahalanobis NIS).
class ExtendedKalmanFilter {
 public:
  struct Config {
    StateCovariance Q{StateCovariance::Zero()};
    Eigen::Matrix<Scalar, 2, 2> R_wheel{Eigen::Matrix<Scalar, 2, 2>::Identity()};
    Eigen::Matrix<Scalar, 1, 1> R_gyro{Eigen::Matrix<Scalar, 1, 1>::Identity()};
    Eigen::Matrix<Scalar, 2, 2> R_accel{Eigen::Matrix<Scalar, 2, 2>::Identity()};
    Eigen::Matrix<Scalar, 3, 3> R_pose{Eigen::Matrix<Scalar, 3, 3>::Identity()};
    Scalar max_dt_s{0.2};
    bool enable_gating{true};
    Scalar chi2_gate_1dof{3.841};  // 95 %
    Scalar chi2_gate_2dof{5.991};
    Scalar chi2_gate_3dof{7.815};
    Scalar min_variance{1e-12};
  };

  struct Diagnostics {
    Scalar last_nis{0};
    bool last_accepted{true};
    std::uint64_t predict_count{0};
    std::uint64_t update_count{0};
    std::uint64_t reject_count{0};
  };

  static Config defaultConfig();

  explicit ExtendedKalmanFilter(const Config& config = defaultConfig());

  void reset(const RobotState& state, const StateCovariance& covariance);
  void reset(const StateVector& state, const StateCovariance& covariance);

  /// Time update. `dt` must be in (0, max_dt]. Throws on invalid dt.
  void predict(Scalar dt);

  /// Measurement updates return false when the sample is rejected (NaN,
  /// gating, or a singular innovation covariance).
  bool updateWheelOdometry(Scalar v_mps, Scalar omega_rad_s);
  bool updateImuGyro(Scalar omega_rad_s);
  bool updateImuAccel(Scalar accel_x_mps2, Scalar accel_y_mps2);
  bool updatePose(Scalar x, Scalar y, Scalar theta);

  [[nodiscard]] const StateVector& stateVector() const noexcept { return x_; }
  [[nodiscard]] const StateCovariance& covariance() const noexcept { return P_; }
  [[nodiscard]] RobotState state() const { return RobotState::fromVector(x_); }
  [[nodiscard]] Pose2D pose() const { return state().pose(); }
  [[nodiscard]] Twist2D twist() const { return state().twist(); }
  [[nodiscard]] const Diagnostics& diagnostics() const noexcept { return diag_; }
  [[nodiscard]] const Config& config() const noexcept { return config_; }
  [[nodiscard]] bool isHealthy() const;

  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

 private:
  template <int M>
  bool updateImpl(const Eigen::Matrix<Scalar, M, 1>& z,
                  const Eigen::Matrix<Scalar, M, 1>& z_hat,
                  const Eigen::Matrix<Scalar, M, kStateDim>& H,
                  const Eigen::Matrix<Scalar, M, M>& R, std::uint32_t wrap_mask,
                  Scalar chi2_gate);

  void symmetrizeAndFloor();

  Config config_{};
  StateVector x_{StateVector::Zero()};
  StateCovariance P_{StateCovariance::Identity()};
  Diagnostics diag_{};
};

}  // namespace amr

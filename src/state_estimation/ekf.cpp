#include "state_estimation/ekf.hpp"

#include "core/logging.hpp"

#include <Eigen/Cholesky>
#include <cmath>
#include <stdexcept>
#include <string>

namespace amr {
namespace {

void requireFinite(const StateVector& x, const char* where) {
  if (!x.allFinite()) {
    throw std::runtime_error(std::string(where) + ": state contains NaN/Inf");
  }
}

}  // namespace

ExtendedKalmanFilter::Config ExtendedKalmanFilter::defaultConfig() {
  Config cfg;
  cfg.Q = StateCovariance::Zero();
  cfg.Q(0, 0) = Scalar{1e-4};
  cfg.Q(1, 1) = Scalar{1e-4};
  cfg.Q(2, 2) = Scalar{5e-5};
  cfg.Q(3, 3) = Scalar{2e-3};
  cfg.Q(4, 4) = Scalar{2e-3};

  cfg.R_wheel = Eigen::Matrix<Scalar, 2, 2>::Zero();
  cfg.R_wheel(0, 0) = Scalar{0.05} * Scalar{0.05};
  cfg.R_wheel(1, 1) = Scalar{0.08} * Scalar{0.08};

  cfg.R_gyro(0, 0) = Scalar{0.02} * Scalar{0.02};

  cfg.R_accel = Eigen::Matrix<Scalar, 2, 2>::Zero();
  cfg.R_accel(0, 0) = Scalar{0.15} * Scalar{0.15};
  cfg.R_accel(1, 1) = Scalar{0.15} * Scalar{0.15};

  cfg.R_pose = Eigen::Matrix<Scalar, 3, 3>::Zero();
  cfg.R_pose(0, 0) = Scalar{0.02} * Scalar{0.02};
  cfg.R_pose(1, 1) = Scalar{0.02} * Scalar{0.02};
  cfg.R_pose(2, 2) = Scalar{0.03} * Scalar{0.03};
  return cfg;
}

ExtendedKalmanFilter::ExtendedKalmanFilter(const Config& config) : config_(config) {
  if (!(config_.max_dt_s > Scalar{0}) || !std::isfinite(config_.max_dt_s)) {
    throw std::invalid_argument("EKF: max_dt_s must be finite and > 0");
  }
  if (!(config_.min_variance > Scalar{0})) {
    throw std::invalid_argument("EKF: min_variance must be > 0");
  }
  P_ = StateCovariance::Identity() * Scalar{0.1};
  P_(2, 2) = Scalar{0.05};
}

void ExtendedKalmanFilter::reset(const RobotState& state, const StateCovariance& covariance) {
  reset(state.toVector(), covariance);
}

void ExtendedKalmanFilter::reset(const StateVector& state, const StateCovariance& covariance) {
  requireFinite(state, "EKF::reset");
  if (!covariance.allFinite()) {
    throw std::invalid_argument("EKF::reset: covariance contains NaN/Inf");
  }
  x_ = state;
  x_(static_cast<int>(StateIndex::kTheta)) =
      wrapToPi(x_(static_cast<int>(StateIndex::kTheta)));
  P_ = covariance;
  symmetrizeAndFloor();
  diag_ = Diagnostics{};
}

void ExtendedKalmanFilter::predict(Scalar dt) {
  if (!std::isfinite(dt) || !(dt > Scalar{0}) || dt > config_.max_dt_s) {
    throw std::invalid_argument(
        "EKF::predict: dt must be in (0, max_dt]; got " + std::to_string(dt));
  }
  requireFinite(x_, "EKF::predict");

  const Scalar px = x_(0);
  const Scalar py = x_(1);
  const Scalar theta = x_(2);
  const Scalar v = x_(3);
  const Scalar omega = x_(4);
  const Scalar c = std::cos(theta);
  const Scalar s = std::sin(theta);

  StateVector xp;
  xp(0) = px + v * c * dt;
  xp(1) = py + v * s * dt;
  xp(2) = wrapToPi(theta + omega * dt);
  xp(3) = v;
  xp(4) = omega;

  Eigen::Matrix<Scalar, kStateDim, kStateDim> F =
      Eigen::Matrix<Scalar, kStateDim, kStateDim>::Identity();
  F(0, 2) = -v * s * dt;
  F(0, 3) = c * dt;
  F(1, 2) = v * c * dt;
  F(1, 3) = s * dt;
  F(2, 4) = dt;

  x_ = xp;
  P_ = F * P_ * F.transpose() + config_.Q * dt;
  symmetrizeAndFloor();
  ++diag_.predict_count;
}

bool ExtendedKalmanFilter::updateWheelOdometry(Scalar v_mps, Scalar omega_rad_s) {
  if (!std::isfinite(v_mps) || !std::isfinite(omega_rad_s)) {
    ++diag_.reject_count;
    return false;
  }
  Eigen::Matrix<Scalar, 2, 1> z;
  z << v_mps, omega_rad_s;
  Eigen::Matrix<Scalar, 2, 1> z_hat;
  z_hat << x_(3), x_(4);
  Eigen::Matrix<Scalar, 2, kStateDim> H = Eigen::Matrix<Scalar, 2, kStateDim>::Zero();
  H(0, 3) = Scalar{1};
  H(1, 4) = Scalar{1};
  return updateImpl<2>(z, z_hat, H, config_.R_wheel, 0U, config_.chi2_gate_2dof);
}

bool ExtendedKalmanFilter::updateImuGyro(Scalar omega_rad_s) {
  if (!std::isfinite(omega_rad_s)) {
    ++diag_.reject_count;
    return false;
  }
  Eigen::Matrix<Scalar, 1, 1> z;
  z << omega_rad_s;
  Eigen::Matrix<Scalar, 1, 1> z_hat;
  z_hat << x_(4);
  Eigen::Matrix<Scalar, 1, kStateDim> H = Eigen::Matrix<Scalar, 1, kStateDim>::Zero();
  H(0, 4) = Scalar{1};
  return updateImpl<1>(z, z_hat, H, config_.R_gyro, 0U, config_.chi2_gate_1dof);
}

bool ExtendedKalmanFilter::updateImuAccel(Scalar accel_x_mps2, Scalar accel_y_mps2) {
  if (!std::isfinite(accel_x_mps2) || !std::isfinite(accel_y_mps2)) {
    ++diag_.reject_count;
    return false;
  }
  const Scalar v = x_(3);
  const Scalar omega = x_(4);
  Eigen::Matrix<Scalar, 2, 1> z;
  z << accel_x_mps2, accel_y_mps2;
  Eigen::Matrix<Scalar, 2, 1> z_hat;
  z_hat << Scalar{0}, v * omega;
  Eigen::Matrix<Scalar, 2, kStateDim> H = Eigen::Matrix<Scalar, 2, kStateDim>::Zero();
  H(1, 3) = omega;
  H(1, 4) = v;
  return updateImpl<2>(z, z_hat, H, config_.R_accel, 0U, config_.chi2_gate_2dof);
}

bool ExtendedKalmanFilter::updatePose(Scalar x, Scalar y, Scalar theta) {
  if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(theta)) {
    ++diag_.reject_count;
    return false;
  }
  Eigen::Matrix<Scalar, 3, 1> z;
  z << x, y, wrapToPi(theta);
  Eigen::Matrix<Scalar, 3, 1> z_hat;
  z_hat << x_(0), x_(1), x_(2);
  Eigen::Matrix<Scalar, 3, kStateDim> H = Eigen::Matrix<Scalar, 3, kStateDim>::Zero();
  H(0, 0) = Scalar{1};
  H(1, 1) = Scalar{1};
  H(2, 2) = Scalar{1};
  return updateImpl<3>(z, z_hat, H, config_.R_pose, 1U << 2U, config_.chi2_gate_3dof);
}

bool ExtendedKalmanFilter::isHealthy() const {
  if (!x_.allFinite() || !P_.allFinite()) {
    return false;
  }
  for (int i = 0; i < kStateDim; ++i) {
    if (P_(i, i) < Scalar{0}) {
      return false;
    }
  }
  return true;
}

template <int M>
bool ExtendedKalmanFilter::updateImpl(const Eigen::Matrix<Scalar, M, 1>& z,
                                      const Eigen::Matrix<Scalar, M, 1>& z_hat,
                                      const Eigen::Matrix<Scalar, M, kStateDim>& H,
                                      const Eigen::Matrix<Scalar, M, M>& R,
                                      std::uint32_t wrap_mask, Scalar chi2_gate) {
  Eigen::Matrix<Scalar, M, 1> innovation = z - z_hat;
  for (int i = 0; i < M; ++i) {
    if ((wrap_mask & (1U << static_cast<unsigned>(i))) != 0U) {
      innovation(i) = wrapToPi(innovation(i));
    }
  }

  const Eigen::Matrix<Scalar, M, M> S = H * P_ * H.transpose() + R;
  Eigen::LDLT<Eigen::Matrix<Scalar, M, M>> ldlt(S);
  if (ldlt.info() != Eigen::Success) {
    ++diag_.reject_count;
    diag_.last_accepted = false;
    return false;
  }

  const Eigen::Matrix<Scalar, M, 1> Sinv_y = ldlt.solve(innovation);
  const Scalar nis = innovation.dot(Sinv_y);
  diag_.last_nis = nis;
  if (config_.enable_gating && std::isfinite(chi2_gate) && nis > chi2_gate) {
    ++diag_.reject_count;
    diag_.last_accepted = false;
    return false;
  }

  const Eigen::Matrix<Scalar, kStateDim, M> PHt = P_ * H.transpose();
  const Eigen::Matrix<Scalar, kStateDim, M> K = ldlt.solve(PHt.transpose()).transpose();

  x_.noalias() += K * innovation;
  x_(static_cast<int>(StateIndex::kTheta)) =
      wrapToPi(x_(static_cast<int>(StateIndex::kTheta)));

  //Joseph form: (I - K H) P (I - K H)^T + K R K^T. More stable than the
  // simplified (I-KH)P when K is slightly inconsistent with P.
  const StateCovariance I = StateCovariance::Identity();
  const StateCovariance KH = K * H;
  P_ = (I - KH) * P_ * (I - KH).transpose() + K * R * K.transpose();
  symmetrizeAndFloor();

  if (!isHealthy()) {
    log(LogLevel::kError, "EKF became unhealthy after update; last NIS=" +
                              std::to_string(nis));
    ++diag_.reject_count;
    diag_.last_accepted = false;
    return false;
  }

  ++diag_.update_count;
  diag_.last_accepted = true;
  return true;
}

void ExtendedKalmanFilter::symmetrizeAndFloor() {
  P_ = Scalar{0.5} * (P_ + P_.transpose());
  for (int i = 0; i < kStateDim; ++i) {
    if (P_(i, i) < config_.min_variance) {
      P_(i, i) = config_.min_variance;
    }
  }
}

// Explicit instantiations so the template can live in the .cpp.
template bool ExtendedKalmanFilter::updateImpl<1>(
    const Eigen::Matrix<Scalar, 1, 1>&, const Eigen::Matrix<Scalar, 1, 1>&,
    const Eigen::Matrix<Scalar, 1, kStateDim>&, const Eigen::Matrix<Scalar, 1, 1>&,
    std::uint32_t, Scalar);
template bool ExtendedKalmanFilter::updateImpl<2>(
    const Eigen::Matrix<Scalar, 2, 1>&, const Eigen::Matrix<Scalar, 2, 1>&,
    const Eigen::Matrix<Scalar, 2, kStateDim>&, const Eigen::Matrix<Scalar, 2, 2>&,
    std::uint32_t, Scalar);
template bool ExtendedKalmanFilter::updateImpl<3>(
    const Eigen::Matrix<Scalar, 3, 1>&, const Eigen::Matrix<Scalar, 3, 1>&,
    const Eigen::Matrix<Scalar, 3, kStateDim>&, const Eigen::Matrix<Scalar, 3, 3>&,
    std::uint32_t, Scalar);

}  // namespace amr

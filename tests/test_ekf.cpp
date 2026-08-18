#include "core/math.hpp"
#include "state_estimation/ekf.hpp"

#include <gtest/gtest.h>

#include <cmath>

using amr::Scalar;

TEST(Ekf, DefaultConstructsHealthy) {
  amr::ExtendedKalmanFilter ekf;
  EXPECT_TRUE(ekf.isHealthy());
  EXPECT_THROW(ekf.predict(0.0), std::invalid_argument);
  EXPECT_THROW(ekf.predict(1.0), std::invalid_argument);
}

TEST(Ekf, PredictMovesAlongHeading) {
  amr::ExtendedKalmanFilter ekf;
  amr::RobotState s;
  s.v = 1.0;
  s.theta = 0;
  amr::StateCovariance P = amr::StateCovariance::Identity() * 0.01;
  ekf.reset(s, P);
  ekf.predict(0.1);
  EXPECT_NEAR(ekf.pose().x, 0.1, 1e-12);
  EXPECT_NEAR(ekf.pose().y, 0.0, 1e-12);
  EXPECT_GT(ekf.covariance()(0, 0), P(0, 0));
}

TEST(Ekf, WheelAndGyroReduceVelocityError) {
  amr::ExtendedKalmanFilter ekf;
  amr::RobotState s;
  s.x = 0;
  s.y = 0;
  s.theta = 0.2;
  s.v = 0.0;
  s.omega = 0.0;
  amr::StateCovariance P = amr::StateCovariance::Identity() * 0.5;
  ekf.reset(s, P);

  for (int i = 0; i < 40; ++i) {
    ekf.predict(0.02);
    ASSERT_TRUE(ekf.updateWheelOdometry(0.6, 0.1));
    ASSERT_TRUE(ekf.updateImuGyro(0.1));
  }
  EXPECT_NEAR(ekf.state().v, 0.6, 0.05);
  EXPECT_NEAR(ekf.state().omega, 0.1, 0.05);
}

TEST(Ekf, GatingRejectsOutliers) {
  amr::ExtendedKalmanFilter ekf;
  amr::RobotState s;
  s.v = 0.5;
  amr::StateCovariance P = amr::StateCovariance::Identity() * 0.01;
  ekf.reset(s, P);
  ekf.predict(0.02);
  EXPECT_FALSE(ekf.updateWheelOdometry(80.0, 40.0));
  EXPECT_GT(ekf.diagnostics().reject_count, 0U);
  EXPECT_FALSE(ekf.diagnostics().last_accepted);
}

TEST(Ekf, PoseUpdateWrapsHeading) {
  amr::ExtendedKalmanFilter ekf;
  amr::RobotState s;
  s.theta = 3.05;
  amr::StateCovariance P = amr::StateCovariance::Identity() * 0.2;
  ekf.reset(s, P);
  ASSERT_TRUE(ekf.updatePose(0.0, 0.0, -3.05));
  EXPECT_NEAR(std::abs(ekf.pose().theta), 3.05, 0.15);
}

TEST(Ekf, CircularTrajectoryStaysBounded) {
  amr::ExtendedKalmanFilter ekf;
  amr::RobotState truth;
  truth.v = 0.7;
  truth.omega = 0.35;
  amr::StateCovariance P = amr::StateCovariance::Identity() * 0.05;
  ekf.reset(truth, P);

  amr::GaussianNoise n_v(1, 0.03);
  amr::GaussianNoise n_w(2, 0.04);
  amr::GaussianNoise n_g(3, 0.01);

  amr::Scalar sse = 0;
  constexpr int kTicks = 500;
  constexpr Scalar kDt = 0.02;
  for (int i = 0; i < kTicks; ++i) {
    truth = amr::integrateUnicycle(truth, kDt);
    ekf.predict(kDt);
    (void)ekf.updateWheelOdometry(truth.v + n_v(), truth.omega + n_w());
    (void)ekf.updateImuGyro(truth.omega + n_g());
    const amr::Scalar dx = ekf.pose().x - truth.x;
    const amr::Scalar dy = ekf.pose().y - truth.y;
    sse += dx * dx + dy * dy;
  }
  const amr::Scalar rmse = std::sqrt(sse / static_cast<Scalar>(kTicks));
  EXPECT_LT(rmse, 0.25);
  EXPECT_TRUE(ekf.isHealthy());
  EXPECT_GT(ekf.diagnostics().update_count, 400U);
}

TEST(Ekf, RejectsNanMeasurements) {
  amr::ExtendedKalmanFilter ekf;
  ekf.predict(0.02);
  EXPECT_FALSE(ekf.updateImuGyro(std::nan("")));
  EXPECT_FALSE(ekf.updateImuAccel(std::nan(""), 0.0));
}

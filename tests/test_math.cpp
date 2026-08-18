#include "core/math.hpp"
#include "core/result.hpp"
#include "core/types.hpp"

#include <gtest/gtest.h>

#include <cmath>

using amr::Scalar;

TEST(Math, WrapToPiRange) {
  EXPECT_NEAR(amr::wrapToPi(0), 0, 1e-12);
  EXPECT_NEAR(amr::wrapToPi(amr::kPi), amr::kPi, 1e-12);
  EXPECT_LT(amr::wrapToPi(amr::kPi + 1e-6), 0);
  EXPECT_NEAR(amr::wrapToPi(3 * amr::kPi), amr::kPi, 1e-9);
  EXPECT_NEAR(amr::wrapToPi(-3 * amr::kPi), amr::kPi, 1e-9);
  EXPECT_NEAR(amr::wrapToPi(amr::kTwoPi + 0.3), 0.3, 1e-9);
}

TEST(Math, AngleDeltaShortestArc) {
  EXPECT_NEAR(amr::angleDelta(0.0, 0.2), 0.2, 1e-12);
  EXPECT_NEAR(amr::angleDelta(0.2, 0.0), -0.2, 1e-12);
  const Scalar d = amr::angleDelta(-3.0, 3.0);
  EXPECT_LT(std::abs(d), 0.5);
  EXPECT_LT(d, 0.0);
}

TEST(Math, ComposeInverseRoundtrip) {
  const amr::Pose2D a{1.2, -0.4, 0.7};
  const amr::Pose2D b{-0.3, 2.1, -1.1};
  const amr::Pose2D ab = amr::compose(a, b);
  const amr::Pose2D recovered = amr::compose(amr::inverse(a), ab);
  EXPECT_NEAR(recovered.x, b.x, 1e-9);
  EXPECT_NEAR(recovered.y, b.y, 1e-9);
  EXPECT_NEAR(amr::wrapToPi(recovered.theta - b.theta), 0, 1e-9);
}

TEST(Math, UnicycleStraightLine) {
  amr::RobotState s;
  s.v = 1.0;
  s.theta = 0;
  s = amr::integrateUnicycle(s, 2.0);
  EXPECT_NEAR(s.x, 2.0, 1e-12);
  EXPECT_NEAR(s.y, 0.0, 1e-12);
}

TEST(Math, UnicycleArcCloses) {
  amr::RobotState s;
  s.v = 1.0;
  s.omega = 0.5;
  const Scalar period = amr::kTwoPi / s.omega;
  s = amr::integrateUnicycle(s, period);
  EXPECT_NEAR(s.x, 0.0, 1e-9);
  EXPECT_NEAR(s.y, 0.0, 1e-9);
  EXPECT_NEAR(amr::wrapToPi(s.theta), 0.0, 1e-9);
}

TEST(Math, WheelKinematicsRoundtrip) {
  const amr::Twist2D twist{0.8, -0.25};
  const Scalar r = 0.076;
  const Scalar b = 0.58;
  const auto wheels = amr::twistToWheelSpeeds(twist, r, b);
  const auto back = amr::wheelSpeedsToTwist(wheels, r, b);
  EXPECT_NEAR(back.v, twist.v, 1e-12);
  EXPECT_NEAR(back.omega, twist.omega, 1e-12);
}

TEST(Math, InvalidDtThrows) {
  amr::RobotState s;
  EXPECT_THROW((void)amr::integrateUnicycle(s, -0.01), std::invalid_argument);
}

TEST(Result, OkAndFail) {
  auto ok = amr::Result<int>::ok(7);
  EXPECT_TRUE(ok);
  EXPECT_EQ(ok.value(), 7);
  auto bad = amr::Result<int>::fail("nope");
  EXPECT_FALSE(bad);
  EXPECT_EQ(bad.error(), "nope");
  EXPECT_THROW((void)bad.value(), std::runtime_error);
}

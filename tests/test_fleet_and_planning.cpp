#include "fleet/mission_dispatcher.hpp"
#include "perception/occupancy_grid.hpp"
#include "planning/global_planner.hpp"
#include "planning/local_planner.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

namespace amr {
namespace {

TEST(GlobalPlannerTest, PlansValidSmoothedPathInWarehouse) {
  const auto grid = OccupancyGrid::makeWarehouseDemo();
  GlobalPlanner planner;
  const Vec2 start{1.5, 1.5};
  const Vec2 goal{18.5, 14.5};

  const Path2D path = planner.plan(grid, start, goal);
  ASSERT_GE(path.waypoints.size(), 2U);
  EXPECT_NEAR(path.waypoints.front().x, start.x, 1e-6);
  EXPECT_NEAR(path.waypoints.back().x, goal.x, 1e-6);
  EXPECT_GT(path.length_m, (goal - start).norm() - 1e-3);

  // Every smoothed chord must stay collision-free
  for (std::size_t i = 1; i < path.waypoints.size(); ++i) {
    EXPECT_TRUE(grid.lineOfSight(path.waypoints[i - 1], path.waypoints[i]));
  }
}

TEST(GlobalPlannerTest, ReturnsEmptyPathWhenGoalInsidePod) {
  OccupancyGrid::Config cfg;
  cfg.width = 10;
  cfg.height = 10;
  cfg.resolution_m = 1.0;
  cfg.default_cell = CellType::kAisle;
  OccupancyGrid grid(cfg);
  grid.setCell(5, 5, CellType::kPod);

  GlobalPlanner planner;
  const auto cells = planner.planCells(grid, GridIndex{1, 1}, GridIndex{5, 5});
  EXPECT_TRUE(cells.empty());
}

TEST(SpaceTimePlannerTest, AvoidsHeadOnEdgeSwapInSingleLaneCorridorWithBay) {
  // Narrow corridor along row 1 (cols 1..6) with a single passing bay at (4, 2)
  OccupancyGrid::Config cfg;
  cfg.width = 8;
  cfg.height = 4;
  cfg.resolution_m = 1.0;
  cfg.default_cell = CellType::kOccupied;
  OccupancyGrid grid(cfg);
  for (int c = 1; c <= 6; ++c) {
    grid.setCell(c, 1, CellType::kAisle);
  }
  grid.setCell(4, 2, CellType::kAisle);  // passing alcove

  ReservationTable reservations;
  SpaceTimePlanner planner;

  const auto p1 = planner.plan(grid, reservations, 1, GridIndex{1, 1}, GridIndex{6, 1}, 0);
  ASSERT_TRUE(p1.has_value());
  reservations.reservePath(p1->steps, 1, 4);

  // Robot 2 travels in the opposite direction and must yield into the alcove without swapping edges
  const auto p2 = planner.plan(grid, reservations, 2, GridIndex{6, 1}, GridIndex{1, 1}, 0);
  ASSERT_TRUE(p2.has_value());

  const std::size_t max_len = std::max(p1->steps.size(), p2->steps.size());
  for (std::size_t t = 0; t < max_len; ++t) {
    const GridIndex a_cur = p1->steps[std::min(t, p1->steps.size() - 1)].cell;
    const GridIndex b_cur = p2->steps[std::min(t, p2->steps.size() - 1)].cell;
    EXPECT_FALSE(a_cur == b_cur) << "Vertex collision at t=" << t;
    if (t > 0) {
      const GridIndex a_prev = p1->steps[std::min(t - 1, p1->steps.size() - 1)].cell;
      const GridIndex b_prev = p2->steps[std::min(t - 1, p2->steps.size() - 1)].cell;
      EXPECT_FALSE(a_prev == b_cur && b_prev == a_cur) << "Head-on edge swap at t=" << t;
    }
  }
}

TEST(MissionDispatcherTest, HungarianAssignmentBeatsGreedyAndHonorsPriority) {
  // Classic 2x2 counterexample where greedy picks (R0->M0: 10, R1->M1: 100 = 110)
  // while Hungarian picks (R0->M1: 12, R1->M0: 11 = 23)
  const std::vector<std::vector<double>> cost = {
      {10.0, 12.0},
      {11.0, 100.0},
  };
  const auto pairs = MissionDispatcher::solveMinCostAssignment(cost);
  ASSERT_EQ(pairs.size(), 2U);
  double total = 0.0;
  for (const auto& [r, c] : pairs) {
    total += cost[static_cast<std::size_t>(r)][static_cast<std::size_t>(c)];
  }
  EXPECT_DOUBLE_EQ(total, 23.0);

  // Verify emergency mission is always selected ahead of low-priority missions
  MissionDispatcher dispatcher;
  dispatcher.enqueue(Mission{1, MissionPriority::kLow, Vec2{1.0, 1.0}, Vec2{2.0, 2.0}, "P1"});
  dispatcher.enqueue(Mission{2, MissionPriority::kEmergency, Vec2{9.0, 9.0}, Vec2{1.0, 1.0}, "P2"});
  const auto assigned = dispatcher.assignOptimal({IdleRobot{1, Vec2{1.0, 1.0}}});
  ASSERT_EQ(assigned.size(), 1U);
  EXPECT_EQ(assigned[0].mission.id, 2U);
}

TEST(LocalPlannerTest, DwaNavigatesAroundCentralPodWithoutCollision) {
  OccupancyGrid::Config cfg;
  cfg.width = 14;
  cfg.height = 10;
  cfg.resolution_m = 0.5;
  cfg.default_cell = CellType::kAisle;
  OccupancyGrid grid(cfg);
  //wall borders + obstacle obstructing direct path
  grid.fillRectCells(0, 0, 13, 0, CellType::kOccupied);
  grid.fillRectCells(0, 9, 13, 9, CellType::kOccupied);
  grid.fillRectCells(0, 0, 0, 9, CellType::kOccupied);
  grid.fillRectCells(13, 0, 13, 9, CellType::kOccupied);
  grid.fillRectCells(6, 4, 7, 5, CellType::kPod);

  GlobalPlanner gplanner;
  const Vec2 start{1.5, 2.5};
  const Vec2 goal{5.5, 2.5};
  const Path2D path = gplanner.plan(grid, start, goal);
  ASSERT_GE(path.waypoints.size(), 2U);

  LocalPlanner dwa;
  RobotState state;
  state.x = start.x;
  state.y = start.y;
  state.theta = 0.0;
  std::size_t wp = 1;

  for (int k = 0; k < 220; ++k) {
    if (wp < path.waypoints.size() && (path.waypoints[wp] - state.pose().position()).norm() < 0.55) {
      ++wp;
    }
    const Vec2 target = (wp < path.waypoints.size()) ? path.waypoints[wp] : goal;
    const Twist2D cmd = dwa.compute(state, target, grid);
    state.v = cmd.v;
    state.omega = cmd.omega;
    state = integrateUnicycle(state, 0.1);
    EXPECT_GT(dwa.pointClearance(grid, state.pose().position(), 1.5), 0.25);
    if ((goal - state.pose().position()).norm() < 0.4) {
      break;
    }
  }
  EXPECT_LT((goal - state.pose().position()).norm(), 0.5);
}

TEST(FleetSimulatorTest, TwelveRobotsCompleteMissionsWithZeroCollisionsUnderBlockages) {
  FleetSimConfig cfg;
  cfg.robot_count = 12;
  cfg.mission_count = 48;
  cfg.aisle_blockages = 4;
  cfg.max_sim_ticks = 900;

  const FleetMetrics m = FleetSimulator::run(cfg);
  EXPECT_EQ(m.vertex_collisions, 0);
  EXPECT_EQ(m.edge_swap_collisions, 0);
  EXPECT_EQ(m.missions_completed, cfg.mission_count);
  EXPECT_GE(m.blockages_injected, 1);
  EXPECT_LE(m.optimal_assign_distance_m, m.greedy_assign_distance_m + 1e-6);
  EXPECT_GT(m.throughput_missions_per_min, 10.0);
}

}  // namespace
}  // namespace amr

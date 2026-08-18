#include "perception/occupancy_grid.hpp"

#include <gtest/gtest.h>

#include <stdexcept>

TEST(OccupancyGrid, RejectsInvalidConfig) {
  amr::OccupancyGrid::Config cfg;
  cfg.width = 0;
  cfg.height = 10;
  EXPECT_THROW(amr::OccupancyGrid{cfg}, std::invalid_argument);

  cfg.width = 8;
  cfg.height = 8;
  cfg.resolution_m = 0;
  EXPECT_THROW(amr::OccupancyGrid{cfg}, std::invalid_argument);
}

TEST(OccupancyGrid, WorldGridRoundtrip) {
  amr::OccupancyGrid::Config cfg;
  cfg.width = 40;
  cfg.height = 20;
  cfg.resolution_m = 0.1;
  cfg.origin_world = {1.0, 2.0};
  cfg.default_cell = amr::CellType::kFree;
  amr::OccupancyGrid grid(cfg);

  const amr::GridIndex idx{5, 7};
  const amr::Vec2 world = grid.gridToWorld(idx);
  const auto back = grid.worldToGrid(world);
  ASSERT_TRUE(back);
  EXPECT_EQ(back.value().col, idx.col);
  EXPECT_EQ(back.value().row, idx.row);
}

TEST(OccupancyGrid, OutOfBoundsWorldFails) {
  amr::OccupancyGrid::Config cfg;
  cfg.width = 10;
  cfg.height = 10;
  cfg.resolution_m = 0.5;
  amr::OccupancyGrid grid(cfg);
  EXPECT_FALSE(grid.worldToGrid({-0.1, 0.2}));
  EXPECT_FALSE(grid.worldToGrid({5.0, 0.2}));
  EXPECT_THROW((void)grid.cell(10, 0), std::out_of_range);
  EXPECT_EQ(grid.cellOr(-1, 0, amr::CellType::kUnknown), amr::CellType::kUnknown);
}

TEST(OccupancyGrid, FillAndOccupancy) {
  amr::OccupancyGrid::Config cfg;
  cfg.width = 30;
  cfg.height = 30;
  cfg.resolution_m = 0.1;
  cfg.default_cell = amr::CellType::kAisle;
  amr::OccupancyGrid grid(cfg);

  grid.fillRectCells(10, 10, 14, 14, amr::CellType::kPod);
  EXPECT_EQ(grid.cell(12, 12), amr::CellType::kPod);
  EXPECT_TRUE(grid.isOccupied(12, 12));
  EXPECT_FALSE(grid.isTraversableCell(12, 12));
  EXPECT_TRUE(grid.isTraversableCell(0, 0));
  EXPECT_GE(grid.occupiedCount(), 25U);
}

TEST(OccupancyGrid, RaycastHitsWall) {
  amr::OccupancyGrid::Config cfg;
  cfg.width = 50;
  cfg.height = 20;
  cfg.resolution_m = 0.1;
  cfg.default_cell = amr::CellType::kFree;
  amr::OccupancyGrid grid(cfg);
  grid.fillRectCells(30, 0, 31, 19, amr::CellType::kOccupied);

  const amr::Vec2 origin = grid.gridToWorld(5, 10);
  const auto hit = grid.raycast(origin, 0.0, 8.0);
  ASSERT_TRUE(hit.hit);
  EXPECT_NEAR(hit.range_m, 2.45, 0.15);
  EXPECT_FALSE(grid.lineOfSight(origin, grid.gridToWorld(40, 10)));
  EXPECT_TRUE(grid.lineOfSight(origin, grid.gridToWorld(8, 10)));
}

TEST(OccupancyGrid, RaycastMissReturnsMaxRange) {
  amr::OccupancyGrid::Config cfg;
  cfg.width = 20;
  cfg.height = 20;
  cfg.resolution_m = 0.2;
  cfg.default_cell = amr::CellType::kFree;
  amr::OccupancyGrid grid(cfg);
  const amr::Vec2 origin = grid.gridToWorld(10, 10);
  const auto hit = grid.raycast(origin, 0.4, 1.0);
  EXPECT_FALSE(hit.hit);
  EXPECT_NEAR(hit.range_m, 1.0, 1e-12);
}

TEST(OccupancyGrid, StampDiskAndWarehouseDemo) {
  amr::OccupancyGrid::Config cfg;
  cfg.width = 80;
  cfg.height = 80;
  cfg.resolution_m = 0.05;
  cfg.default_cell = amr::CellType::kAisle;
  amr::OccupancyGrid grid(cfg);
  grid.stampDisk({2.0, 2.0}, 0.4, amr::CellType::kOccupied);
  EXPECT_TRUE(grid.isOccupied(grid.worldToGrid({2.0, 2.0}).value().col,
                              grid.worldToGrid({2.0, 2.0}).value().row));

  auto warehouse = amr::OccupancyGrid::makeWarehouseDemo(12.0, 10.0, 0.1, 3);
  EXPECT_GT(warehouse.occupiedCount(), 0U);
  EXPECT_GT(warehouse.traversableCount(), 0U);
  const std::string ascii = warehouse.toAscii(4);
  EXPECT_FALSE(ascii.empty());
  EXPECT_NE(ascii.find('P'), std::string::npos);
  EXPECT_NE(ascii.find('#'), std::string::npos);
}

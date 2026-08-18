#pragma once

#include "core/math.hpp"
#include "core/result.hpp"
#include "core/types.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace amr {

/// 2-D discrete occupancy grid for a fulfillment-center floor.
///
/// Coordinate convention
/// ---------------------
/// * Cell (0, 0) is the lower-left cell. Its lower-left corner sits at
///   `origin_world`.
/// * World point (x, y) maps to
///     col = floor((x - origin.x) / resolution)
///     row = floor((y - origin.y) / resolution)
/// * `gridToWorld` returns the **center** of a cell.
///
/// Storage
/// -------
/// Two parallel arrays (row-major): semantic `CellType` and occupancy
/// probability in [0, 1]. Semantics drive planning (pods vs walls); occupancy
/// drives raycasting and costmaps.
///
/// Thread-safety: not thread-safe. Perception / planning must serialize access.
class OccupancyGrid {
 public:
  struct Config {
    int width{0};
    int height{0};
    Scalar resolution_m{kDefaultGridResolutionM};
    Vec2 origin_world{0, 0};
    CellType default_cell{CellType::kUnknown};
  };

  struct RayHit {
    bool hit{false};
    int col{0};
    int row{0};
    Scalar range_m{0};
    Vec2 point{};
  };

  /// Builds a zeroed grid. Throws `std::invalid_argument` if dimensions or
  /// resolution are non-positive, or if the allocation would overflow.
  explicit OccupancyGrid(const Config& config);

  [[nodiscard]] int width() const noexcept { return config_.width; }
  [[nodiscard]] int height() const noexcept { return config_.height; }
  [[nodiscard]] Scalar resolution() const noexcept { return config_.resolution_m; }
  [[nodiscard]] Vec2 origin() const noexcept { return config_.origin_world; }
  [[nodiscard]] const Config& config() const noexcept { return config_; }

  [[nodiscard]] Scalar widthMeters() const noexcept {
    return static_cast<Scalar>(config_.width) * config_.resolution_m;
  }
  [[nodiscard]] Scalar heightMeters() const noexcept {
    return static_cast<Scalar>(config_.height) * config_.resolution_m;
  }

  [[nodiscard]] bool inBounds(int col, int row) const noexcept;
  [[nodiscard]] bool inBounds(const GridIndex& idx) const noexcept {
    return inBounds(idx.col, idx.row);
  }
  [[nodiscard]] bool worldInBounds(const Vec2& world) const noexcept;

  /// Converts world metres to a grid index. Fails if the point is outside.
  [[nodiscard]] Result<GridIndex> worldToGrid(const Vec2& world) const;

  /// World-space center of cell (col, row). Throws if out of bounds.
  [[nodiscard]] Vec2 gridToWorld(int col, int row) const;
  [[nodiscard]] Vec2 gridToWorld(const GridIndex& idx) const {
    return gridToWorld(idx.col, idx.row);
  }

  /// Lower-left corner of cell (col, row).
  [[nodiscard]] Vec2 gridToWorldCorner(int col, int row) const;

  void setCell(int col, int row, CellType type);
  [[nodiscard]] CellType cell(int col, int row) const;
  [[nodiscard]] CellType cellOr(int col, int row, CellType fallback) const noexcept;

  void setOccupancy(int col, int row, float probability);
  [[nodiscard]] float occupancy(int col, int row) const;

  [[nodiscard]] bool isOccupied(int col, int row) const;
  [[nodiscard]] bool isTraversableCell(int col, int row) const;

  void fillRectCells(int col0, int row0, int col1, int row1, CellType type);
  void fillRectWorld(const Vec2& min_world, const Vec2& max_world, CellType type);
  void stampDisk(const Vec2& center_world, Scalar radius_m, CellType type);

  /// Amanatides & Woo grid traversal. The origin cell is skipped so a robot
  /// sitting on its own footprint does not immediately self-hit. `max_range_m`
  /// must be > 0. Heading is world-frame yaw.
  [[nodiscard]] RayHit raycast(const Vec2& origin_world, Scalar heading_rad,
                               Scalar max_range_m) const;

  [[nodiscard]] bool lineOfSight(const Vec2& a, const Vec2& b) const;

  void clear(CellType type);
  [[nodiscard]] std::size_t cellCount() const noexcept { return cells_.size(); }
  [[nodiscard]] std::size_t occupiedCount() const;
  [[nodiscard]] std::size_t traversableCount() const;

  /// Compact ASCII preview. `stride` downsamples large maps for logging.
  [[nodiscard]] std::string toAscii(int stride = 1) const;

  /// Procedural warehouse: outer walls, pod blocks, aisles, charging pads and
  /// pick stations. Used by the demo, visualizer, and unit tests.
  static OccupancyGrid makeWarehouseDemo(Scalar width_m = Scalar{20},
                                         Scalar height_m = Scalar{16},
                                         Scalar resolution_m = kDefaultGridResolutionM,
                                         int aisle_count = 5);

 private:
  [[nodiscard]] std::size_t index(int col, int row) const noexcept;
  void setCellUnchecked(int col, int row, CellType type);
  void requireInBounds(int col, int row) const;

  Config config_{};
  std::vector<CellType> cells_{};
  std::vector<float> occupancy_{};
};

}  // namespace amr

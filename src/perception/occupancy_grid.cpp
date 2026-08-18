#include "perception/occupancy_grid.hpp"

#include "core/logging.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

namespace amr {
namespace {

constexpr int kMaxDim = 10'000;

void validateConfig(const OccupancyGrid::Config& cfg) {
  if (cfg.width <= 0 || cfg.height <= 0) {
    throw std::invalid_argument("OccupancyGrid: width and height must be > 0");
  }
  if (cfg.width > kMaxDim || cfg.height > kMaxDim) {
    throw std::invalid_argument("OccupancyGrid: dimension exceeds 10000 cells");
  }
  if (!(cfg.resolution_m > Scalar{0}) || !std::isfinite(cfg.resolution_m)) {
    throw std::invalid_argument("OccupancyGrid: resolution_m must be finite and > 0");
  }
  if (!std::isfinite(cfg.origin_world.x) || !std::isfinite(cfg.origin_world.y)) {
    throw std::invalid_argument("OccupancyGrid: origin must be finite");
  }
  const auto cells =
      static_cast<std::size_t>(cfg.width) * static_cast<std::size_t>(cfg.height);
  if (cfg.width > 0 && cells / static_cast<std::size_t>(cfg.width) !=
                            static_cast<std::size_t>(cfg.height)) {
    throw std::invalid_argument("OccupancyGrid: width*height overflows size_t");
  }
}

int clampInt(int value, int lo, int hi) noexcept {
  if (value < lo) {
    return lo;
  }
  if (value > hi) {
    return hi;
  }
  return value;
}

}  // namespace

OccupancyGrid::OccupancyGrid(const Config& config) : config_(config) {
  validateConfig(config_);
  const std::size_t n =
      static_cast<std::size_t>(config_.width) * static_cast<std::size_t>(config_.height);
  cells_.assign(n, config_.default_cell);
  occupancy_.assign(n, defaultOccupancy(config_.default_cell));
}

bool OccupancyGrid::inBounds(int col, int row) const noexcept {
  return col >= 0 && row >= 0 && col < config_.width && row < config_.height;
}

bool OccupancyGrid::worldInBounds(const Vec2& world) const noexcept {
  const Scalar max_x = config_.origin_world.x + widthMeters();
  const Scalar max_y = config_.origin_world.y + heightMeters();
  return world.x >= config_.origin_world.x && world.x < max_x &&
         world.y >= config_.origin_world.y && world.y < max_y;
}

Result<GridIndex> OccupancyGrid::worldToGrid(const Vec2& world) const {
  if (!std::isfinite(world.x) || !std::isfinite(world.y)) {
    return Result<GridIndex>::fail("worldToGrid: non-finite world point");
  }
  const Scalar col_f = (world.x - config_.origin_world.x) / config_.resolution_m;
  const Scalar row_f = (world.y - config_.origin_world.y) / config_.resolution_m;
  //floor toward -inf, then reject anything outside [0, dim).
  const int col = static_cast<int>(std::floor(col_f));
  const int row = static_cast<int>(std::floor(row_f));
  if (!inBounds(col, row)) {
    return Result<GridIndex>::fail("worldToGrid: point is outside the map");
  }
  return Result<GridIndex>::ok(GridIndex{col, row});
}

Vec2 OccupancyGrid::gridToWorld(int col, int row) const {
  requireInBounds(col, row);
  const Scalar half = config_.resolution_m * Scalar{0.5};
  return {config_.origin_world.x + static_cast<Scalar>(col) * config_.resolution_m + half,
          config_.origin_world.y + static_cast<Scalar>(row) * config_.resolution_m + half};
}

Vec2 OccupancyGrid::gridToWorldCorner(int col, int row) const {
  requireInBounds(col, row);
  return {config_.origin_world.x + static_cast<Scalar>(col) * config_.resolution_m,
          config_.origin_world.y + static_cast<Scalar>(row) * config_.resolution_m};
}

void OccupancyGrid::setCell(int col, int row, CellType type) {
  requireInBounds(col, row);
  setCellUnchecked(col, row, type);
}

CellType OccupancyGrid::cell(int col, int row) const {
  requireInBounds(col, row);
  return cells_[index(col, row)];
}

CellType OccupancyGrid::cellOr(int col, int row, CellType fallback) const noexcept {
  if (!inBounds(col, row)) {
    return fallback;
  }
  return cells_[index(col, row)];
}

void OccupancyGrid::setOccupancy(int col, int row, float probability) {
  requireInBounds(col, row);
  if (!std::isfinite(probability)) {
    throw std::invalid_argument("setOccupancy: probability must be finite");
  }
  occupancy_[index(col, row)] = std::clamp(probability, 0.0F, 1.0F);
}

float OccupancyGrid::occupancy(int col, int row) const {
  requireInBounds(col, row);
  return occupancy_[index(col, row)];
}

bool OccupancyGrid::isOccupied(int col, int row) const {
  requireInBounds(col, row);
  const std::size_t i = index(col, row);
  return isSolid(cells_[i]) || occupancy_[i] >= kOccupiedThreshold;
}

bool OccupancyGrid::isTraversableCell(int col, int row) const {
  requireInBounds(col, row);
  const std::size_t i = index(col, row);
  return isTraversable(cells_[i]) && occupancy_[i] < kOccupiedThreshold;
}

void OccupancyGrid::fillRectCells(int col0, int row0, int col1, int row1, CellType type) {
  const int c_lo = clampInt(std::min(col0, col1), 0, config_.width - 1);
  const int c_hi = clampInt(std::max(col0, col1), 0, config_.width - 1);
  const int r_lo = clampInt(std::min(row0, row1), 0, config_.height - 1);
  const int r_hi = clampInt(std::max(row0, row1), 0, config_.height - 1);
  for (int r = r_lo; r <= r_hi; ++r) {
    for (int c = c_lo; c <= c_hi; ++c) {
      setCellUnchecked(c, r, type);
    }
  }
}

void OccupancyGrid::fillRectWorld(const Vec2& min_world, const Vec2& max_world,
                                  CellType type) {
  const Vec2 lo{std::min(min_world.x, max_world.x), std::min(min_world.y, max_world.y)};
  const Vec2 hi{std::max(min_world.x, max_world.x), std::max(min_world.y, max_world.y)};
  const Scalar max_x =
      config_.origin_world.x + widthMeters() - config_.resolution_m * Scalar{0.5};
  const Scalar max_y =
      config_.origin_world.y + heightMeters() - config_.resolution_m * Scalar{0.5};
  const Vec2 lo_clamped{clamp(lo.x, config_.origin_world.x, max_x),
                        clamp(lo.y, config_.origin_world.y, max_y)};
  const Vec2 hi_clamped{clamp(hi.x - Scalar{1e-9}, config_.origin_world.x, max_x),
                        clamp(hi.y - Scalar{1e-9}, config_.origin_world.y, max_y)};
  const auto a = worldToGrid(lo_clamped);
  const auto b = worldToGrid(hi_clamped);
  if (!a || !b) {
    return;
  }
  fillRectCells(a.value().col, a.value().row, b.value().col, b.value().row, type);
}

void OccupancyGrid::stampDisk(const Vec2& center_world, Scalar radius_m, CellType type) {
  if (!(radius_m > Scalar{0})) {
    return;
  }
  const Scalar r2 = radius_m * radius_m;
  const Vec2 min_w{center_world.x - radius_m, center_world.y - radius_m};
  const Vec2 max_w{center_world.x + radius_m, center_world.y + radius_m};
  const Scalar max_x =
      config_.origin_world.x + widthMeters() - config_.resolution_m * Scalar{0.5};
  const Scalar max_y =
      config_.origin_world.y + heightMeters() - config_.resolution_m * Scalar{0.5};
  const Vec2 lo{clamp(min_w.x, config_.origin_world.x, max_x),
                clamp(min_w.y, config_.origin_world.y, max_y)};
  const Vec2 hi{clamp(max_w.x, config_.origin_world.x, max_x),
                clamp(max_w.y, config_.origin_world.y, max_y)};
  const auto a = worldToGrid(lo);
  const auto b = worldToGrid(hi);
  if (!a || !b) {
    return;
  }
  for (int r = a.value().row; r <= b.value().row; ++r) {
    for (int c = a.value().col; c <= b.value().col; ++c) {
      const Vec2 p = gridToWorld(c, r);
      if ((p - center_world).squaredNorm() <= r2) {
        setCellUnchecked(c, r, type);
      }
    }
  }
}

OccupancyGrid::RayHit OccupancyGrid::raycast(const Vec2& origin_world, Scalar heading_rad,
                                             Scalar max_range_m) const {
  RayHit result;
  result.range_m = max_range_m;
  if (!(max_range_m > Scalar{0}) || !std::isfinite(max_range_m) ||
      !std::isfinite(heading_rad) || !std::isfinite(origin_world.x) ||
      !std::isfinite(origin_world.y)) {
    return result;
  }

  const Scalar dx = std::cos(heading_rad);
  const Scalar dy = std::sin(heading_rad);
  const auto start = worldToGrid(origin_world);
  if (!start) {
    return result;
  }

  int col = start.value().col;
  int row = start.value().row;
  const int start_col = col;
  const int start_row = row;

  const int step_x = (dx > Scalar{0}) ? 1 : ((dx < Scalar{0}) ? -1 : 0);
  const int step_y = (dy > Scalar{0}) ? 1 : ((dy < Scalar{0}) ? -1 : 0);

  const Scalar inf = std::numeric_limits<Scalar>::infinity();
  const Scalar res = config_.resolution_m;
  const Scalar ox = config_.origin_world.x;
  const Scalar oy = config_.origin_world.y;

  const Scalar t_delta_x =
      (step_x == 0) ? inf : std::abs(res / dx);
  const Scalar t_delta_y =
      (step_y == 0) ? inf : std::abs(res / dy);

  Scalar t_max_x = inf;
  Scalar t_max_y = inf;
  if (step_x > 0) {
    t_max_x = ((ox + static_cast<Scalar>(col + 1) * res) - origin_world.x) / dx;
  } else if (step_x < 0) {
    t_max_x = ((ox + static_cast<Scalar>(col) * res) - origin_world.x) / dx;
  }
  if (step_y > 0) {
    t_max_y = ((oy + static_cast<Scalar>(row + 1) * res) - origin_world.y) / dy;
  } else if (step_y < 0) {
    t_max_y = ((oy + static_cast<Scalar>(row) * res) - origin_world.y) / dy;
  }

  Scalar t = Scalar{0};
  //Hard cap: never visit more cells than exist plus a small margin.
  int guard = config_.width * config_.height + 2;
  while (t <= max_range_m && guard-- > 0) {
    if (!inBounds(col, row)) {
      break;
    }
    const bool origin_cell = (col == start_col && row == start_row);
    if (!origin_cell && isOccupied(col, row)) {
      result.hit = true;
      result.col = col;
      result.row = row;
      result.range_m = t;
      result.point = {origin_world.x + dx * t, origin_world.y + dy * t};
      return result;
    }

    if (t_max_x < t_max_y) {
      t = t_max_x;
      col += step_x;
      t_max_x += t_delta_x;
    } else {
      t = t_max_y;
      row += step_y;
      t_max_y += t_delta_y;
    }
  }

  result.point = {origin_world.x + dx * max_range_m, origin_world.y + dy * max_range_m};
  result.range_m = max_range_m;
  return result;
}

bool OccupancyGrid::lineOfSight(const Vec2& a, const Vec2& b) const {
  const Scalar dx = b.x - a.x;
  const Scalar dy = b.y - a.y;
  const Scalar range = std::hypot(dx, dy);
  if (range < config_.resolution_m * Scalar{0.5}) {
    return true;
  }
  const Scalar heading = std::atan2(dy, dx);
  const RayHit hit = raycast(a, heading, range);
  return !hit.hit;
}

void OccupancyGrid::clear(CellType type) {
  std::fill(cells_.begin(), cells_.end(), type);
  std::fill(occupancy_.begin(), occupancy_.end(), defaultOccupancy(type));
}

std::size_t OccupancyGrid::occupiedCount() const {
  std::size_t n = 0;
  for (int r = 0; r < config_.height; ++r) {
    for (int c = 0; c < config_.width; ++c) {
      if (isOccupied(c, r)) {
        ++n;
      }
    }
  }
  return n;
}

std::size_t OccupancyGrid::traversableCount() const {
  std::size_t n = 0;
  for (int r = 0; r < config_.height; ++r) {
    for (int c = 0; c < config_.width; ++c) {
      if (isTraversableCell(c, r)) {
        ++n;
      }
    }
  }
  return n;
}

std::string OccupancyGrid::toAscii(int stride) const {
  if (stride < 1) {
    stride = 1;
  }
  std::ostringstream oss;
  // Print top row first so +Y is up in the terminal.
  for (int r = config_.height - 1; r >= 0; r -= stride) {
    for (int c = 0; c < config_.width; c += stride) {
      const CellType type = cells_[index(c, r)];
      char ch = '.';
      switch (type) {
        case CellType::kOccupied:
          ch = '#';
          break;
        case CellType::kPod:
          ch = 'P';
          break;
        case CellType::kAisle:
          ch = ' ';
          break;
        case CellType::kChargingPad:
          ch = 'C';
          break;
        case CellType::kPickStation:
          ch = 'S';
          break;
        case CellType::kRestricted:
          ch = 'X';
          break;
        case CellType::kFree:
          ch = '.';
          break;
        case CellType::kUnknown:
          ch = '?';
          break;
      }
      oss << ch;
    }
    oss << '\n';
  }
  return oss.str();
}

OccupancyGrid OccupancyGrid::makeWarehouseDemo(Scalar width_m, Scalar height_m,
                                               Scalar resolution_m, int aisle_count) {
  if (!(width_m > Scalar{1}) || !(height_m > Scalar{1})) {
    throw std::invalid_argument("makeWarehouseDemo: map extent must be > 1 m");
  }
  if (aisle_count < 1) {
    throw std::invalid_argument("makeWarehouseDemo: aisle_count must be >= 1");
  }

  Config cfg;
  cfg.resolution_m = resolution_m;
  cfg.width = static_cast<int>(std::lround(width_m / resolution_m));
  cfg.height = static_cast<int>(std::lround(height_m / resolution_m));
  cfg.origin_world = {0, 0};
  cfg.default_cell = CellType::kAisle;
  OccupancyGrid grid(cfg);

  const int w = grid.width();
  const int h = grid.height();
  // Outer walls (2-cell / ~10 cm).
  grid.fillRectCells(0, 0, w - 1, 1, CellType::kOccupied);
  grid.fillRectCells(0, h - 2, w - 1, h - 1, CellType::kOccupied);
  grid.fillRectCells(0, 0, 1, h - 1, CellType::kOccupied);
  grid.fillRectCells(w - 2, 0, w - 1, h - 1, CellType::kOccupied);

  // Charging pads along the south wall, pick stations along the east wall.
  const int pad_h = std::max(2, static_cast<int>(std::lround(Scalar{0.8} / resolution_m)));
  grid.fillRectCells(4, 2, w / 3, 2 + pad_h, CellType::kChargingPad);
  const int station_w = std::max(2, static_cast<int>(std::lround(Scalar{1.0} / resolution_m)));
  grid.fillRectCells(w - 2 - station_w, h / 4, w - 3, (3 * h) / 4, CellType::kPickStation);

  // Pod blocks between aisles. Aisles run north-south.
  const int margin = std::max(6, static_cast<int>(std::lround(Scalar{1.2} / resolution_m)));
  const int usable_w = w - 2 * margin;
  const int aisle_w = std::max(3, static_cast<int>(std::lround(Scalar{1.1} / resolution_m)));
  const int block_h = std::max(4, static_cast<int>(std::lround(Scalar{2.4} / resolution_m)));
  const int gap_h = std::max(3, static_cast<int>(std::lround(Scalar{1.0} / resolution_m)));

  const int n_blocks = aisle_count;
  const int remaining = usable_w - aisle_w * (n_blocks + 1);
  const int pod_w = std::max(3, remaining / std::max(1, n_blocks));

  int cursor = margin + aisle_w;
  for (int i = 0; i < n_blocks; ++i) {
    int y = margin;
    while (y + block_h < h - margin) {
      grid.fillRectCells(cursor, y, cursor + pod_w - 1, y + block_h - 1, CellType::kPod);
      y += block_h + gap_h;
    }
    cursor += pod_w + aisle_w;
  }

  log(LogLevel::kInfo, "OccupancyGrid warehouse demo " + std::to_string(w) + "x" +
                           std::to_string(h) + " cells, occupied=" +
                           std::to_string(grid.occupiedCount()));
  return grid;
}

std::size_t OccupancyGrid::index(int col, int row) const noexcept {
  return static_cast<std::size_t>(row) * static_cast<std::size_t>(config_.width) +
         static_cast<std::size_t>(col);
}

void OccupancyGrid::setCellUnchecked(int col, int row, CellType type) {
  const std::size_t i = index(col, row);
  cells_[i] = type;
  occupancy_[i] = defaultOccupancy(type);
}

void OccupancyGrid::requireInBounds(int col, int row) const {
  if (!inBounds(col, row)) {
    throw std::out_of_range("OccupancyGrid index (" + std::to_string(col) + ", " +
                            std::to_string(row) + ") out of bounds");
  }
}

}  // namespace amr

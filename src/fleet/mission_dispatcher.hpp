#pragma once

// Phase 2 - pod pick/drop mission queue, aisle-blockage reroute, and
// priority waypoint locks for multi-AMR fleets.

#include "core/types.hpp"

#include <cstdint>
#include <queue>
#include <stdexcept>
#include <string>
#include <vector>

namespace amr {

enum class MissionPriority : std::uint8_t { kLow = 0, kNormal = 1, kHigh = 2, kEmergency = 3 };

struct Mission {
  std::uint64_t id{0};
  MissionPriority priority{MissionPriority::kNormal};
  Vec2 pickup{};
  Vec2 dropoff{};
  std::string pod_id;
};

class MissionDispatcher {
 public:
  void enqueue(Mission /*mission*/) {
    throw std::logic_error("MissionDispatcher::enqueue is scheduled for phase 2");
  }

  [[nodiscard]] bool empty() const noexcept { return queue_.empty(); }

 private:
  std::queue<Mission> queue_{};
};

}  // namespace amr

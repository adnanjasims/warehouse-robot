#pragma once

#include <iostream>
#include <mutex>
#include <string_view>

namespace amr {

enum class LogLevel { kError = 0, kWarn = 1, kInfo = 2, kDebug = 3 };

inline LogLevel& globalLogLevel() noexcept {
  static LogLevel level = LogLevel::kInfo;
  return level;
}

inline void setLogLevel(LogLevel level) noexcept { globalLogLevel() = level; }

inline void log(LogLevel level, std::string_view message) {
  if (static_cast<int>(level) > static_cast<int>(globalLogLevel())) {
    return;
  }
  static std::mutex mutex;
  const std::lock_guard<std::mutex> lock(mutex);
  const char* tag = "INFO";
  switch (level) {
    case LogLevel::kError:
      tag = "ERROR";
      break;
    case LogLevel::kWarn:
      tag = "WARN";
      break;
    case LogLevel::kInfo:
      tag = "INFO";
      break;
    case LogLevel::kDebug:
      tag = "DEBUG";
      break;
  }
  std::clog << '[' << tag << "] " << message << '\n';
}

}  // namespace amr

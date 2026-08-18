#pragma once

#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace amr {

/// Minimal `Result<T>` for recoverable runtime failures (I/O, out-of-map
/// queries). Setup errors still throw: invalid grid size is a programmer
/// contract violation, not a sensor glitch.
template <typename T>
class [[nodiscard]] Result {
 public:
  static Result ok(T value) { return Result(std::move(value), {}); }

  static Result fail(std::string error) {
    Result r;
    r.error_ = std::move(error);
    return r;
  }

  [[nodiscard]] bool hasValue() const noexcept { return value_.has_value(); }
  [[nodiscard]] explicit operator bool() const noexcept { return hasValue(); }

  [[nodiscard]] const T& value() const & {
    if (!value_) {
      throw std::runtime_error(error_.empty() ? "Result has no value" : error_);
    }
    return *value_;
  }

  [[nodiscard]] T& value() & {
    if (!value_) {
      throw std::runtime_error(error_.empty() ? "Result has no value" : error_);
    }
    return *value_;
  }

  [[nodiscard]] T value() && {
    if (!value_) {
      throw std::runtime_error(error_.empty() ? "Result has no value" : error_);
    }
    return std::move(*value_);
  }

  [[nodiscard]] const T& valueOr(const T& fallback) const {
    return value_ ? *value_ : fallback;
  }

  [[nodiscard]] const std::string& error() const noexcept { return error_; }

 private:
  Result() = default;
  Result(T value, std::string error)
      : value_(std::move(value)), error_(std::move(error)) {}

  std::optional<T> value_{};
  std::string error_{};
};

}  // namespace amr

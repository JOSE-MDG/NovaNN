/**
 * @file Device.hpp
 * @brief Shared device placement and restoration helpers for tests.
 */

#pragma once

#include <cstdint>
#include <string>

#include <ncore/core/device.h>
#include <ncore/rand/generator.h>

namespace tests::common {

/// @brief Restores the runtime device active before construction.
class ScopedCurrentDevice {
public:
  ScopedCurrentDevice() : id_{get_device_id()} {}
  ScopedCurrentDevice(const ScopedCurrentDevice &) = delete;
  ScopedCurrentDevice &operator=(const ScopedCurrentDevice &) = delete;

  ~ScopedCurrentDevice() {
    if (id_ >= 0) {
      (void)set_device(id_);
    }
  }

  /// @brief Device ordinal captured at construction.
  [[nodiscard]] int32_t id() const { return id_; }

private:
  int32_t id_;
};

/// @brief Builds an explicit GPU placement for ordinal @p id.
inline Device_ gpuAt(int32_t id) {
  return Device_{
      .tag = DeviceGPU,
      .id = id,
      .repr = nullptr,
  };
}

/// @brief Canonical repr string for a GPU ordinal under the active backend.
inline std::string gpuReprForId(int32_t id) {
  if (id < 0) {
    return "'null'";
  }
#ifdef NOVA_HAS_HIP
  return "'hip:" + std::to_string(id) + "'";
#elifdef NOVA_HAS_CUDA
  return "'cuda:" + std::to_string(id) + "'";
#else
  return "'null'";
#endif
}

/// @brief Returns a process-default generator lease when leaving scope.
struct ScopedDefaultLease {
  DefaultGeneratorLease lease{};

  ScopedDefaultLease() = default;
  ScopedDefaultLease(const ScopedDefaultLease &) = delete;
  ScopedDefaultLease &operator=(const ScopedDefaultLease &) = delete;

  ~ScopedDefaultLease() { (void)default_generator_return(&lease); }
};

} // namespace tests::common

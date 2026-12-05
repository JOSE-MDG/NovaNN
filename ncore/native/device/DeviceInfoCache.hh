/**
 * @file DeviceInfoCache.hh
 * @brief Per-ordinal cache for GPU property and attribute structs.
 *
 * @details
 * Both GPU backends keep one instance per property type. Values are
 * stored under the ordinal that produced them, so inspecting device 1
 * never returns device 0's limits. A mutex guards the vector and each
 * accessor copies its value, so callers hold no reference across calls.
 *
 * @see DetectCudaDeviceInfo.cpp  CUDA consumer.
 * @see DetectHipDeviceInfo.cpp   HIP consumer.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <vector>

/**
 * @class DeviceInfoCache
 * @brief One cached value per GPU ordinal.
 *
 * @tparam Props  Property struct returned by the backend query.
 */
template <typename Props> class DeviceInfoCache {
public:
  /**
   * @brief Return the cached value for an ordinal, if present.
   *
   * @param[in] device_id  Ordinal to look up.
   * @return Copy of the cached value, or an empty optional.
   */
  std::optional<Props> get(int32_t device_id) const {
    if (device_id < 0) {
      return std::nullopt;
    }
    const std::scoped_lock lock(mutex_);
    const size_t index = static_cast<size_t>(device_id);
    if (index >= entries_.size()) {
      return std::nullopt;
    }
    return entries_[index];
  }

  /**
   * @brief Store a value under an ordinal.
   *
   * @param[in] device_id  Ordinal that produced @p value.
   * @param[in] value      Value to cache.
   */
  void store(int32_t device_id, const Props &value) {
    if (device_id < 0) {
      return;
    }
    const std::scoped_lock lock(mutex_);
    const size_t index = static_cast<size_t>(device_id);
    if (index >= entries_.size()) {
      entries_.resize(index + 1);
    }
    entries_[index] = value;
  }

private:
  mutable std::mutex mutex_;                  ///< Guards @ref entries_.
  std::vector<std::optional<Props>> entries_; ///< One slot per ordinal.
};

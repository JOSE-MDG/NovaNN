/**
 * @file PoolStats.hpp
 * @brief Pool statistics probe shared by the device-pool suites.
 */

#pragma once

#include <gtest/gtest.h>

#include <cstdint>

#include <ncore/core/status.h>
#include <ncore/memory/ffi.hpp>

#include <tests/common/Status.hpp>
#include <tests/memory/DeviceBuffer.hpp>

#if defined(NOVA_HAS_CUDA) || defined(NOVA_HAS_HIP)

namespace tests::memory {

/// @brief Reads the pool statistics of the device this build reserves on.
inline novaStatus_t getPoolStats(int32_t device_id,
                                 DeviceMemoryPoolStats *stats) {
  return devicePoolStats(kTestDeviceBackend, device_id, stats);
}

} // namespace tests::memory

/// @brief Skips when the device lacks native pools, otherwise requires stats.
#define NOVA_TEST_REQUIRE_NATIVE_POOL(device_id, stats)                        \
  do {                                                                         \
    const novaStatus_t poolStatus_ =                                           \
        tests::memory::getPoolStats((device_id), (stats));                     \
    if (poolStatus_.err == novaMemoryPoolsNotNativelySupported) {              \
      GTEST_SKIP() << "Current device does not support native memory pools";   \
    }                                                                          \
    ASSERT_EQ(poolStatus_.err, novaSuccess)                                    \
        << tests::common::messageOf(poolStatus_);                              \
    ASSERT_TRUE((stats)->native_pool_supported);                               \
  } while (0)

#endif // NOVA_HAS_CUDA || NOVA_HAS_HIP

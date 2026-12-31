/**
 * @file MemoryPoolTerminal_test.cpp
 * @brief A destroyed device pool rejects later operations.
 */

#include <gtest/gtest.h>

#include <cstdint>

#include <ncore/core/status.h>
#include <ncore/memory/ffi.hpp>

#include <tests/common/Gpu.hpp>
#include <tests/common/Status.hpp>
#include <tests/memory/DeviceBuffer.hpp>
#include <tests/memory/PoolStats.hpp>

#if defined(NOVA_HAS_CUDA) || defined(NOVA_HAS_HIP)

using tests::common::expectError;
using tests::common::expectOk;
using tests::common::messageOf;
using tests::memory::getPoolStats;
using tests::memory::kTestDeviceBackend;
using tests::memory::ScopedDeviceBuffer;

TEST(MemoryPoolTerminal, DestroyedPoolRejectsSubsequentOperations) {
  NOVA_TEST_REQUIRE_GPU();

  ScopedDeviceBuffer buffer;
  novaStatus_t status = buffer.reserve(256);
  expectOk(status, "reserve");
  ASSERT_NE(buffer.get().ptr, nullptr);

  // The reservation lands on the active device, so destroy that pool.
  const int32_t deviceId = buffer.deviceId();

  DeviceMemoryPoolStats stats{};
  NOVA_TEST_REQUIRE_NATIVE_POOL(deviceId, &stats);

  status = devicePoolDestroy(kTestDeviceBackend, deviceId);
  EXPECT_EQ(status.err, novaResourceBusy) << messageOf(status);

  status = buffer.release();
  expectOk(status, "release");
  EXPECT_EQ(buffer.get().ptr, nullptr);

  status = devicePoolDestroy(kTestDeviceBackend, deviceId);
  expectOk(status, "destroy");

  DeviceMemoryPoolStats afterDestroy{};
  status = getPoolStats(deviceId, &afterDestroy);
  expectError(status, novaInvalidResourceHandle, "stats after destroy");

  status = devicePoolSetReleaseThreshold(kTestDeviceBackend, deviceId, 4096);
  expectError(status, novaInvalidResourceHandle, "threshold after destroy");

  status = deviceEmptyCache(kTestDeviceBackend, deviceId, 0);
  expectError(status, novaInvalidResourceHandle, "empty cache after destroy");

  status = devicePoolDestroy(kTestDeviceBackend, deviceId);
  expectError(status, novaInvalidResourceHandle, "repeat destroy");

  deviceBuffer_t afterDestroyBuffer{};
  int32_t afterDestroyDeviceId = -1;
  status = deviceReserve(64, &afterDestroyBuffer, false, kTestDeviceBackend, -1,
                         &afterDestroyDeviceId);
  expectError(status, novaInvalidResourceHandle, "reserve after destroy");
  EXPECT_EQ(afterDestroyBuffer.ptr, nullptr);
}

#endif // NOVA_HAS_CUDA || NOVA_HAS_HIP

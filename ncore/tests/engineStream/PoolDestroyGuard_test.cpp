/**
 * @file PoolDestroyGuard_test.cpp
 * @brief The device pool rejects destroy while a live allocation exists.
 */

#include <gtest/gtest.h>

#include <cstddef>

#include <ncore/memory/ffi.hpp>
#include <tests/common/Gpu.hpp>
#include <tests/common/Status.hpp>
#include <tests/gpu/Stream.hpp>
#include <tests/memory/DeviceBuffer.hpp>
#include <tests/memory/PoolStats.hpp>

#if defined(NOVA_HAS_CUDA) || defined(NOVA_HAS_HIP)

using tests::common::expectOk;
using tests::common::messageOf;
using tests::gpu::kRuntimeSuccess;
using tests::gpu::runtimeDeviceSynchronize;
using tests::gpu::runtimeGetDevice;
using tests::memory::getPoolStats;
using tests::memory::kTestDeviceBackend;
using tests::memory::ScopedDeviceBuffer;

TEST(PoolDestroyGuard, PendingAllocationRejected) {
  NOVA_TEST_REQUIRE_GPU();

  int deviceId = -1;
  ASSERT_EQ(runtimeGetDevice(&deviceId), kRuntimeSuccess);

  DeviceMemoryPoolStats stats{};
  NOVA_TEST_REQUIRE_NATIVE_POOL(deviceId, &stats);

  constexpr size_t kBytes = 4096;
  ScopedDeviceBuffer buffer;
  novaStatus_t status = buffer.reserve(kBytes);
  expectOk(status, "reserve");
  ASSERT_EQ(buffer.deviceId(), deviceId);
  ASSERT_NE(buffer.get().ptr, nullptr);

  // The allocation runs on the engine stream. Drain before checking the pool.
  ASSERT_EQ(runtimeDeviceSynchronize(), kRuntimeSuccess);

  const novaStatus_t destroyStatus =
      devicePoolDestroy(kTestDeviceBackend, deviceId);
  EXPECT_EQ(destroyStatus.err, novaResourceBusy) << messageOf(destroyStatus);

  status = buffer.release();
  expectOk(status, "release");

  // The free is queued on the engine stream. The pool reports idle after drain.
  ASSERT_EQ(runtimeDeviceSynchronize(), kRuntimeSuccess);

  DeviceMemoryPoolStats after{};
  status = getPoolStats(deviceId, &after);
  expectOk(status, "post-release stats");
  EXPECT_EQ(after.used_current, 0U);
}

#endif // NOVA_HAS_CUDA || NOVA_HAS_HIP

/**
 * @file MultiGpuEngineStream_test.cpp
 * @brief Pins that every GPU ordinal owns a distinct engine stream.
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include <ncore/core/device.h>
#include <ncore/core/status.h>

#include <tests/common/Device.hpp>
#include <tests/common/Gpu.hpp>
#include <tests/common/Status.hpp>

#if defined(NOVA_HAS_CUDA) || defined(NOVA_HAS_HIP)

#include <ncore/memory/ffi.hpp>
#include <tests/gpu/Stream.hpp>

namespace {

using tests::common::ScopedCurrentDevice;
using tests::gpu::RuntimeStream;

} // namespace

TEST(MultiGpuEngineStream, DistinctStreamPerDevice) {
  if (get_device_count() < 2) {
    GTEST_SKIP() << "requires 2 GPUs";
  }
  ScopedCurrentDevice restore;

  const int32_t deviceCount = get_device_count();
  ASSERT_GE(deviceCount, 2);

  std::vector<RuntimeStream> streams(static_cast<size_t>(deviceCount));
  for (int32_t id = 0; id < deviceCount; ++id) {
    const novaStatus_t status =
        deviceEngineStream(id, reinterpret_cast<void **>(&streams[id]));
    ASSERT_EQ(status.err, novaSuccess) << tests::common::messageOf(status);
    ASSERT_NE(streams[id], nullptr) << "engine stream null for device " << id;
  }

  for (int32_t i = 0; i < deviceCount; ++i) {
    for (int32_t j = i + 1; j < deviceCount; ++j) {
      EXPECT_NE(streams[i], streams[j])
          << "devices " << i << " and " << j << " share the same engine stream";
    }
  }
}

TEST(MultiGpuEngineStream, StreamIsPersistentPerDevice) {
  if (get_device_count() < 2) {
    GTEST_SKIP() << "requires 2 GPUs";
  }
  ScopedCurrentDevice restore;

  RuntimeStream stream0a{}, stream0b{}, stream1a{};
  ASSERT_EQ(deviceEngineStream(0, reinterpret_cast<void **>(&stream0a)).err,
            novaSuccess);
  ASSERT_EQ(deviceEngineStream(0, reinterpret_cast<void **>(&stream0b)).err,
            novaSuccess);
  ASSERT_EQ(deviceEngineStream(1, reinterpret_cast<void **>(&stream1a)).err,
            novaSuccess);

  EXPECT_EQ(stream0a, stream0b)
      << "engine stream for device 0 is not persistent across calls";
  EXPECT_NE(stream0a, stream1a)
      << "devices 0 and 1 share the same engine stream";
}

TEST(MultiGpuEngineStream, CurrentMatchesActiveDevice) {
  if (get_device_count() < 2) {
    GTEST_SKIP() << "requires 2 GPUs";
  }
  ScopedCurrentDevice restore;

  const int32_t deviceCount = get_device_count();
  for (int32_t id = 0; id < deviceCount; ++id) {
    ASSERT_EQ(set_device(id).err, novaSuccess)
        << "set_device(" << id << ") failed";

    RuntimeStream currentStream{};
    ASSERT_EQ(
        deviceEngineStream(-1, reinterpret_cast<void **>(&currentStream)).err,
        novaSuccess);

    RuntimeStream expectedStream{};
    ASSERT_EQ(
        deviceEngineStream(id, reinterpret_cast<void **>(&expectedStream)).err,
        novaSuccess);

    EXPECT_EQ(currentStream, expectedStream)
        << "current() did not return the engine stream of device " << id;
  }
}

TEST(MultiGpuEngineStream, DrainPerDeviceSucceeds) {
  if (get_device_count() < 2) {
    GTEST_SKIP() << "requires 2 GPUs";
  }
  ScopedCurrentDevice restore;

  const int32_t deviceCount = get_device_count();
  for (int32_t id = 0; id < deviceCount; ++id) {
    EXPECT_EQ(deviceEngineStreamDrain(id).err, novaSuccess)
        << "drain failed for device " << id;
  }
}

#endif // NOVA_HAS_CUDA || NOVA_HAS_HIP

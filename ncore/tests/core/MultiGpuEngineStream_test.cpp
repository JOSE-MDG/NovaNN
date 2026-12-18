/**
 * @file MultiGpuEngineStream_test.cpp
 * @brief Pins that every GPU ordinal owns a distinct engine stream.
 *
 * @details
 * The engine stream is the single non-blocking stream reused by every
 * allocation, transfer, and kernel launch on a device.  Two different
 * ordinals must never share the same stream handle, or cross-device
 * ordering would break.  These tests pin the per-ordinal stream identity
 * required by pool and engine-stream state indexed by ordinal
 * and by the AGENTS.md stream contract.
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include <ncore/core/device.h>
#include <ncore/core/status.h>

#include <tests/common/Gpu.hpp>

#if defined(NOVA_HAS_CUDA) || defined(NOVA_HAS_HIP)

#include <ncore/headeronly/stream_types.h>
#include <ncore/memory/ffi.hpp>

#if defined(NOVA_HAS_CUDA)
using StreamType = cudaStream_t;
#elifdef NOVA_HAS_HIP
using StreamType = hipStream_t;
#endif

namespace {

struct CurrentDeviceRestorer {
  int32_t id{get_device_id()};

  ~CurrentDeviceRestorer() {
    if (id >= 0) {
      (void)set_device(id);
    }
  }
};

} // namespace

TEST(MultiGpuEngineStream, DistinctStreamPerDevice) {
  if (get_device_count() < 2) {
    GTEST_SKIP() << "requires 2 GPUs";
  }
  CurrentDeviceRestorer restore;

  const int32_t deviceCount = get_device_count();
  ASSERT_GE(deviceCount, 2);

  std::vector<StreamType> streams(deviceCount);
  for (int32_t id = 0; id < deviceCount; ++id) {
    const novaStatus_t status =
        deviceEngineStream(id, reinterpret_cast<void **>(&streams[id]));
    ASSERT_EQ(status.err, novaSuccess) << status.message;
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
  CurrentDeviceRestorer restore;

  StreamType stream0a, stream0b, stream1a;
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
  CurrentDeviceRestorer restore;

  const int32_t deviceCount = get_device_count();
  for (int32_t id = 0; id < deviceCount; ++id) {
    ASSERT_EQ(set_device(id).err, novaSuccess)
        << "set_device(" << id << ") failed";

    StreamType currentStream;
    ASSERT_EQ(
        deviceEngineStream(-1, reinterpret_cast<void **>(&currentStream)).err,
        novaSuccess);

    StreamType expectedStream;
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
  CurrentDeviceRestorer restore;

  const int32_t deviceCount = get_device_count();
  for (int32_t id = 0; id < deviceCount; ++id) {
    EXPECT_EQ(deviceEngineStreamDrain(id).err, novaSuccess)
        << "drain failed for device " << id;
  }
}

#endif // NOVA_HAS_CUDA || NOVA_HAS_HIP

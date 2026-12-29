/**
 * @file DeviceDetection_test.cpp
 * @brief GPU backend detection and its cached runtime probes.
 *
 * A backend that was not compiled in reports false without touching the
 * runtime. A compiled-in probe depends on the machine's hardware and skips
 * when no device answers.
 */

#include <gtest/gtest.h>

#include <ncore/core/device.h>

#ifdef NOVA_HAS_CUDA
/// @brief A visible CUDA device makes the cached probe report available.
TEST(DeviceDetection, CudaDetectionWorks) {
  if (get_device_count() <= 0) {
    GTEST_SKIP() << "No CUDA device visible to this runner";
  }
  EXPECT_TRUE(is_cuda_available());
}

/// @brief HIP stays unavailable in a CUDA-only build.
TEST(DeviceDetection, HipUnavailableInCudaOnlyBuild) {
  EXPECT_FALSE(is_hip_available());
}
#elifdef NOVA_HAS_HIP
/// @brief CUDA stays unavailable in a HIP-only build.
TEST(DeviceDetection, CudaUnavailableInHipOnlyBuild) {
  EXPECT_FALSE(is_cuda_available());
}

/// @brief A visible HIP device makes the cached probe report available.
TEST(DeviceDetection, HipDetectionWorks) {
  if (get_device_count() <= 0) {
    GTEST_SKIP() << "No HIP device visible to this runner";
  }
  EXPECT_TRUE(is_hip_available());
}
#elif !defined(NOVA_HAS_CUDA) && !defined(NOVA_HAS_HIP)
/// @brief CUDA reports unavailable without compiled GPU backends.
TEST(DeviceDetection, CudaUnavailableWithoutBackends) {
  EXPECT_FALSE(is_cuda_available());
}

/// @brief HIP reports unavailable without compiled GPU backends.
TEST(DeviceDetection, HipUnavailableWithoutBackends) {
  EXPECT_FALSE(is_hip_available());
}
#endif

/**
 * @file RngDefaults_test.cpp
 * @brief Process-default fills advance the shared stream.
 */

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <vector>

#include <ncore/core/device.h>
#include <ncore/core/dtype.h>
#include <ncore/core/status.h>
#include <ncore/headeronly/wrappers/tensor.hh>
#include <ncore/rand/generator.h>

#include <tests/common/Gpu.hpp>
#include <tests/common/Status.hpp>
#include <tests/tensor/TensorUtils.hpp>

namespace {

using ncore::wrappers::TensorCXX;
using tests::common::expectError;
using tests::common::expectOk;
using tests::common::messageOf;
using tests::tensor::expectBytesDiffer;
using tests::tensor::expectBytesEqual;

TEST(RngDefaults, CpuDefaultFillAdvancesTheSharedStream) {
  constexpr size_t kN = 8;
  constexpr uint64_t kSeed = 77;

  expectOk(manual_seed(kSeed), "seed");

  Generator_ ref{};
  expectOk(generator_init(&ref, RngEngine::Xoshiro256, kDeviceCPU, kSeed, 0),
           "ref init");
  std::array<uint32_t, kN * 2> refWhole{};
  expectOk(generator_fill_u32(&ref, refWhole.data(), refWhole.size()),
           "ref fill");

  std::array<uint32_t, kN> first{};
  expectOk(default_fill_u32(kDeviceCPU, first.data(), kN),
           "first default fill");
  expectBytesEqual(first.data(), refWhole.data(), sizeof(first),
                   "first default draw matches a fresh seeded handle");

  std::array<uint32_t, kN> second{};
  expectOk(default_fill_u32(kDeviceCPU, second.data(), kN),
           "second default fill");
  expectBytesEqual(second.data(), refWhole.data() + kN, sizeof(second),
                   "second default draw continues the stream");
  expectBytesDiffer(first.data(), second.data(), sizeof(first),
                    "successive default fills must be disjoint");
}

TEST(RngDefaults, DefaultGeneratorSnapshotsStayFrozen) {
  constexpr size_t kN = 4;
  constexpr uint64_t kSeed = 91;

  expectOk(manual_seed(kSeed), "seed");

  Generator_ a{};
  Generator_ b{};
  expectOk(default_generator(kDeviceCPU, &a), "copy a");
  expectOk(default_generator(kDeviceCPU, &b), "copy b");

  std::array<uint32_t, kN> fa{};
  std::array<uint32_t, kN> fb{};
  expectOk(generator_fill_u32(&a, fa.data(), kN), "fill a");
  expectOk(generator_fill_u32(&b, fb.data(), kN), "fill b");
  expectBytesEqual(fa.data(), fb.data(), sizeof(fa),
                   "snapshots must stay reproducible");
}

TEST(RngDefaults, DefaultFillGuardsPlacementAndEmptyDemands) {
  std::array<uint32_t, 4> unused{};

  const novaStatus_t meta =
      default_fill_u32(kDeviceMeta, unused.data(), unused.size());
  expectError(meta, novaInvalidDevice, "meta default fill");

  const novaStatus_t unknown =
      default_fill_u32(Device_{static_cast<DeviceTag>(77), -1, nullptr},
                       unused.data(), unused.size());
  expectError(unknown, novaInvalidDevice, "unknown default fill");

  const novaStatus_t empty = default_fill_u32(kDeviceCPU, nullptr, 0);
  expectOk(empty, "zero demand is inert");
}

TEST(RngDefaults, GpuDefaultFillAdvancesTheSharedStream) {
  NOVA_TEST_REQUIRE_GPU();
  constexpr size_t kN = 8;
  constexpr uint64_t kSeed = 88;

  expectOk(manual_seed(kSeed), "seed");

  Generator_ ref{};
  expectOk(generator_init(&ref, RngEngine::Philox4x32, kDeviceCPU, kSeed, 0),
           "ref init");
  std::array<uint32_t, kN * 2> refWhole{};
  expectOk(generator_fill_u32(&ref, refWhole.data(), refWhole.size()),
           "ref fill");

  const std::vector<size_t> shape{kN};
  novaStatus_t st{};
  TensorCXX dev(shape, kUnSigned32, kDeviceGPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  TensorCXX home(shape, kUnSigned32, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);

  uint32_t *devPtr = dev.mutableCTensor().data.u32;

  expectOk(default_fill_u32(kDeviceGPU, devPtr, kN), "first default fill");
  {
    Tensor devTen = dev.mutableCTensor();
    Tensor homeTen = home.mutableCTensor();
    expectOk(transf_tensor_from_device(&devTen, &homeTen, false),
             "fetch first");
    expectBytesEqual(homeTen.data.u32, refWhole.data(), kN * sizeof(uint32_t),
                     "first device draw reproduces the host reference");
  }

  expectOk(default_fill_u32(kDeviceGPU, devPtr, kN), "second default fill");
  {
    Tensor devTen = dev.mutableCTensor();
    Tensor homeTen = home.mutableCTensor();
    expectOk(transf_tensor_from_device(&devTen, &homeTen, false),
             "fetch second");
    expectBytesEqual(homeTen.data.u32, refWhole.data() + kN,
                     kN * sizeof(uint32_t),
                     "second device draw continues the stream");
  }
}

} // namespace

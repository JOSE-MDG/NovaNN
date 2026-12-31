/**
 * @file RngLease_test.cpp
 * @brief Exclusive leases over the process default generators.
 */

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <ncore/core/device.h>
#include <ncore/core/status.h>
#include <ncore/rand/generator.h>

#include <tests/common/Device.hpp>
#include <tests/common/Gpu.hpp>
#include <tests/common/Status.hpp>
#include <tests/tensor/TensorUtils.hpp>

namespace {

using tests::common::expectError;
using tests::common::expectOk;
using tests::common::ScopedDefaultLease;
using tests::tensor::expectBytesDiffer;
using tests::tensor::expectBytesEqual;

constexpr size_t kN = 8;
constexpr uint64_t kSeed = 77;

TEST(RngLease, CpuLeaseHandsOutTheLiveDefault) {
  DefaultGeneratorLease lease{};
  expectOk(default_generator_lease(kDeviceCPU, &lease), "lease");
  ASSERT_NE(lease.gen, nullptr);
  EXPECT_EQ(lease.device, kDeviceCPU);

  expectOk(default_generator_return(&lease), "return");
  EXPECT_EQ(lease.gen, nullptr) << "a returned lease must drop the default";
}

TEST(RngLease, DrawsThroughTheLeaseAdvanceTheSharedDefault) {
  expectOk(manual_seed(kSeed), "seed");

  Generator_ ref{};
  expectOk(generator_init(&ref, RngEngine::Xoshiro256, kDeviceCPU, kSeed, 0),
           "ref init");
  std::vector<uint32_t> refWhole(kN * 3);
  expectOk(generator_fill_u32(&ref, refWhole.data(), refWhole.size()),
           "ref fill");

  std::vector<uint32_t> leased(kN);
  {
    ScopedDefaultLease hold;
    expectOk(default_generator_lease(kDeviceCPU, &hold.lease), "lease");
    ASSERT_NE(hold.lease.gen, nullptr);
    expectOk(generator_fill_u32(hold.lease.gen, leased.data(), kN),
             "leased fill");
  }
  expectBytesEqual(leased.data(), refWhole.data(), kN * sizeof(uint32_t),
                   "a leased draw consumes the shared default stream");

  std::vector<uint32_t> shared(kN);
  expectOk(default_fill_u32(kDeviceCPU, shared.data(), kN), "default fill");
  expectBytesEqual(shared.data(), refWhole.data() + kN, kN * sizeof(uint32_t),
                   "the default must continue after the lease");
  expectBytesDiffer(leased.data(), shared.data(), kN * sizeof(uint32_t),
                    "successive draws must be disjoint");

  std::vector<uint32_t> again(kN);
  {
    ScopedDefaultLease hold;
    expectOk(default_generator_lease(kDeviceCPU, &hold.lease), "second lease");
    ASSERT_NE(hold.lease.gen, nullptr);
    expectOk(generator_fill_u32(hold.lease.gen, again.data(), kN),
             "second leased fill");
  }
  expectBytesEqual(again.data(), refWhole.data() + 2 * kN,
                   kN * sizeof(uint32_t),
                   "the second lease resumes the shared stream");
}

TEST(RngLease, LeaseSpansMultiStepFillsOfBothWidths) {
  expectOk(manual_seed(kSeed), "seed");

  constexpr size_t kHead = 5;
  constexpr size_t kMid = 9;
  constexpr size_t kLast = 3;

  Generator_ ref{};
  expectOk(generator_init(&ref, RngEngine::Xoshiro256, kDeviceCPU, kSeed, 0),
           "ref init");
  std::array<uint32_t, kHead> refHead{};
  std::array<uint64_t, kMid> refMid{};
  std::array<uint32_t, kLast> refLast{};
  std::array<uint32_t, kN> refTail{};
  expectOk(generator_fill_u32(&ref, refHead.data(), kHead), "ref u32");
  expectOk(generator_fill_u64(&ref, refMid.data(), kMid), "ref u64");
  expectOk(generator_fill_u32(&ref, refLast.data(), kLast), "ref u32 again");
  expectOk(generator_fill_u32(&ref, refTail.data(), kN), "ref u32 tail");

  std::array<uint32_t, kHead> leasedHead{};
  std::array<uint64_t, kMid> leasedMid{};
  std::array<uint32_t, kLast> leasedLast{};
  {
    ScopedDefaultLease hold;
    expectOk(default_generator_lease(kDeviceCPU, &hold.lease), "lease");
    ASSERT_NE(hold.lease.gen, nullptr);
    expectOk(generator_fill_u32(hold.lease.gen, leasedHead.data(), kHead),
             "leased u32");
    expectOk(generator_fill_u64(hold.lease.gen, leasedMid.data(), kMid),
             "leased u64");
    expectOk(generator_fill_u32(hold.lease.gen, leasedLast.data(), kLast),
             "leased u32 again");
  }

  std::array<uint32_t, kN> tail{};
  expectOk(default_fill_u32(kDeviceCPU, tail.data(), kN), "default fill");

  expectBytesEqual(leasedHead.data(), refHead.data(), sizeof(refHead),
                   "leased head");
  expectBytesEqual(leasedMid.data(), refMid.data(), sizeof(refMid),
                   "leased u64 continues the u32 head");
  expectBytesEqual(leasedLast.data(), refLast.data(), sizeof(refLast),
                   "leased u32 sees the parked half lane");
  expectBytesEqual(tail.data(), refTail.data(), sizeof(tail),
                   "default resumes where the lease stopped");
}

TEST(RngLease, LeaseRejectsNullSlotAndUnknownPlacements) {
  EXPECT_EQ(default_generator_lease(kDeviceCPU, nullptr).err,
            novaInvalidPointer);

  Generator_ scratch{};
  DefaultGeneratorLease lease{};
  lease.gen = &scratch;
  lease.device = kDeviceMeta;

  const novaStatus_t meta = default_generator_lease(kDeviceMeta, &lease);
  expectError(meta, novaInvalidDevice, "meta lease");
  const novaStatus_t unknown = default_generator_lease(
      Device_{static_cast<DeviceTag>(77), -1, nullptr}, &lease);
  expectError(unknown, novaInvalidDevice, "unknown placement");
  EXPECT_EQ(lease.gen, &scratch) << "a rejected lease must stay untouched";
  EXPECT_EQ(lease.device, kDeviceMeta)
      << "a rejected lease must stay untouched";
}

TEST(RngLease, ReturnWithoutAHoldIsInert) {
  DefaultGeneratorLease lease{};
  expectOk(default_generator_return(&lease), "no-op return");
  EXPECT_EQ(lease.gen, nullptr);

  EXPECT_EQ(default_generator_return(nullptr).err, novaInvalidPointer);
}

TEST(RngLease, GpuLeaseUsesExplicitOrdinal) {
  NOVA_TEST_REQUIRE_GPU();
  const Device_ gpu0{
      .tag = DeviceGPU,
      .id = 0,
      .repr = nullptr,
  };
  ScopedDefaultLease hold;
  expectOk(default_generator_lease(gpu0, &hold.lease), "lease");
  ASSERT_NE(hold.lease.gen, nullptr);
  EXPECT_TRUE(device_equal(hold.lease.device, gpu0));
  EXPECT_EQ(hold.lease.gen->device.id, 0);

  expectOk(default_generator_return(&hold.lease), "return");
  EXPECT_EQ(hold.lease.gen, nullptr);
}

} // namespace

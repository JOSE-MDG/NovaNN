/**
 * @file RngGenerator_test.cpp
 * @brief Tests for the generator wrapper: determinism, snapshots, clone,
 *        byte and lane mappings, placement parity, and failure surfacing.
 */

#include <gtest/gtest.h>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <thread>
#include <utility>
#include <vector>

#include <ncore/core/device.h>
#include <ncore/core/dtype.h>
#include <ncore/core/status.h>
#include <ncore/headeronly/wrappers/generator.hh>
#include <ncore/headeronly/wrappers/tensor.hh>
#include <ncore/tensor.h>

#include <tests/common/Gpu.hpp>
#include <tests/common/Status.hpp>
#include <tests/tensor/DeviceMirror.hpp>
#include <tests/tensor/TensorUtils.hpp>

namespace {

using ncore::wrappers::GeneratorCXX;
using ncore::wrappers::TensorCXX;
using tests::common::expectError;
using tests::common::expectOk;
using tests::common::messageOf;
using tests::tensor::DeviceMirror;
using tests::tensor::expectBytesDiffer;
using tests::tensor::expectBytesEqual;

constexpr uint64_t kSeed = 123;
constexpr uint64_t kSub = 7;
constexpr uint64_t kSubDev = 11;

/// @brief One CPU Philox handle for the host side checks.
GeneratorCXX hostGen(uint64_t seed, uint64_t subsequence) {
  return GeneratorCXX(RngEngine::Philox4x32, kDeviceCPU, seed, subsequence);
}

TEST(RngGenerator, SameInputsProduceSameBits) {
  constexpr size_t kN = 256;
  GeneratorCXX a = hostGen(kSeed, kSub);
  GeneratorCXX b = hostGen(kSeed, kSub);
  std::array<uint32_t, kN> x{};
  std::array<uint32_t, kN> y{};
  expectOk(a.fillU32(x.data(), kN), "a fill");
  expectOk(b.fillU32(y.data(), kN), "b fill");
  expectBytesEqual(x.data(), y.data(), sizeof(x), "seeded handles match");
}

TEST(RngGenerator, MoveTransfersStreamAndInvalidatesSource) {
  constexpr size_t kPrefix = 4;
  constexpr size_t kNext = 4;
  GeneratorCXX source = hostGen(kSeed, kSub);
  std::array<uint32_t, kPrefix> prefix{};
  expectOk(source.fillU32(prefix.data(), kPrefix), "source prefix");

  GeneratorCXX reference = hostGen(kSeed, kSub);
  std::array<uint32_t, kPrefix> discard{};
  expectOk(reference.fillU32(discard.data(), kPrefix), "reference prefix");
  std::array<uint32_t, kNext> expected{};
  expectOk(reference.fillU32(expected.data(), kNext), "reference next");

  GeneratorCXX moved(std::move(source));
  expectError(source.fillU32(discard.data(), kPrefix), novaInvalidHandle,
              "moved-from constructor source");

  std::array<uint32_t, kNext> actual{};
  expectOk(moved.fillU32(actual.data(), kNext), "moved constructor fill");
  expectBytesEqual(actual.data(), expected.data(), sizeof(actual),
                   "moved stream continues");

  std::array<uint32_t, kNext> expectedAfter{};
  expectOk(reference.fillU32(expectedAfter.data(), kNext),
           "reference after move");
  GeneratorCXX target = hostGen(kSeed, kSub + 1);
  target = std::move(moved);
  expectError(moved.fillU32(actual.data(), kNext), novaInvalidHandle,
              "moved-from assignment source");
  expectOk(target.fillU32(actual.data(), kNext), "moved assignment fill");
  expectBytesEqual(actual.data(), expectedAfter.data(), sizeof(actual),
                   "move-assigned stream continues");
}

TEST(RngGenerator, DistinctSubsequencesDrawIndependently) {
  constexpr size_t kN = 256;
  GeneratorCXX a = hostGen(kSeed, 3);
  GeneratorCXX b = hostGen(kSeed, 4);
  std::array<uint32_t, kN> x{};
  std::array<uint32_t, kN> y{};
  expectOk(a.fillU32(x.data(), kN), "a fill");
  expectOk(b.fillU32(y.data(), kN), "b fill");
  expectBytesDiffer(x.data(), y.data(), sizeof(x), "subsequences differ");
}

TEST(RngGenerator, ByteFillMapsLanesLittleEndFirst) {
  constexpr size_t kLanes = 2;
  constexpr size_t kTail = 3;
  constexpr size_t kBytes = (kLanes * 4) + kTail;

  std::array<uint32_t, kLanes> lanes{};
  uint32_t tailLane = 0;
  GeneratorCXX laneStream = hostGen(kSeed, kSub);
  expectOk(laneStream.fillU32(lanes.data(), kLanes), "lane fill");
  expectOk(laneStream.fillU32(&tailLane, 1), "tail lane fill");

  std::array<uint8_t, kBytes> bytes{};
  GeneratorCXX byteStream = hostGen(kSeed, kSub);
  expectOk(byteStream.fillBytes(bytes.data(), kBytes), "byte fill");

  expectBytesEqual(bytes.data(), lanes.data(), kLanes * 4, "lane bytes");
  for (size_t i = 0; i < kTail; ++i) {
    EXPECT_EQ(bytes[(kLanes * 4) + i],
              static_cast<uint8_t>(tailLane >> (8 * i)))
        << "tail byte " << i;
  }
}

TEST(RngGenerator, ByteFillAcceptsUnalignedDestination) {
  constexpr size_t kBytes = 11;
  constexpr uint8_t kGuard = 0xA5;

  alignas(4) std::array<uint8_t, kBytes + 1> aligned{};
  alignas(4) std::array<uint8_t, kBytes + 2> storage{};
  uint8_t *unaligned = storage.data() + 1;
  aligned[kBytes] = kGuard;
  storage[kBytes + 1] = kGuard;

  GeneratorCXX alignedStream = hostGen(kSeed, kSub);
  expectOk(alignedStream.fillBytes(aligned.data(), kBytes),
           "aligned byte fill");

  GeneratorCXX unalignedStream = hostGen(kSeed, kSub);
  expectOk(unalignedStream.fillBytes(unaligned, kBytes), "unaligned byte fill");

  expectBytesEqual(aligned.data(), unaligned, kBytes, "aligned vs unaligned");
  EXPECT_EQ(aligned[kBytes], kGuard);
  EXPECT_EQ(unaligned[kBytes], kGuard);

  // Tail-only demand leaves the staged vector empty but still peels a lane.
  std::array<uint8_t, 3> shortAligned{};
  std::array<uint8_t, 4> shortUnaligned{};
  GeneratorCXX shortAlignedStream = hostGen(kSeed, kSub);
  expectOk(shortAlignedStream.fillBytes(shortAligned.data(), 3),
           "short aligned fill");
  GeneratorCXX shortUnalignedStream = hostGen(kSeed, kSub);
  expectOk(shortUnalignedStream.fillBytes(shortUnaligned.data() + 1, 3),
           "short unaligned fill");
  expectBytesEqual(shortAligned.data(), shortUnaligned.data() + 1, 3,
                   "tail-only byte fill");
}

TEST(RngGenerator, ZeroDemandDoesNotAdvanceTheStream) {
  std::array<uint32_t, 8> fresh{};
  expectOk(hostGen(kSeed, kSub).fillU32(fresh.data(), fresh.size()),
           "fresh fill");

  GeneratorCXX advanced = hostGen(kSeed, kSub);
  expectOk(advanced.fillU32(nullptr, 0), "zero fill");

  std::array<uint32_t, 8> cont{};
  expectOk(advanced.fillU32(cont.data(), cont.size()), "continued fill");
  expectBytesEqual(fresh.data(), cont.data(), sizeof(fresh),
                   "zero demand advanced the stream");
}

TEST(RngGenerator, SnapshotRestoreReproducesBoundaryFills) {
  GeneratorCXX a = hostGen(kSeed, kSub + 1);

  std::array<uint32_t, 4> first{};
  expectOk(a.fillU32(first.data(), first.size()), "first fill");
  std::array<uint64_t, 7> snap{};
  expectOk(a.snapshot(snap.data()), "snapshot");
  std::array<uint32_t, 4> second{};
  expectOk(a.fillU32(second.data(), second.size()), "second fill");

  GeneratorCXX b = hostGen(kSeed, kSub + 1);
  std::array<uint32_t, 4> mirror{};
  expectOk(b.fillU32(mirror.data(), mirror.size()), "mirror fill");
  expectBytesEqual(first.data(), mirror.data(), sizeof(first), "prefix");
  expectOk(b.restore(snap.data()), "restore");
  std::array<uint32_t, 4> last{};
  expectOk(b.fillU32(last.data(), last.size()), "restored fill");
  expectBytesEqual(second.data(), last.data(), sizeof(second), "restored");
}

TEST(RngGenerator, CloneForksAndDiverges) {
  GeneratorCXX base = hostGen(kSeed, kSub + 2);
  std::array<uint32_t, 4> prefix{};
  expectOk(base.fillU32(prefix.data(), prefix.size()), "prefix fill");

  GeneratorCXX forked = base.clone();
  std::array<uint32_t, 4> baseNext{};
  std::array<uint32_t, 4> baseThird{};
  std::array<uint32_t, 4> forkNext{};
  expectOk(base.fillU32(baseNext.data(), baseNext.size()), "base next");
  expectOk(base.fillU32(baseThird.data(), baseThird.size()), "base third");
  expectOk(forked.fillU32(forkNext.data(), forkNext.size()), "fork next");

  expectBytesEqual(baseNext.data(), forkNext.data(), sizeof(baseNext),
                   "fork matches next draw");
  expectBytesDiffer(baseThird.data(), forkNext.data(), sizeof(baseThird),
                    "fork diverges after one draw");
}

TEST(RngGenerator, CopyForkMatchesClone) {
  GeneratorCXX base = hostGen(kSeed, kSub + 3);
  std::array<uint32_t, 5> prefix{};
  expectOk(base.fillU32(prefix.data(), prefix.size()), "prefix fill");

  GeneratorCXX copied = base;
  GeneratorCXX forked = base.clone();
  std::array<uint32_t, 4> copyNext{};
  std::array<uint32_t, 4> cloneNext{};
  expectOk(copied.fillU32(copyNext.data(), copyNext.size()), "copy fill");
  expectOk(forked.fillU32(cloneNext.data(), cloneNext.size()), "clone fill");
  expectBytesEqual(copyNext.data(), cloneNext.data(), sizeof(copyNext),
                   "copy and clone agree");

  std::array<uint32_t, 4> baseNext{};
  expectOk(base.fillU32(baseNext.data(), baseNext.size()), "base fill");
  expectBytesEqual(copyNext.data(), baseNext.data(), sizeof(baseNext),
                   "source continues in lockstep");
}

TEST(RngGenerator, FailedInitCloneSurfacesOnNextCall) {
  GeneratorCXX bad(RngEngine::Xoshiro256, kDeviceGPU, kSeed, 0);
  GeneratorCXX forked = bad.clone();
  expectError(forked.fillU32(nullptr, 0), novaInvalidValue,
              "clone of failed handle");
}

TEST(RngGenerator, FailedInitSurfacesOnNextCall) {
  GeneratorCXX bad(RngEngine::Xoshiro256, kDeviceGPU, kSeed, 0);
  expectError(bad.fillU32(nullptr, 0), novaInvalidValue, "failed handle");
}

TEST(RngGenerator, TensorPlacementMixReportsInvalidDevice) {
  const Device_ gpu0{
      .tag = DeviceGPU,
      .id = 0,
      .repr = nullptr,
  };
  GeneratorCXX dev(RngEngine::Philox4x32, gpu0, kSeed, 0);
  novaStatus_t st{};
  TensorCXX homeTen(std::vector<size_t>{4}, kUnSigned32, kDeviceCPU, false,
                    false, &st);
  EXPECT_EQ(st.err, novaSuccess) << messageOf(st);
  Tensor ten = homeTen.mutableCTensor();
  expectError(dev.fill(ten), novaInvalidDevice, "placement mix");
}

TEST(RngGenerator, DeviceFillMatchesHostBitwise) {
  NOVA_TEST_REQUIRE_GPU();
  constexpr size_t kN = 64;

  GeneratorCXX host = hostGen(kSeed, kSubDev);
  std::array<uint32_t, kN> hostBits{};
  expectOk(host.fillU32(hostBits.data(), kN), "host fill");

  GeneratorCXX dev(RngEngine::Philox4x32, kDeviceGPU, kSeed, kSubDev);
  DeviceMirror mirror(kN, kUnSigned32);
  ASSERT_EQ(mirror.st.err, novaSuccess) << messageOf(mirror.st);
  expectOk(dev.fillU32(mirror.devTen().data.u32, kN), "device fill");
  mirror.fetch();

  expectBytesEqual(hostBits.data(), mirror.homeTen().data.u32,
                   kN * sizeof(uint32_t), "device parity");
}

TEST(RngGenerator, DeviceTailAndContinuationMatchHost) {
  NOVA_TEST_REQUIRE_GPU();
  constexpr size_t kHead = 5;
  constexpr size_t kNext = 8;
  constexpr size_t kN = kHead + kNext;

  GeneratorCXX host = hostGen(kSeed, kSubDev + 1);
  std::array<uint32_t, kN> hostBits{};
  expectOk(host.fillU32(hostBits.data(), kHead), "host head");
  expectOk(host.fillU32(hostBits.data() + kHead, kNext), "host tail");

  GeneratorCXX dev(RngEngine::Philox4x32, kDeviceGPU, kSeed, kSubDev + 1);
  DeviceMirror mirror(kN, kUnSigned32);
  ASSERT_EQ(mirror.st.err, novaSuccess) << messageOf(mirror.st);
  expectOk(dev.fillU32(mirror.devTen().data.u32, kHead), "device head");
  expectOk(dev.fillU32(mirror.devTen().data.u32 + kHead, kNext), "device tail");
  mirror.fetch();

  expectBytesEqual(hostBits.data(), mirror.homeTen().data.u32,
                   kN * sizeof(uint32_t), "tail parity");
}

TEST(RngGenerator, DeviceByteTailRejected) {
  NOVA_TEST_REQUIRE_GPU();
  GeneratorCXX dev(RngEngine::Philox4x32, kDeviceGPU, kSeed, 0);
  DeviceMirror mirror(4, kUnSigned32);
  ASSERT_EQ(mirror.st.err, novaSuccess) << messageOf(mirror.st);
  const novaStatus_t rejected = dev.fillBytes(mirror.devTen().data.data, 6);
  expectError(rejected, novaInvalidValue, "device byte tail");
}

TEST(RngGenerator, DeviceU64FillMatchesHostBitwise) {
  NOVA_TEST_REQUIRE_GPU();
  constexpr size_t kHead = 5;
  constexpr size_t kNext = 8;
  constexpr size_t kN = kHead + kNext;

  GeneratorCXX host = hostGen(kSeed, kSubDev + 2);
  std::array<uint64_t, kN> hostBits{};
  expectOk(host.fillU64(hostBits.data(), kHead), "host head");
  expectOk(host.fillU64(hostBits.data() + kHead, kNext), "host tail");

  GeneratorCXX dev(RngEngine::Philox4x32, kDeviceGPU, kSeed, kSubDev + 2);
  DeviceMirror mirror(kN, kUnSigned64);
  ASSERT_EQ(mirror.st.err, novaSuccess) << messageOf(mirror.st);
  expectOk(dev.fillU64(mirror.devTen().data.u64, kHead), "device head");
  expectOk(dev.fillU64(mirror.devTen().data.u64 + kHead, kNext), "device tail");
  mirror.fetch();

  expectBytesEqual(hostBits.data(), mirror.homeTen().data.u64,
                   kN * sizeof(uint64_t), "u64 parity");
}

TEST(RngGenerator, DeviceByteFillRoundTrip) {
  NOVA_TEST_REQUIRE_GPU();
  GeneratorCXX host = hostGen(kSeed, kSubDev + 3);
  std::array<uint8_t, 8> hostBits{};
  expectOk(host.fillBytes(hostBits.data(), hostBits.size()), "host byte fill");

  GeneratorCXX dev(RngEngine::Philox4x32, kDeviceGPU, kSeed, kSubDev + 3);
  DeviceMirror mirror(2, kUnSigned32);
  ASSERT_EQ(mirror.st.err, novaSuccess) << messageOf(mirror.st);
  expectOk(dev.fillBytes(mirror.devTen().data.data, 8), "device byte fill");
  mirror.fetch();

  expectBytesEqual(hostBits.data(), mirror.homeTen().data.data, 8,
                   "device byte round trip");
}

TEST(RngGenerator, DeviceFillSurvivesHostDelayBeforeRead) {
  NOVA_TEST_REQUIRE_GPU();
  GeneratorCXX host = hostGen(kSeed, kSubDev + 4);
  std::array<uint32_t, 8> hostBits{};
  expectOk(host.fillU32(hostBits.data(), hostBits.size()), "host fill");

  GeneratorCXX dev(RngEngine::Philox4x32, kDeviceGPU, kSeed, kSubDev + 4);
  DeviceMirror mirror(8, kUnSigned32);
  ASSERT_EQ(mirror.st.err, novaSuccess) << messageOf(mirror.st);
  expectOk(dev.fillU32(mirror.devTen().data.u32, 8), "device fill");
  std::this_thread::sleep_for(std::chrono::milliseconds(2));
  mirror.fetch();

  expectBytesEqual(hostBits.data(), mirror.homeTen().data.u32,
                   8 * sizeof(uint32_t), "delayed readback");
}

} // namespace

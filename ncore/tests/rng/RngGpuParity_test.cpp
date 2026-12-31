/**
 * @file RngGpuParity_test.cpp
 * @brief Bitwise host/device parity for the Philox fills.
 */

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <ncore/core/device.h>
#include <ncore/core/dtype.h>
#include <ncore/core/status.h>
#include <ncore/headeronly/wrappers/tensor.hh>
#include <ncore/native/kernels/random/rng.h>
#include <ncore/rand/generator.h>
#include <ncore/rand/philox.h>

#include <tests/common/Gpu.hpp>
#include <tests/common/Status.hpp>
#include <tests/tensor/DeviceMirror.hpp>
#include <tests/tensor/TensorUtils.hpp>

namespace {

using tests::common::expectOk;
using tests::common::messageOf;
using tests::tensor::DeviceMirror;
using tests::tensor::expectBytesEqual;

constexpr uint64_t kSeed = 123;
constexpr uint64_t kSubsequence = 5;

/// @brief Builds a host Philox handle for the parity checks.
Generator_ makePhiloxHost(uint64_t seed, uint64_t subsequence) {
  Generator_ gen{};
  const novaStatus_t st = generator_init(&gen, RngEngine::Philox4x32,
                                         kDeviceCPU, seed, subsequence);
  EXPECT_EQ(st.err, novaSuccess) << messageOf(st);
  return gen;
}

/// @brief Snapshots the key and counter before any fill advances the handle.
void captureBase(const Generator_ &gen, std::array<uint32_t, 2> &key,
                 std::array<uint32_t, 4> &base) {
  key = {gen.state.philox.key[0], gen.state.philox.key[1]};
  for (size_t w = 0; w < base.size(); ++w) {
    base[w] = gen.state.philox.ctr[w];
  }
}

void expectCtr(const std::array<uint32_t, 4> &actual,
               const std::array<uint32_t, 4> &expected) {
  for (size_t i = 0; i < actual.size(); ++i) {
    EXPECT_EQ(actual[i], expected[i]) << "lane " << i;
  }
}

TEST(RngPhiloxCounter, CtrAddCarriesOnEveryWordBoundary) {
  const std::array<uint32_t, 4> baseWord1{0xFFFFFFFFU, 0, 0, 0};
  const std::array<uint32_t, 4> baseWord2{0xFFFFFFFFU, 0xFFFFFFFFU, 0, 0};
  const std::array<uint32_t, 4> baseWord3{
      0xFFFFFFFFU,
      0xFFFFFFFFU,
      0xFFFFFFFFU,
      0,
  };
  const std::array<uint32_t, 4> expectWord1{0, 1, 0, 0};
  const std::array<uint32_t, 4> expectWord2{0, 0, 1, 0};
  const std::array<uint32_t, 4> expectWord3{0, 0, 0, 1};
  const std::array<uint32_t, 4> expectSpread{0, 2, 0, 0};
  std::array<uint32_t, 4> out{};

  philox_ctr_add(baseWord1.data(), 1, out.data());
  expectCtr(out, expectWord1);

  philox_ctr_add(baseWord2.data(), 1, out.data());
  expectCtr(out, expectWord2);

  philox_ctr_add(baseWord3.data(), 1, out.data());
  expectCtr(out, expectWord3);

  const std::array<uint32_t, 4> zeroSpread{};
  philox_ctr_add(zeroSpread.data(), 1ULL << 33, out.data());
  expectCtr(out, expectSpread);
}

TEST(RngGpuParity, FillU32MatchesHostBitwise) {
  NOVA_TEST_REQUIRE_GPU();
  constexpr size_t kN = 64;

  Generator_ gen = makePhiloxHost(kSeed, kSubsequence);
  std::array<uint32_t, 2> key{};
  std::array<uint32_t, 4> base{};
  captureBase(gen, key, base);
  std::array<uint32_t, kN> host{};
  expectOk(generator_fill_u32(&gen, host.data(), kN), "host");

  DeviceMirror mirror(kN, kUnSigned32);
  ASSERT_EQ(mirror.st.err, novaSuccess) << messageOf(mirror.st);
  expectOk(launchRngFillU32Kernel(key.data(), base.data(),
                                  mirror.devTen().data.u32, kN,
                                  mirror.devTen().device.id),
           "device");
  mirror.fetch();

  expectBytesEqual(host.data(), mirror.homeTen().data.u32, sizeof(host),
                   "device Philox must reproduce the host stream bitwise");
}

TEST(RngGpuParity, FillU64MatchesHostBitwise) {
  NOVA_TEST_REQUIRE_GPU();
  constexpr size_t kN = 64;

  Generator_ gen = makePhiloxHost(kSeed, kSubsequence);
  std::array<uint32_t, 2> key{};
  std::array<uint32_t, 4> base{};
  captureBase(gen, key, base);
  std::array<uint64_t, kN> host{};
  expectOk(generator_fill_u64(&gen, host.data(), kN), "host");

  DeviceMirror mirror(kN, kUnSigned64);
  ASSERT_EQ(mirror.st.err, novaSuccess) << messageOf(mirror.st);
  expectOk(launchRngFillU64Kernel(key.data(), base.data(),
                                  mirror.devTen().data.u64, kN,
                                  mirror.devTen().device.id),
           "device");
  mirror.fetch();

  expectBytesEqual(host.data(), mirror.homeTen().data.u64, sizeof(host),
                   "device Philox u64 byte parity");
}

TEST(RngGpuParity, PartialTailMatchesHostBitwise) {
  NOVA_TEST_REQUIRE_GPU();
  constexpr size_t kN = 5;

  Generator_ gen = makePhiloxHost(kSeed, kSubsequence);
  std::array<uint32_t, 2> key{};
  std::array<uint32_t, 4> base{};
  captureBase(gen, key, base);
  std::array<uint32_t, kN> host{};
  expectOk(generator_fill_u32(&gen, host.data(), kN), "host");

  DeviceMirror mirror(kN, kUnSigned32);
  ASSERT_EQ(mirror.st.err, novaSuccess) << messageOf(mirror.st);
  expectOk(launchRngFillU32Kernel(key.data(), base.data(),
                                  mirror.devTen().data.u32, kN,
                                  mirror.devTen().device.id),
           "device");
  mirror.fetch();

  expectBytesEqual(host.data(), mirror.homeTen().data.u32, sizeof(host),
                   "masked tail discards the same lanes on both sides");
}

TEST(RngGpuParity, CounterCrossesCountsAcross32Bit) {
  NOVA_TEST_REQUIRE_GPU();
  constexpr size_t kN = 8;
  const std::array<uint32_t, 4> boundary{0xFFFFFFFFU, 0, 0, 0};

  Generator_ gen = makePhiloxHost(kSeed, kSubsequence);
  expectOk(philox_set_state(&gen.state.philox, boundary.data(),
                            gen.state.philox.key),
           "state boundary");
  std::array<uint32_t, kN> host{};
  expectOk(generator_fill_u32(&gen, host.data(), kN), "host");

  DeviceMirror mirror(kN, kUnSigned32);
  ASSERT_EQ(mirror.st.err, novaSuccess) << messageOf(mirror.st);
  expectOk(launchRngFillU32Kernel(gen.state.philox.key, boundary.data(),
                                  mirror.devTen().data.u32, kN,
                                  mirror.devTen().device.id),
           "device");
  mirror.fetch();

  expectBytesEqual(host.data(), mirror.homeTen().data.u32, sizeof(host),
                   "carry across counter word 0 must match on both sides");
}

TEST(RngGpuParity, CounterCrossesCountsAcross64Bit) {
  NOVA_TEST_REQUIRE_GPU();
  constexpr size_t kN = 8;
  const std::array<uint32_t, 4> boundary{0xFFFFFFFFU, 0xFFFFFFFFU, 0, 0};

  Generator_ gen = makePhiloxHost(kSeed, kSubsequence);
  expectOk(philox_set_state(&gen.state.philox, boundary.data(),
                            gen.state.philox.key),
           "state boundary");
  std::array<uint32_t, kN> host{};
  expectOk(generator_fill_u32(&gen, host.data(), kN), "host");

  DeviceMirror mirror(kN, kUnSigned32);
  ASSERT_EQ(mirror.st.err, novaSuccess) << messageOf(mirror.st);
  expectOk(launchRngFillU32Kernel(gen.state.philox.key, boundary.data(),
                                  mirror.devTen().data.u32, kN,
                                  mirror.devTen().device.id),
           "device");
  mirror.fetch();

  expectBytesEqual(host.data(), mirror.homeTen().data.u32, sizeof(host),
                   "carry across counter words 0-1 must match on both sides");
}

TEST(RngGpuParity, ZeroDemandSucceedsAndLeavesTheBufferAlone) {
  NOVA_TEST_REQUIRE_GPU();
  constexpr size_t kN = 8;

  Generator_ gen = makePhiloxHost(kSeed, kSubsequence);
  DeviceMirror mirror(kN, kUnSigned32);
  ASSERT_EQ(mirror.st.err, novaSuccess) << messageOf(mirror.st);

  expectOk(launchRngFillU32Kernel(gen.state.philox.key, gen.state.philox.ctr,
                                  mirror.devTen().data.u32, kN,
                                  mirror.devTen().device.id),
           "pattern launch");
  mirror.fetch();
  const std::vector<uint32_t> pattern(mirror.homeTen().data.u32,
                                      mirror.homeTen().data.u32 + kN);

  const novaStatus_t zero = launchRngFillU32Kernel(
      gen.state.philox.key, gen.state.philox.ctr, mirror.devTen().data.u32, 0,
      mirror.devTen().device.id);
  expectOk(zero, "zero demand");
  mirror.fetch();
  expectBytesEqual(pattern.data(), mirror.homeTen().data.u32,
                   kN * sizeof(uint32_t), "zero demand touched the buffer");
}

} // namespace

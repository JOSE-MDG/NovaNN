/**
 * @file RngStateSnapshot_test.cpp
 * @brief Snapshot capacity, offset coherence, and restoration guards.
 */

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>

#include <ncore/core/status.h>
#include <ncore/rand/generator.h>

#include <tests/common/Status.hpp>

namespace {

using tests::common::expectError;
using tests::common::expectOk;

constexpr uint64_t kSeed = 7;

/// Maximum snapshot entries any engine emits (state + offset + spares).
constexpr size_t kMaxSnapshot = 16;

TEST(RngStateSnapshot, SnapshotWritesNothingPastThePassedCapacity) {
  Generator_ philox{};
  expectOk(generator_init(&philox, RngEngine::Philox4x32, kDeviceCPU, kSeed, 0),
           "philox init");

  constexpr uint64_t kSentinel = 0xA5A5A5A5A5A5A5A5ULL;
  size_t capacity = 2;
  std::array<uint64_t, kMaxSnapshot> snap{};
  snap.fill(kSentinel);
  const novaStatus_t st = generator_get_state(&philox, snap.data(), &capacity);

  expectError(st, novaInvalidValue, "undersized snapshot count");
  EXPECT_EQ(capacity, 7U)
      << "the out count must report how many entries Philox needs";
  for (const uint64_t entry : snap) {
    EXPECT_EQ(entry, kSentinel) << "snapshot wrote past the supplied capacity";
  }
}

TEST(RngStateSnapshot, XoshiroSnapshotReportsFiveEntries) {
  Generator_ xoshiro{};
  expectOk(
      generator_init(&xoshiro, RngEngine::Xoshiro256, kDeviceCPU, kSeed, 0),
      "xoshiro init");

  size_t capacity = kMaxSnapshot;
  std::array<uint64_t, kMaxSnapshot> snap{};
  const novaStatus_t st = generator_get_state(&xoshiro, snap.data(), &capacity);

  expectOk(st, "xoshiro snapshot");
  EXPECT_EQ(capacity, 5U) << "four state entries plus the offset slot";
}

TEST(RngStateSnapshot, PhiloxSnapshotReportsSevenEntries) {
  Generator_ philox{};
  expectOk(generator_init(&philox, RngEngine::Philox4x32, kDeviceCPU, kSeed, 0),
           "philox init");

  size_t capacity = kMaxSnapshot;
  std::array<uint64_t, kMaxSnapshot> snap{};
  const novaStatus_t st = generator_get_state(&philox, snap.data(), &capacity);

  expectOk(st, "philox snapshot");
  EXPECT_EQ(capacity, 7U) << "counter then key then offset";
}

TEST(RngStateSnapshot, SnapshotCarriesTheEmittedOffset) {
  Generator_ src{};
  expectOk(generator_init(&src, RngEngine::Philox4x32, kDeviceCPU, kSeed, 0),
           "src init");
  std::array<uint32_t, 6> scratch{};
  expectOk(generator_fill_u32(&src, scratch.data(), scratch.size()), "fill");
  ASSERT_EQ(src.offset, 6U);

  std::array<uint64_t, kMaxSnapshot> snap{};
  size_t capacity = kMaxSnapshot;
  expectOk(generator_get_state(&src, snap.data(), &capacity), "snapshot");
  ASSERT_EQ(capacity, 7U);

  Generator_ dst{};
  expectOk(generator_init(&dst, RngEngine::Philox4x32, kDeviceCPU, 0, 0),
           "dst init");
  expectOk(generator_set_state(&dst, snap.data(), capacity), "set state");
  EXPECT_EQ(dst.offset, 6U)
      << "a restored handle must keep the count of emitted values";
}

TEST(RngStateSnapshot, SetStateRejectsEntriesBeyond32Bits) {
  std::array<uint64_t, kMaxSnapshot> snap{0, 0, 0, 0, 5, 7, 0};
  snap[0] = (uint64_t{1} << 32) | 5; // out of counter range.

  Generator_ dst{};
  expectOk(generator_init(&dst, RngEngine::Philox4x32, kDeviceCPU, 0, 0),
           "dst init");
  const novaStatus_t st = generator_set_state(&dst, snap.data(), 7);

  expectError(st, novaInvalidValue, "64-bit entry truncation");
}

} // namespace

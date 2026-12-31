/**
 * @file RngStreamAt_test.cpp
 * @brief Stream cursors split one handle into byte-identical views.
 */

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

#include <ncore/core/device.h>
#include <ncore/core/status.h>
#include <ncore/rand/generator.h>

#include <tests/common/Status.hpp>
#include <tests/tensor/TensorUtils.hpp>

namespace {

using tests::common::expectError;
using tests::common::expectOk;
using tests::tensor::expectBytesEqual;

constexpr uint64_t kSeed = 42;

/// Continuation length every cursor fills after positioning.
constexpr size_t kTail = 64;

constexpr std::array<size_t, 5> kNearOffsets{0, 1, 2, 3, 5};

constexpr std::array<size_t, 36> kOffsets{
    0,    1,    2,    3,     4,     5,     6,     7,     8,
    9,    15,   17,   31,    33,    63,    65,    127,   129,
    255,  257,  511,  513,   1023,  1025,  2047,  2049,  4095,
    4097, 8191, 8193, 16383, 16385, 32767, 32769, 65535, 65537,
};

constexpr std::array<std::pair<size_t, bool>, 4> kParkedShapes{
    {
        {5, false},
        {6, false},
        {7, false},
        {5, true},
    },
};

template <typename T>
novaStatus_t streamAtTyped(const Generator_ *src, size_t offset,
                           Generator_ *cursor) {
  if constexpr (std::is_same_v<T, uint32_t>) {
    return generator_u32_stream_at(src, offset, cursor);
  } else {
    return generator_u64_stream_at(src, offset, cursor);
  }
}

template <typename T>
novaStatus_t fillTyped(Generator_ *gen, T *dst, size_t count) {
  if constexpr (std::is_same_v<T, uint32_t>) {
    return generator_fill_u32(gen, dst, count);
  } else {
    return generator_fill_u64(gen, dst, count);
  }
}

template <typename T>
void expectCursorsContinueTheSerialFill(RngEngine engine) {
  constexpr size_t kLast = 65537;
  std::vector<T> reference(kLast + kTail);
  Generator_ serial{};
  expectOk(generator_init(&serial, engine, kDeviceCPU, kSeed, 0),
           "serial init");
  expectOk(fillTyped(&serial, reference.data(), reference.size()),
           "serial fill");

  for (const size_t offset : kOffsets) {
    SCOPED_TRACE(::testing::Message() << "offset=" << offset);
    Generator_ source{};
    Generator_ cursor{};
    expectOk(generator_init(&source, engine, kDeviceCPU, kSeed, 0),
             "source init");
    expectOk(streamAtTyped<T>(&source, offset, &cursor), "stream at");
    EXPECT_EQ(source.offset, 0U) << "positioning consumed the source";

    std::vector<T> tail(kTail);
    expectOk(fillTyped<T>(&cursor, tail.data(), kTail), "cursor fill");
    expectBytesEqual(reference.data() + offset, tail.data(), kTail * sizeof(T),
                     "cursor left the serial stream");
    EXPECT_EQ(cursor.offset, offset + kTail);
  }
}

void expectCursorEquivalence(const Generator_ &source, bool wide,
                             size_t offset) {
  Generator_ clone{};
  Generator_ cursor{};
  expectOk(generator_clone(&source, &clone), "clone");

  std::vector<uint32_t> skipNarrow(offset);
  std::vector<uint64_t> skipWide(offset);
  if (wide) {
    expectOk(generator_u64_stream_at(&source, offset, &cursor), "u64 cursor");
    expectOk(generator_fill_u64(&clone, skipWide.data(), offset), "u64 skip");
  } else {
    expectOk(generator_u32_stream_at(&source, offset, &cursor), "u32 cursor");
    expectOk(generator_fill_u32(&clone, skipNarrow.data(), offset), "u32 skip");
  }
  EXPECT_EQ(cursor.offset, clone.offset);

  constexpr size_t kWide = 9;
  constexpr size_t kNarrow = 11;
  std::vector<uint64_t> cursorWide(kWide);
  std::vector<uint32_t> cursorNarrow(kNarrow);
  std::vector<uint64_t> cloneWide(kWide);
  std::vector<uint32_t> cloneNarrow(kNarrow);
  expectOk(generator_fill_u64(&cursor, cursorWide.data(), kWide), "wide");
  expectOk(generator_fill_u32(&cursor, cursorNarrow.data(), kNarrow), "narrow");
  expectOk(generator_fill_u64(&clone, cloneWide.data(), kWide), "clone wide");
  expectOk(generator_fill_u32(&clone, cloneNarrow.data(), kNarrow),
           "clone narrow");

  expectBytesEqual(cursorWide.data(), cloneWide.data(),
                   kWide * sizeof(uint64_t),
                   "u64 continuation diverged after positioning");
  expectBytesEqual(cursorNarrow.data(), cloneNarrow.data(),
                   kNarrow * sizeof(uint32_t),
                   "u32 continuation diverged after positioning");
}

/// @brief Builds a Philox source holding parked lanes for @p demand.
Generator_ parkedPhiloxSource(size_t demand, bool wide) {
  Generator_ source{};
  expectOk(generator_init(&source, RngEngine::Philox4x32, kDeviceCPU, kSeed, 0),
           "source init");
  if (wide) {
    std::vector<uint64_t> scratch(demand);
    expectOk(generator_fill_u64(&source, scratch.data(), demand), "park wide");
  } else {
    std::vector<uint32_t> scratch(demand);
    expectOk(generator_fill_u32(&source, scratch.data(), demand),
             "park narrow");
  }
  return source;
}

/// @brief Builds a Xoshiro source holding one parked half lane.
Generator_ parkedXoshiroSource(size_t demand) {
  Generator_ source{};
  expectOk(generator_init(&source, RngEngine::Xoshiro256, kDeviceCPU, kSeed, 0),
           "source init");
  std::vector<uint32_t> scratch(demand);
  expectOk(generator_fill_u32(&source, scratch.data(), demand), "park");
  return source;
}

TEST(RngStreamAt, PhiloxU32CursorContinuesTheSerialFill) {
  expectCursorsContinueTheSerialFill<uint32_t>(RngEngine::Philox4x32);
}

TEST(RngStreamAt, PhiloxU64CursorContinuesTheSerialFill) {
  expectCursorsContinueTheSerialFill<uint64_t>(RngEngine::Philox4x32);
}

TEST(RngStreamAt, XoshiroU32CursorContinuesTheSerialFill) {
  expectCursorsContinueTheSerialFill<uint32_t>(RngEngine::Xoshiro256);
}

TEST(RngStreamAt, XoshiroU64CursorContinuesTheSerialFill) {
  expectCursorsContinueTheSerialFill<uint64_t>(RngEngine::Xoshiro256);
}

TEST(RngStreamAt, PhiloxU64CursorMatchesTheSourceAfterTheSkipFill) {
  for (const auto &[demand, wide] : kParkedShapes) {
    const Generator_ source = parkedPhiloxSource(demand, wide);
    for (const size_t offset : kNearOffsets) {
      SCOPED_TRACE(::testing::Message() << "demand=" << demand << " wide="
                                        << wide << " offset=" << offset);
      expectCursorEquivalence(source, true, offset);
    }
  }
}

TEST(RngStreamAt, PhiloxU32CursorMatchesTheSourceAfterTheSkipFill) {
  for (const auto &[demand, wide] : kParkedShapes) {
    const Generator_ source = parkedPhiloxSource(demand, wide);
    for (const size_t offset : kNearOffsets) {
      SCOPED_TRACE(::testing::Message() << "demand=" << demand << " wide="
                                        << wide << " offset=" << offset);
      expectCursorEquivalence(source, false, offset);
    }
  }
}

TEST(RngStreamAt, XoshiroU64CursorMatchesTheSourceAfterTheSkipFill) {
  const Generator_ source = parkedXoshiroSource(5);
  for (const size_t offset : kNearOffsets) {
    SCOPED_TRACE(::testing::Message() << "offset=" << offset);
    expectCursorEquivalence(source, true, offset);
  }
}

TEST(RngStreamAt, XoshiroU32CursorMatchesTheSourceAfterTheSkipFill) {
  const Generator_ source = parkedXoshiroSource(5);
  for (const size_t offset : kNearOffsets) {
    SCOPED_TRACE(::testing::Message() << "offset=" << offset);
    expectCursorEquivalence(source, false, offset);
  }
}

TEST(RngStreamAt, PhiloxLoneLaneSurvivesAU64Cursor) {
  Generator_ observer = parkedPhiloxSource(7, false);
  uint32_t lone = 0;
  expectOk(generator_fill_u32(&observer, &lone, 1), "observer fill");

  Generator_ probe = parkedPhiloxSource(7, false);
  Generator_ mirror{};
  expectOk(generator_init(&mirror, RngEngine::Philox4x32, kDeviceCPU, kSeed, 0),
           "mirror init");
  std::vector<uint64_t> spent(4);
  expectOk(generator_fill_u64(&mirror, spent.data(), spent.size()),
           "mirror spend");

  Generator_ source = parkedPhiloxSource(7, false);
  Generator_ cursor{};
  expectOk(generator_u64_stream_at(&source, 0, &cursor), "u64 cursor");

  std::vector<uint64_t> tail(kTail);
  std::vector<uint64_t> mirrorTail(kTail);
  expectOk(generator_fill_u64(&cursor, tail.data(), kTail), "cursor tail");
  expectOk(generator_fill_u64(&mirror, mirrorTail.data(), kTail),
           "mirror tail");
  expectBytesEqual(tail.data(), mirrorTail.data(), kTail * sizeof(uint64_t),
                   "u64 cursor must continue the pure stream");

  std::vector<uint64_t> probeSpend(kTail);
  expectOk(generator_fill_u64(&probe, probeSpend.data(), kTail), "probe spend");

  std::vector<uint32_t> narrow(11);
  std::vector<uint32_t> probeNarrow(11);
  expectOk(generator_fill_u32(&cursor, narrow.data(), 11), "cursor narrow");
  expectOk(generator_fill_u32(&probe, probeNarrow.data(), 11), "probe narrow");
  EXPECT_EQ(narrow[0], lone) << "the surviving lane must lead the u32 fill";
  expectBytesEqual(narrow.data(), probeNarrow.data(), 11 * sizeof(uint32_t),
                   "u32 continuation after the u64 cursor diverged");
}

TEST(RngStreamAt, XoshiroHalfLaneSurvivesAU64Cursor) {
  Generator_ observer = parkedXoshiroSource(5);
  uint32_t lone = 0;
  expectOk(generator_fill_u32(&observer, &lone, 1), "observer fill");

  Generator_ probe = parkedXoshiroSource(5);
  Generator_ mirror{};
  expectOk(generator_init(&mirror, RngEngine::Xoshiro256, kDeviceCPU, kSeed, 0),
           "mirror init");
  std::vector<uint64_t> spent(3);
  expectOk(generator_fill_u64(&mirror, spent.data(), spent.size()),
           "mirror spend");

  Generator_ source = parkedXoshiroSource(5);
  Generator_ cursor{};
  expectOk(generator_u64_stream_at(&source, 0, &cursor), "u64 cursor");

  std::vector<uint64_t> tail(kTail);
  std::vector<uint64_t> mirrorTail(kTail);
  expectOk(generator_fill_u64(&cursor, tail.data(), kTail), "cursor tail");
  expectOk(generator_fill_u64(&mirror, mirrorTail.data(), kTail),
           "mirror tail");
  expectBytesEqual(tail.data(), mirrorTail.data(), kTail * sizeof(uint64_t),
                   "u64 cursor must continue the pure sample stream");

  std::vector<uint64_t> probeSpend(kTail);
  expectOk(generator_fill_u64(&probe, probeSpend.data(), kTail), "probe spend");

  std::vector<uint32_t> narrow(11);
  std::vector<uint32_t> probeNarrow(11);
  expectOk(generator_fill_u32(&cursor, narrow.data(), 11), "cursor narrow");
  expectOk(generator_fill_u32(&probe, probeNarrow.data(), 11), "probe narrow");
  EXPECT_EQ(narrow[0], lone) << "the surviving half lane must lead the fill";
  expectBytesEqual(narrow.data(), probeNarrow.data(), 11 * sizeof(uint32_t),
                   "u32 continuation after the u64 cursor diverged");
}

TEST(RngStreamAt, CursorPositioningsCompose) {
  constexpr size_t kFirst = 5;
  constexpr size_t kSecond = 3;

  for (const RngEngine engine :
       {RngEngine::Philox4x32, RngEngine::Xoshiro256}) {
    SCOPED_TRACE(::testing::Message()
                 << "engine="
                 << (engine == RngEngine::Philox4x32 ? "philox" : "xoshiro"));
    std::vector<uint32_t> reference(kFirst + kSecond + kTail);
    Generator_ serial{};
    expectOk(generator_init(&serial, engine, kDeviceCPU, kSeed, 0),
             "serial init");
    expectOk(generator_fill_u32(&serial, reference.data(), reference.size()),
             "serial fill");

    Generator_ source{};
    Generator_ mid{};
    Generator_ deep{};
    expectOk(generator_init(&source, engine, kDeviceCPU, kSeed, 0),
             "source init");
    expectOk(generator_u32_stream_at(&source, kFirst, &mid), "first cursor");
    expectOk(generator_u32_stream_at(&mid, kSecond, &deep), "second cursor");

    std::vector<uint32_t> tail(kTail);
    expectOk(generator_fill_u32(&deep, tail.data(), kTail), "deep fill");
    expectBytesEqual(reference.data() + kFirst + kSecond, tail.data(),
                     kTail * sizeof(uint32_t),
                     "chained positionings must compose");
  }
}

TEST(RngStreamAt, CursorGuardsRejectNullsDevicesAndOverflow) {
  Generator_ cpu{};
  expectOk(generator_init(&cpu, RngEngine::Philox4x32, kDeviceCPU, kSeed, 0),
           "cpu init");
  Generator_ cursor{};

  expectError(generator_u32_stream_at(nullptr, 0, &cursor), novaInvalidPointer,
              "u32 null source");
  expectError(generator_u64_stream_at(nullptr, 0, &cursor), novaInvalidPointer,
              "u64 null source");
  expectError(generator_u32_stream_at(&cpu, 0, nullptr), novaInvalidPointer,
              "u32 null cursor");
  expectError(generator_u64_stream_at(&cpu, 0, nullptr), novaInvalidPointer,
              "u64 null cursor");

  const Device_ gpu0{
      .tag = DeviceGPU,
      .id = 0,
      .repr = nullptr,
  };
  Generator_ gpu{};
  expectOk(generator_init(&gpu, RngEngine::Philox4x32, gpu0, kSeed, 0),
           "explicit ordinal init");
  expectError(generator_u32_stream_at(&gpu, 0, &cursor), novaInvalidDevice,
              "u32 gpu source");
  expectError(generator_u64_stream_at(&gpu, 0, &cursor), novaInvalidDevice,
              "u64 gpu source");

  cpu.offset = UINT64_MAX;
  expectError(generator_u32_stream_at(&cpu, 1, &cursor), novaInvalidValue,
              "u32 offset overflow");
  expectError(generator_u64_stream_at(&cpu, 1, &cursor), novaInvalidValue,
              "u64 offset overflow");
}

template <typename T>
void expectTwoRngShardsJoinReference(RngEngine engine, size_t boundary) {
  constexpr size_t kTotal = 257;
  ASSERT_LT(boundary, kTotal);

  Generator_ serial{};
  expectOk(generator_init(&serial, engine, kDeviceCPU, kSeed, 0),
           "serial init");
  Generator_ source{};
  Generator_ first{};
  Generator_ second{};
  expectOk(generator_init(&source, engine, kDeviceCPU, kSeed, 0),
           "source init");

  std::vector<T> reference(kTotal);
  std::vector<T> shards(kTotal);
  expectOk(fillTyped<T>(&serial, reference.data(), kTotal), "serial fill");
  expectOk(streamAtTyped<T>(&source, 0, &first), "first cursor");
  expectOk(streamAtTyped<T>(&source, boundary, &second), "second cursor");
  expectOk(fillTyped<T>(&first, shards.data(), boundary), "first shard");
  expectOk(fillTyped<T>(&second, shards.data() + boundary, kTotal - boundary),
           "second shard");
  expectBytesEqual(reference.data(), shards.data(), kTotal * sizeof(T),
                   "shards must rejoin the serial stream");
  EXPECT_EQ(first.offset, boundary);
  EXPECT_EQ(second.offset, kTotal);
}

TEST(RngStreamAt, ShardOffsetsJoinOneSerialSequence) {
  constexpr std::array<size_t, 2> kBoundaries{31, 128};
  for (const RngEngine engine :
       {RngEngine::Philox4x32, RngEngine::Xoshiro256}) {
    for (const bool wide : {false, true}) {
      for (const size_t boundary : kBoundaries) {
        SCOPED_TRACE(::testing::Message()
                     << "engine="
                     << (engine == RngEngine::Philox4x32 ? "philox" : "xoshiro")
                     << " wide=" << wide << " boundary=" << boundary);
        if (wide) {
          expectTwoRngShardsJoinReference<uint64_t>(engine, boundary);
        } else {
          expectTwoRngShardsJoinReference<uint32_t>(engine, boundary);
        }
      }
    }
  }
}

} // namespace

/**
 * @file SaturationInvariant_test.cpp
 * @brief Saturation-policy tests for float-to-int and int-to-int casts.
 *
 * Float-to-int clamps in the source precision and maps NaN to zero. Integer
 * narrowing clamps for the documented 8-bit-target set and truncates
 * modularly elsewhere.
 */

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <vector>

#include <ncore/core/device.h>
#include <ncore/core/dtype.h>
#include <ncore/headeronly/cast.h>
#include <ncore/headeronly/macros.h>

#include <tests/common/Naming.hpp>
#include <tests/oracle/CastingOracle.hpp>
#include <tests/rng/Fill.hpp>

namespace {

using tests::casting::allPairs;
using tests::casting::findPairFor;
using tests::casting::isFloatDtype;
using tests::casting::makePair;
using tests::casting::PairInfo;
using tests::casting::payloadEqual;
using tests::casting::quantizeToSource;
using tests::casting::readAs;
using tests::casting::referenceDecode;
using tests::casting::referenceNarrow;
using tests::casting::referenceSaturate;
using tests::casting::runScalar;
using tests::casting::specialValuesOf;
using tests::casting::withIntType;
using tests::casting::writeFloatValue;
using tests::casting::writeRaw;
using tests::rng::kDefaultSeed;

/// @brief Builds the float->int and int->int parameter sets from the registry.
std::vector<PairInfo> buildParams() {
  std::vector<PairInfo> params;
  for (const PairInfo &p : allPairs()) {
    if (!isFloatDtype(p.dst)) {
      params.push_back(p);
    }
  }
  return params;
}

/// @brief Parameterized fixture over float->int and int->int pairs.
class SaturationInvariant : public ::testing::TestWithParam<PairInfo> {};
} // namespace

TEST_P(SaturationInvariant, FloatOverflowClampsToMax) {
  const PairInfo &p = GetParam();
  if (!isFloatDtype(p.src)) {
    GTEST_SKIP() << "float-only case";
  }

  for (const double v : {1e30, HUGE_VAL}) {
    SCOPED_TRACE(::testing::Message() << p.label << " v=" << v);
    auto pair = makePair(p.src, p.dst, 4, kDefaultSeed);
    ASSERT_TRUE(pair.ok);

    for (size_t i = 0; i < 4; ++i) {
      writeFloatValue(pair.src.mutableCTensor(), i, v);
    }
    runScalar(pair);

    withIntType(p.dst, [&]<typename D>() {
      for (size_t i = 0; i < 4; ++i) {
        EXPECT_EQ(readAs<D>(pair.dst.getCTensor(), i),
                  referenceSaturate<D>(quantizeToSource(p.src, v), p.src))
            << "element=" << i;
      }
    });
  }
}

TEST_P(SaturationInvariant, FloatUnderflowClampsToMin) {
  const PairInfo &p = GetParam();
  if (!isFloatDtype(p.src)) {
    GTEST_SKIP() << "float-only case";
  }

  for (const double v : {-1e30, -HUGE_VAL}) {
    SCOPED_TRACE(::testing::Message() << p.label << " v=" << v);
    auto pair = makePair(p.src, p.dst, 4, kDefaultSeed);
    ASSERT_TRUE(pair.ok);

    for (size_t i = 0; i < 4; ++i) {
      writeFloatValue(pair.src.mutableCTensor(), i, v);
    }
    runScalar(pair);

    withIntType(p.dst, [&]<typename D>() {
      for (size_t i = 0; i < 4; ++i) {
        EXPECT_EQ(readAs<D>(pair.dst.getCTensor(), i),
                  referenceSaturate<D>(quantizeToSource(p.src, v), p.src))
            << "element=" << i;
      }
    });
  }
}

TEST_P(SaturationInvariant, NanMapsToZero) {
  const PairInfo &p = GetParam();
  if (!isFloatDtype(p.src)) {
    GTEST_SKIP() << "float-only case";
  }

  for (const auto &sv : specialValuesOf(p.src)) {
    // Only canonical quiet-NaN patterns of this source format.
    const std::string_view name{sv.name};
    if (name != "qnan_pos" && name != "qnan_neg") {
      continue;
    }
    SCOPED_TRACE(::testing::Message() << p.label << " " << sv.name);

    auto pair = makePair(p.src, p.dst, 2, kDefaultSeed);
    ASSERT_TRUE(pair.ok);
    writeRaw(pair.src.mutableCTensor(), 0, sv.pattern);
    runScalar(pair);

    withIntType(p.dst, [&]<typename D>() {
      EXPECT_EQ(readAs<D>(pair.dst.getCTensor(), 0), D{0}) << sv.name;
    });
  }
}

TEST_P(SaturationInvariant, InRangeValuesUnaffected) {
  const PairInfo &p = GetParam();
  if (!isFloatDtype(p.src)) {
    GTEST_SKIP() << "float-only case";
  }

  for (const double v : {-2.9, -0.5, 0.5, 2.9}) {
    SCOPED_TRACE(::testing::Message() << p.label << " v=" << v);
    auto pair = makePair(p.src, p.dst, 1, kDefaultSeed);
    ASSERT_TRUE(pair.ok);
    writeFloatValue(pair.src.mutableCTensor(), 0, v);
    runScalar(pair);

    withIntType(p.dst, [&]<typename D>() {
      EXPECT_EQ(readAs<D>(pair.dst.getCTensor(), 0),
                referenceSaturate<D>(quantizeToSource(p.src, v), p.src))
          << "v=" << v;
    });
  }
}

/**
 * @brief Pins exact boundary conversions: every destination-boundary input converts
 * exactly as the kernel-faithful oracle predicts for THIS source format,
 * including the float-precision clamp constants (which differ between f32- and
 * f64-sourced kernels for wide destinations).
 */
TEST_P(SaturationInvariant, ExactBoundariesMapToExtremes) {
  const PairInfo &p = GetParam();
  if (!isFloatDtype(p.src)) {
    GTEST_SKIP() << "float-only case";
  }

  struct Pin {
    double input;
    const char *name;
  };

  std::vector<Pin> pins;
  switch (p.dst.tag) {
  case DTypeTag::Signed8:
    pins = {
        {.input = 127.0, .name = "s8 max"},
        {.input = -128.0, .name = "s8 min"},
        {.input = 255.0, .name = "s8 clamp-high"},
    };
    break;
  case DTypeTag::UnSigned8:
    pins = {
        {.input = 255.0, .name = "u8 max"},
        {.input = 0.0, .name = "u8 zero"},
        {.input = -1.0, .name = "u8 clamp-low"},
    };
    break;
  case DTypeTag::Signed16:
    pins = {
        {.input = 32767.0, .name = "s16 max"},
        {.input = -32768.0, .name = "s16 min"},
    };
    break;
  case DTypeTag::UnSigned16:
    pins = {{.input = 65535.0, .name = "u16 max"}};
    break;
  case DTypeTag::Signed32:
    // Largest f32 below 2^31: the kernel's clamp constant.
    pins = {
        {.input = 2147483520.0, .name = "f32 s32 hi pin"},
        {.input = -2147483648.0, .name = "f32 s32 lo pin"},
    };
    break;
  case DTypeTag::UnSigned32:
    pins = {{.input = 4294967040.0, .name = "f32 u32 hi pin"}};
    break;
  case DTypeTag::Signed64:
    pins = {
        {.input = 9223371487098961920.0, .name = "f32 s64 hi pin"},
        {.input = -9223372036854775808.0, .name = "f32 s64 lo pin"},
    };
    break;
  case DTypeTag::UnSigned64:
    pins = {{.input = 18446744073709549568.0, .name = "f64 u64 hi pin"}};
    break;
  default:
    GTEST_SKIP() << "non-integer destination";
  }

  for (const Pin &pin : pins) {
    SCOPED_TRACE(::testing::Message() << p.label << " " << pin.name);
    auto pair = makePair(p.src, p.dst, 1, kDefaultSeed);
    ASSERT_TRUE(pair.ok);
    writeFloatValue(pair.src.mutableCTensor(), 0, pin.input);
    runScalar(pair);

    withIntType(p.dst, [&]<typename D>() {
      EXPECT_EQ(readAs<D>(pair.dst.getCTensor(), 0),
                referenceSaturate<D>(quantizeToSource(p.src, pin.input), p.src))
          << pin.name;
    });
  }
}

TEST_P(SaturationInvariant, IntConversionsMatchKernelPolicy) {
  const PairInfo &p = GetParam();
  if (isFloatDtype(p.src) || isFloatDtype(p.dst)) {
    GTEST_SKIP() << "int-only case";
  }

  withIntType(p.src, [&]<typename S>() {
    withIntType(p.dst, [&]<typename D>() {
      const std::array<S, 3> values{
          std::numeric_limits<S>::min(),
          std::numeric_limits<S>::max(),
          static_cast<S>(1),
      };
      for (const S v : values) {
        SCOPED_TRACE(::testing::Message()
                     << p.label << " v=" << static_cast<int64_t>(v));
        auto pair = makePair(p.src, p.dst, 1, kDefaultSeed);
        ASSERT_TRUE(pair.ok);
        writeRaw(pair.src.mutableCTensor(), 0,
                 static_cast<uint64_t>(static_cast<int64_t>(v)));
        runScalar(pair);
        EXPECT_EQ(readAs<D>(pair.dst.getCTensor(), 0),
                  (referenceNarrow<S, D>(v)))
            << p.label;
      }
    });
  });
}

TEST_P(SaturationInvariant, TailElementsAlsoSaturate) {
  const PairInfo &p = GetParam();
  if (!isFloatDtype(p.src)) {
    GTEST_SKIP() << "float-only case";
  }

  for (const size_t count : {size_t{15}, size_t{17}, size_t{31}, size_t{33}}) {
    SCOPED_TRACE(::testing::Message() << p.label << " count=" << count);
    const size_t bodyLen = count >= 16 ? count - 3 : count - 1;

    auto scalarPair = makePair(p.src, p.dst, count, kDefaultSeed);
    auto wrapperPair = makePair(p.src, p.dst, count, kDefaultSeed);
    ASSERT_TRUE(scalarPair.ok);
    ASSERT_TRUE(wrapperPair.ok);

    for (size_t i = 0; i < count; ++i) {
      const double v = i < bodyLen ? 1.0 : 1e30;
      writeFloatValue(scalarPair.src.mutableCTensor(), i, v);
      writeFloatValue(wrapperPair.src.mutableCTensor(), i, v);
    }

    runScalar(scalarPair);
    const tests::casting::PairInfo *info = findPairFor(p.src, p.dst);
    ASSERT_NE(info, nullptr);
    novaStatus_t wrapperSt;
    info->wrapper(&wrapperPair.src.mutableCTensor(),
                  &wrapperPair.dst.mutableCTensor(), &wrapperSt);
    ASSERT_EQ(wrapperSt.err, novaSuccess);

    size_t mismatch = 0;
    EXPECT_TRUE(payloadEqual(scalarPair.dst.getCTensor(),
                             wrapperPair.dst.getCTensor(), count, &mismatch))
        << "count=" << count << " first mismatch at " << mismatch;

    // The last element sits in the tail and must be saturated to max.
    withIntType(p.dst, [&]<typename D>() {
      EXPECT_EQ(readAs<D>(scalarPair.dst.getCTensor(), count - 1),
                referenceSaturate<D>(quantizeToSource(p.src, 1e30), p.src))
          << "tail not saturated, count=" << count;
    });
  }
}

TEST(SaturationInvariant, Fp4SourcesNeverTriggerUb) {
  constexpr std::array<DType_, 8> kIntDsts{
      {
          kSigned8,
          kUnSigned8,
          kSigned16,
          kUnSigned16,
          kSigned32,
          kUnSigned32,
          kSigned64,
          kUnSigned64,
      },
  };

  for (const DType_ dst : kIntDsts) {
    SCOPED_TRACE(testing::Message() << "dst=" << static_cast<int>(dst.tag));
    auto pair = makePair(kFloat4E2M1fn, dst, 16, kDefaultSeed);
    ASSERT_TRUE(pair.ok);

    for (uint32_t nibble = 0; nibble < 16U; ++nibble) {
      writeRaw(pair.src.mutableCTensor(), nibble, nibble);
    }
    runScalar(pair);

    withIntType(dst, [&]<typename D>() {
      for (uint32_t nibble = 0; nibble < 16U; ++nibble) {
        const double decoded =
            referenceDecode(tests::casting::kFp4E2M1, nibble);
        EXPECT_EQ(readAs<D>(pair.dst.getCTensor(), nibble),
                  referenceSaturate<D>(decoded, kFloat4E2M1fn))
            << "nibble=0x" << std::hex << nibble;
      }
    });
  }
}

INSTANTIATE_TEST_SUITE_P(
    AllPairs, SaturationInvariant, ::testing::ValuesIn(buildParams()),
    [](const ::testing::TestParamInfo<PairInfo> &paramInfo) {
      return tests::common::sanitize(paramInfo.param.label);
    });

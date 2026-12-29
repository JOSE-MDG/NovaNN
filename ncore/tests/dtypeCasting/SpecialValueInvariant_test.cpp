/**
 * @file SpecialValueInvariant_test.cpp
 * @brief NaN, infinity, negative-zero, and subnormal propagation tests.
 *
 * Finite-only formats substitute specials and BF16 canonicalizes NaN to
 * 0x7FC0. Expectations come from the policy helpers here. Each case also
 * checks that the dispatch wrapper agrees with the scalar kernel.
 */

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdint>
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

using tests::casting::f32BitsOf;
using tests::casting::floatSourcePairs;
using tests::casting::FormatSpec;
using tests::casting::isFloatDtype;
using tests::casting::isNaNPattern;
using tests::casting::makePair;
using tests::casting::readAs;
using tests::casting::readRaw;
using tests::casting::referenceDecode;
using tests::casting::referenceEncode;
using tests::casting::referenceSaturate;
using tests::casting::runScalar;
using tests::casting::specialValuesOf;
using tests::casting::specOf;
using tests::casting::withIntType;
using tests::casting::writeFloatValue;
using tests::casting::writeRaw;
using tests::rng::kDefaultSeed;

enum class InfPolicy : uint8_t { PreserveInfinity, SaturateMaxFinite };

InfPolicy infPolicyOf(DType_ dst) {
  switch (dst.tag) {
  case DTypeTag::Float16:
  case DTypeTag::BFloat16:
  case DTypeTag::Float8E5M2:
  case DTypeTag::Float32:
  case DTypeTag::Float64:
    return InfPolicy::PreserveInfinity;
  default:
    return InfPolicy::SaturateMaxFinite;
  }
}

/// Sign bit of a reduced-format raw pattern.
bool signRaw(DType_ dtype, uint64_t pattern) {
  const uint64_t total =
      static_cast<uint64_t>(tests::casting::totalBits(specOf(dtype)));
  return ((pattern >> (total - 1)) & 1ULL) != 0ULL;
}

/// Checks destination element @p idx against the policy for a NaN source.
void expectNanResult(const tests::casting::PairInfo &p, bool srcNegative,
                     const Tensor &dst, size_t idx) {
  if (p.dst == kFloat4E2M1fn) {
    // Finite-only: saturates to max magnitude with the source sign.
    const uint64_t want =
        (srcNegative ? UINT64_C(0x8) : UINT64_C(0x0)) | UINT64_C(0x7);
    EXPECT_EQ(readRaw(dst, idx), want) << p.label;
    return;
  }
  if (p.dst == kBFloat16) {
    // Documented: bf16_from_float canonicalizes to 0x7FC0, dropping sign.
    EXPECT_EQ(readRaw(dst, idx), UINT64_C(0x7FC0)) << p.label;
    return;
  }
  // IEEE-style destinations: exponent field all ones, sign preserved.
  const uint64_t got = readRaw(dst, idx);
  EXPECT_TRUE(isNaNPattern(p.dst, got)) << p.label;
  EXPECT_EQ(signRaw(p.dst, got), srcNegative) << p.label;
}

/// Checks destination element @p idx against the policy for an Inf source.
void expectInfResult(const tests::casting::PairInfo &p, bool srcNegative,
                     const Tensor &dst, size_t idx) {
  const FormatSpec spec = specOf(p.dst);
  const uint64_t total = static_cast<uint64_t>(tests::casting::totalBits(spec));
  const uint64_t sign = srcNegative ? (1ULL << (total - 1)) : 0ULL;

  if (infPolicyOf(p.dst) == InfPolicy::PreserveInfinity) {
    const uint64_t want =
        sign | (((1ULL << spec.expBits) - 1ULL) << spec.manBits);
    EXPECT_EQ(readRaw(dst, idx), want) << p.label;
  } else {
    EXPECT_EQ(readRaw(dst, idx),
              sign | tests::casting::maxFiniteMagnitude(spec))
        << p.label;
  }
}

/// Parameterized fixture over every float-source cast pair.
class SpecialValueInvariant
    : public ::testing::TestWithParam<tests::casting::PairInfo> {};
} // namespace

TEST_P(SpecialValueInvariant, NanPropagatesPerDestinationPolicy) {
  const tests::casting::PairInfo &p = GetParam();
  if (!isFloatDtype(p.dst)) {
    GTEST_SKIP() << "float-destination case";
  }

  for (const auto &sv : specialValuesOf(p.src)) {
    const std::string_view name{sv.name};
    if (name != "qnan_pos" && name != "qnan_neg") {
      continue;
    }
    SCOPED_TRACE(::testing::Message() << p.label << " " << sv.name);

    auto pair = makePair(p.src, p.dst, 2, kDefaultSeed);
    ASSERT_TRUE(pair.ok);
    writeRaw(pair.src.mutableCTensor(), 0, sv.pattern);
    writeRaw(pair.src.mutableCTensor(), 1,
             tests::casting::minNormalMagnitude(specOf(p.src)));
    runScalar(pair);

    expectNanResult(p, name == "qnan_neg", pair.dst.getCTensor(), 0);

    // Canary element must convert normally, proving no lane/element smear.
    const double canaryDecoded = referenceDecode(
        specOf(p.src), tests::casting::minNormalMagnitude(specOf(p.src)));
    EXPECT_EQ(readRaw(pair.dst.getCTensor(), 1),
              tests::casting::referenceEncode(specOf(p.dst), canaryDecoded))
        << p.label << " canary drifted";
  }
}

TEST_P(SpecialValueInvariant, InfinityMapsToInfOrSaturates) {
  const tests::casting::PairInfo &p = GetParam();
  if (!isFloatDtype(p.dst)) {
    GTEST_SKIP() << "float-destination case";
  }
  if (!specOf(p.src).hasInf) {
    // E4M3FN and FP4 have no infinity encoding.
    GTEST_SKIP() << "source format has no infinity";
  }

  for (const auto &sv : specialValuesOf(p.src)) {
    const std::string_view name{sv.name};
    if (name != "inf_pos" && name != "inf_neg") {
      continue;
    }
    SCOPED_TRACE(::testing::Message() << p.label << " " << sv.name);
    const bool negative = name == "inf_neg";

    auto pair = makePair(p.src, p.dst, 1, kDefaultSeed);
    ASSERT_TRUE(pair.ok);
    writeRaw(pair.src.mutableCTensor(), 0, sv.pattern);
    runScalar(pair);

    expectInfResult(p, negative, pair.dst.getCTensor(), 0);
  }
}

TEST_P(SpecialValueInvariant, NegativeZeroIsPreservedBitwise) {
  const tests::casting::PairInfo &p = GetParam();
  if (!isFloatDtype(p.dst)) {
    GTEST_SKIP() << "float-destination case";
  }

  for (const auto &sv : specialValuesOf(p.src)) {
    const std::string_view name{sv.name};
    if (name != "zero_pos" && name != "zero_neg") {
      continue;
    }
    SCOPED_TRACE(::testing::Message() << p.label << " " << sv.name);

    auto pair = makePair(p.src, p.dst, 1, kDefaultSeed);
    ASSERT_TRUE(pair.ok);
    writeRaw(pair.src.mutableCTensor(), 0, sv.pattern);
    runScalar(pair);

    const FormatSpec dstSpec = specOf(p.dst);
    const uint64_t wantSign =
        name == "zero_neg" ? (1ULL << (tests::casting::totalBits(dstSpec) - 1))
                           : 0ULL;
    EXPECT_EQ(readRaw(pair.dst.getCTensor(), 0), wantSign) << p.label;
  }
}

TEST_P(SpecialValueInvariant, SubnormalsRoundOrFlushCorrectly) {
  const tests::casting::PairInfo &p = GetParam();
  if (!isFloatDtype(p.dst)) {
    GTEST_SKIP() << "float-destination case";
  }
#ifdef __clang__
  // Kernel bodies call the bf16 C API, whose __bf16 ABI edges are
  // re-narrowed by Clang. See
  // ncore/tests/dtypes/BFloat16ClangLimitations.md.
  if (p.src == kBFloat16 || p.dst == kBFloat16) {
    GTEST_SKIP() << "bf16 pair under Clang __bf16 ABI limitation";
  }
#endif

  for (const auto &sv : specialValuesOf(p.src)) {
    const std::string_view name{sv.name};
    if (name != "min_sub" && name != "max_sub") {
      continue;
    }
    SCOPED_TRACE(::testing::Message() << p.label << " " << sv.name);

    auto pair = makePair(p.src, p.dst, 1, kDefaultSeed);
    ASSERT_TRUE(pair.ok);
    writeRaw(pair.src.mutableCTensor(), 0, sv.pattern);
    runScalar(pair);

    const double decoded = referenceDecode(specOf(p.src), sv.pattern);
    EXPECT_EQ(readRaw(pair.dst.getCTensor(), 0),
              referenceEncode(specOf(p.dst), decoded))
        << p.label << " " << sv.name;
  }
}

TEST_P(SpecialValueInvariant, FpToIntSpecialsAreDefined) {
  const tests::casting::PairInfo &p = GetParam();
  if (isFloatDtype(p.dst)) {
    GTEST_SKIP() << "int-destination case";
  }
  if (p.src == kFloat4E2M1fn) {
    // FP4 has no NaN or infinity encoding.
    GTEST_SKIP() << "finite-only source format";
  }

  struct Case {
    const char *srcName;
    double value;
  };
  const bool srcHasInf = specOf(p.src).hasInf;
  const std::array<Case, 3> cases{
      {
          {.srcName = "pinf", .value = HUGE_VAL},
          {.srcName = "ninf", .value = -HUGE_VAL},
          {.srcName = "nzero", .value = -0.0},
      },
  };
  for (const auto &c : cases) {
    if (std::string_view{c.srcName} != "nzero" && !srcHasInf) {
      continue;
    }
    SCOPED_TRACE(::testing::Message() << p.label << " " << c.srcName);
    auto pair = makePair(p.src, p.dst, 1, kDefaultSeed);
    ASSERT_TRUE(pair.ok);

    writeFloatValue(pair.src.mutableCTensor(), 0, c.value);
    runScalar(pair);

    withIntType(p.dst, [&]<typename D>() {
      D want{};
      if (std::string_view{c.srcName} == "pinf") {
        want = referenceSaturate<D>(HUGE_VAL, p.src);
      } else if (std::string_view{c.srcName} == "ninf") {
        want = referenceSaturate<D>(-HUGE_VAL, p.src);
      } else {
        want = D{0};
      }
      EXPECT_EQ(readAs<D>(pair.dst.getCTensor(), 0), want) << c.srcName;
    });
  }

  // NaN via explicit source patterns.
  for (const auto &sv : specialValuesOf(p.src)) {
    const std::string_view name{sv.name};
    if (name != "qnan_pos" && name != "qnan_neg") {
      continue;
    }
    SCOPED_TRACE(::testing::Message() << p.label << " " << name);
    auto pair = makePair(p.src, p.dst, 1, kDefaultSeed);
    ASSERT_TRUE(pair.ok);
    writeRaw(pair.src.mutableCTensor(), 0, sv.pattern);
    runScalar(pair);

    withIntType(p.dst, [&]<typename D>() {
      EXPECT_EQ(readAs<D>(pair.dst.getCTensor(), 0), D{0}) << name;
    });
  }
}

TEST_P(SpecialValueInvariant, DispatchAgreesWithScalarOnSpecials) {
  const tests::casting::PairInfo &p = GetParam();
#ifdef __clang__
  // Kernel bodies call the bf16 C API, whose __bf16 ABI edges are
  // re-narrowed by Clang. See
  // ncore/tests/dtypes/BFloat16ClangLimitations.md.
  if (p.src == kBFloat16 || p.dst == kBFloat16) {
    GTEST_SKIP() << "bf16 pair under Clang __bf16 ABI limitation";
  }
#endif

  const tests::casting::PairInfo *info =
      tests::casting::findPairFor(p.src, p.dst);
  ASSERT_NE(info, nullptr) << p.label;

  for (const auto &sv : specialValuesOf(p.src)) {
    SCOPED_TRACE(::testing::Message() << p.label << " " << sv.name);
    auto scalarPair = makePair(p.src, p.dst, 2, kDefaultSeed);
    auto wrapperPair = makePair(p.src, p.dst, 2, kDefaultSeed);
    ASSERT_TRUE(scalarPair.ok);
    ASSERT_TRUE(wrapperPair.ok);

    for (auto *t : {&scalarPair, &wrapperPair}) {
      writeRaw(t->src.mutableCTensor(), 0, sv.pattern);
      writeRaw(t->src.mutableCTensor(), 1,
               tests::casting::minNormalMagnitude(specOf(p.src)));
    }

    novaStatus_t scalarSt;
    novaStatus_t wrapperSt;
    info->scalar(&scalarPair.src.mutableCTensor(),
                 &scalarPair.dst.mutableCTensor(), &scalarSt);
    info->wrapper(&wrapperPair.src.mutableCTensor(),
                  &wrapperPair.dst.mutableCTensor(), &wrapperSt);
    ASSERT_EQ(scalarSt.err, novaSuccess);
    ASSERT_EQ(wrapperSt.err, novaSuccess);

    const Tensor &srcView = scalarPair.src.getCTensor();
    const Tensor &scalarDst = scalarPair.dst.getCTensor();
    const Tensor &wrapperDst = wrapperPair.dst.getCTensor();
    for (size_t i = 0; i < 2; ++i) {
      if (!isNaNPattern(p.src, readRaw(srcView, i))) {
        EXPECT_EQ(readRaw(scalarDst, i), readRaw(wrapperDst, i))
            << "element=" << i;
        continue;
      }
      if (p.dst == kFloat4E2M1fn) {
        expectNanResult(p, std::string_view{sv.name} == "qnan_neg", wrapperDst,
                        i);
      } else if (isFloatDtype(p.dst)) {
        EXPECT_TRUE(isNaNPattern(p.dst, readRaw(wrapperDst, i)))
            << "element=" << i << " is not a NaN";
      } else {
        EXPECT_EQ(readRaw(wrapperDst, i), UINT64_C(0))
            << "element=" << i << " NaN did not map to 0";
      }
    }
  }
}

TEST(SpecialValueInvariant, PackedFp4LanesCarrySpecialsIndependently) {
  auto pair = makePair(kFloat4E2M1fn, kFloat32, 2, kDefaultSeed);
  ASSERT_TRUE(pair.ok);

  // Byte 0x07: low lane +6.0 (max), high lane +0.0.
  writeRaw(pair.src.mutableCTensor(), 0, 0x7);
  writeRaw(pair.src.mutableCTensor(), 1, 0x0);
  runScalar(pair);

  EXPECT_FLOAT_EQ(tests::casting::readAsF32(pair.dst.getCTensor(), 0), 6.0F);
  EXPECT_FLOAT_EQ(tests::casting::readAsF32(pair.dst.getCTensor(), 1), 0.0F);
  EXPECT_FALSE(signRaw(kFloat32, f32BitsOf(tests::casting::readAsF32(
                                     pair.dst.getCTensor(), 1))));

  // Byte 0x87: low lane -6.0, high lane -0.0. Signs stay per-lane.
  writeRaw(pair.src.mutableCTensor(), 0, 0xF);
  writeRaw(pair.src.mutableCTensor(), 1, 0x8);
  runScalar(pair);

  EXPECT_FLOAT_EQ(tests::casting::readAsF32(pair.dst.getCTensor(), 0), -6.0F);
  const uint32_t negZeroBits =
      f32BitsOf(tests::casting::readAsF32(pair.dst.getCTensor(), 1));
  EXPECT_EQ(negZeroBits, UINT32_C(0x80000000));
}

INSTANTIATE_TEST_SUITE_P(
    AllPairs, SpecialValueInvariant, ::testing::ValuesIn(floatSourcePairs()),
    [](const ::testing::TestParamInfo<tests::casting::PairInfo> &paramInfo) {
      return tests::common::sanitize(paramInfo.param.label);
    });

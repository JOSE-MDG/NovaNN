/**
 * @file RangeAndDensity_test.cpp
 * @brief Numeric-range and spacing tests for the reduced formats.
 *
 * Expectations are exact dyadic doubles. No tolerances are used.
 */

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <string>

#include <ncore/core/dtype.h>
#include <ncore/core/fp_utils.h>
#include <ncore/headeronly/dtypes/bfloat16.hh>
#include <ncore/headeronly/dtypes/fp4_e2m1fn_x2.hh>
#include <ncore/headeronly/dtypes/fp8_e4m3fn.hh>
#include <ncore/headeronly/dtypes/fp8_e5m2.hh>
#include <ncore/headeronly/dtypes/half.hh>

#include <tests/oracle/CastingOracle.hpp>
#include <tests/oracle/FpClassification.hpp>

namespace {

using tests::casting::buildFormatTable;
using tests::casting::FormatSpec;
using tests::casting::FormatUnderTest;
using tests::casting::maxFiniteMagnitude;
using tests::casting::minNormalMagnitude;
using tests::fpc::f32BitsOf;
using tests::fpc::isNaNF32Bits;

/// Documented max-finite bound per format (exact dyadic doubles).
double documentedMaxFinite(const FormatSpec &spec) {
  switch (spec.bias) {
  case 15: // FP16 and E5M2 share the bias; distinguish by mantissa width.
    return spec.manBits == 10 ? 65504.0 : 57344.0;
  case 127:
    // BF16: (2 - 2^-7) * 2^127.
    return std::ldexp(2.0 - std::ldexp(1.0, -7), 127);
  case 7:
    return 448.0;
  case 1:
    return 6.0;
  default:
    ADD_FAILURE() << "unknown format";
    return 0.0;
  }
}

} // namespace

TEST(RangeAndDensity, MaxFiniteMatchesDocumentedBound) {
  auto formats = buildFormatTable();
  for (const FormatUnderTest &fmt : formats) {
    SCOPED_TRACE(fmt.label);
    const double got = fmt.decodeBits(maxFiniteMagnitude(fmt.spec));
    EXPECT_DOUBLE_EQ(got, documentedMaxFinite(fmt.spec)) << fmt.label;

    const double neg =
        fmt.decodeBits(maxFiniteMagnitude(fmt.spec) |
                       (1ULL << (tests::casting::totalBits(fmt.spec) - 1)));
    EXPECT_DOUBLE_EQ(neg, -documentedMaxFinite(fmt.spec)) << fmt.label;
  }
}

TEST(RangeAndDensity, MinNormalAndMinSubnormalMatchBiasModel) {
  auto formats = buildFormatTable();
  for (const FormatUnderTest &fmt : formats) {
    SCOPED_TRACE(fmt.label);
    const FormatSpec &spec = fmt.spec;

    const double minNormal = fmt.decodeBits(minNormalMagnitude(spec));
    EXPECT_DOUBLE_EQ(minNormal, std::ldexp(1.0, 1 - spec.bias)) << fmt.label;

    const double minSub =
        fmt.decodeBits(tests::casting::minSubnormalMagnitude(spec));
    EXPECT_DOUBLE_EQ(minSub, std::ldexp(1.0, 1 - spec.bias - spec.manBits))
        << fmt.label;
  }
}

TEST(RangeAndDensity, NormalBinadeSpacingEqualsUlp) {
  auto formats = buildFormatTable();
  for (const FormatUnderTest &fmt : formats) {
    SCOPED_TRACE(fmt.label);
    const FormatSpec &spec = fmt.spec;
    const uint64_t maxMag = maxFiniteMagnitude(spec);

    for (const int expField : {1, 2}) {
      const uint64_t binadeBase = static_cast<uint64_t>(expField)
                                  << spec.manBits;
      if (binadeBase > maxMag) {
        continue; // FP4's domain ends inside the first normal binade.
      }
      const double ulp = std::ldexp(1.0, expField - spec.bias - spec.manBits);
      // Stay strictly inside this binade: the ULP doubles in the next one.
      const uint64_t binadeEnd =
          ((static_cast<uint64_t>(expField) + 1U) << spec.manBits) - 1U;
      const uint64_t lastPattern =
          std::min(binadeBase + 14U, std::min(binadeEnd - 1U, maxMag));
      for (uint64_t p = binadeBase; p <= lastPattern; ++p) {
        const double v0 = fmt.decodeBits(p);
        const double v1 = fmt.decodeBits(p + 1);
        EXPECT_DOUBLE_EQ(v1 - v0, ulp)
            << fmt.label << " pattern=0x" << std::hex << p;
      }
    }
  }
}

TEST(RangeAndDensity, SubnormalSpacingIsConstant) {
  auto formats = buildFormatTable();
  for (const FormatUnderTest &fmt : formats) {
    SCOPED_TRACE(fmt.label);
    const FormatSpec &spec = fmt.spec;
    const double step = std::ldexp(1.0, 1 - spec.bias - spec.manBits);
    const uint64_t count = (1ULL << spec.manBits);

    double previous = 0.0;
    for (uint64_t man = 1; man < count; ++man) {
      const double value = fmt.decodeBits(man);
      EXPECT_DOUBLE_EQ(value, static_cast<double>(man) * step)
          << fmt.label << " man=" << man;
      EXPECT_GT(value, previous) << fmt.label << " man=" << man;
      previous = value;
    }
  }
}

TEST(RangeAndDensity, PatternWalkIsStrictlyMonotonic) {
  auto formats = buildFormatTable();
  for (const FormatUnderTest &fmt : formats) {
    SCOPED_TRACE(fmt.label);
    const uint64_t maxMag = maxFiniteMagnitude(fmt.spec);

    double previous = -1.0;
    for (uint64_t mag = 0; mag <= maxMag; ++mag) {
      // mag <= maxFiniteMagnitude excludes the reserved exponent fields, so
      // decode cannot produce NaN here.
      const double value = fmt.decodeBits(mag);
      EXPECT_GT(value, previous)
          << fmt.label << " pattern=0x" << std::hex << mag;
      previous = value;
    }
  }
}

TEST(RangeAndDensity, NumericLimitsHalfAgreeWithReferenceModel) {
  using L = std::numeric_limits<ncore::dtypes::Half>;
  auto decode = [](ncore::dtypes::Half h) {
    return static_cast<double>(static_cast<float>(h));
  };

  EXPECT_TRUE(L::has_infinity);
  EXPECT_EQ(L::digits, 11);
  EXPECT_DOUBLE_EQ(decode(L::max()), 65504.0);
  EXPECT_DOUBLE_EQ(decode(L::lowest()), -65504.0);
  EXPECT_DOUBLE_EQ(decode(L::min()), std::ldexp(1.0, -14));
  EXPECT_DOUBLE_EQ(decode(L::denorm_min()), std::ldexp(1.0, -24));
  EXPECT_DOUBLE_EQ(decode(L::epsilon()), std::ldexp(1.0, -10));

  const uint32_t infBits = f32BitsOf(static_cast<float>(decode(L::infinity())));
  EXPECT_TRUE(tests::fpc::isInfF32Bits(infBits));
  const uint32_t nanBits =
      f32BitsOf(static_cast<float>(decode(L::quiet_NaN())));
  EXPECT_TRUE(isNaNF32Bits(nanBits));
}

TEST(RangeAndDensity, NumericLimitsBFloat16AgreeWithReferenceModel) {
  using L = std::numeric_limits<ncore::dtypes::BFloat16>;
  auto decode = [](ncore::dtypes::BFloat16 b) {
    return static_cast<double>(static_cast<float>(b));
  };

  EXPECT_TRUE(L::has_infinity);
  EXPECT_EQ(L::digits, 8);
  EXPECT_DOUBLE_EQ(decode(L::max()),
                   std::ldexp(2.0 - std::ldexp(1.0, -7), 127));
  EXPECT_DOUBLE_EQ(decode(L::lowest()),
                   -std::ldexp(2.0 - std::ldexp(1.0, -7), 127));
  EXPECT_DOUBLE_EQ(decode(L::min()), std::ldexp(1.0, -126));
  EXPECT_DOUBLE_EQ(decode(L::denorm_min()), std::ldexp(1.0, -133));
  EXPECT_DOUBLE_EQ(decode(L::epsilon()), std::ldexp(1.0, -7));

  const uint32_t infBits = f32BitsOf(static_cast<float>(decode(L::infinity())));
  EXPECT_TRUE(tests::fpc::isInfF32Bits(infBits));
  const uint32_t nanBits =
      f32BitsOf(static_cast<float>(decode(L::quiet_NaN())));
  EXPECT_TRUE(isNaNF32Bits(nanBits));
}

TEST(RangeAndDensity, NumericLimitsFp8E4M3AgreeWithReferenceModel) {
  using L = std::numeric_limits<ncore::dtypes::Float8_e4m3fn>;
  auto decode = [](ncore::dtypes::Float8_e4m3fn v) {
    return static_cast<double>(static_cast<float>(v));
  };

  EXPECT_FALSE(L::has_infinity);
  EXPECT_EQ(L::digits, 4);
  EXPECT_DOUBLE_EQ(decode(L::max()), 448.0);
  EXPECT_DOUBLE_EQ(decode(L::lowest()), -448.0);
  EXPECT_DOUBLE_EQ(decode(L::min()), std::ldexp(1.0, -6));
  EXPECT_DOUBLE_EQ(decode(L::denorm_min()), std::ldexp(1.0, -9));
  EXPECT_DOUBLE_EQ(decode(L::epsilon()), std::ldexp(1.0, -3));

  const uint32_t nanBits =
      f32BitsOf(static_cast<float>(decode(L::quiet_NaN())));
  EXPECT_TRUE(isNaNF32Bits(nanBits));
}

TEST(RangeAndDensity, NumericLimitsFp8E5M2AgreeWithReferenceModel) {
  using L = std::numeric_limits<ncore::dtypes::Float8_e5m2>;
  auto decode = [](ncore::dtypes::Float8_e5m2 v) {
    return static_cast<double>(static_cast<float>(v));
  };

  EXPECT_TRUE(L::has_infinity);
  EXPECT_EQ(L::digits, 3);
  EXPECT_DOUBLE_EQ(decode(L::max()), 57344.0);
  EXPECT_DOUBLE_EQ(decode(L::lowest()), -57344.0);
  EXPECT_DOUBLE_EQ(decode(L::min()), std::ldexp(1.0, -14));
  EXPECT_DOUBLE_EQ(decode(L::denorm_min()), std::ldexp(1.0, -16));
  EXPECT_DOUBLE_EQ(decode(L::epsilon()), std::ldexp(1.0, -2));

  const uint32_t infBits = f32BitsOf(static_cast<float>(decode(L::infinity())));
  EXPECT_TRUE(tests::fpc::isInfF32Bits(infBits));
  const uint32_t nanBits =
      f32BitsOf(static_cast<float>(decode(L::quiet_NaN())));
  EXPECT_TRUE(isNaNF32Bits(nanBits));
}

TEST(RangeAndDensity, NumericLimitsFp4AgreeWithReferenceModel) {
  using L = std::numeric_limits<ncore::dtypes::Float4_e2m1fn>;
  auto decode = [](ncore::dtypes::Float4_e2m1fn v) {
    return static_cast<double>(static_cast<float>(v));
  };

  EXPECT_FALSE(L::has_infinity);
  EXPECT_EQ(L::digits, 2);
  EXPECT_DOUBLE_EQ(decode(L::max()), 6.0);
  EXPECT_DOUBLE_EQ(decode(L::lowest()), -6.0);
  EXPECT_DOUBLE_EQ(decode(L::min()), 1.0);
  EXPECT_DOUBLE_EQ(decode(L::denorm_min()), 0.5);
  // Conventional machine epsilon: the gap between 1.0 and the next
  // representable value (1.5), i.e. 0.5.
  EXPECT_DOUBLE_EQ(decode(L::epsilon()), 0.5);
}

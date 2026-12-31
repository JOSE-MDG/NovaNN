/**
 * @file IEEESemantic_test.cpp
 * @brief Semantic property tests for the reduced-precision conversions.
 *
 * Pins exact rounding ties, monotonicity, idempotence, sign symmetry, and
 * the per-format overflow policy with literals derived from the formats.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <vector>

#include <ncore/core/dtype.h>
#include <ncore/core/fp_utils.h>
#include <ncore/headeronly/dtypes/bfloat16.hh>
#include <ncore/headeronly/dtypes/fp4_e2m1fn_x2.hh>
#include <ncore/headeronly/wrappers/generator.hh>

#include <tests/oracle/CastingOracle.hpp>
#include <tests/oracle/FpClassification.hpp>
#include <tests/rng/Fill.hpp>

namespace {

using tests::casting::buildFormatTable;
using tests::casting::FormatSpec;
using tests::casting::FormatUnderTest;
using tests::fpc::f32BitsOf;
using tests::fpc::f32FromBits;
using tests::fpc::isInfF32Bits;
using tests::rng::kDefaultSeed;

/// One RNE tie point: value plus expected even/lower/upper patterns.
struct TiePoint {
  double value;
  uint64_t expectedEven;
  uint64_t lowerNeighbor;
  uint64_t upperNeighbor;
};

/// Tie tables per format index (matches buildFormatTable() order).
constexpr std::array<std::array<TiePoint, 2>, 5> kTieTables{
    {
        // fp16
        {
            {
                {
                    .value = 1.00048828125,
                    .expectedEven = 0x3C00,
                    .lowerNeighbor = 0x3C00,
                    .upperNeighbor = 0x3C01,
                }, // midpoint(1.0, 1+2^-10)
                {
                    .value = 1.00146484375,
                    .expectedEven = 0x3C02,
                    .lowerNeighbor = 0x3C01,
                    .upperNeighbor = 0x3C02,
                }, // midpoint(1+2^-10, +2ulp)
            },
        },
        // bf16
        {
            {
                {
                    .value = 1.00390625,
                    .expectedEven = 0x3F80,
                    .lowerNeighbor = 0x3F80,
                    .upperNeighbor = 0x3F81,
                }, // midpoint(1.0, 1+2^-7)
                {
                    .value = 1.01171875,
                    .expectedEven = 0x3F82,
                    .lowerNeighbor = 0x3F81,
                    .upperNeighbor = 0x3F82,
                },
            },
        },
        // fp8e4m3
        {
            {
                {
                    .value = 1.0625,
                    .expectedEven = 0x38,
                    .lowerNeighbor = 0x38,
                    .upperNeighbor = 0x39,
                }, // midpoint(1.0, 1.125)
                {
                    .value = 17.0,
                    .expectedEven = 0x58,
                    .lowerNeighbor = 0x58,
                    .upperNeighbor = 0x59,
                }, // midpoint(16.0, 18.0)
            },
        },
        // fp8e5m2
        {
            {
                // 2-bit mantissa: ULP(1) = 0.25, so midpoints sit at x.125 steps.
                {
                    .value = 1.125,
                    .expectedEven = 0x3C,
                    .lowerNeighbor = 0x3C,
                    .upperNeighbor = 0x3D,
                }, // midpoint(1.0, 1.25); even q=4
                {
                    .value = 1.375,
                    .expectedEven = 0x3E,
                    .lowerNeighbor = 0x3D,
                    .upperNeighbor = 0x3E,
                }, // midpoint(1.25, 1.5); even q=6
            },
        },
        // fp4e2m1
        {
            {
                {
                    .value = 0.25,
                    .expectedEven = 0x0,
                    .lowerNeighbor = 0x0,
                    .upperNeighbor = 0x1,
                },
                {
                    .value = 0.75,
                    .expectedEven = 0x2,
                    .lowerNeighbor = 0x1,
                    .upperNeighbor = 0x2,
                },
            },
        },
    },
};

/// Extra FP4 ties beyond the two-slot table above.
constexpr std::array<TiePoint, 5> kFp4ExtraTies{
    {
        {
            .value = 1.25,
            .expectedEven = 0x2,
            .lowerNeighbor = 0x2,
            .upperNeighbor = 0x3,
        },
        {
            .value = 1.75,
            .expectedEven = 0x4,
            .lowerNeighbor = 0x3,
            .upperNeighbor = 0x4,
        },
        {
            .value = 2.5,
            .expectedEven = 0x4,
            .lowerNeighbor = 0x4,
            .upperNeighbor = 0x5,
        },
        {
            .value = 3.5,
            .expectedEven = 0x6,
            .lowerNeighbor = 0x5,
            .upperNeighbor = 0x6,
        },
        {
            .value = 5.0,
            .expectedEven = 0x6,
            .lowerNeighbor = 0x6,
            .upperNeighbor = 0x7,
        }, // Ties to even: 4.0 wins over 6.0.
    },
};

/// Sign-magnitude ordering rank of a raw pattern within one format.
int64_t patternRank(uint64_t pattern, const tests::casting::FormatSpec &spec) {
  const uint64_t total = static_cast<uint64_t>(tests::casting::totalBits(spec));
  const uint64_t magnitude = pattern & ((1ULL << (total - 1)) - 1ULL);
  const bool neg = (pattern >> (total - 1)) != 0ULL;
  return neg ? -static_cast<int64_t>(magnitude)
             : static_cast<int64_t>(magnitude);
}

} // namespace

TEST(IEEESemantic, MidpointsRoundToEvenMantissa) {
  auto formats = buildFormatTable();
  for (size_t f = 0; f < formats.size(); ++f) {
    const FormatUnderTest &fmt = formats[f];
    SCOPED_TRACE(fmt.label);

    for (const TiePoint &tie : kTieTables[f]) {
      EXPECT_EQ(fmt.encodeBits(tie.value), tie.expectedEven)
          << fmt.label << " tie=" << tie.value;

      // Neighbors are taken in float space: the encoders consume floats,
      // and a double-space nextafter would round straight back to the tie.
      const float tieF = static_cast<float>(tie.value);
      const double below = static_cast<double>(std::nextafterf(tieF, 0.0F));
      const double above = static_cast<double>(
          std::nextafterf(tieF, std::numeric_limits<float>::infinity()));
      EXPECT_EQ(fmt.encodeBits(below), tie.lowerNeighbor)
          << fmt.label << " below=" << below;
      EXPECT_EQ(fmt.encodeBits(above), tie.upperNeighbor)
          << fmt.label << " above=" << above;
    }
  }

  // FP4 has seven documented midpoints. Five more live in kFp4ExtraTies.
  const FormatUnderTest &fp4 = formats[4];
  for (const TiePoint &tie : kFp4ExtraTies) {
    EXPECT_EQ(fp4.encodeBits(tie.value), tie.expectedEven)
        << "fp4 tie=" << tie.value;
    const float tieF = static_cast<float>(tie.value);
    const double below = static_cast<double>(std::nextafterf(tieF, 0.0F));
    const double above = static_cast<double>(
        std::nextafterf(tieF, std::numeric_limits<float>::infinity()));
    EXPECT_EQ(fp4.encodeBits(below), tie.lowerNeighbor)
        << "fp4 below=" << below;
    EXPECT_EQ(fp4.encodeBits(above), tie.upperNeighbor)
        << "fp4 above=" << above;
  }
}

TEST(IEEESemantic, QuantizationIsMonotonic) {
  auto formats = buildFormatTable();
  for (const FormatUnderTest &fmt : formats) {
    SCOPED_TRACE(fmt.label);

    std::vector<double> values;
    values.reserve(2048);

    // Geometric ladder spanning several binades around 1.0.
    for (int e = -24; e <= 16; ++e) {
      const double base = std::ldexp(1.0, e);
      values.push_back(std::nextafter(base, 0.0));
      values.push_back(base);
      values.push_back(
          std::nextafter(base, std::numeric_limits<double>::infinity()));
      values.push_back(base * 1.25);
      values.push_back(base * 1.5);
    }

    // Seeded pseudo-random mantissas inside [1, 2) scaled across binades.
    std::vector<uint32_t> draws(2048);
    ncore::wrappers::GeneratorCXX rng(RngEngine::Philox4x32, kDeviceCPU,
                                      kDefaultSeed);
    ASSERT_EQ(rng.fillU32(draws.data(), draws.size()).err, novaSuccess);
    for (int i = 0; i < 1024; ++i) {
      const double frac =
          1.0 +
          (static_cast<double>(
               draws[static_cast<size_t>(2) * static_cast<size_t>(i)] >> 8) /
           16777216.0);
      const int e =
          -20 +
          static_cast<int>(
              draws[(static_cast<size_t>(2) * static_cast<size_t>(i)) + 1] %
              32U);
      values.push_back(frac * std::ldexp(1.0, e));
    }

    std::sort(values.begin(), values.end());

    int64_t previousRank = std::numeric_limits<int64_t>::min();
    for (const double v : values) {
      const int64_t rank = patternRank(fmt.encodeBits(v), fmt.spec);
      EXPECT_GE(rank, previousRank) << fmt.label << " non-monotonic at v=" << v;
      previousRank = rank;
    }
  }
}

TEST(IEEESemantic, QuantizationIsIdempotent) {
  auto formats = buildFormatTable();
  for (const FormatUnderTest &fmt : formats) {
    SCOPED_TRACE(fmt.label);
    const FormatSpec &spec = fmt.spec;
    const uint64_t maxFinite = tests::casting::maxFiniteMagnitude(spec);

    const auto isNaNPattern = [&spec](uint64_t p) {
      if (!spec.hasNan) {
        return false;
      }
      const uint64_t maxExpField = (1ULL << spec.expBits) - 1ULL;
      const uint64_t expField = (p >> spec.manBits) & maxExpField;
      const uint64_t man = p & ((1ULL << spec.manBits) - 1ULL);
      return expField == maxExpField && man != 0ULL;
    };

    for (uint64_t magnitude = 0; magnitude <= maxFinite; ++magnitude) {
      for (const uint64_t sign : {uint64_t{0}, uint64_t{1}}) {
        const uint64_t pattern =
            (sign << (tests::casting::totalBits(spec) - 1)) | magnitude;
        if (isNaNPattern(pattern)) {
          continue;
        }
        const double decoded = fmt.decodeBits(pattern);
        if (isInfF32Bits(f32BitsOf(static_cast<float>(decoded)))) {
          continue; // Overflow policy target; not part of the projection.
        }
        const uint64_t once = fmt.encodeBits(decoded);
        ASSERT_EQ(once, pattern)
            << fmt.label << " first encode drifted, pattern=0x" << std::hex
            << pattern;
        const uint64_t twice = fmt.encodeBits(fmt.decodeBits(once));
        EXPECT_EQ(twice, once) << fmt.label << " not idempotent, pattern=0x"
                               << std::hex << pattern;
      }
    }
  }
}

TEST(IEEESemantic, SignSymmetryHolds) {
  auto formats = buildFormatTable();
  for (const FormatUnderTest &fmt : formats) {
    SCOPED_TRACE(fmt.label);
    const uint64_t signBit = 1ULL << (tests::casting::totalBits(fmt.spec) - 1);

    std::vector<uint32_t> draws(1024);
    ncore::wrappers::GeneratorCXX rng(RngEngine::Philox4x32, kDeviceCPU,
                                      kDefaultSeed, 1U);
    ASSERT_EQ(rng.fillU32(draws.data(), draws.size()).err, novaSuccess);
    for (int i = 0; i < 512; ++i) {
      const double frac =
          1.0 +
          (static_cast<double>(
               draws[static_cast<size_t>(2) * static_cast<size_t>(i)] >> 8) /
           16777216.0);
      const int e =
          -12 +
          static_cast<int>(
              draws[(static_cast<size_t>(2) * static_cast<size_t>(i)) + 1] %
              20U);
      const double v = frac * std::ldexp(1.0, e);

      const uint64_t positive = fmt.encodeBits(v);
      const uint64_t negative = fmt.encodeBits(-v);
      EXPECT_EQ(negative, positive | signBit)
          << fmt.label << " asymmetry at v=" << v;
    }
    // Signed zero included explicitly.
    EXPECT_EQ(fmt.encodeBits(-0.0), fmt.encodeBits(0.0) | signBit);
  }
}

/**
 * @brief Pins each format's overflow policy at one boundary pair: the largest
 * finite-representable input stays put and the next representable input
 * crosses to inf / max-finite per policy.
 */
TEST(IEEESemantic, OverflowBoundaryRoundsPerPolicy) {
  auto formats = buildFormatTable();

  // FP16: 65519 rounds to max finite. 65520 (the overflow midpoint) -> inf.
  EXPECT_EQ(formats[0].encodeBits(65519.0), UINT64_C(0x7BFF));
  EXPECT_EQ(formats[0].encodeBits(65520.0), UINT64_C(0x7C00));

  // BF16: f32 bit patterns bracketing the overflow midpoint
  // (midpoint between max finite and the hypothetical next value).
  EXPECT_EQ(
      formats[1].encodeBits(static_cast<double>(f32FromBits(0x7F7F7FFFU))),
      UINT64_C(0x7F7F));
  EXPECT_EQ(
      formats[1].encodeBits(static_cast<double>(f32FromBits(0x7F7F8000U))),
      UINT64_C(0x7F80));

  // E4M3FN: saturates to max finite. No infinity exists.
  EXPECT_EQ(formats[2].encodeBits(460.0), UINT64_C(0x7E));
  EXPECT_EQ(formats[2].encodeBits(464.0), UINT64_C(0x7E));
  EXPECT_EQ(formats[2].encodeBits(480.0), UINT64_C(0x7E));

  // E5M2: max finite 57344 and the exact 61440 overflow midpoint to infinity.
  EXPECT_EQ(formats[3].encodeBits(61439.0), UINT64_C(0x7B));
  EXPECT_EQ(formats[3].encodeBits(61440.0), UINT64_C(0x7C));

  // FP4: saturates at 6.0. The 5.0 tie rounds DOWN to 4.0 (ties-to-even).
  EXPECT_EQ(formats[4].encodeBits(5.0), UINT64_C(0x6));
  EXPECT_EQ(formats[4].encodeBits(5.5), UINT64_C(0x7));
  EXPECT_EQ(formats[4].encodeBits(100.0), UINT64_C(0x7));
}

/**
 * @file Float8_e8m0fnu_test.cpp
 * @brief Exhaustive bit-pattern tests for the E8M0 scale factor.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#include <ncore/core/dtype.h>
#include <ncore/core/fp_utils.h>
#include <ncore/headeronly/dtypes/fp8_e8m0fnu.hh>
#include <ncore/headeronly/wrappers/generator.hh>
#include <ncore/headeronly/wrappers/tensor.hh>

#include <tests/common/Status.hpp>
#include <tests/oracle/CastingOracle.hpp>
#include <tests/oracle/FpClassification.hpp>

namespace {

using ncore::dtypes::Float8_e8m0fnu;

/// Total number of E8M0 storage patterns.
constexpr uint32_t kE8M0Patterns = 0x100U;

using tests::common::expectOk;
using tests::fpc::f32BitsOf;
using tests::fpc::f32FromBits;
using tests::fpc::isInfF32Bits;
using tests::fpc::isNaNF32Bits;

/// @brief Independent decode reference: exact float32 pattern for an E8M0 byte.
uint32_t referenceDecodeBitsE8M0(uint8_t bits) {
  if (bits == UINT8_C(0x00)) {
    return UINT32_C(0x00400000); // The f32 subnormal 2^-127.
  }
  if (bits == UINT8_C(0xFF)) {
    return UINT32_C(0x7F800001); // Quiet NaN.
  }
  return static_cast<uint32_t>(bits) << 23;
}

/**
 * @brief Independent RNE encode reference for E8M0.
 *
 * Uses exact dyadic arithmetic in double instead of the kernel's bit fields,
 * mirroring PyTorch's Float8_e8m0fnu reference. NaN and infinity map to 0xFF,
 * normals round at fractional 1.5, and subnormals above 2^-127 bump up. No
 * upper clamp is applied: larger normals legitimately overflow to 0xFF.
 */
uint8_t referenceEncodeRneE8M0(float v) {
  if (isNaNF32Bits(f32BitsOf(v)) || isInfF32Bits(f32BitsOf(v))) {
    return UINT8_C(0xFF);
  }
  const double w = static_cast<double>(std::fabs(v));
  if (w <= 0.0) {
    return UINT8_C(0x00); // Zero keeps exponent field 0 -> scale 0x00.
  }
  if (w < std::ldexp(1.0, -126)) {
    // Subnormal band: strictly above 2^-127 takes the next scale 0x01.
    return w > std::ldexp(1.0, -127) ? UINT8_C(0x01) : UINT8_C(0x00);
  }
  int e2 = 0;
  const double frac = std::frexp(w, &e2); // w = frac * 2^e2, frac in [0.5, 1).
  const double m = 2.0 * frac;            // In [1, 2).
  long long k = e2 - 1;
  if (m >= 1.5) {
    ++k; // Normal inputs carry the implied 1 as their lsb.
  }
  return static_cast<uint8_t>(k + 127);
}

/**
 * @brief Independent round-up reference (cuBLASLt UE8M0 derivation): keep the
 * exponent when the magnitude is an exact power of two, add one step
 * otherwise, clamp to the largest finite pattern 0xFE.
 */
uint8_t referenceEncodeRoundupE8M0(float v) {
  if (isNaNF32Bits(f32BitsOf(v)) || isInfF32Bits(f32BitsOf(v))) {
    return UINT8_C(0xFF);
  }
  const double w = static_cast<double>(std::fabs(v));
  if (w <= 0.0) {
    return UINT8_C(0x00);
  }
  int e2 = 0;
  const double frac = std::frexp(w, &e2);
  const double m = 2.0 * frac;
  long long k = e2 - 1 + (m > 1.0 ? 1 : 0);
  k = std::max<long long>(k, -127);
  k = std::min<long long>(k, 127);
  return static_cast<uint8_t>(k + 127);
}

/// Mantissa patterns covering every decision boundary of the encode.
constexpr std::array<uint32_t, 11> kMantissaCorners{
    {
        0x000000U, // Exact power of two.
        0x000001U, // One ulp above a power of two.
        0x1FFFFFU, // All low bits set, guard bit clear.
        0x200000U, // Round bit set only.
        0x3FFFFFU, // Guard and round set.
        0x400000U, // Exact tie (guard set, round and sticky clear).
        0x400001U, // One ulp past the exact tie.
        0x600000U, // Upper halfway fraction (m = 1.5).
        0x600001U, // Just above the upper halfway fraction.
        0x7FFFFEU, // Two ulps below the next binade boundary.
        0x7FFFFFU, // Largest mantissa of the binade.
    },
};

} // namespace

/// @brief All 256 patterns decode to the exact float32 reference bits.
TEST(BitPatternIdentityFloat8_e8m0fnu, AllPatternsDecodeToReferenceValue) {
  for (uint32_t b = 0; b < kE8M0Patterns; ++b) {
    const auto bits = static_cast<uint8_t>(b);
    const uint32_t want = referenceDecodeBitsE8M0(bits);
    EXPECT_EQ(fp8e8m0fnu_to_f32_bits(bits), want)
        << "pattern=0x" << std::hex << b;
    EXPECT_EQ(f32BitsOf(ncore::dtypes::detail::fp8e8m0fnu_to_fp32_value(bits)),
              want)
        << "pattern=0x" << std::hex << b;
    const Float8_e8m0fnu wrapped{bits, Float8_e8m0fnu::from_bits()};
    EXPECT_EQ(f32BitsOf(static_cast<float>(wrapped)), want)
        << "pattern=0x" << std::hex << b;
  }
}

/// @brief Struct decode then re-encode is the identity for every pattern.
TEST(BitPatternIdentityFloat8_e8m0fnu,
     StructDecodeReencodeIsIdentityForAllPatterns) {
  for (uint32_t b = 0; b < kE8M0Patterns; ++b) {
    const auto bits = static_cast<uint8_t>(b);
    const Float8_e8m0fnu value{bits, Float8_e8m0fnu::from_bits()};
    const float widened = static_cast<float>(value);
    const Float8_e8m0fnu back = widened;
    EXPECT_EQ(back.x, bits) << "pattern=0x" << std::hex << b;
  }
}

/// @brief Bit-level widening matches floating-point decode for every byte.
TEST(BitPatternIdentityFloat8_e8m0fnu, ToF32BitsMatchesNumericDecode) {
  for (uint32_t b = 0; b < kE8M0Patterns; ++b) {
    const auto bits = static_cast<uint8_t>(b);
    const uint32_t viaBitApi = fp8e8m0fnu_to_f32_bits(bits);
    const uint32_t viaNumeric = f32BitsOf(fp8e8m0fnu_to_float(bits));
    EXPECT_EQ(viaBitApi, viaNumeric) << "pattern=0x" << std::hex << b;
  }
}

/// @brief Encoding a decoded float32 pattern recovers the E8M0 byte.
TEST(BitPatternIdentityFloat8_e8m0fnu, FromF32BitsInvertsToF32Bits) {
  for (uint32_t b = 0; b < kE8M0Patterns; ++b) {
    const auto bits = static_cast<uint8_t>(b);
    EXPECT_EQ(fp8e8m0fnu_from_f32_bits(fp8e8m0fnu_to_f32_bits(bits)), bits)
        << "pattern=0x" << std::hex << b;
    EXPECT_EQ(fp8e8m0fnu_from_float(fp8e8m0fnu_to_float(bits)), bits)
        << "pattern=0x" << std::hex << b;
  }
}

/// @brief Float encoding matches the independent round-to-nearest-even reference.
TEST(BitPatternIdentityFloat8_e8m0fnu, FromFloatMatchesReferenceEncodeRne) {
  const std::array<uint32_t, 18> cornerBits{
      {
          UINT32_C(0x7FC00000), // qNaN.
          UINT32_C(0x7F800000), // +inf.
          UINT32_C(0xFF800000), // -inf (sign ignored).
          UINT32_C(0x00000000), // +0 -> lowest scale.
          UINT32_C(0x80000000), // -0 -> lowest scale, sign ignored.
          UINT32_C(0x00000001), // Min subnormal, stays at the bottom scale.
          UINT32_C(0x00200000), // 2^-128, below the smallest scale.
          UINT32_C(0x00400000), // Exactly 2^-127, the smallest scale itself.
          UINT32_C(0x00600000), // 1.5 * 2^-127: subnormal above 2^-127 bumps.
          UINT32_C(0x00800000), // Exactly 2^-126, first normal exponent field.
          UINT32_C(0x3F800000), // 1.0.
          UINT32_C(0x3FC00000), // 1.5: tie on a normal, rounds up.
          UINT32_C(0x40400000), // 3.0: halfway between 2 and 4, rounds up.
          UINT32_C(0x43000000), // 128.0.
          UINT32_C(0x43000001), // One ulp past 128.
          UINT32_C(0x7F000000), // 2^127.
          UINT32_C(0x7F7FFFFF), // Float32 max overflows the format to 0xFF.
          UINT32_C(0x7F000001), // Tiny ulp above 2^127 stays at 0xFE.
      },
  };
  for (const uint32_t bits : cornerBits) {
    const float v = f32FromBits(bits);
    EXPECT_EQ(fp8e8m0fnu_from_float(v), referenceEncodeRneE8M0(v))
        << "float32 bits=0x" << std::hex << bits;
  }

  // Every exponent field crossed with the decision-boundary mantissas.
  for (uint32_t exp = 0; exp < 0xFFU; ++exp) {
    for (const uint32_t mant : kMantissaCorners) {
      const uint32_t bits = (exp << 23) | mant;
      const float v = f32FromBits(bits);
      EXPECT_EQ(fp8e8m0fnu_from_float(v), referenceEncodeRneE8M0(v))
          << "float32 bits=0x" << std::hex << bits;
    }
  }

  // Deterministic random sweep over the full bit space.
  std::vector<uint32_t> draws(4096);
  ncore::wrappers::GeneratorCXX rng(RngEngine::Philox4x32, kDeviceCPU, 1U);
  expectOk(rng.fillU32(draws.data(), draws.size()), "random sweep");
  for (size_t i = 0; i < draws.size(); ++i) {
    const float v = f32FromBits(draws[i]);
    EXPECT_EQ(fp8e8m0fnu_from_float(v), referenceEncodeRneE8M0(v))
        << "float32 bits=0x" << std::hex << draws[i] << " at " << i;
  }
}

/// @brief Round-up encoding matches the cuBLASLt derivation.
TEST(BitPatternIdentityFloat8_e8m0fnu, RoundupMatchesCublasltDerivation) {
  // Absolute expectations for the documented behavior.
  struct Case {
    uint32_t bits;
    uint8_t want;
    const char *what;
  };
  const std::array<Case, 11> cases{
      {
          {.bits = UINT32_C(0x7FC00000), .want = UINT8_C(0xFF), .what = "qNaN"},
          {.bits = UINT32_C(0x7F800000), .want = UINT8_C(0xFF), .what = "+inf"},
          {.bits = UINT32_C(0x00000000), .want = UINT8_C(0x00), .what = "zero"},
          {
              .bits = UINT32_C(0x00400000),
              .want = UINT8_C(0x00),
              .what = "2^-127 exact",
          },
          {
              .bits = UINT32_C(0x00800000),
              .want = UINT8_C(0x01),
              .what = "2^-126 exact keeps exponent",
          },
          {
              .bits = UINT32_C(0x00080000),
              .want = UINT8_C(0x00),
              .what = "tiny subnormal clamps low",
          },
          {
              .bits = UINT32_C(0x3F800000),
              .want = UINT8_C(0x7F),
              .what = "1.0 exact keeps exponent",
          },
          {
              .bits = UINT32_C(0x3F8CCCCD),
              .want = UINT8_C(0x80),
              .what = "1.1 rounds up to 2",
          },
          {
              .bits = UINT32_C(0x405FFFFF),
              .want = UINT8_C(0x81),
              .what = "non-power rounds up a binade",
          },
          {
              .bits = UINT32_C(0x7F000000),
              .want = UINT8_C(0xFE),
              .what = "2^127 exact",
          },
          {
              .bits = UINT32_C(0x7F7FFFFF),
              .want = UINT8_C(0xFE),
              .what = "f32 max clamps, never NaN",
          },
      },
  };
  for (const Case &c : cases) {
    const uint8_t got = fp8e8m0fnu_roundup_from_float(f32FromBits(c.bits));
    EXPECT_EQ(got, c.want) << c.what << " (float32 bits=0x" << std::hex
                           << c.bits << ")";
  }

  // Reference agreement over exponents, corner mantissas, and random bits.
  for (uint32_t exp = 0; exp < 0xFFU; ++exp) {
    for (const uint32_t mant : kMantissaCorners) {
      const uint32_t bits = (exp << 23) | mant;
      const float v = f32FromBits(bits);
      EXPECT_EQ(fp8e8m0fnu_roundup_from_float(v), referenceEncodeRoundupE8M0(v))
          << "float32 bits=0x" << std::hex << bits;
    }
  }
  std::vector<uint32_t> draws(4096);
  ncore::wrappers::GeneratorCXX rng(RngEngine::Philox4x32, kDeviceCPU, 2U);
  expectOk(rng.fillU32(draws.data(), draws.size()), "roundup sweep");
  for (size_t i = 0; i < draws.size(); ++i) {
    const float v = f32FromBits(draws[i]);
    EXPECT_EQ(fp8e8m0fnu_roundup_from_float(v), referenceEncodeRoundupE8M0(v))
        << "float32 bits=0x" << std::hex << draws[i] << " at " << i;
  }
}

/// @brief Only the Float32 and E8M0 pair exposes cast kernels.
TEST(BitPatternIdentityFloat8_e8m0fnu, PairRegistryResolvesExactlyTwoKernels) {
  EXPECT_TRUE(cast_supported(kFloat32, kFloat8E8M0fnu));
  EXPECT_TRUE(cast_supported(kFloat8E8M0fnu, kFloat32));

  for (size_t i = 0; i < NUM_DTYPES; ++i) {
    const DType_ d = {
        .tag = static_cast<DTypeTag>(i),
        .abbr = nullptr,
        .repr = nullptr,
    };
    if (d == kFloat32 || d == kFloat8E8M0fnu) {
      continue;
    }
    EXPECT_FALSE(cast_supported(d, kFloat8E8M0fnu)) << "dtype index=" << i;
    EXPECT_FALSE(cast_supported(kFloat8E8M0fnu, d)) << "dtype index=" << i;
  }
  EXPECT_FALSE(cast_supported(kFloat8E8M0fnu, kFloat8E8M0fnu));
}

/// @brief E8M0 tensors classify as floating, never integer.
TEST(BitPatternIdentityFloat8_e8m0fnu, TensorClassificationMatchesFormat) {
  novaStatus_t st{};
  ncore::wrappers::TensorCXX ten({4}, kFloat8E8M0fnu, kDeviceCPU, false, false,
                                 &st);
  ASSERT_EQ(st.err, novaSuccess);
  Tensor view = ten.getCTensor();

  EXPECT_TRUE(is_floating(&view));
  EXPECT_FALSE(is_integer(&view));
  EXPECT_FALSE(is_signed_integer(&view));
  EXPECT_FALSE(is_unsigned_integer(&view));
  EXPECT_FALSE(is_quantized_signed_integer(&view));
  EXPECT_FALSE(is_quantized_unsigned_integer(&view));
}

/// @brief End-to-end casts match scalar kernels over boundary values.
TEST(BitPatternIdentityFloat8_e8m0fnu, CastEndToEndMatchesScalarKernel) {
  const std::array<uint32_t, 20> inputBits{
      {
          UINT32_C(0x00000000), // 0.0 -> 0x00.
          UINT32_C(0x80000000), // -0.0, sign ignored -> 0x00.
          UINT32_C(0x3F800000), // 1.0 -> 0x7F (scale 2^0).
          UINT32_C(0x3F8CCCCD), // 1.1 -> 0x7F (below the halfway fraction).
          UINT32_C(0x00400000), // 2^-127 -> 0x00.
          UINT32_C(0x40400000), // 3.0 -> 0x81 (halfway tie rounds up to 4.0).
          UINT32_C(0x43000000), // 128.0 -> 0x86 (exact scale 2^7).
          UINT32_C(0x7F000000), // 2^127 -> 0xFE.
          UINT32_C(0x7F7FFFFF), // f32 max -> 0xFF (overflow leg).
          UINT32_C(0x7FC00000), // qNaN -> 0xFF.
          UINT32_C(0x3F800001), // 1.0 + 1 ulp -> 0x80.
          UINT32_C(0x3F7FFFFF), // 1.0 - 1 ulp -> 0x7F.
          UINT32_C(0x40000000), // 2.0 -> 0x80 (exact scale 2^1).
          UINT32_C(0x3F400000), // 0.75 -> 0x7E (below the 1.0 midpoint).
          UINT32_C(0x7F7FFFFE), // f32 max with low mantissa bit clear.
          UINT32_C(0xFF7FFFFF), // negative max, sign ignored.
          UINT32_C(0x00800000), // minimum normal -> 0x01.
          UINT32_C(0x00800001), // minimum normal + 1 ulp -> 0x02.
          UINT32_C(0xFF800000), // -inf -> 0xFF.
          UINT32_C(0x7F800001), // signaling NaN -> 0xFF.
      },
  };
  constexpr size_t kCount = inputBits.size();

  auto dispatchPair =
      tests::casting::makePair(kFloat32, kFloat8E8M0fnu, kCount, 1U);
  ASSERT_TRUE(dispatchPair.ok);
  for (size_t i = 0; i < kCount; ++i) {
    tests::casting::writeRaw(dispatchPair.src.mutableCTensor(), i,
                             inputBits[i]);
  }

  const novaStatus_t dispatchSt =
      cast(&dispatchPair.src.mutableCTensor(),
           &dispatchPair.dst.mutableCTensor(), kFloat8E8M0fnu);
  ASSERT_EQ(dispatchSt.err, novaSuccess);

  for (size_t i = 0; i < kCount; ++i) {
    const float v = f32FromBits(inputBits[i]);
    const uint8_t scalar = fp8e8m0fnu_from_float(v);
    const uint8_t viaCast = static_cast<uint8_t>(
        tests::casting::readRaw(dispatchPair.dst.getCTensor(), i));
    EXPECT_EQ(viaCast, scalar)
        << "idx=" << i << " bits=0x" << std::hex << inputBits[i];
  }

  // Cast back to f32: the decode must be bit-exactly the scalar kernel's.
  const novaStatus_t backSt =
      cast(&dispatchPair.dst.mutableCTensor(),
           &dispatchPair.src.mutableCTensor(), kFloat32);
  ASSERT_EQ(backSt.err, novaSuccess);
  for (size_t i = 0; i < kCount; ++i) {
    const uint32_t reconstituted = static_cast<uint32_t>(
        tests::casting::readRaw(dispatchPair.src.getCTensor(), i));
    const uint32_t want = referenceDecodeBitsE8M0(
        fp8e8m0fnu_from_float(f32FromBits(inputBits[i])));
    EXPECT_EQ(reconstituted, want)
        << "idx=" << i << " bits=0x" << std::hex << inputBits[i];
  }
}

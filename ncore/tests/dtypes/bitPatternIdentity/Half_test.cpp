/**
 * @file Half_test.cpp
 * @brief Exhaustive bit-pattern identity tests for IEEE 754 binary16.
 */

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>

#include <ncore/core/dtype.h>
#include <ncore/core/fp_utils.h>
#include <ncore/headeronly/dtypes/half.hh>

#include <tests/oracle/FpClassification.hpp>

namespace {

using tests::fpc::f32BitsOf;
using tests::fpc::isNaNF32Bits;
using tests::fpc::isNaNPatternFp16;
using tests::fpc::referenceDecodeFp16;
using tests::fpc::signBitF32Bits;

/// Total number of FP16 storage patterns.
constexpr uint32_t kFp16Patterns = 0x10000U;

/// @brief Reinterprets a raw 16-bit pattern as the float16 storage alias.
inline float16 bitsToFp16(uint16_t bits) {
  return std::bit_cast<float16>(bits);
}

} // namespace

TEST(BitPatternIdentityHalf, AllPatternsDecodeToReferenceValue) {
  for (uint32_t b = 0; b < kFp16Patterns; ++b) {
    const auto bits = static_cast<uint16_t>(b);
    const float got = fp16_to_float(bitsToFp16(bits));
    const uint32_t gotBits = f32BitsOf(got);
    if (isNaNPatternFp16(bits)) {
      EXPECT_TRUE(isNaNF32Bits(gotBits)) << "pattern=0x" << std::hex << b;
      EXPECT_EQ(signBitF32Bits(gotBits), (bits >> 15) != 0)
          << "NaN sign mismatch, pattern=0x" << std::hex << b;
    } else {
      const double want = referenceDecodeFp16(bits);
      EXPECT_FLOAT_EQ(got, static_cast<float>(want))
          << "pattern=0x" << std::hex << b;
    }
  }
}

TEST(BitPatternIdentityHalf, DecodeReencodeRoundTripsFinitePatterns) {
  for (uint32_t b = 0; b < kFp16Patterns; ++b) {
    const auto bits = static_cast<uint16_t>(b);
    if (isNaNPatternFp16(bits)) {
      continue;
    }
    const float16 h = bitsToFp16(bits);
    EXPECT_EQ(fp16_from_float(fp16_to_float(h)), h)
        << "pattern=0x" << std::hex << b;
  }
}

TEST(BitPatternIdentityHalf, NanDecodesPreserveClassAndSign) {
  for (uint32_t b = 0; b < kFp16Patterns; ++b) {
    const auto bits = static_cast<uint16_t>(b);
    if (!isNaNPatternFp16(bits)) {
      continue;
    }
    const uint32_t gotBits = f32BitsOf(fp16_to_float(bitsToFp16(bits)));
    EXPECT_TRUE(isNaNF32Bits(gotBits)) << "pattern=0x" << std::hex << b;
    EXPECT_EQ(signBitF32Bits(gotBits), (bits >> 15) != 0)
        << "NaN sign mismatch, pattern=0x" << std::hex << b;
  }
}

TEST(BitPatternIdentityHalf, ToF32BitsMatchesNumericDecode) {
  for (uint32_t b = 0; b < kFp16Patterns; ++b) {
    const auto bits = static_cast<uint16_t>(b);
    const uint32_t viaBitApi = fp16_to_f32_bits(bitsToFp16(bits));
    const uint32_t viaNumeric = f32BitsOf(fp16_to_float(bitsToFp16(bits)));
    if (isNaNPatternFp16(bits)) {
      EXPECT_TRUE(isNaNF32Bits(viaBitApi)) << "pattern=0x" << std::hex << b;
      EXPECT_TRUE(isNaNF32Bits(viaNumeric)) << "pattern=0x" << std::hex << b;
      EXPECT_EQ(signBitF32Bits(viaBitApi), signBitF32Bits(viaNumeric))
          << "pattern=0x" << std::hex << b;
    } else {
      EXPECT_EQ(viaBitApi, viaNumeric) << "pattern=0x" << std::hex << b;
    }
  }
}

TEST(BitPatternIdentityHalf, FromF32BitsInvertsToF32Bits) {
  for (uint32_t b = 0; b < kFp16Patterns; ++b) {
    const auto bits = static_cast<uint16_t>(b);
    if (isNaNPatternFp16(bits)) {
      continue;
    }
    const uint32_t wide = fp16_to_f32_bits(bitsToFp16(bits));
    const uint32_t roundTrip = fp16_to_f32_bits(fp16_from_f32_bits(wide));
    EXPECT_EQ(roundTrip, wide) << "pattern=0x" << std::hex << b;
  }
}

TEST(BitPatternIdentityHalf, StorageBitsAreIdentity) {
  for (uint32_t b = 0; b < kFp16Patterns; ++b) {
    const auto bits = static_cast<uint16_t>(b);
    const ncore::dtypes::Half half{bits, ncore::dtypes::Half::from_bits()};
    EXPECT_EQ(fp16_to_bits(bitsToFp16(half.x)), bits)
        << "pattern=0x" << std::hex << b;
  }
}

TEST(BitPatternIdentityHalf, StructConversionAgreesWithCApi) {
  for (uint32_t b = 0; b < kFp16Patterns; ++b) {
    const auto bits = static_cast<uint16_t>(b);
    const ncore::dtypes::Half half{bits, ncore::dtypes::Half::from_bits()};
    const uint32_t viaStruct = f32BitsOf(static_cast<float>(half));
    const uint32_t viaCApi = f32BitsOf(fp16_to_float(bitsToFp16(bits)));
    EXPECT_EQ(viaStruct, viaCApi) << "pattern=0x" << std::hex << b;
  }
}

TEST(BitPatternIdentityHalf, KnownSpecialsDecodeExactly) {
  struct Sentinel {
    uint16_t bits;
    double want;
    const char *name;
  };
  constexpr std::array<Sentinel, 10> kSentinels{
      {
          {.bits = 0x0000, .want = 0.0, .name = "+0.0"},
          {.bits = 0x8000, .want = -0.0, .name = "-0.0"},
          {.bits = 0x3C00, .want = 1.0, .name = "1.0"},
          {.bits = 0x3555, .want = 0.333251953125, .name = "0.333251953125"},
          {.bits = 0x7C00, .want = HUGE_VAL, .name = "+inf"},
          {.bits = 0xFC00, .want = -HUGE_VAL, .name = "-inf"},
          {.bits = 0x0400, .want = 6.103515625e-05, .name = "min normal 2^-14"},
          {
              .bits = 0x0001,
              .want = 5.9604644775390625e-08,
              .name = "min subnormal 2^-24",
          },
          {
              .bits = 0x03FF,
              .want = 6.097555160522461e-05,
              .name = "max subnormal",
          },
          {.bits = 0x7BFF, .want = 65504.0, .name = "max finite"},
      },
  };
  for (const auto &s : kSentinels) {
    const double got = referenceDecodeFp16(s.bits);
    if (std::isnan(s.want)) {
      EXPECT_TRUE(std::isnan(got)) << s.name;
      continue;
    }
    EXPECT_DOUBLE_EQ(got, s.want) << s.name;

    const float viaKernel = fp16_to_float(bitsToFp16(s.bits));
    EXPECT_FLOAT_EQ(viaKernel, static_cast<float>(s.want)) << s.name;
  }
}

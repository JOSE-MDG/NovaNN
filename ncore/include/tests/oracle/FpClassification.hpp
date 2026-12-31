/**
 * @file FpClassification.hpp
 * @brief Independent pattern classifiers and reference decoders for the
 *        reduced-precision dtype suites.
 *
 * The decoders stay separate from the casting oracle so each test tree can
 * fail independently when a format constant is wrong.
 */

#pragma once

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>

#include <ncore/core/dtype.h>
#include <ncore/core/fp_utils.h>
#include <ncore/headeronly/dtypes/bfloat16.hh>
#include <ncore/headeronly/dtypes/fp8_e4m3fn.hh>
#include <ncore/headeronly/dtypes/fp8_e5m2.hh>
#include <ncore/headeronly/dtypes/half.hh>

namespace tests::fpc {

/// @brief Reinterprets a float as its 32-bit pattern.
inline uint32_t f32BitsOf(float v) { return std::bit_cast<uint32_t>(v); }

/// @brief Reinterprets a 32-bit pattern as a float.
inline float f32FromBits(uint32_t w) { return std::bit_cast<float>(w); }

/// @brief True when raw binary32 bits encode a NaN.
inline bool isNaNF32Bits(uint32_t w) {
  return (w & 0x7F800000U) == 0x7F800000U && (w & 0x007FFFFFU) != 0U;
}

/// @brief True when raw binary32 bits encode infinity.
inline bool isInfF32Bits(uint32_t w) {
  return (w & 0x7FFFFFFFU) == 0x7F800000U;
}

/// @brief Extracts the sign bit from raw binary32 bits.
inline bool signBitF32Bits(uint32_t w) { return (w >> 31) != 0U; }

/// @brief Value class of one raw storage pattern.
enum class FpClass {
  kZero,      ///< Zero (positive or negative).
  kSubnormal, ///< Subnormal (nonzero, exponent field zero).
  kNormal,    ///< Normal finite value.
  kInf,       ///< Infinity.
  kNaN,       ///< Not a Number.
};

/// @brief Declarative field layout of one reduced-precision format.
struct FormatModel {
  int expBits; ///< Width of the biased exponent field.
  int manBits; ///< Width of the explicit mantissa field.
  bool hasInf; ///< Whether an infinity encoding exists.
  bool hasNan; ///< Whether a NaN encoding exists.
};

inline constexpr FormatModel kFp16Model{
    .expBits = 5,
    .manBits = 10,
    .hasInf = true,
    .hasNan = true,
};
inline constexpr FormatModel kBf16Model{
    .expBits = 8,
    .manBits = 7,
    .hasInf = true,
    .hasNan = true,
};
inline constexpr FormatModel kFp8E4M3Model{
    .expBits = 4,
    .manBits = 3,
    .hasInf = false,
    .hasNan = true,
};
inline constexpr FormatModel kFp8E5M2Model{
    .expBits = 5,
    .manBits = 2,
    .hasInf = true,
    .hasNan = true,
};

/// @brief Classifies a raw storage pattern against a format model.
inline FpClass classify(uint32_t pattern, FormatModel m) {
  const uint32_t maxExpField = (1U << m.expBits) - 1U;
  const uint32_t expField = (pattern >> m.manBits) & maxExpField;
  const uint32_t man = pattern & ((1U << m.manBits) - 1U);

  if (expField == 0) {
    return man == 0 ? FpClass::kZero : FpClass::kSubnormal;
  }
  if (expField == maxExpField) {
    if (!m.hasInf && !m.hasNan) {
      return FpClass::kNormal;
    }
    if (m.hasInf) {
      return man == 0 ? FpClass::kInf : FpClass::kNaN;
    }
    const uint32_t manMask = (1U << m.manBits) - 1U;
    return man == manMask ? FpClass::kNaN : FpClass::kNormal;
  }
  return FpClass::kNormal;
}

/// @brief Extracts the sign bit of a raw storage pattern.
inline bool signBit(uint32_t pattern, FormatModel m) {
  const uint32_t total = static_cast<uint32_t>(1 + m.expBits + m.manBits);
  return ((pattern >> (total - 1)) & 1U) != 0U;
}

/// @brief True when a raw binary16 pattern encodes NaN.
inline bool isNaNPatternFp16(uint16_t bits) {
  return (bits & 0x7C00U) == 0x7C00U && (bits & 0x03FFU) != 0U;
}

/// @brief True when a raw bfloat16 pattern encodes NaN.
inline bool isNaNPatternBf16(uint16_t bits) {
  return (bits & 0x7F80U) == 0x7F80U && (bits & 0x007FU) != 0U;
}

/// @brief True when an E4M3FN byte encodes NaN.
inline bool isNaNPatternE4M3(uint8_t bits) { return (bits & 0x7FU) == 0x7FU; }

/// @brief True when an E5M2 byte encodes NaN.
inline bool isNaNPatternE5M2(uint8_t bits) { return (bits & 0x7FU) > 0x7CU; }

/// @brief True when an E5M2 byte encodes infinity.
inline bool isInfPatternE5M2(uint8_t bits) { return (bits & 0x7FU) == 0x7CU; }

/// @brief Exact binary16 value of a raw pattern.
inline double referenceDecodeFp16(uint16_t bits) {
  const bool neg = (bits >> 15) != 0;
  const uint32_t expField = (bits >> 10) & 0x1FU;
  const uint32_t man = bits & 0x03FFU;

  double out = 0.0;
  if (expField == 0) {
    out = std::ldexp(static_cast<double>(man), -24);
  } else if (expField == 0x1FU) {
    out = man == 0 ? HUGE_VAL : std::numeric_limits<double>::quiet_NaN();
  } else {
    out = std::ldexp(1.0 + (static_cast<double>(man) / 1024.0),
                     static_cast<int>(expField) - 15);
  }
  return neg ? -out : out;
}

/// @brief Exact bfloat16 value of a raw pattern.
inline double referenceDecodeBf16(uint16_t bits) {
  const bool neg = (bits >> 15) != 0;
  const uint32_t expField = (bits >> 7) & 0xFFU;
  const uint32_t man = bits & 0x007FU;

  double out = 0.0;
  if (expField == 0) {
    out = std::ldexp(static_cast<double>(man), -126 - 7);
  } else if (expField == 0xFFU) {
    out = man == 0 ? HUGE_VAL : std::numeric_limits<double>::quiet_NaN();
  } else {
    out = std::ldexp(1.0 + (static_cast<double>(man) / 128.0),
                     static_cast<int>(expField) - 127);
  }
  return neg ? -out : out;
}

/// @brief Exact E4M3FN value of a raw byte.
inline double referenceDecodeFp8E4M3(uint8_t bits) {
  const bool neg = (bits >> 7) != 0;
  const uint32_t expField = (bits >> 3) & 0x0FU;
  const uint32_t man = bits & 0x07U;

  double out = 0.0;
  if (expField == 0) {
    out = std::ldexp(static_cast<double>(man), -9);
  } else if (expField == 0x0FU && man == 0x07U) {
    out = std::numeric_limits<double>::quiet_NaN();
  } else {
    out = std::ldexp(1.0 + (static_cast<double>(man) / 8.0),
                     static_cast<int>(expField) - 7);
  }
  return neg ? -out : out;
}

/// @brief Exact E5M2 value of a raw byte.
inline double referenceDecodeFp8E5M2(uint8_t bits) {
  const bool neg = (bits >> 7) != 0;
  const uint32_t expField = (bits >> 2) & 0x1FU;
  const uint32_t man = bits & 0x03U;

  double out = 0.0;
  if (expField == 0) {
    out = std::ldexp(static_cast<double>(man), -16);
  } else if (expField == 0x1FU) {
    out = man == 0 ? HUGE_VAL : std::numeric_limits<double>::quiet_NaN();
  } else {
    out = std::ldexp(1.0 + (static_cast<double>(man) / 4.0),
                     static_cast<int>(expField) - 15);
  }
  return neg ? -out : out;
}

/// @brief The eight E2M1FN magnitudes, declared independently of the decoder.
inline constexpr std::array<float, 8> kFp4Magnitudes{
    0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F,
};

/// @brief Exact E2M1FN lane value of a raw nibble.
inline float referenceDecodeFp4Nibble(uint8_t nibble) {
  const uint8_t sign = static_cast<uint8_t>((nibble >> 3) & 0x1U);
  const uint8_t mag = nibble & 0x7U;
  const float magnitude = kFp4Magnitudes[mag];
  return sign != 0 ? -magnitude : magnitude;
}

/// @brief One format wired to its decode entry point for classification tests.
struct FormatClassifier {
  const char *label;                         ///< Diagnostic tag.
  FormatModel model;                         ///< Field layout under test.
  std::function<float(uint32_t)> decodeBits; ///< Raw pattern to float.
};

/// @brief Builds the four classifiers used by the exhaustive domain suites.
inline std::array<FormatClassifier, 4> classificationFormats() {
  return {
      {
          {
              .label = "fp16",
              .model = kFp16Model,
              .decodeBits =
                  [](uint32_t p) {
                    const float16 h =
                        std::bit_cast<float16>(static_cast<uint16_t>(p));
                    return fp16_to_float(h);
                  },
          },
          {
              .label = "bf16",
              .model = kBf16Model,
              .decodeBits =
                  [](uint32_t p) {
#ifdef __clang__
                    // Clang bf16 ABI limitation. See BFloat16ClangLimitations.md.
                    return ncore::dtypes::detail::f32_from_bits(
                        static_cast<uint16_t>(p));
#else
                    const bfloat16 b =
                        std::bit_cast<bfloat16>(static_cast<uint16_t>(p));
                    return bf16_to_float(b);
#endif
                  },
          },
          {
              .label = "fp8e4m3",
              .model = kFp8E4M3Model,
              .decodeBits =
                  [](uint32_t p) {
                    return fp8e4m3fn_to_float(static_cast<float8_e4m3fn>(p));
                  },
          },
          {
              .label = "fp8e5m2",
              .model = kFp8E5M2Model,
              .decodeBits =
                  [](uint32_t p) {
                    return fp8e5m2_to_float(static_cast<float8_e5m2>(p));
                  },
          },
      },
  };
}

} // namespace tests::fpc

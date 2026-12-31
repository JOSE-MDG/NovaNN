/**
 * @file CastingOracle.hpp
 * @brief Independent test oracle and fixtures for the dtype-casting suites.
 *
 * Decode and encode derive from declarative FormatSpec values, the pair
 * registry re-expands the cast.h X-macro families, and tensor fixtures keep
 * ownership in TensorCXX. Generators are deterministic.
 */

#pragma once

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <string_view>
#include <type_traits>
#include <vector>

#include <ncore/core/device.h>
#include <ncore/core/dtype.h>
#include <ncore/core/fp_utils.h>
#include <ncore/headeronly/cast.h>
#include <ncore/headeronly/dtypes/bfloat16.hh>
#include <ncore/headeronly/dtypes/fp4_e2m1fn_x2.hh>
#include <ncore/headeronly/dtypes/fp8_e4m3fn.hh>
#include <ncore/headeronly/dtypes/fp8_e5m2.hh>
#include <ncore/headeronly/dtypes/half.hh>
#include <ncore/headeronly/macros.h>
#include <ncore/headeronly/wrappers/generator.hh>
#include <ncore/headeronly/wrappers/tensor.hh>
#include <ncore/native/cpu/dtype/casting.h>
#include <ncore/simd/simd.h>
#include <ncore/tables/cast_tables.h>
#include <ncore/tensor.h>

#include <tests/common/Status.hpp>

namespace tests::casting {

/* ==========================================================================
 * Format model: declared independently of the public headers
 * ========================================================================== */

/// @brief Declarative description of one reduced-precision format.
struct FormatSpec {
  int expBits; ///< Width of the biased exponent field.
  int manBits; ///< Width of the explicit mantissa field.
  int bias;    ///< Exponent bias.
  bool hasInf; ///< Whether an infinity encoding exists.
  bool hasNan; ///< Whether a NaN encoding exists.
};

inline constexpr FormatSpec kFp16{
    .expBits = 5,
    .manBits = 10,
    .bias = 15,
    .hasInf = true,
    .hasNan = true,
};
inline constexpr FormatSpec kBf16{
    .expBits = 8,
    .manBits = 7,
    .bias = 127,
    .hasInf = true,
    .hasNan = true,
};
inline constexpr FormatSpec kFp8E4M3{
    .expBits = 4,
    .manBits = 3,
    .bias = 7,
    .hasInf = false,
    .hasNan = true,
};
inline constexpr FormatSpec kFp8E5M2{
    .expBits = 5,
    .manBits = 2,
    .bias = 15,
    .hasInf = true,
    .hasNan = true,
};
inline constexpr FormatSpec kFp4E2M1{
    .expBits = 2,
    .manBits = 1,
    .bias = 1,
    .hasInf = false,
    .hasNan = false,
};
// Full-IEEE widths share the model so field math covers every float dtype.
inline constexpr FormatSpec kF32{
    .expBits = 8,
    .manBits = 23,
    .bias = 127,
    .hasInf = true,
    .hasNan = true,
};
inline constexpr FormatSpec kF64{
    .expBits = 11,
    .manBits = 52,
    .bias = 1023,
    .hasInf = true,
    .hasNan = true,
};

/// @brief One reduced format wired to its encode and decode entry points.
struct FormatUnderTest {
  const char *label;
  FormatSpec spec;
  std::function<uint64_t(double)> encodeBits;
  std::function<double(uint64_t)> decodeBits;
};

/// @brief Builds the five-format table shared by the semantic suites.
inline std::array<FormatUnderTest, 5> buildFormatTable() {
  return {
      {
          {
              .label = "fp16",
              .spec = kFp16,
              .encodeBits =
                  [](double v) {
                    const float16 h = fp16_from_float(static_cast<float>(v));
                    return static_cast<uint64_t>(std::bit_cast<uint16_t>(h));
                  },
              .decodeBits =
                  [](uint64_t p) {
                    const float16 h =
                        std::bit_cast<float16>(static_cast<uint16_t>(p));
                    return static_cast<double>(fp16_to_float(h));
                  },
          },
          {
              .label = "bf16",
              .spec = kBf16,
              .encodeBits =
                  [](double v) {
#ifdef __clang__
                    // Clang bf16 ABI limitation. See BFloat16ClangLimitations.md.
                    return static_cast<uint64_t>(
                        ncore::dtypes::detail::round_to_nearest_even(
                            static_cast<float>(v)));
#else
                    const bfloat16 b = bf16_from_float(static_cast<float>(v));
                    return static_cast<uint64_t>(std::bit_cast<uint16_t>(b));
#endif
                  },
              .decodeBits =
                  [](uint64_t p) {
#ifdef __clang__
                    return static_cast<double>(
                        ncore::dtypes::detail::f32_from_bits(
                            static_cast<uint16_t>(p)));
#else
                    const bfloat16 b =
                        std::bit_cast<bfloat16>(static_cast<uint16_t>(p));
                    return static_cast<double>(bf16_to_float(b));
#endif
                  },
          },
          {
              .label = "fp8e4m3",
              .spec = kFp8E4M3,
              .encodeBits =
                  [](double v) {
                    return fp8e4m3fn_from_float(static_cast<float>(v));
                  },
              .decodeBits =
                  [](uint64_t p) {
                    return static_cast<double>(
                        fp8e4m3fn_to_float(static_cast<float8_e4m3fn>(p)));
                  },
          },
          {
              .label = "fp8e5m2",
              .spec = kFp8E5M2,
              .encodeBits =
                  [](double v) {
                    return fp8e5m2_from_float(static_cast<float>(v));
                  },
              .decodeBits =
                  [](uint64_t p) {
                    return static_cast<double>(
                        fp8e5m2_to_float(static_cast<float8_e5m2>(p)));
                  },
          },
          {
              .label = "fp4e2m1",
              .spec = kFp4E2M1,
              .encodeBits =
                  [](double v) {
                    const ncore::dtypes::Float4_e2m1fn lane(
                        static_cast<float>(v));
                    return static_cast<uint64_t>(lane.x);
                  },
              .decodeBits =
                  [](uint64_t p) {
                    const ncore::dtypes::Float4_e2m1fn lane{
                        static_cast<uint8_t>(p),
                        ncore::dtypes::Float4_e2m1fn::from_bits()};
                    return static_cast<double>(static_cast<float>(lane));
                  },
          },
      },
  };
}

/// @brief One family-representative conversion with absolute expectations.
struct FamilySample {
  DType_ src;
  DType_ dst;
  uint64_t srcPattern; ///< Raw bits written into element 0.
  uint64_t dstPattern; ///< Expected raw bits in destination element 0.
  const char *label;
};

/// @brief One representative per X-macro cast family.
inline constexpr std::array<FamilySample, 7> kFamilySamples{
    {
        {
            .src = kFloat16,
            .dst = kFloat32,
            .srcPattern = 0x3C00,
            .dstPattern = 0x3F800000,
            .label = "fp->fp",
        },
        {
            .src = kFloat32,
            .dst = kSigned8,
            .srcPattern = 0x40600000,
            .dstPattern = 0x03,
            .label = "fp->int",
        },
        {
            .src = kSigned8,
            .dst = kFloat32,
            .srcPattern = 0xFD,
            .dstPattern = 0xC0400000,
            .label = "int->fp",
        },
        {
            .src = kSigned8,
            .dst = kSigned32,
            .srcPattern = 0xFB,
            .dstPattern = 0xFFFFFFFBULL,
            .label = "s->s",
        },
        {
            .src = kUnSigned8,
            .dst = kUnSigned32,
            .srcPattern = 0xC8,
            .dstPattern = 0xC8,
            .label = "u->u",
        },
        {
            .src = kSigned16,
            .dst = kUnSigned8,
            .srcPattern = 0xFFFF,
            .dstPattern = 0x00,
            .label = "s->u",
        },
        {
            .src = kUnSigned64,
            .dst = kSigned8,
            .srcPattern = 100,
            .dstPattern = 100,
            .label = "u->s",
        },
    },
};

/// @brief Total storage width of a format in bits, sign bit included.
constexpr int totalBits(FormatSpec f) { return 1 + f.expBits + f.manBits; }

/**
 * @brief Largest finite raw magnitude of a format (sign bit excluded).
 *
 * Reserved exponent fields reduce the finite domain:
 * @li Formats with infinity lose their whole top exponent binade.
 * @li Formats without infinity but with NaN (E4M3FN) keep the top binade
 * except its all-ones mantissa slot, which encodes NaN.
 * @li Finite-only formats keep every pattern.
 */
constexpr uint64_t maxFiniteMagnitude(FormatSpec f) {
  const uint64_t maxExpField = (1ULL << f.expBits) - 1ULL;
  const uint64_t manMask = (1ULL << f.manBits) - 1ULL;
  if (f.hasInf) {
    return ((maxExpField - 1ULL) << f.manBits) | manMask;
  }
  if (f.hasNan) {
    return (maxExpField << f.manBits) | (manMask - 1ULL);
  }
  return (maxExpField << f.manBits) | manMask;
}

/// @brief Smallest positive normal raw magnitude (sign bit excluded).
constexpr uint64_t minNormalMagnitude(FormatSpec f) {
  return 1ULL << f.manBits;
}

/// @brief Smallest positive subnormal raw magnitude (sign bit excluded).
constexpr uint64_t minSubnormalMagnitude(FormatSpec f) {
  (void)f;
  return 1ULL;
}

/* ==========================================================================
 * Reference decode: exact dyadic arithmetic
 * ========================================================================== */

/**
 * @brief Exact value of a raw storage pattern as a @c double.
 *
 * Every reduced-format value is a dyadic rational, so the result is exact.
 * The sign is applied last. Infinities map to +/-inf via HUGE_VAL.
 */
inline double referenceDecode(FormatSpec f, uint64_t pattern) {
  const auto manBits = static_cast<uint32_t>(f.manBits);
  const auto total = static_cast<uint32_t>(totalBits(f));
  const bool neg = ((pattern >> (total - 1)) & 1U) != 0U;
  const uint32_t maxExpField = (1U << f.expBits) - 1U;
  const uint32_t expField =
      static_cast<uint32_t>((pattern >> manBits) & maxExpField);
  const uint64_t man = pattern & ((1ULL << manBits) - 1ULL);

  double out = 0.0;
  if (expField == 0) {
    // Zero or subnormal: man * 2^(1 - bias - manBits).
    out = std::ldexp(static_cast<double>(man), 1 - f.bias - f.manBits);
  } else if (expField == maxExpField && f.hasInf) {
    // Reserved exponent field with infinity: mantissa zero is infinity,
    // anything else is NaN.
    out = (man == 0) ? HUGE_VAL : std::numeric_limits<double>::quiet_NaN();
  } else if (expField == maxExpField && f.hasNan &&
             man == ((1ULL << manBits) - 1ULL)) {
    // Finite-only formats (E4M3FN): exactly one NaN slot at the top of
    // the top binade. Every other top-binade pattern is a normal number
    // (e.g. 0x7E decodes to 448, the format's largest finite value).
    out = std::numeric_limits<double>::quiet_NaN();
  } else {
    // Normal: (1 + man / 2^manBits) * 2^(expField - bias).
    const double scale = std::ldexp(1.0, static_cast<int>(expField) - f.bias);
    out = (1.0 + (static_cast<double>(man) /
                  std::ldexp(1.0, static_cast<int>(manBits)))) *
          scale;
  }
  return neg ? -out : out;
}

/* ==========================================================================
 * Reference encode: round-to-nearest-even plus documented overflow policy
 *
 * Finite inputs are handled purely mathematically. Non-finite inputs follow
 * the per-format saturation policy (infinity stays infinity when the format
 * has one, otherwise saturates to max finite. NaN maps to the canonical
 * all-ones NaN). NaN payload handling differs across conversion paths and is
 * therefore asserted by SpecialValueInvariant through policy tables, never
 * through this encoder.
 * ========================================================================== */

namespace detail {

// The oracle compares dyadic values exactly, so equality is intended here.
#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wfloat-equal"
#elifdef __GNUC__
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wfloat-equal"
#endif
/// @brief Round-to-nearest-even for a non-negative dyadic rational.
inline double roundHalfToEven(double x) {
  const double fl = std::floor(x);
  const double diff = x - fl;
  if (diff > 0.5) {
    return fl + 1.0;
  }
  if (diff < 0.5) {
    return fl;
  }
  // Exact tie: round to the even integer.
  return std::fmod(fl, 2.0) != 0.0 ? fl + 1.0 : fl;
}
#ifdef __clang__
#pragma clang diagnostic pop
#elifdef __GNUC__
#pragma GCC diagnostic pop
#endif

} // namespace detail

// The oracle compares dyadic values exactly, so equality is intended here.
#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wfloat-equal"
#elifdef __GNUC__
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wfloat-equal"
#endif
/// @brief Round-to-nearest-even quantization of a double into format @p f.
inline uint64_t referenceEncode(FormatSpec f, double v) {
  const auto manBits = static_cast<uint32_t>(f.manBits);
  const auto total = static_cast<uint32_t>(totalBits(f));
  // Exact for -0.0: Release builds carry -fsigned-zeros, so the sign of a
  // zero is never optimized away.
  const uint64_t sign = std::signbit(v) ? (1ULL << (total - 1)) : 0ULL;
  const uint64_t maxExpField = (1ULL << f.expBits) - 1ULL;
  const uint64_t manMask = (1ULL << manBits) - 1ULL;
  const int emin = 1 - f.bias;
  // Formats without infinity keep their whole top exponent binade finite,
  // so the normal maximum extends past the IEEE bias (E4M3FN: 8, FP4: 2).
  const int emax =
      f.hasInf ? f.bias : static_cast<int>((1ULL << f.expBits) - 1ULL) - f.bias;

  if (std::isnan(v)) {
    return sign | (maxExpField << manBits) | manMask;
  }
  if (std::isinf(v)) {
    return f.hasInf ? (sign | (maxExpField << manBits))
                    : (sign | maxFiniteMagnitude(f));
  }

  const double a = std::fabs(v);
  if (a == 0.0) {
    return sign;
  }

  int ea = 0;
  std::frexp(a, &ea);   // a = frac * 2^ea with frac in [0.5, 1)
  const int e = ea - 1; // Unbiased binary exponent.

  uint64_t expField = 0;
  uint64_t man = 0;
  if (e >= emin) {
    // Normal range (or rounding up from the smallest normal binade).
    const double q = std::ldexp(a, f.manBits - e); // in [2^m, 2^(m+1))
    double qr = detail::roundHalfToEven(q);
    int e2 = e;
    if (qr >= std::ldexp(1.0, f.manBits + 1)) { // Mantissa carry.
      qr = std::ldexp(1.0, f.manBits);
      e2 += 1;
    }
    if (e2 > emax) {
      // Overflow: infinity when available, else saturate to max finite.
      return f.hasInf ? (sign | (maxExpField << manBits))
                      : (sign | maxFiniteMagnitude(f));
    }
    expField = static_cast<uint64_t>(e2 + f.bias);
    man = static_cast<uint64_t>(qr) - (1ULL << manBits);
  } else {
    // Subnormal territory (possibly rounding up to the smallest normal).
    const double q = std::ldexp(a, f.manBits - emin); // Units of the step.
    const double qr = detail::roundHalfToEven(q);
    if (qr == 0.0) {
      return sign; // Flush to zero.
    }
    if (qr >= std::ldexp(1.0, f.manBits)) {
      expField = 1; // Smallest normal.
      man = 0;
    } else {
      expField = 0;
      man = static_cast<uint64_t>(qr);
    }
  }
  return sign | (expField << manBits) | man;
}
#ifdef __clang__
#pragma clang diagnostic pop
#elifdef __GNUC__
#pragma GCC diagnostic pop
#endif

/* ==========================================================================
 * Reference integer-conversion policies
 * ========================================================================== */

/**
 * @brief Reference float-to-int conversion mirroring the cast kernels:
 * NaN maps to 0, out-of-range values clamp in the SOURCE float
 * precision, then the value truncates toward zero.
 *
 * The kernels clamp at the largest value of the source float type strictly
 * below the exclusive destination bound and convert that constant: an
 * f32-sourced kernel yields 2147483520 for s32 overflow while an f64-
 * sourced one yields INT32_MAX. The oracle derives the same constants via
 * @c std::nextafter instead of hardcoding them.
 */
template <typename D> D referenceSaturate(double v, DType_ src) {
  static_assert(std::is_integral_v<D>);
  if (std::isnan(v)) {
    return D{0};
  }
  const double lo = static_cast<double>(std::numeric_limits<D>::min());
  if (v <= lo) {
    return std::numeric_limits<D>::min();
  }
  // Exclusive upper bound: a power of two, exact in both float widths.
  const double hiBound =
      static_cast<double>(std::numeric_limits<D>::max()) + 1.0;
  if (v >= hiBound) {
    const double hi = src == kFloat64 ? std::nextafter(hiBound, 0.0)
                                      : static_cast<double>(std::nextafter(
                                            static_cast<float>(hiBound), 0.0F));
    return static_cast<D>(hi);
  }
  return static_cast<D>(v);
}

/**
 * @brief True when an int->int kernel clamps into the destination range
 * instead of truncating modularly: every narrowing whose target is
 * 8-bit wide, plus u8 -> s8. All other width/sign changes are plain
 * C conversions (modular two's-complement truncation), verified
 * against the scalar kernels in @c DTypeCasting.c.
 */
template <typename S, typename D>
constexpr bool kKernelClamps =
    (sizeof(D) == sizeof(char) && sizeof(S) > sizeof(D)) ||
    (std::is_same_v<S, uint8_t> && std::is_same_v<D, int8_t>);

/**
 * @brief Reference integer conversion mirroring the kernels' per-pair
 * policy: clamping kernels clamp @p v into D's range and convert.
 * Every other pair converts modularly like a plain C cast.
 */
template <typename S, typename D> D referenceNarrow(S v) {
  static_assert(std::is_integral_v<S> && std::is_integral_v<D>);
  if constexpr (kKernelClamps<S, D>) {
    if constexpr (std::is_signed_v<S>) {
      // Signed source: clamp into [D::min, D::max] on both sides.
      const int64_t x = static_cast<int64_t>(v);
      constexpr int64_t lo =
          static_cast<int64_t>(std::numeric_limits<D>::min());
      constexpr int64_t hi =
          static_cast<int64_t>(std::numeric_limits<D>::max());
      if (x <= lo) {
        return std::numeric_limits<D>::min();
      }
      if (x >= hi) {
        return std::numeric_limits<D>::max();
      }
      return static_cast<D>(x);
    } else {
      // Unsigned source: nothing below the destination range exists, so
      // only the high side clamps: this matches the kernels' high-only
      // ternaries (e.g. tu16_to_s8, tu32_to_u8).
      const uint64_t x = static_cast<uint64_t>(v);
      constexpr uint64_t hi =
          static_cast<uint64_t>(std::numeric_limits<D>::max());
      if (x >= hi) {
        return std::numeric_limits<D>::max();
      }
      return static_cast<D>(x);
    }
  } else {
    // Modular path: truncate to D's width and reinterpret. C++20 and
    // later define both steps (two's-complement), matching the plain-cast
    // kernels on every supported compiler.
    using U = std::make_unsigned_t<D>;
    const uint64_t wide = std::is_signed_v<S>
                              ? static_cast<uint64_t>(static_cast<int64_t>(v))
                              : static_cast<uint64_t>(v);
    return static_cast<D>(static_cast<U>(wide));
  }
}

/* ==========================================================================
 * Pair registry: generated from the cast.h X-macro families
 * ========================================================================== */

/// @brief Maps a cast.h short dtype name to its DType_ value.
inline DType_ dtypeFrom(std::string_view name) {
  if (name == "fp16") {
    return kFloat16;
  }
  if (name == "f32") {
    return kFloat32;
  }
  if (name == "f64") {
    return kFloat64;
  }
  if (name == "bf16") {
    return kBFloat16;
  }
  if (name == "fp8e4m3") {
    return kFloat8E4M3fn;
  }
  if (name == "fp8e5m2") {
    return kFloat8E5M2;
  }
  if (name == "fp8e8m0") {
    return kFloat8E8M0fnu;
  }
  if (name == "fp4e2m1") {
    return kFloat4E2M1fn;
  }
  if (name == "s8") {
    return kSigned8;
  }
  if (name == "s16") {
    return kSigned16;
  }
  if (name == "s32") {
    return kSigned32;
  }
  if (name == "s64") {
    return kSigned64;
  }
  if (name == "u8") {
    return kUnSigned8;
  }
  if (name == "u16") {
    return kUnSigned16;
  }
  if (name == "u32") {
    return kUnSigned32;
  }
  if (name == "u64") {
    return kUnSigned64;
  }
  return kFloat32;
}

/**
 * @brief True when @p d is one of the eight floating dtypes.
 *
 * E8M0 scale factor is an exponent-only floating-point encoding,
 * mirroring the runtime @c floating[] classification table.
 */
constexpr bool isFloatDtype(DType_ d) {
  switch (d.tag) {
  case DTypeTag::Float32:
  case DTypeTag::Float64:
  case DTypeTag::Float16:
  case DTypeTag::BFloat16:
  case DTypeTag::Float8E4M3fn:
  case DTypeTag::Float8E5M2:
  case DTypeTag::Float4E2M1fn:
  case DTypeTag::Float8E8M0fnu:
    return true;
  default:
    return false;
  }
}

/**
 * @brief Declarative format description for any floating dtype.
 *
 * @note @c Float8E8M0fnu has no declarative spec here on purpose: with
 * zero mantissa bits its tie rounding and overflow leg do not fit
 * the shared r/g/s encode model, and the pair registry never hands
 * it to @c specOf. The dedicated
 * @c ncore/tests/dtypes/bitPatternIdentity/Float8_e8m0fnu_test.cpp pins
 * its semantics through its own frexp-based reference.
 */
inline FormatSpec specOf(DType_ d) {
  switch (d.tag) {
  case DTypeTag::Float16:
    return kFp16;
  case DTypeTag::BFloat16:
    return kBf16;
  case DTypeTag::Float8E4M3fn:
    return kFp8E4M3;
  case DTypeTag::Float8E5M2:
    return kFp8E5M2;
  case DTypeTag::Float4E2M1fn:
    return kFp4E2M1;
  case DTypeTag::Float32:
    return kF32;
  case DTypeTag::Float64:
    return kF64;
  default:
    return kFp16;
  }
}

/// @brief One supported (src, dst) cast pair with its callable entry points.
struct PairInfo {
  DType_ src;             ///< Source dtype.
  DType_ dst;             ///< Destination dtype.
  CastFn wrapper;         ///< tSRC_to_DST dispatch wrapper from cast.h.
  CastFn scalar;          ///< tSRC_to_DST_scalar portable kernel.
  std::string_view label; ///< Human-readable "src->dst" tag.
};

/// @brief Number of cast pairs generated by the seven @c cast.h X-macro families.
inline constexpr size_t kExpectedCastPairCount = 212;

/// @brief Builds the full registry of supported cast pairs once.
inline std::vector<PairInfo> buildAllPairs() {
  std::vector<PairInfo> pairs;
  pairs.reserve(kExpectedCastPairCount);
#define NOVA_TEST_PUSH_PAIR(FROM, TO)                                          \
  pairs.push_back(PairInfo{.src = dtypeFrom(#FROM),                            \
                           .dst = dtypeFrom(#TO),                              \
                           .wrapper = &t##FROM##_to_##TO,                      \
                           .scalar = &t##FROM##_to_##TO##_scalar,              \
                           .label = #FROM "->" #TO});
  CAST_FP_TYPES(NOVA_TEST_PUSH_PAIR)
  CAST_FP_TO_INT(NOVA_TEST_PUSH_PAIR)
  CAST_INT_TO_FP(NOVA_TEST_PUSH_PAIR)
  CAST_SINT_TO_SINT(NOVA_TEST_PUSH_PAIR)
  CAST_UINT_TO_UINT(NOVA_TEST_PUSH_PAIR)
  CAST_SINT_TO_UINT(NOVA_TEST_PUSH_PAIR)
  CAST_UINT_TO_SINT(NOVA_TEST_PUSH_PAIR)
#undef NOVA_TEST_PUSH_PAIR
  return pairs;
}

/// @brief Process-wide pair registry (thread-safe magic static).
inline const std::vector<PairInfo> &allPairs() {
  static const std::vector<PairInfo> pairs = buildAllPairs();
  return pairs;
}

/// @brief Cast pairs with a floating source and no E8M0 on either side.
inline std::vector<PairInfo> floatSourcePairs() {
  std::vector<PairInfo> out;
  for (const PairInfo &p : allPairs()) {
    if (p.src == kFloat8E8M0fnu || p.dst == kFloat8E8M0fnu) {
      continue;
    }
    if (isFloatDtype(p.src)) {
      out.push_back(p);
    }
  }
  return out;
}

/* ==========================================================================
 * Bit reinterpretation helpers (memcpy-based, strict-aliasing safe)
 * ========================================================================== */

/// @brief Reinterprets a float as its 32-bit pattern.
inline uint32_t f32BitsOf(float v) { return std::bit_cast<uint32_t>(v); }

/**
 * @brief True when raw binary32 bits encode a NaN.
 *
 * Bit-level on purpose: the input is a storage pattern, not a float
 * object, so classification must not round-trip through the FP type.
 */
inline bool isNaNF32Bits(uint32_t w) {
  return (w & 0x7F800000U) == 0x7F800000U && (w & 0x007FFFFFU) != 0U;
}

/// @brief True when raw binary32 bits encode infinity.
inline bool isInfF32Bits(uint32_t w) {
  return (w & 0x7FFFFFFFU) == 0x7F800000U;
}

/// @brief Extracts the sign bit from raw binary32 bits.
inline bool signBitF32Bits(uint32_t w) { return (w >> 31) != 0U; }

/// @brief Reinterprets a double as its 64-bit pattern.
inline uint64_t f64BitsOf(double v) { return std::bit_cast<uint64_t>(v); }

/**
 * @brief True when a raw pattern of @p dtype encodes NaN (field-level
 * decision on the storage bits).
 *
 * Supports all eight floating dtypes: full-IEEE widths use their wider
 * exponent/mantissa fields. Reduced formats follow their documented NaN
 * slot rules (E4M3FN: single all-ones slot. FP4: none). The E8M0 scale
 * byte reserves only pattern 0xFF, which the decode widens to a quiet
 * NaN.
 */
inline bool isNaNPattern(DType_ dtype, uint64_t pattern) {
  if (dtype == kFloat32) {
    const uint32_t w = static_cast<uint32_t>(pattern);
    return (w & 0x7F800000U) == 0x7F800000U && (w & 0x007FFFFFU) != 0U;
  }
  if (dtype == kFloat8E8M0fnu) {
    return pattern == 0xFFU;
  }
  if (dtype == kFloat64) {
    return ((pattern >> 52) & 0x7FFULL) == 0x7FFULL &&
           (pattern & ((1ULL << 52) - 1ULL)) != 0ULL;
  }
  const FormatSpec spec = specOf(dtype);
  if (!spec.hasNan) {
    return false;
  }
  const uint64_t maxExpField = (1ULL << spec.expBits) - 1ULL;
  const uint64_t expField = (pattern >> spec.manBits) & maxExpField;
  const uint64_t man = pattern & ((1ULL << spec.manBits) - 1ULL);
  if (expField != maxExpField) {
    return false;
  }
  return spec.hasInf ? (man != 0ULL) : (man == ((1ULL << spec.manBits) - 1ULL));
}

/**
 * @brief The exact value a source tensor holds after writing @p v into it:
 * full-IEEE sources narrow natively, reduced sources quantize
 * through the reference encoder.
 */
inline double quantizeToSource(DType_ src, double v) {
  switch (src.tag) {
  case DTypeTag::Float32:
    return static_cast<double>(static_cast<float>(v));
  case DTypeTag::Float64:
    return v;
  default:
    return referenceDecode(specOf(src), referenceEncode(specOf(src), v));
  }
}

/* ==========================================================================
 * Tensor fixtures: packing-aware raw access
 * ========================================================================== */

/// @brief An owned src/dst CPU tensor pair for one cast kernel invocation.
struct CastPair {
  ncore::wrappers::TensorCXX src; ///< Owned source tensor.
  ncore::wrappers::TensorCXX dst; ///< Owned destination tensor.
  bool ok = false;                ///< True when both allocations succeeded.
};

/**
 * @brief Allocates an unfilled 1-D CPU src/dst pair.
 *
 * Shared seam for the makePair() overloads: a packed dtype rounds the
 * count up to an even length and both buffers stay untouched until the
 * caller fills them.
 */
[[nodiscard]] inline CastPair allocPair(DType_ from, DType_ to,
                                        size_t logicalCount) {
  CastPair pair;
  size_t n = logicalCount;
  if (dtype_packing_factor(from) == 2 || dtype_packing_factor(to) == 2) {
    n += n % 2;
  }
  novaStatus_t st{};
  constexpr bool kNoGrad = false;
  constexpr bool kNoPin = false;
  pair.src = ncore::wrappers::TensorCXX(std::vector<size_t>{n}, from,
                                        kDeviceCPU, kNoGrad, kNoPin, &st);
  if (st.err != novaSuccess) {
    ADD_FAILURE() << "makePair: src allocation failed: "
                  << (st.message != nullptr ? st.message : "");
    return pair;
  }
  pair.dst = ncore::wrappers::TensorCXX(std::vector<size_t>{n}, to, kDeviceCPU,
                                        kNoGrad, kNoPin, &st);
  if (st.err != novaSuccess) {
    ADD_FAILURE() << "makePair: dst allocation failed: "
                  << (st.message != nullptr ? st.message : "");
    return pair;
  }
  pair.ok = true;
  return pair;
}

/**
 * @brief Allocates a CPU src/dst pair filled by the generator.
 *
 * Source stream at @p subsequence, destination at @p subsequence + 1.
 */
[[nodiscard]] inline CastPair makePair(DType_ from, DType_ to,
                                       size_t logicalCount, uint64_t seed,
                                       uint64_t subsequenceBase = 0) {
  CastPair pair = allocPair(from, to, logicalCount);
  if (!pair.ok) {
    return pair;
  }
  ncore::wrappers::GeneratorCXX fillSrc(RngEngine::Philox4x32, kDeviceCPU, seed,
                                        subsequenceBase);
  ncore::wrappers::GeneratorCXX fillDst(RngEngine::Philox4x32, kDeviceCPU, seed,
                                        subsequenceBase + 1U);
  Tensor sv = pair.src.mutableCTensor();
  Tensor dv = pair.dst.mutableCTensor();
  EXPECT_EQ(fillSrc.fill(sv).err, novaSuccess) << "makePair: src fill";
  EXPECT_EQ(fillDst.fill(dv).err, novaSuccess) << "makePair: dst fill";

  return pair;
}

/**
 * @brief Writes the low bytes of @p pattern into logical element @p idx.
 *
 * Packing-aware: for Float4E2M1fn, @p idx selects one nibble (low nibble
 * first) inside the addressed storage byte. Otherwise item_size bytes are
 * copied at the linear offset.
 */
inline void writeRaw(Tensor &ten, size_t idx, uint64_t pattern) {
  if (dtype_packing_factor(ten.dtype) == 2) {
    const auto nibble = static_cast<uint8_t>(pattern & 0xFU);
    uint8_t &byte = ten.data.data[idx / 2];
    const auto high = static_cast<uint32_t>(byte) & 0xF0U;
    const auto low = static_cast<uint32_t>(byte) & 0x0FU;
    const auto shifted = static_cast<uint32_t>(nibble) << 4U;
    byte = (idx % 2 == 0)
               ? static_cast<uint8_t>(high | static_cast<uint32_t>(nibble))
               : static_cast<uint8_t>(low | shifted);
    return;
  }
  std::memcpy(ten.data.data + (idx * ten.item_size), &pattern, ten.item_size);
}

/**
 * @brief Reads logical element @p idx zero-extended into a uint64_t.
 *
 * Packing-aware (low nibble first for Float4E2M1fn).
 */
[[nodiscard]] inline uint64_t readRaw(const Tensor &ten, size_t idx) {
  uint64_t out = 0;
  if (dtype_packing_factor(ten.dtype) == 2) {
    const uint8_t byte = ten.data.data[idx / 2];
    return (idx % 2 == 0) ? static_cast<uint64_t>(byte & 0x0FU)
                          : static_cast<uint64_t>((byte >> 4) & 0x0FU);
  }
  std::memcpy(&out, ten.data.data + (idx * ten.item_size), ten.item_size);
  return out;
}

/// @brief Reads logical element @p idx reinterpreted as @p T (low bytes).
template <typename T>
[[nodiscard]] inline T readAs(const Tensor &ten, size_t idx) {
  static_assert(std::is_integral_v<T>);
  const uint64_t raw = readRaw(ten, idx);
  T out;
  std::memcpy(&out, &raw, sizeof(T));
  return out;
}

/**
 * @brief Writes a floating-point value into a float-dtype tensor element.
 *
 * Full-IEEE sources store the value natively (f32 after narrowing, f64
 * verbatim). Reduced sources quantize through the reference encoder so the
 * exact stored pattern is known to the caller.
 */
inline void writeFloatValue(Tensor &ten, size_t idx, double v) {
  switch (ten.dtype.tag) {
  case DTypeTag::Float32: {
    const float f = static_cast<float>(v);
    writeRaw(ten, idx, f32BitsOf(f));
    break;
  }
  case DTypeTag::Float64: {
    writeRaw(ten, idx, std::bit_cast<uint64_t>(v));
    break;
  }
  default:
    writeRaw(ten, idx, referenceEncode(specOf(ten.dtype), v));
    break;
  }
}

/// @brief Reads logical element @p idx of a Float32 tensor as a float.
[[nodiscard]] inline float readAsF32(const Tensor &ten, size_t idx) {
  return std::bit_cast<float>(static_cast<uint32_t>(readRaw(ten, idx)));
}

/// @brief Invokes @p f with the C integer type matching integer dtype @p d.
template <typename F> decltype(auto) withIntType(DType_ d, F &&f) {
  switch (d.tag) {
  case DTypeTag::Signed8:
    return std::forward<F>(f).template operator()<int8_t>();
  case DTypeTag::UnSigned8:
    return std::forward<F>(f).template operator()<uint8_t>();
  case DTypeTag::Signed16:
    return std::forward<F>(f).template operator()<int16_t>();
  case DTypeTag::UnSigned16:
    return std::forward<F>(f).template operator()<uint16_t>();
  case DTypeTag::Signed32:
    return std::forward<F>(f).template operator()<int32_t>();
  case DTypeTag::UnSigned32:
    return std::forward<F>(f).template operator()<uint32_t>();
  case DTypeTag::Signed64:
    return std::forward<F>(f).template operator()<int64_t>();
  case DTypeTag::UnSigned64:
    return std::forward<F>(f).template operator()<uint64_t>();
  default:
    ADD_FAILURE() << "withIntType: dtype " << static_cast<int>(d.tag)
                  << " is not an integer dtype";
    return std::forward<F>(f).template operator()<int8_t>();
  }
}

/**
 * @brief Non-fatal element-wise comparison of two same-dtype tensors over
 * the first @p logicalCount logical elements.
 */
[[nodiscard]] inline bool payloadEqual(const Tensor &a, const Tensor &b,
                                       size_t logicalCount,
                                       size_t *firstMismatch) {
  if (a.dtype != b.dtype) {
    ADD_FAILURE() << "payloadEqual: dtype mismatch";
    return false;
  }
  for (size_t i = 0; i < logicalCount; ++i) {
    if (readRaw(a, i) != readRaw(b, i)) {
      if (firstMismatch != nullptr) {
        *firstMismatch = i;
      }
      return false;
    }
  }
  return true;
}

/**
 * @brief Bitwise comparison of two same-dtype destinations that skips
 * elements whose SOURCE pattern is NaN.
 *
 * NaN payload handling legitimately differs across conversion paths (the
 * scalar software path canonicalizes. Hardware paths quiet), and the
 * project contract does not guarantee payload preservation. Everything
 * else, including infinities, must match bitwise.
 */
inline void expectEqualSkippingSrcNan(const Tensor &src, const Tensor &a,
                                      const Tensor &b, size_t count,
                                      std::string_view label) {
  for (size_t i = 0; i < count; ++i) {
    if (isNaNPattern(src.dtype, readRaw(src, i))) {
      continue;
    }
    EXPECT_EQ(readRaw(a, i), readRaw(b, i)) << label << " element=" << i;
  }
}

/// @brief Finds the registry entry for a dtype pair.
[[nodiscard]] inline const PairInfo *findPairFor(DType_ src, DType_ dst) {
  for (const auto &p : allPairs()) {
    if (p.src == src && p.dst == dst) {
      return &p;
    }
  }
  return nullptr;
}

/// @brief Runs the portable scalar kernel of @p c's pair on @p c.
inline void runScalar(CastPair &c) {
  const PairInfo *p = findPairFor(c.src.getDType(), c.dst.getDType());
  if (p == nullptr) {
    ADD_FAILURE() << "runScalar: no registered pair";
    return;
  }
  novaStatus_t st;
  p->scalar(&c.src.mutableCTensor(), &c.dst.mutableCTensor(), &st);
  EXPECT_EQ(st.err, novaSuccess) << common::messageOf(st);
}

/// @brief Runs the live dispatch wrapper of @p c's pair on @p c.
inline void runWrapper(CastPair &c) {
  const PairInfo *p = findPairFor(c.src.getDType(), c.dst.getDType());
  if (p == nullptr) {
    ADD_FAILURE() << "runWrapper: no registered pair";
    return;
  }
  novaStatus_t st;
  p->wrapper(&c.src.mutableCTensor(), &c.dst.mutableCTensor(), &st);
  EXPECT_EQ(st.err, novaSuccess) << common::messageOf(st);
}

/* ==========================================================================
 * Special-value pattern sets (declared independently per format)
 * ========================================================================== */

/// One named raw pattern for a floating dtype.
struct SpecialValue {
  const char *name; ///< Stable identifier for diagnostics.
  uint64_t pattern; ///< Raw storage pattern (zero-extended).
};

/**
 * @brief Canonical special-value patterns for one of the seven sampleable
 * floating dtypes (all except the E8M0 scale factor).
 *
 * Formats without inf/NaN simply omit those entries. FP4 omits NaN and Inf
 * entirely because it is a finite-only format. For Float8E4M3fn the "inf"
 * slots hold the saturation target (max finite) so policy tables can treat
 * every format uniformly.
 */
inline std::vector<SpecialValue> specialValuesOf(DType_ d) {
  std::vector<SpecialValue> vals;
  switch (d.tag) {
  case DTypeTag::Float16:
    vals = {
        {.name = "zero_pos", .pattern = 0x0000},
        {.name = "zero_neg", .pattern = 0x8000},
        {.name = "qnan_pos", .pattern = 0x7E00},
        {.name = "qnan_neg", .pattern = 0xFE00},
        {.name = "inf_pos", .pattern = 0x7C00},
        {.name = "inf_neg", .pattern = 0xFC00},
        {.name = "min_sub", .pattern = 0x0001},
        {.name = "max_sub", .pattern = 0x03FF},
        {.name = "min_normal", .pattern = 0x0400},
        {.name = "max_finite", .pattern = 0x7BFF},
    };
    break;

  case DTypeTag::BFloat16:
    vals = {
        {.name = "zero_pos", .pattern = 0x0000},
        {.name = "zero_neg", .pattern = 0x8000},
        {.name = "qnan_pos", .pattern = 0x7FC0},
        {.name = "qnan_neg", .pattern = 0xFFC0},
        {.name = "inf_pos", .pattern = 0x7F80},
        {.name = "inf_neg", .pattern = 0xFF80},
        {.name = "min_sub", .pattern = 0x0001},
        {.name = "max_sub", .pattern = 0x007F},
        {.name = "min_normal", .pattern = 0x0080},
        {.name = "max_finite", .pattern = 0x7F7F},
    };
    break;
  case DTypeTag::Float8E4M3fn:
    vals = {
        {.name = "zero_pos", .pattern = 0x00},
        {.name = "zero_neg", .pattern = 0x80},
        {.name = "qnan_pos", .pattern = 0x7F},
        {.name = "qnan_neg", .pattern = 0xFF},
        // Saturation target: E4M3FN has no inf.
        {.name = "inf_pos", .pattern = 0x7E},
        {.name = "inf_neg", .pattern = 0xFE},
        {.name = "min_sub", .pattern = 0x01},
        {.name = "max_sub", .pattern = 0x07},
        {.name = "min_normal", .pattern = 0x08},
        {.name = "max_finite", .pattern = 0x7E},
    };
    break;
  case DTypeTag::Float8E5M2:
    vals = {
        {.name = "zero_pos", .pattern = 0x00},
        {.name = "zero_neg", .pattern = 0x80},
        {.name = "qnan_pos", .pattern = 0x7F},
        {.name = "qnan_neg", .pattern = 0xFF},
        {.name = "inf_pos", .pattern = 0x7C},
        {.name = "inf_neg", .pattern = 0xFC},
        {.name = "min_sub", .pattern = 0x01},
        {.name = "max_sub", .pattern = 0x03},
        {.name = "min_normal", .pattern = 0x04},
        {.name = "max_finite", .pattern = 0x7B},
    };
    break;
  case DTypeTag::Float4E2M1fn:
    vals = {
        {.name = "zero_pos", .pattern = 0x0},
        {.name = "zero_neg", .pattern = 0x8},
        {.name = "max_mag", .pattern = 0x7},
        {.name = "max_mag_neg", .pattern = 0xF},
        {.name = "min_sub", .pattern = 0x1},
        {.name = "min_sub_neg", .pattern = 0x9},
        {.name = "min_normal", .pattern = 0x2},
    };
    break;
  default:
    if (d == kFloat32) {
      vals = {
          {.name = "zero_pos", .pattern = 0x00000000U},
          {.name = "zero_neg", .pattern = 0x80000000U},
          {.name = "qnan_pos", .pattern = 0x7FC00000U},
          {.name = "qnan_neg", .pattern = 0xFFC00000U},
          {.name = "inf_pos", .pattern = 0x7F800000U},
          {.name = "inf_neg", .pattern = 0xFF800000U},
          {.name = "min_sub", .pattern = 0x00000001U},
          {.name = "max_sub", .pattern = 0x007FFFFFU},
          {.name = "min_normal", .pattern = 0x00800000U},
          {.name = "max_finite", .pattern = 0x7F7FFFFFU},
      };
    } else if (d == kFloat64) {
      vals = {
          {.name = "zero_pos", .pattern = 0x0000000000000000ULL},
          {.name = "zero_neg", .pattern = 0x8000000000000000ULL},
          {.name = "qnan_pos", .pattern = 0x7FF8000000000000ULL},
          {.name = "qnan_neg", .pattern = 0xFFF8000000000000ULL},
          {.name = "inf_pos", .pattern = 0x7FF0000000000000ULL},
          {.name = "inf_neg", .pattern = 0xFFF0000000000000ULL},
          {.name = "min_sub", .pattern = 0x0000000000000001ULL},
          {.name = "max_sub", .pattern = 0x000FFFFFFFFFFFFFULL},
          {.name = "min_normal", .pattern = 0x0010000000000000ULL},
          {.name = "max_finite", .pattern = 0x7FEFFFFFFFFFFFFFULL},
      };
    } else {
      ADD_FAILURE() << "specialValuesOf: unsupported dtype tag "
                    << static_cast<int>(d.tag);
    }
    break;
  }
  return vals;
}

} // namespace tests::casting

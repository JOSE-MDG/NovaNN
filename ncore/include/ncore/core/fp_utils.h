/**
 * @file fp_utils.h
 * @brief C API for reduced-precision floating-point conversions.
 *
 * Covers FP16, BF16, FP8 E5M2, FP8 E4M3FN, FP8 E8M0 (scale factor) and
 * FP4 E2M1FN (pair-packed). Each conversion has a numeric form and a
 * bit-pattern form. Widening conversions are inline on GCC/Clang: FP16
 * uses the native @c _Float16 type and BF16 zero-extends its bit pattern.
 * Narrowing conversions
 * use the bit-exact helpers in
 * @c ncore/include/ncore/headeronly/dtypes/, with round-to-nearest-even
 * semantics where the format requires rounding.
 */

#pragma once

#include <string.h>

#include <ncore/core/dtype.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Convert a single-precision float to IEEE 754 half-precision (FP16).
 *
 * Round-to-nearest-even via
 * @ref ncore::dtypes::detail::fp16_ieee_from_fp32_value, which lowers to a
 * single F16C instruction when the target provides one.
 *
 * @param[in] val  The float value to convert.  NaN, +/-inf, and values
 *                 outside the representable FP16 range are handled
 *                 according to IEEE 754 rules.
 * @return The half-precision representation of @p val.
 */
extern float16 fp16_from_float(float val);

/**
 * @brief Convert an IEEE 754 half-precision (FP16) value to
 *        single-precision float.
 *
 * Inline on GCC/Clang via the native @c _Float16 compiler type; otherwise
 * it forwards to a software bit-manipulation routine.
 *
 * @param[in] val  The FP16 value to convert.
 * @return The single-precision float representation of @p val.
 */
#ifdef _GNUC_CLANG_
static inline float fp16_to_float(float16 val) {
  return STATIC_CAST(float, val);
}
#else
extern float fp16_to_float(float16 val);
#endif

/**
 * @brief Convert a single-precision float to bfloat16 (Brain Float 16).
 *
 * Round-to-nearest-even via @ref
 * ncore::dtypes::detail::round_to_nearest_even. NaN maps to the canonical
 * bf16 NaN pattern (0x7FC0).
 *
 * @param[in] val  The float value to convert.
 * @return The bfloat16 representation of @p val.
 */
extern bfloat16 bf16_from_float(float val);

/**
 * @brief Convert a bfloat16 (Brain Float 16) value to single-precision float.
 *
 * Zero-extends the bf16 bit pattern into the high 16 bits of a 32-bit
 * float (pure bit-shift; no special-case handling is required because BF16
 * shares the exponent width and bias of IEEE 754 float32). Inline on
 * GCC/Clang so hot loops avoid a libgcc widening helper call.
 *
 * @param[in] val  The bfloat16 value to convert.
 * @return The single-precision float representation of @p val.
 */
#ifdef _GNUC_CLANG_
static inline float bf16_to_float(bfloat16 val) {
  uint16_t bits;
  memcpy(&bits, &val, sizeof(bits));
  const uint32_t widened = STATIC_CAST(uint32_t, bits) << 16;
  float out;
  memcpy(&out, &widened, sizeof(out));
  return out;
}
#else
extern float bf16_to_float(bfloat16 val);
#endif

/**
 * @brief Decode a raw BF16 bit pattern to float without a @c bfloat16 value.
 *
 * The pattern is zero-extended into the high 16 bits of a float32, which
 * preserves subnormals and quiet or signaling NaN payloads exactly.
 *
 * @param[in] bits  Raw 16-bit BF16 pattern.
 * @return The float value encoded by @p bits.
 */
static inline float bf16_float_from_bits(uint16_t bits) {
  const uint32_t wide = STATIC_CAST(uint32_t, bits) << 16U;
  float out = 0.0F;
  memcpy(&out, &wide, sizeof(out));
  return out;
}

/**
 * @brief Encode a float into a raw BF16 bit pattern.
 *
 * Uses round-to-nearest-even on the integer representation, preserving
 * BF16 subnormals and mapping every NaN to the canonical @c 0x7FC0
 * pattern without relying on compiler @c bfloat16 conversion edges.
 *
 * @param[in] val  Float value to encode.
 * @return The raw 16-bit BF16 pattern.
 */
static inline uint16_t bf16_bits_from_float(float val) {
  uint32_t bits = 0U;
  memcpy(&bits, &val, sizeof(bits));
  if ((bits & UINT32_C(0x7FFFFFFF)) > UINT32_C(0x7F800000)) {
    return UINT16_C(0x7FC0);
  }
  const uint32_t bias = ((bits >> 16U) & UINT32_C(1)) + UINT32_C(0x7FFF);
  return STATIC_CAST(uint16_t, (bits + bias) >> 16U);
}

/**
 * @brief Convert a single-precision float to FP8 E5M2 format.
 *
 * E5M2 has 1 sign bit, 5 exponent bits (bias = 15, same as FP16) and 2
 * mantissa bits.  Values that overflow the representable range saturate
 * to +/-inf (the E5M2 infinity encoding, 0x7C/0xFC).  NaN input is mapped
 * to the canonical E5M2 NaN pattern (0x7F).
 *
 * Implementation reuses the FP16 bit-manipulation helpers after a
 * bit-shift, the same approach as PyTorch's reference implementation.
 *
 * @param[in] val  The float value to convert.
 * @return The FP8 E5M2 representation of @p val.
 */
extern float8_e5m2 fp8e5m2_from_float(float val);

/**
 * @brief Convert an FP8 E5M2 value to single-precision float.
 *
 * Zero-extends the 8-bit pattern into the upper 8 bits of a 16-bit half
 * and reuses the IEEE 754 FP16-to-float conversion routine (E5M2 shares
 * FP16's exponent width and bias).
 *
 * @param[in] val  The FP8 E5M2 value to convert.
 * @return The single-precision float representation of @p val.
 */
extern float fp8e5m2_to_float(float8_e5m2 val);

/**
 * @brief Convert a single-precision float to FP8 E4M3FN format.
 *
 * E4M3FN has 1 sign bit, 4 exponent bits (bias = 7) and 3 mantissa bits.
 * The @c fn suffix is "finite": the format has no infinity encoding, so
 * overflowing values (including +/-inf and NaN inputs) saturate to the
 * maximum finite magnitude (448.0, pattern 0x7E).  NaN input maps to
 * 0x7F, the canonical E4M3FN NaN pattern.
 *
 * @param[in] val  The float value to convert.
 * @return The FP8 E4M3FN representation of @p val.
 */
extern float8_e4m3fn fp8e4m3fn_from_float(float val);

/**
 * @brief Convert an FP8 E4M3FN value to single-precision float.
 *
 * Integer-only bit manipulation that handles normals, denormals, zero
 * and NaN without raising floating-point exceptions.
 *
 * @param[in] val  The FP8 E4M3FN value to convert.
 * @return The single-precision float representation of @p val.
 */
extern float fp8e4m3fn_to_float(float8_e4m3fn val);

/**
 * @brief Convert a single-precision float to an FP8 E8M0 scale factor.
 *
 * E8M0 is the OCP MX scale format: eight exponent bits, no sign, no
 * mantissa, bias 127. The result is the nearest power of two in
 * round-to-nearest-even applied to the exponent; values that round past
 * the largest finite exponent land on 0xFF, which the format defines as
 * NaN. The sign of @p val is ignored: the scale is a magnitude.
 *
 * The conversion follows the OCP MX specification (Section 5.4.1) as
 * implemented by PyTorch's checked-in Float8_e8m0fnu conversion; the
 * deterministic cuBLASLt round-up derivation used by block-scale
 * generators lives in @ref fp8e8m0fnu_roundup_from_float.
 *
 * @param[in] val  The float value to convert.
 * @return The FP8 E8M0 scale-factor representation of @p val, or 0xFF
 *         (NaN) for NaN/+/-inf inputs.
 */
extern float8_e8m0fnu fp8e8m0fnu_from_float(float val);

/**
 * @brief Convert a single-precision float to an FP8 E8M0 scale factor with
 *        the exponent rounded up.
 *
 * Derivation prescribed by the cuBLASLt "1D block quantization" recipe for
 * UE8M0 scale factors: keep the exponent when @p val is an exact power of
 * two, round one step up otherwise, and clamp to the largest finite
 * pattern 0xFE so the result can never be NaN. NVIDIA documents this
 * scheme as different from the OCP suggested rounding.
 *
 * @param[in] val  The float value to convert.
 * @return The FP8 E8M0 scale factor, at most 0xFE.
 */
extern float8_e8m0fnu fp8e8m0fnu_roundup_from_float(float val);

/**
 * @brief Convert an FP8 E8M0 scale factor to single-precision float.
 *
 * For every pattern except the specials, the result is the stored exponent
 * field shifted into place (E8M0 shares float32's bias 127). Pattern 0x00
 * widens to the float32 subnormal 2^-127 rather than collapsing to zero,
 * and 0xFF widens to a quiet NaN.
 *
 * @param[in] val  The FP8 E8M0 scale factor to convert.
 * @return The single-precision float representation of @p val.
 */
extern float fp8e8m0fnu_to_float(float8_e8m0fnu val);

/**
 * @brief Pack two single-precision floats into a single FP4 E2M1FN
 *        pair-packed byte.
 *
 * E2M1FN has 1 sign bit, 2 exponent bits (bias = 1) and 1 mantissa bit
 * per lane. The format is finite only, so out-of-range inputs
 * (including +/-inf and NaN) saturate to the maximum finite magnitude
 * (6.0).
 *
 * @param[in] lo  The value to pack into the low nibble.
 * @param[in] hi  The value to pack into the high nibble.
 * @return The pair-packed byte, high nibble = @p hi, low nibble = @p lo.
 */
extern float4_e2m1fn_x2 fp4e2m1x2_from_floats(float lo, float hi);

/**
 * @brief Unpack a single FP4 E2M1FN pair-packed byte into two
 *        single-precision floats.
 *
 * Each nibble goes through a direct lookup table; with only 8 possible
 * finite magnitudes the table is the simplest implementation.
 *
 * @param[in]  val  The pair-packed FP4 byte to unpack.
 * @param[out] lo   Receives the value of the low nibble.
 * @param[out] hi   Receives the value of the high nibble.
 */
extern void fp4e2m1x2_to_floats(float4_e2m1fn_x2 val, float *lo, float *hi);

/**
 * @struct fp4e2m1x2Result_t
 * @brief Raw nibbles of a pair-packed FP4 E2M1FN byte.
 *
 * @c lo and @c hi hold the low and high 4-bit values. @c val
 * reproduces the original byte as @c (hi << 4) | lo.
 */
struct fp4e2m1x2Result_t {
  uint32_t lo;
  uint32_t hi;
  float4_e2m1fn_x2 val;
};

/**
 * @brief Convert an FP16 value to the bit pattern of its float32
 *        equivalent.
 *
 * Bit-level counterpart of @ref fp16_to_float.  On GCC/Clang the
 * conversion goes through the native @c _Float16 type, otherwise the
 * software @ref ncore::dtypes::detail::fp16_ieee_to_fp32_bits runs.
 *
 * @param[in] val  The FP16 value to convert.
 * @return The float32 bit pattern of @p val.
 */
extern uint32_t fp16_to_f32_bits(float16 val);

/**
 * @brief Convert a float32 bit pattern to an IEEE 754 half-precision
 *        (FP16) value.
 *
 * Bit-level counterpart of @ref fp16_from_float for patterns read from
 * serialized data.
 *
 * @param[in] val  The float32 bit pattern to convert.
 * @return The FP16 representation of the value described by @p val.
 */
extern float16 fp16_from_f32_bits(uint32_t val);

/**
 * @brief Return the raw 16-bit storage pattern of an FP16 value.
 *
 * Unlike @ref fp16_to_f32_bits (the widened float32 pattern) this is
 * what a memory dump would contain.
 *
 * @param[in] val  The FP16 value to inspect.
 * @return The raw 16-bit storage pattern of @p val.
 */
extern uint16_t fp16_to_bits(float16 val);

/**
 * @brief Convert a bfloat16 value to the bit pattern of its float32
 *        equivalent.
 *
 * A pure bit-shift: BF16 shares the exponent width and bias of float32,
 * so the pattern is zero-extended into the high 16 bits.
 *
 * @param[in] val  The bfloat16 value to convert.
 * @return The float32 bit pattern of @p val (low 16 bits are zero).
 */
extern uint32_t bf16_to_f32_bits(bfloat16 val);

/**
 * @brief Convert a float32 bit pattern to a bfloat16 value.
 *
 * The mantissa reduces to 7 bits with round-to-nearest-even.
 *
 * @param[in] val  The float32 bit pattern to convert.
 * @return The bfloat16 representation of the value described by @p val.
 */
extern bfloat16 bf16_from_f32_bits(uint32_t val);

/**
 * @brief Return the raw 16-bit storage pattern of a bfloat16 value.
 *
 * Counterpart of @ref bf16_to_f32_bits for the un-widened pattern.
 *
 * @param[in] val  The bfloat16 value to inspect.
 * @return The raw 16-bit storage pattern of @p val.
 */
extern uint16_t bf16_to_bits(bfloat16 val);

/**
 * @brief Convert an FP8 E5M2 value to the bit pattern of its float32
 *        equivalent.
 *
 * The value is widened to float32 (E5M2 shares FP16's exponent width and
 * bias) and the pattern returned as a @c uint32_t.
 *
 * @param[in] val  The FP8 E5M2 value to convert.
 * @return The float32 bit pattern of @p val.
 */
extern uint32_t fp8e5m2_to_f32_bits(float8_e5m2 val);

/**
 * @brief Convert a float32 bit pattern to an FP8 E5M2 value.
 *
 * Bit-level counterpart of @ref fp8e5m2_from_float, with the same
 * saturation semantics.
 *
 * @param[in] val  The float32 bit pattern to convert.
 * @return The FP8 E5M2 representation of the value described by @p val.
 */
extern float8_e5m2 fp8e5m2_from_f32_bits(uint32_t val);

/**
 * @brief Convert an FP8 E4M3FN value to the bit pattern of its float32
 *        equivalent.
 *
 * @param[in] val  The FP8 E4M3FN value to convert.
 * @return The float32 bit pattern of @p val.
 */
extern uint32_t fp8e4m3fn_to_f32_bits(float8_e4m3fn val);

/**
 * @brief Convert a float32 bit pattern to an FP8 E4M3FN value.
 *
 * Finite-only format: out-of-range values (including +/-inf and NaN
 * inputs) saturate to the maximum finite magnitude 448.0 (0x7E), NaN
 * input maps to the canonical pattern (0x7F).
 *
 * @param[in] val  The float32 bit pattern to convert.
 * @return The FP8 E4M3FN representation of the value described by @p val.
 */
extern float8_e4m3fn fp8e4m3fn_from_f32_bits(uint32_t val);

/**
 * @brief Convert an FP8 E8M0 scale factor to the bit pattern of its
 *        float32 equivalent.
 *
 * Minor caveat for pattern 0x00: the widened float32 2^-127 is a subnormal,
 * not the zero a naive left-shift by 23 would produce, and 0xFF widens to
 * the quiet NaN. All other patterns are the raw byte shifted into the
 * exponent field.
 *
 * @param[in] val  The FP8 E8M0 scale factor to convert.
 * @return The float32 bit pattern of @p val.
 */
extern uint32_t fp8e8m0fnu_to_f32_bits(float8_e8m0fnu val);

/**
 * @brief Convert a float32 bit pattern to an FP8 E8M0 scale factor.
 *
 * Bit-level counterpart of @ref fp8e8m0fnu_from_float with the same
 * round-to-nearest-even exponent semantics; NaN and both infinities map
 * to the 0xFF (NaN) pattern.
 *
 * @param[in] val  The float32 bit pattern to convert.
 * @return The FP8 E8M0 scale factor for the value described by @p val.
 */
extern float8_e8m0fnu fp8e8m0fnu_from_f32_bits(uint32_t val);

/**
 * @brief Decompose a pair-packed FP4 E2M1FN byte into its constituent
 *        nibbles.
 *
 * Nibbles are raw FP4 bit patterns, not decoded magnitudes (use
 * @ref fp4e2m1x2_to_floats for those). @c val of the result reproduces
 * the original byte as @c (hi << 4) | lo.
 *
 * @param[in] val  The pair-packed FP4 byte to decompose.
 * @return The decomposed nibbles together with the original byte.
 */
extern struct fp4e2m1x2Result_t fp4e2m1x2_to_f32_bits(float4_e2m1fn_x2 val);

/**
 * @brief Reassemble a pair-packed FP4 E2M1FN byte from a decomposition
 *        produced by @ref fp4e2m1x2_to_f32_bits.
 *
 * @param[in] val  The decomposition to reassemble.  Must not be null.
 * @return The @c val member of @p val.
 */
extern float4_e2m1fn_x2
fp4e2m1x2_from_f32_bits(const struct fp4e2m1x2Result_t *val);

#ifdef __cplusplus
}
#endif

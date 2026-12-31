/**
 * @file uniform_math.h
 * @brief Shared range, sampling and layout helpers for uniform fills.
 *
 * @details
 * The unit-interval mapping and clamp helpers are host/device so CPU
 * variants and GPU kernels sample the same values. Range resolution is
 * host-only; CPU and GPU host paths share it so reduced-precision
 * grids and endpoint handling stay identical.
 */

#pragma once

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include <math.h>

#include <ncore/core/dtype.h>
#include <ncore/core/fp_utils.h>
#include <ncore/headeronly/macros.h>
#include <ncore/headeronly/tensor_utils.h>

/**
 * @def UNIFORM_GRID_MASK_16
 * @brief Magnitude mask of the 16-bit floating point formats.
 */
#define UNIFORM_GRID_MASK_16 0x7FFFU

/**
 * @def UNIFORM_GRID_MASK_8
 * @brief Magnitude mask of the 8-bit floating point formats.
 */
#define UNIFORM_GRID_MASK_8 0x7FU

/**
 * @def UNIFORM_FP16_MAX_FINITE
 * @brief Largest finite float16 magnitude pattern.
 */
#define UNIFORM_FP16_MAX_FINITE 0x7BFFU

/**
 * @def UNIFORM_BF16_MAX_FINITE
 * @brief Largest finite bfloat16 magnitude pattern.
 */
#define UNIFORM_BF16_MAX_FINITE 0x7F7FU

/**
 * @def UNIFORM_FP8E4M3_MAX_FINITE
 * @brief Largest finite float8_e4m3fn magnitude pattern.
 */
#define UNIFORM_FP8E4M3_MAX_FINITE 0x7EU

/**
 * @def UNIFORM_FP8E5M2_MAX_FINITE
 * @brief Largest finite float8_e5m2 magnitude pattern.
 */
#define UNIFORM_FP8E5M2_MAX_FINITE 0x7BU

/**
 * @struct UniformRangeU32
 * @brief Sampling interval and clamping bounds of a 32-bit-sourced fill.
 */
typedef struct {
  float base;     ///< Lower end of the sampled interval.
  float span;     ///< Width of the sampled interval.
  float clamp_lo; ///< Smallest representable value inside the interval.
  float clamp_hi; ///< Largest representable value inside the interval.
} UniformRangeU32;

/**
 * @brief Unit-interval sample built from a raw 32-bit draw.
 *
 * @param[in] raw Drawn word to map into the unit interval.
 *
 * @return A value strictly inside (0, 1) at mantissa resolution.
 */
NCORE_HOST_DEVICE static inline float uniform_unit_f32(uint32_t raw) {
  return STATIC_CAST(float, (raw >> 8) | 1U) * 0x1p-24f;
}

/**
 * @brief Unit-interval sample built from a raw 64-bit draw.
 *
 * @param[in] raw Drawn word to map into the unit interval.
 *
 * @return A value strictly inside (0, 1) at mantissa resolution.
 */
NCORE_HOST_DEVICE static inline double uniform_unit_f64(uint64_t raw) {
  return STATIC_CAST(double, (raw >> 11) | 1ULL) * 0x1p-53;
}

/**
 * @brief Clamp a narrowed sample to its representable endpoints.
 *
 * @details
 * Ordered compares preserve signed zeros and pass NaNs through unchanged,
 * matching the SIMD clamp helpers on both host and device.
 *
 * @param[in] value  Sample before conversion.
 * @param[in] range  Sampling interval and clamp bounds.
 *
 * @return @p value clamped to [@c range->clamp_lo, @c range->clamp_hi].
 */
NCORE_HOST_DEVICE static inline float
uniform_clamp_f32(float value, const UniformRangeU32 *range) {
  const float above_lo = value < range->clamp_lo ? range->clamp_lo : value;
  return above_lo > range->clamp_hi ? range->clamp_hi : above_lo;
}

/**
 * @brief Map one raw 32-bit word into a float32 sample.
 */
NCORE_HOST_DEVICE static inline float
uniform_sample_f32(uint32_t raw, const UniformRangeU32 *range) {
  return fmaf(uniform_unit_f32(raw), range->span, range->base);
}

/**
 * @brief Map one raw 32-bit word into a clamped float32 sample.
 */
NCORE_HOST_DEVICE static inline float
uniform_clamped_sample_f32(uint32_t raw, const UniformRangeU32 *range) {
  return uniform_clamp_f32(uniform_sample_f32(raw, range), range);
}

/**
 * @brief Decode the byte offset of one logical index in a collapsed view.
 *
 * @details
 * Logical indices follow row-major order over the collapsed dimensions,
 * so CPU and GPU consume the generator stream in the same order for
 * contiguous and strided tensors.
 *
 * @param[in] layout Collapsed layout.
 * @param[in] index  Logical element index.
 *
 * @return Byte offset from the tensor's data origin.
 */
NCORE_HOST_DEVICE static inline size_t
uniform_layout_offset(const CollapsedView *layout, size_t index) {
  size_t rem = index;
  size_t offset = 0;
  for (size_t dim = layout->ndims; dim-- > 0;) {
    const size_t extent = layout->shape[dim];
    const size_t coord = rem % extent;
    rem /= extent;
    offset += coord * layout->strides[dim];
  }
  return offset;
}

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)

/**
 * @typedef UniformToFloat
 * @brief Decoder of a reduced-precision format.
 */
typedef float (*UniformToFloat)(uint16_t bits);

/**
 * @typedef UniformFromFloat
 * @brief Encoder of a reduced-precision format.
 */
typedef uint16_t (*UniformFromFloat)(float value);

/**
 * @brief Next representable value above @p bits in the same format.
 *
 * @param[in] bits        Raw pattern of the current value.
 * @param[in] mask        Magnitude mask of the format.
 * @param[in] max_finite  Largest finite magnitude pattern.
 *
 * @return The successor pattern, or @p bits when the format has none.
 */
static inline uint16_t uniform_grid_next_up(uint16_t bits, uint16_t mask,
                                            uint16_t max_finite) {
  const uint16_t sign = STATIC_CAST(uint16_t, bits &(mask + 1U));
  const uint16_t mag = STATIC_CAST(uint16_t, bits &mask);
  if (sign == 0U) {
    if (mag >= max_finite) {
      return bits;
    }
    return STATIC_CAST(uint16_t, mag + 1U);
  }
  if (mag == 0U) {
    /* Both zero signs encode zero; the successor is the smallest positive
       subnormal, not the duplicate positive zero. */
    return 1U;
  }
  return STATIC_CAST(uint16_t, sign | STATIC_CAST(uint16_t, mag - 1U));
}

/**
 * @brief Next representable value below @p bits in the same format.
 *
 * @param[in] bits        Raw pattern of the current value.
 * @param[in] mask        Magnitude mask of the format.
 * @param[in] max_finite  Largest finite magnitude pattern.
 *
 * @return The predecessor pattern, or @p bits when the format has none.
 */
static inline uint16_t uniform_grid_next_down(uint16_t bits, uint16_t mask,
                                              uint16_t max_finite) {
  const uint16_t sign = STATIC_CAST(uint16_t, bits &(mask + 1U));
  const uint16_t mag = STATIC_CAST(uint16_t, bits &mask);
  if (sign == 0U) {
    if (mag == 0U) {
      /* Negative zero duplicates positive zero, so the next distinct
         value below zero is the smallest negative subnormal. */
      return STATIC_CAST(uint16_t, (mask + 1U) | 1U);
    }
    return STATIC_CAST(uint16_t, mag - 1U);
  }
  if (mag >= max_finite) {
    return bits;
  }
  return STATIC_CAST(uint16_t, sign | STATIC_CAST(uint16_t, mag + 1U));
}

/**
 * @brief Value carried by a float16 raw pattern.
 *
 * @param[in] bits Raw pattern to decode.
 *
 * @return The value the pattern encodes.
 */
static inline float uniform_fp16_value(uint16_t bits) {
  float16 half;
  memcpy(&half, &bits, sizeof half);
  return fp16_to_float(half);
}

/**
 * @brief Raw pattern a value takes in float16.
 *
 * @param[in] value Value to encode.
 *
 * @return The raw pattern, rounded to nearest even.
 */
static inline uint16_t uniform_fp16_pattern(float value) {
  return fp16_to_bits(fp16_from_float(value));
}

/**
 * @brief Value carried by a bfloat16 raw pattern.
 *
 * @details
 * Zero-extends the pattern into float32 bits without materializing a
 * bfloat16 value, so subnormal patterns stay intact on every host compiler.
 *
 * @param[in] bits Raw pattern to decode.
 *
 * @return The value the pattern encodes.
 */
static inline float uniform_bf16_value(uint16_t bits) {
  const uint32_t wide = STATIC_CAST(uint32_t, bits) << 16U;
  float value = 0.0f;
  memcpy(&value, &wide, sizeof value);
  return value;
}

/**
 * @brief Raw pattern a value takes in bfloat16.
 *
 * @details
 * Pure integer round-to-nearest-even with canonical NaN, matching the
 * shared scalar encoder without crossing a bfloat16 call edge.
 *
 * @param[in] value Value to encode.
 *
 * @return The raw pattern, rounded to nearest even.
 */
static inline uint16_t uniform_bf16_pattern(float value) {
  uint32_t bits = 0U;
  memcpy(&bits, &value, sizeof bits);
  if ((bits & UINT32_C(0x7FFFFFFF)) > UINT32_C(0x7F800000)) {
    return UINT16_C(0x7FC0);
  }
  const uint32_t bias = ((bits >> 16U) & UINT32_C(1)) + UINT32_C(0x7FFF);
  return STATIC_CAST(uint16_t, (bits + bias) >> 16U);
}

/**
 * @brief Value carried by a float8_e4m3fn raw pattern.
 *
 * @param[in] bits Raw pattern to decode.
 *
 * @return The value the pattern encodes.
 */
static inline float uniform_fp8e4m3_value(uint16_t bits) {
  const uint32_t wide =
      fp8e4m3fn_to_f32_bits(STATIC_CAST(float8_e4m3fn, bits & 0xFFU));
  float value = 0.0f;
  memcpy(&value, &wide, sizeof value);
  return value;
}

/**
 * @brief Raw pattern a value takes in float8_e4m3fn.
 *
 * @param[in] value Value to encode.
 *
 * @return The raw pattern, rounded to nearest even.
 */
static inline uint16_t uniform_fp8e4m3_pattern(float value) {
  return fp8e4m3fn_from_float(value);
}

/**
 * @brief Value carried by a float8_e5m2 raw pattern.
 *
 * @param[in] bits Raw pattern to decode.
 *
 * @return The value the pattern encodes.
 */
static inline float uniform_fp8e5m2_value(uint16_t bits) {
  const uint32_t wide =
      fp8e5m2_to_f32_bits(STATIC_CAST(float8_e5m2, bits & 0xFFU));
  float value = 0.0f;
  memcpy(&value, &wide, sizeof value);
  return value;
}

/**
 * @brief Raw pattern a value takes in float8_e5m2.
 *
 * @param[in] value Value to encode.
 *
 * @return The raw pattern, rounded to nearest even.
 */
static inline uint16_t uniform_fp8e5m2_pattern(float value) {
  return fp8e5m2_from_float(value);
}

/**
 * @brief Sampling interval of a float32 fill.
 *
 * @param[in]  low    Lower bound of the requested interval.
 * @param[in]  high   Exclusive upper bound of the requested interval.
 * @param[out] range  Sampling interval and unused clamp bounds.
 *
 * @return @c true when the interval can be sampled.
 */
static inline bool uniform_range_f32(float low, float high,
                                     UniformRangeU32 *range) {
  if (!(low < high)) {
    return false;
  }
  const float hi = nextafterf(high, low);
  const float width = hi - low;
  if (!isfinite(width)) {
    return false;
  }
  range->base = low;
  range->span = width;
  range->clamp_lo = low;
  range->clamp_hi = high;
  return true;
}

/**
 * @brief Sampling interval of a float64 fill.
 *
 * @param[in]  low    Lower bound of the requested interval.
 * @param[in]  high   Exclusive upper bound of the requested interval.
 * @param[out] base   Lower end of the sampling interval.
 * @param[out] span   Width of the sampling interval.
 *
 * @return @c true when the interval can be sampled.
 */
static inline bool uniform_range_f64(float low, float high, double *base,
                                     double *span) {
  if (!(low < high)) {
    return false;
  }
  const double lo = STATIC_CAST(double, low);
  const double hi = nextafter(STATIC_CAST(double, high), lo);
  const double width = hi - lo;
  if (!isfinite(width)) {
    return false;
  }
  *base = lo;
  *span = width;
  return true;
}

/**
 * @brief Sampling interval and clamp bounds of a reduced-precision fill.
 *
 * @param[in]  low         Lower bound of the requested interval.
 * @param[in]  high        Exclusive upper bound of the requested interval.
 * @param[in]  to_float    Decoder of the format.
 * @param[in]  from_float  Encoder of the format.
 * @param[in]  mask        Magnitude mask of the format.
 * @param[in]  max_finite  Largest finite magnitude pattern.
 * @param[out] range       Sampling interval and representable clamp bounds.
 *
 * @return @c true when the interval can be sampled.
 */
static inline bool uniform_range_narrow(float low, float high,
                                        UniformToFloat to_float,
                                        UniformFromFloat from_float,
                                        uint16_t mask, uint16_t max_finite,
                                        UniformRangeU32 *range) {
  if (!(low < high)) {
    return false;
  }
  const float width = high - low;
  if (!isfinite(width)) {
    return false;
  }

  uint16_t lo_bits = from_float(low);
  float lo_value = to_float(lo_bits);
  if (lo_value < low) {
    const uint16_t up = uniform_grid_next_up(lo_bits, mask, max_finite);
    if (up == lo_bits) {
      return false;
    }
    lo_bits = up;
    lo_value = to_float(lo_bits);
  }

  uint16_t hi_bits = from_float(high);
  float hi_value = to_float(hi_bits);
  if (hi_value >= high) {
    const uint16_t down = uniform_grid_next_down(hi_bits, mask, max_finite);
    if (down == hi_bits) {
      return false;
    }
    hi_bits = down;
    hi_value = to_float(hi_bits);
  }

  if (!(lo_value <= hi_value)) {
    return false;
  }
  if (!(lo_value < hi_value)) {
    range->base = lo_value;
    range->span = 0.0f;
    range->clamp_lo = lo_value;
    range->clamp_hi = hi_value;
    return true;
  }

  float base = low;
  float span = width;
  const double width_d = STATIC_CAST(double, width);
  const double gap_lo =
      STATIC_CAST(double, lo_value) - STATIC_CAST(double, low);
  const double gap_hi =
      STATIC_CAST(double, high) - STATIC_CAST(double, hi_value);
  const double lo_sq = gap_lo * gap_lo;
  const double hi_sq = gap_hi * gap_hi;
  if (hi_sq > lo_sq) {
    const double denom = width_d - (2.0 * gap_hi);
    if (denom > 0.0) {
      const double extra = (hi_sq - lo_sq) / denom;
      const double extended = width_d + extra;
      if (isfinite(extra) && isfinite(extended) &&
          isfinite(STATIC_CAST(float, extended))) {
        span = STATIC_CAST(float, extended);
      }
    }
  } else if (lo_sq > hi_sq) {
    const double denom = width_d - (2.0 * gap_lo);
    if (denom > 0.0) {
      const double extra = (lo_sq - hi_sq) / denom;
      const double extended = width_d + extra;
      const double start = STATIC_CAST(double, low) - extra;
      if (isfinite(extra) && isfinite(extended) && isfinite(start) &&
          isfinite(STATIC_CAST(float, extended)) &&
          isfinite(STATIC_CAST(float, start))) {
        base = STATIC_CAST(float, start);
        span = STATIC_CAST(float, extended);
      }
    }
  }
  range->base = base;
  range->span = span;
  range->clamp_lo = lo_value;
  range->clamp_hi = hi_value;
  return true;
}

/**
 * @brief Map one raw 64-bit word into a float64 sample.
 */
static inline double uniform_sample_f64(uint64_t raw, double base,
                                        double span) {
  return fma(uniform_unit_f64(raw), span, base);
}

/**
 * @brief Map one raw 32-bit word into a float16 sample.
 */
static inline float16 uniform_sample_fp16(uint32_t raw,
                                          const UniformRangeU32 *range) {
  return fp16_from_float(uniform_clamped_sample_f32(raw, range));
}

/**
 * @brief Map one raw 32-bit word into a bfloat16 sample.
 */
static inline bfloat16 uniform_sample_bf16(uint32_t raw,
                                           const UniformRangeU32 *range) {
  const uint16_t bits =
      uniform_bf16_pattern(uniform_clamped_sample_f32(raw, range));
  bfloat16 value;
  memcpy(&value, &bits, sizeof value);
  return value;
}

/**
 * @brief Map one raw 32-bit word into a float8_e4m3fn sample.
 */
static inline float8_e4m3fn
uniform_sample_fp8e4m3(uint32_t raw, const UniformRangeU32 *range) {
  return fp8e4m3fn_from_float(uniform_clamped_sample_f32(raw, range));
}

/**
 * @brief Map one raw 32-bit word into a float8_e5m2 sample.
 */
static inline float8_e5m2 uniform_sample_fp8e5m2(uint32_t raw,
                                                 const UniformRangeU32 *range) {
  return fp8e5m2_from_float(uniform_clamped_sample_f32(raw, range));
}

#endif

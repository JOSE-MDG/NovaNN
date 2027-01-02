/**
 * @file DtypeCastingKernel.cu
 * @brief CUDA kernels for tensor dtype casting.
 *
 * @details
 * Covers all 212 supported dtype conversions with three dense kernel
 * shapes (plain one to one, FP4 unpack, FP4 pack) and three strided
 * source shapes (1-D, multiply-shift N-D, and a size_t fallback),
 * selected at run time through a dense dtype pair table in
 * @ref launchCudaDtypeCastingKernel. Dense kernels are grid stride loops
 * that move whole 16B transactions when both pointers prove a
 * 16B-aligned run (plain: W = 16 / narrower item elements per chunk;
 * unpack: eight bytes into sixteen elements; pack: sixteen elements
 * into 8/S bytes), with a masked scalar loop covering the tail and the
 * misaligned case, so any grid size and any pointer stay correct.
 * Strided kernels decode the source byte offset and always write the
 * dense row-major destination.
 * Low precision float paths use hardware intrinsics for FP16
 * and BF16; FP8 and FP4 reuse the shared soft float helpers from
 * @ref ncore::dtypes::detail, so device conversions follow the same
 * rules as the host scalar kernels (saturating narrowing, NaN to zero
 * for float to integer, round to nearest even packing). The FP8 E8M0
 * scale-factor pair keeps the host semantics exactly: exponent
 * round-to-nearest-even on narrowing and the subnormal 2^-127 widening
 * on expansion.
 */

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <ncore/core/device.h>
#include <ncore/core/dtype.h>
#include <ncore/core/status.h>
#include <ncore/headeronly/dtypes/fp4_e2m1fn_x2.hh>
#include <ncore/headeronly/dtypes/fp8_e4m3fn.hh>
#include <ncore/headeronly/dtypes/fp8_e5m2.hh>
#include <ncore/headeronly/dtypes/fp8_e8m0fnu.hh>
#include <ncore/headeronly/heuristics/kernels/launch_config.hh>
#include <ncore/headeronly/macros.h>
#include <ncore/headeronly/magic_division.hh>
#include <ncore/headeronly/tensor_utils.h>
#include <ncore/tensor.h>

namespace hk = ncore::heuristics::kernels;
namespace nm = ncore::magic;

#include "DtypeCastingKernel.h"
#include <ncore/memory/ffi.hpp>

#ifndef __CUDA_ARCH__
#include "DetectCudaDeviceInfo.hpp"
#endif

namespace {

using F16T = __half;
using BF16T = __nv_bfloat16;

/**
 * @brief True when FP16 bits encode a NaN.
 *
 * @param[in] h  Raw FP16 bit pattern.
 * @return @c true when the exponent is all ones and the mantissa is nonzero.
 */
__device__ inline bool f16IsNan(uint16_t h) {
  return ((h >> 10U) & 0x1FU) == 0x1FU && (h & 0x3FFU) != 0U;
}

/**
 * @brief Widens FP16 NaN bits to float, preserving sign and payload.
 *
 * @param[in] h  Raw FP16 NaN pattern.
 * @return Widened float with the same sign and quiet payload.
 */
__device__ inline float f16NanToF32(uint16_t h) {
  const uint32_t sign = (static_cast<uint32_t>(h) >> 15U) << 31U;
  const uint32_t payload = static_cast<uint32_t>(h) & 0x3FFU;
  uint32_t mant = payload << 13U;
  if ((payload & 0x200U) == 0U) {
    mant |= 0x400000U;
  }
  return __uint_as_float(sign | 0x7F800000U | mant);
}

/**
 * @brief Converts FP16 bits to float while preserving NaN payloads.
 *
 * @param[in] h  Raw FP16 bit pattern.
 * @return Widened float value.
 */
__device__ inline float f16BitsToF32(uint16_t h) {
  if (f16IsNan(h)) {
    return f16NanToF32(h);
  }
  return __half2float(__ushort_as_half(h));
}

/// @brief Conversion shape of one dtype pair.
enum class CastKind : uint8_t { kPlain, kUnpack, kPack };

/**
 * @brief True when @p d is a non-quantized integer dtype tag.
 *
 * @param[in] d  Dtype tag to classify.
 * @return @c true for every signed or unsigned integer dtype.
 */
__host__ __device__ constexpr bool isIntDType(DTypeTag d) {
  return d >= DTypeTag::Signed8;
}

/**
 * @brief True when @p d is a signed integer dtype tag.
 *
 * @param[in] d  Dtype tag to classify.
 * @return @c true for the signed integer dtypes.
 */
__host__ __device__ constexpr bool isSignedInt(DTypeTag d) {
  return d == DTypeTag::Signed8 || d == DTypeTag::Signed16 ||
         d == DTypeTag::Signed32 || d == DTypeTag::Signed64;
}

// Reduced precision conversions reuse the shared soft float helpers.
namespace dd = ncore::dtypes::detail;

/// @brief Conversion trait from source storage type @p ST to float.
template <DTypeTag S, typename ST> struct ToF32;
template <> struct ToF32<DTypeTag::Float32, float> {
  /// @brief Converts @p v to float.
  /// @param[in] v  Value to convert.
  /// @return Converted float value.
  static __device__ float convert(float v) { return v; }
};
template <> struct ToF32<DTypeTag::Float64, double> {
  /// @brief Converts @p v to float.
  /// @param[in] v  Value to convert.
  /// @return Converted float value.
  static __device__ float convert(double v) { return static_cast<float>(v); }
};
template <> struct ToF32<DTypeTag::Float16, F16T> {
  /// @brief Converts @p v to float.
  /// @param[in] v  Value to convert.
  /// @return Converted float value.
  static __device__ float convert(F16T v) {
    return f16BitsToF32(__half_as_ushort(v));
  }
};
template <> struct ToF32<DTypeTag::BFloat16, BF16T> {
  /// @brief Converts @p v to float.
  /// @param[in] v  Value to convert.
  /// @return Converted float value.
  static __device__ float convert(BF16T v) {
    uint16_t bits = __bfloat16_as_ushort(v);
    if (((bits >> 7U) & 0xFFU) == 0xFFU && (bits & 0x7FU) != 0U &&
        (bits & 0x40U) == 0U) {
      // Replicate x86 widening: the intrinsic preserves signaling NaN
      // patterns, while the CPU reference quietizes them.
      bits |= 0x40U;
      const BF16T quiet = __ushort_as_bfloat16(bits);
      return __bfloat162float(quiet);
    }
    return __bfloat162float(v);
  }
};
template <> struct ToF32<DTypeTag::Float8E4M3fn, uint8_t> {
  /// @brief Converts @p v to float.
  /// @param[in] v  Value to convert.
  /// @return Converted float value.
  static __device__ float convert(uint8_t v) {
    return dd::fp8e4m3fn_to_fp32_value(v);
  }
};
template <> struct ToF32<DTypeTag::Float8E5M2, uint8_t> {
  /// @brief Converts @p v to float.
  /// @param[in] v  Value to convert.
  /// @return Converted float value.
  static __device__ float convert(uint8_t v) {
    // Widen into the half domain and reuse the F16C-equivalent path:
    // E5M2 shares the FP16 exponent layout exactly.
    const uint16_t wide = static_cast<uint16_t>(static_cast<uint16_t>(v) << 8U);
    return f16BitsToF32(wide);
  }
};
template <> struct ToF32<DTypeTag::Float8E8M0fnu, uint8_t> {
  /// @brief Converts @p v to float.
  /// @param[in] v  Value to convert.
  /// @return Converted float value.
  static __device__ float convert(uint8_t v) {
    return dd::fp8e8m0fnu_to_fp32_value(v);
  }
};
template <> struct ToF32<DTypeTag::Signed8, int8_t> {
  /// @brief Converts @p v to float.
  /// @param[in] v  Value to convert.
  /// @return Converted float value.
  static __device__ float convert(int8_t v) { return static_cast<float>(v); }
};
template <> struct ToF32<DTypeTag::UnSigned8, uint8_t> {
  /// @brief Converts @p v to float.
  /// @param[in] v  Value to convert.
  /// @return Converted float value.
  static __device__ float convert(uint8_t v) { return static_cast<float>(v); }
};
template <> struct ToF32<DTypeTag::Signed16, int16_t> {
  /// @brief Converts @p v to float.
  /// @param[in] v  Value to convert.
  /// @return Converted float value.
  static __device__ float convert(int16_t v) { return static_cast<float>(v); }
};
template <> struct ToF32<DTypeTag::UnSigned16, uint16_t> {
  /// @brief Converts @p v to float.
  /// @param[in] v  Value to convert.
  /// @return Converted float value.
  static __device__ float convert(uint16_t v) { return static_cast<float>(v); }
};
template <> struct ToF32<DTypeTag::Signed32, int32_t> {
  /// @brief Converts @p v to float.
  /// @param[in] v  Value to convert.
  /// @return Converted float value.
  static __device__ float convert(int32_t v) { return static_cast<float>(v); }
};
template <> struct ToF32<DTypeTag::UnSigned32, uint32_t> {
  /// @brief Converts @p v to float.
  /// @param[in] v  Value to convert.
  /// @return Converted float value.
  static __device__ float convert(uint32_t v) { return static_cast<float>(v); }
};
template <> struct ToF32<DTypeTag::Signed64, int64_t> {
  /// @brief Converts @p v to float.
  /// @param[in] v  Value to convert.
  /// @return Converted float value.
  static __device__ float convert(int64_t v) { return static_cast<float>(v); }
};
template <> struct ToF32<DTypeTag::UnSigned64, uint64_t> {
  /// @brief Converts @p v to float.
  /// @param[in] v  Value to convert.
  /// @return Converted float value.
  static __device__ float convert(uint64_t v) { return static_cast<float>(v); }
};

/// @brief Conversion trait from source storage type @p ST to double.
template <DTypeTag S, typename ST> struct ToF64;
template <> struct ToF64<DTypeTag::Float32, float> {
  /// @brief Converts @p v to double.
  /// @param[in] v  Value to convert.
  /// @return Converted double value.
  static __device__ double convert(float v) { return static_cast<double>(v); }
};
template <> struct ToF64<DTypeTag::Float64, double> {
  /// @brief Converts @p v to double.
  /// @param[in] v  Value to convert.
  /// @return Converted double value.
  static __device__ double convert(double v) { return v; }
};
template <> struct ToF64<DTypeTag::Float16, F16T> {
  /// @brief Converts @p v to double.
  /// @param[in] v  Value to convert.
  /// @return Converted double value.
  static __device__ double convert(F16T v) {
    return static_cast<double>(ToF32<DTypeTag::Float16, F16T>::convert(v));
  }
};
template <> struct ToF64<DTypeTag::BFloat16, BF16T> {
  /// @brief Converts @p v to double.
  /// @param[in] v  Value to convert.
  /// @return Converted double value.
  static __device__ double convert(BF16T v) {
    return static_cast<double>(ToF32<DTypeTag::BFloat16, BF16T>::convert(v));
  }
};
template <> struct ToF64<DTypeTag::Float8E4M3fn, uint8_t> {
  /// @brief Converts @p v to double.
  /// @param[in] v  Value to convert.
  /// @return Converted double value.
  static __device__ double convert(uint8_t v) {
    return static_cast<double>(dd::fp8e4m3fn_to_fp32_value(v));
  }
};
template <> struct ToF64<DTypeTag::Float8E5M2, uint8_t> {
  /// @brief Converts @p v to double.
  /// @param[in] v  Value to convert.
  /// @return Converted double value.
  static __device__ double convert(uint8_t v) {
    return static_cast<double>(
        ToF32<DTypeTag::Float8E5M2, uint8_t>::convert(v));
  }
};
template <> struct ToF64<DTypeTag::Signed8, int8_t> {
  /// @brief Converts @p v to double.
  /// @param[in] v  Value to convert.
  /// @return Converted double value.
  static __device__ double convert(int8_t v) { return static_cast<double>(v); }
};
template <> struct ToF64<DTypeTag::UnSigned8, uint8_t> {
  /// @brief Converts @p v to double.
  /// @param[in] v  Value to convert.
  /// @return Converted double value.
  static __device__ double convert(uint8_t v) { return static_cast<double>(v); }
};
template <> struct ToF64<DTypeTag::Signed16, int16_t> {
  /// @brief Converts @p v to double.
  /// @param[in] v  Value to convert.
  /// @return Converted double value.
  static __device__ double convert(int16_t v) { return static_cast<double>(v); }
};
template <> struct ToF64<DTypeTag::UnSigned16, uint16_t> {
  /// @brief Converts @p v to double.
  /// @param[in] v  Value to convert.
  /// @return Converted double value.
  static __device__ double convert(uint16_t v) {
    return static_cast<double>(v);
  }
};
template <> struct ToF64<DTypeTag::Signed32, int32_t> {
  /// @brief Converts @p v to double.
  /// @param[in] v  Value to convert.
  /// @return Converted double value.
  static __device__ double convert(int32_t v) { return static_cast<double>(v); }
};
template <> struct ToF64<DTypeTag::UnSigned32, uint32_t> {
  /// @brief Converts @p v to double.
  /// @param[in] v  Value to convert.
  /// @return Converted double value.
  static __device__ double convert(uint32_t v) {
    return static_cast<double>(v);
  }
};
template <> struct ToF64<DTypeTag::Signed64, int64_t> {
  /// @brief Converts @p v to double.
  /// @param[in] v  Value to convert.
  /// @return Converted double value.
  static __device__ double convert(int64_t v) { return static_cast<double>(v); }
};
template <> struct ToF64<DTypeTag::UnSigned64, uint64_t> {
  /// @brief Converts @p v to double.
  /// @param[in] v  Value to convert.
  /// @return Converted double value.
  static __device__ double convert(uint64_t v) {
    return static_cast<double>(v);
  }
};

/**
 * @brief Conversion trait from float to destination storage type @p DT.
 *
 * NaN maps to zero for integer destinations.
 */
template <DTypeTag D, typename DT> struct FromF32;
template <> struct FromF32<DTypeTag::Float32, float> {
  /// @brief Converts @p v to the destination storage type.
  /// @param[in] v  Value to convert.
  /// @return Converted destination value.
  static __device__ float convert(float v) { return v; }
};
template <> struct FromF32<DTypeTag::Float64, double> {
  /// @brief Converts @p v to the destination storage type.
  /// @param[in] v  Value to convert.
  /// @return Converted destination value.
  static __device__ double convert(float v) { return static_cast<double>(v); }
};
template <> struct FromF32<DTypeTag::Float16, F16T> {
  /// @brief Converts @p v to the destination storage type.
  /// @param[in] v  Value to convert.
  /// @return Converted destination value.
  static __device__ F16T convert(float v) {
    const uint32_t w = dd::fp32_to_bits(v);
    if (((w >> 23U) & 0xFFU) == 0xFFU && (w & 0x7FFFFFU) != 0U) {
      // Replicate x86 narrowing: __float2half drops the sign of NaN
      // inputs, while the CPU reference preserves it and shifts the
      // payload, quietizing signaling inputs.
      const uint32_t sign = (w >> 31U) << 15U;
      const uint32_t payload = w & 0x7FFFFFU;
      uint32_t mant = payload >> 13U;
      if ((payload & 0x400000U) == 0U) {
        mant |= 0x200U;
      }
      return __ushort_as_half(static_cast<uint16_t>(sign | 0x7C00U | mant));
    }
    return __float2half(v);
  }
};
template <> struct FromF32<DTypeTag::BFloat16, BF16T> {
  /// @brief Converts @p v to the destination storage type.
  /// @param[in] v  Value to convert.
  /// @return Converted destination value.
  static __device__ BF16T convert(float v) {
    if (isnan(v)) {
      return __ushort_as_bfloat16(UINT16_C(0x7FC0));
    }
    const uint32_t bits = __float_as_uint(v);
    const uint32_t bias = ((bits >> 16U) & 1U) + UINT32_C(0x7FFF);
    return __ushort_as_bfloat16(static_cast<uint16_t>((bits + bias) >> 16U));
  }
};
template <> struct FromF32<DTypeTag::Float8E4M3fn, uint8_t> {
  /// @brief Converts @p v to the destination storage type.
  /// @param[in] v  Value to convert.
  /// @return Converted destination value.
  static __device__ uint8_t convert(float v) {
    return dd::fp8e4m3fn_from_fp32_value(v);
  }
};
template <> struct FromF32<DTypeTag::Float8E5M2, uint8_t> {
  /// @brief Converts @p v to the destination storage type.
  /// @param[in] v  Value to convert.
  /// @return Converted destination value.
  static __device__ uint8_t convert(float v) {
    return dd::fp8e5m2_from_fp32_value(v);
  }
};
template <> struct FromF32<DTypeTag::Float8E8M0fnu, uint8_t> {
  /// @brief Converts @p v to the destination storage type.
  /// @param[in] v  Value to convert.
  /// @return Converted destination value.
  static __device__ uint8_t convert(float v) {
    return dd::fp8e8m0fnu_from_fp32_value(v);
  }
};
template <> struct FromF32<DTypeTag::Signed8, int8_t> {
  /// @brief Converts @p v to the destination storage type.
  /// @param[in] v  Value to convert.
  /// @return Converted destination value.
  static __device__ int8_t convert(float v) {
    if (isnan(v)) {
      return static_cast<int8_t>(0);
    }
    const float c = v < -128.0F ? -128.0F : (v > 127.0F ? 127.0F : v);
    return static_cast<int8_t>(c);
  }
};
template <> struct FromF32<DTypeTag::UnSigned8, uint8_t> {
  /// @brief Converts @p v to the destination storage type.
  /// @param[in] v  Value to convert.
  /// @return Converted destination value.
  static __device__ uint8_t convert(float v) {
    if (isnan(v)) {
      return static_cast<uint8_t>(0);
    }
    const float c = v <= 0.0F ? 0.0F : (v > 255.0F ? 255.0F : v);
    return static_cast<uint8_t>(c);
  }
};
template <> struct FromF32<DTypeTag::Signed16, int16_t> {
  /// @brief Converts @p v to the destination storage type.
  /// @param[in] v  Value to convert.
  /// @return Converted destination value.
  static __device__ int16_t convert(float v) {
    if (isnan(v)) {
      return static_cast<int16_t>(0);
    }
    const float c = v < -32768.0F ? -32768.0F : (v > 32767.0F ? 32767.0F : v);
    return static_cast<int16_t>(c);
  }
};
template <> struct FromF32<DTypeTag::UnSigned16, uint16_t> {
  /// @brief Converts @p v to the destination storage type.
  /// @param[in] v  Value to convert.
  /// @return Converted destination value.
  static __device__ uint16_t convert(float v) {
    if (isnan(v)) {
      return static_cast<uint16_t>(0);
    }
    const float c = v <= 0.0F ? 0.0F : (v > 65535.0F ? 65535.0F : v);
    return static_cast<uint16_t>(c);
  }
};
template <> struct FromF32<DTypeTag::Signed32, int32_t> {
  /// @brief Converts @p v to the destination storage type.
  /// @param[in] v  Value to convert.
  /// @return Converted destination value.
  static __device__ int32_t convert(float v) {
    if (isnan(v)) {
      return static_cast<int32_t>(0);
    }
    const float c = v < -2147483648.0F
                        ? -2147483648.0F
                        : (v > 2147483520.0F ? 2147483520.0F : v);
    return static_cast<int32_t>(c);
  }
};
template <> struct FromF32<DTypeTag::UnSigned32, uint32_t> {
  /// @brief Converts @p v to the destination storage type.
  /// @param[in] v  Value to convert.
  /// @return Converted destination value.
  static __device__ uint32_t convert(float v) {
    if (isnan(v)) {
      return static_cast<uint32_t>(0);
    }
    const float c = v <= 0.0F ? 0.0F : (v > 4294967040.0F ? 4294967040.0F : v);
    return static_cast<uint32_t>(c);
  }
};
template <> struct FromF32<DTypeTag::Signed64, int64_t> {
  /// @brief Converts @p v to the destination storage type.
  /// @param[in] v  Value to convert.
  /// @return Converted destination value.
  static __device__ int64_t convert(float v) {
    if (isnan(v)) {
      return static_cast<int64_t>(0);
    }
    const float c =
        v < -9223372036854775808.0F
            ? -9223372036854775808.0F
            : (v > 9223371487098961920.0F ? 9223371487098961920.0F : v);
    return static_cast<int64_t>(c);
  }
};
template <> struct FromF32<DTypeTag::UnSigned64, uint64_t> {
  /// @brief Converts @p v to the destination storage type.
  /// @param[in] v  Value to convert.
  /// @return Converted destination value.
  static __device__ uint64_t convert(float v) {
    if (isnan(v)) {
      return static_cast<uint64_t>(0);
    }
    const float c =
        v <= 0.0F ? 0.0F
                  : (v > 18446742974197923840.0F ? 18446742974197923840.0F : v);
    return static_cast<uint64_t>(c);
  }
};

/**
 * @brief Conversion trait from double to destination storage type @p DT.
 *
 * Integer destinations clamp at double precision bounds.
 */
template <DTypeTag D, typename DT> struct FromF64;
template <> struct FromF64<DTypeTag::Float32, float> {
  /// @brief Converts @p v to the destination storage type.
  /// @param[in] v  Value to convert.
  /// @return Converted destination value.
  static __device__ float convert(double v) { return static_cast<float>(v); }
};
template <> struct FromF64<DTypeTag::Float64, double> {
  /// @brief Converts @p v to the destination storage type.
  /// @param[in] v  Value to convert.
  /// @return Converted destination value.
  static __device__ double convert(double v) { return v; }
};
template <> struct FromF64<DTypeTag::Float16, F16T> {
  /// @brief Converts @p v to the destination storage type.
  /// @param[in] v  Value to convert.
  /// @return Converted destination value.
  static __device__ F16T convert(double v) {
    return FromF32<DTypeTag::Float16, F16T>::convert(static_cast<float>(v));
  }
};
template <> struct FromF64<DTypeTag::BFloat16, BF16T> {
  /// @brief Converts @p v to the destination storage type.
  /// @param[in] v  Value to convert.
  /// @return Converted destination value.
  static __device__ BF16T convert(double v) {
    return FromF32<DTypeTag::BFloat16, BF16T>::convert(static_cast<float>(v));
  }
};
template <> struct FromF64<DTypeTag::Float8E4M3fn, uint8_t> {
  /// @brief Converts @p v to the destination storage type.
  /// @param[in] v  Value to convert.
  /// @return Converted destination value.
  static __device__ uint8_t convert(double v) {
    return dd::fp8e4m3fn_from_fp32_value(static_cast<float>(v));
  }
};
template <> struct FromF64<DTypeTag::Float8E5M2, uint8_t> {
  /// @brief Converts @p v to the destination storage type.
  /// @param[in] v  Value to convert.
  /// @return Converted destination value.
  static __device__ uint8_t convert(double v) {
    return dd::fp8e5m2_from_fp32_value(static_cast<float>(v));
  }
};
template <> struct FromF64<DTypeTag::Signed8, int8_t> {
  /// @brief Converts @p v to the destination storage type.
  /// @param[in] v  Value to convert.
  /// @return Converted destination value.
  static __device__ int8_t convert(double v) {
    if (isnan(v)) {
      return static_cast<int8_t>(0);
    }
    const double c = v < -128.0 ? -128.0 : (v > 127.0 ? 127.0 : v);
    return static_cast<int8_t>(c);
  }
};
template <> struct FromF64<DTypeTag::UnSigned8, uint8_t> {
  /// @brief Converts @p v to the destination storage type.
  /// @param[in] v  Value to convert.
  /// @return Converted destination value.
  static __device__ uint8_t convert(double v) {
    if (isnan(v)) {
      return static_cast<uint8_t>(0);
    }
    const double c = v <= 0.0 ? 0.0 : (v > 255.0 ? 255.0 : v);
    return static_cast<uint8_t>(c);
  }
};
template <> struct FromF64<DTypeTag::Signed16, int16_t> {
  /// @brief Converts @p v to the destination storage type.
  /// @param[in] v  Value to convert.
  /// @return Converted destination value.
  static __device__ int16_t convert(double v) {
    if (isnan(v)) {
      return static_cast<int16_t>(0);
    }
    const double c = v < -32768.0 ? -32768.0 : (v > 32767.0 ? 32767.0 : v);
    return static_cast<int16_t>(c);
  }
};
template <> struct FromF64<DTypeTag::UnSigned16, uint16_t> {
  /// @brief Converts @p v to the destination storage type.
  /// @param[in] v  Value to convert.
  /// @return Converted destination value.
  static __device__ uint16_t convert(double v) {
    if (isnan(v)) {
      return static_cast<uint16_t>(0);
    }
    const double c = v <= 0.0 ? 0.0 : (v > 65535.0 ? 65535.0 : v);
    return static_cast<uint16_t>(c);
  }
};
template <> struct FromF64<DTypeTag::Signed32, int32_t> {
  /// @brief Converts @p v to the destination storage type.
  /// @param[in] v  Value to convert.
  /// @return Converted destination value.
  static __device__ int32_t convert(double v) {
    if (isnan(v)) {
      return static_cast<int32_t>(0);
    }
    const double c = v < -2147483648.0 ? -2147483648.0
                                       : (v > 2147483647.0 ? 2147483647.0 : v);
    return static_cast<int32_t>(c);
  }
};
template <> struct FromF64<DTypeTag::UnSigned32, uint32_t> {
  /// @brief Converts @p v to the destination storage type.
  /// @param[in] v  Value to convert.
  /// @return Converted destination value.
  static __device__ uint32_t convert(double v) {
    if (isnan(v)) {
      return static_cast<uint32_t>(0);
    }
    const double c = v <= 0.0 ? 0.0 : (v > 4294967295.0 ? 4294967295.0 : v);
    return static_cast<uint32_t>(c);
  }
};
template <> struct FromF64<DTypeTag::Signed64, int64_t> {
  /// @brief Converts @p v to the destination storage type.
  /// @param[in] v  Value to convert.
  /// @return Converted destination value.
  static __device__ int64_t convert(double v) {
    if (isnan(v)) {
      return static_cast<int64_t>(0);
    }
    const double c =
        v < -9223372036854775808.0
            ? -9223372036854775808.0
            : (v > 9223372036854774784.0 ? 9223372036854774784.0 : v);
    return static_cast<int64_t>(c);
  }
};
template <> struct FromF64<DTypeTag::UnSigned64, uint64_t> {
  /// @brief Converts @p v to the destination storage type.
  /// @param[in] v  Value to convert.
  /// @return Converted destination value.
  static __device__ uint64_t convert(double v) {
    if (isnan(v)) {
      return static_cast<uint64_t>(0);
    }
    const double c =
        v <= 0.0 ? 0.0
                 : (v > 18446744073709549568.0 ? 18446744073709549568.0 : v);
    return static_cast<uint64_t>(c);
  }
};

/**
 * @brief Integer to integer conversion.
 *
 * Only 8 bit destinations saturate.
 */
/**
 * @brief Converts an integer value using the kernel clamp and truncation policy.
 *
 * @param[in] v Source integer value.
 * @return Destination value, clamped where the pair narrows or changes sign.
 */
template <DTypeTag D, DTypeTag S, typename DT, typename ST>
__device__ inline DT intToInt(ST v) {
  if constexpr (D == S) {
    return v;
  } else if constexpr (D == DTypeTag::Signed8) {
    if constexpr (isSignedInt(S)) {
      const int64_t x = static_cast<int64_t>(v);
      const int64_t c = x < -128 ? -128 : (x > 127 ? 127 : x);
      return static_cast<DT>(c);
    } else {
      return static_cast<DT>(v > static_cast<ST>(127) ? static_cast<ST>(127)
                                                      : v);
    }
  } else if constexpr (D == DTypeTag::UnSigned8) {
    if constexpr (S == DTypeTag::Signed8) {
      return static_cast<DT>(v);
    } else if constexpr (isSignedInt(S)) {
      const int64_t x = static_cast<int64_t>(v);
      const int64_t c = x <= 0 ? 0 : (x > 255 ? 255 : x);
      return static_cast<DT>(c);
    } else {
      return static_cast<DT>(v > static_cast<ST>(255) ? static_cast<ST>(255)
                                                      : v);
    }
  } else {
    return static_cast<DT>(v);
  }
}

/**
 * @brief Converts one element selected by the dtype pair @p S to @p D.
 *
 * @tparam S   Source dtype tag.
 * @tparam D   Destination dtype tag.
 * @tparam ST  Source storage type.
 * @tparam DT  Destination storage type.
 * @param[in] v  Source value to convert.
 * @return Converted destination value.
 */
template <DTypeTag S, DTypeTag D, typename ST, typename DT>
__device__ inline DT convertElem(ST v) {
  if constexpr (isIntDType(S) && isIntDType(D)) {
    return intToInt<D, S, DT, ST>(v);
  } else if constexpr (S == DTypeTag::Float64 || D == DTypeTag::Float64) {
    const double d = ToF64<S, ST>::convert(v);
    return FromF64<D, DT>::convert(d);
  } else {
    const float f = ToF32<S, ST>::convert(v);
    return FromF32<D, DT>::convert(f);
  }
}

/**
 * @brief Reinterprets an element value as its raw storage bits.
 *
 * The vectorized paths move elements through raw words, so this bit view
 * must match the scalar conversion's input exactly.
 *
 * @tparam T  Element storage type.
 * @param[in] v  Element value to inspect.
 * @return Raw zero-extended bit pattern of @p v.
 */
template <typename T> __device__ inline uint64_t bitsOf(T v) {
  if constexpr (sizeof(T) == 8U) {
    if constexpr (std::is_same_v<T, double>) {
      return static_cast<uint64_t>(__double_as_longlong(v));
    } else {
      return static_cast<uint64_t>(v);
    }
  } else if constexpr (sizeof(T) == 4U) {
    if constexpr (std::is_same_v<T, float>) {
      return __float_as_uint(v);
    } else {
      return static_cast<uint32_t>(v);
    }
  } else if constexpr (sizeof(T) == 2U) {
    if constexpr (std::is_same_v<T, F16T>) {
      return __half_as_ushort(v);
    } else if constexpr (std::is_same_v<T, BF16T>) {
      return __bfloat16_as_ushort(v);
    } else {
      return static_cast<uint16_t>(v);
    }
  } else {
    return static_cast<uint8_t>(v);
  }
}

/**
 * @brief Reinterprets raw storage bits as element type @p T.
 *
 * @tparam T  Element storage type.
 * @param[in] bits  Raw storage bits to reinterpret.
 * @return Element value with the given raw bits.
 */
template <typename T> __device__ inline T fromBits(uint64_t bits) {
  if constexpr (sizeof(T) == 8U) {
    if constexpr (std::is_same_v<T, double>) {
      return __longlong_as_double(static_cast<long long>(bits));
    } else {
      return static_cast<T>(bits);
    }
  } else if constexpr (sizeof(T) == 4U) {
    if constexpr (std::is_same_v<T, float>) {
      return __uint_as_float(static_cast<uint32_t>(bits));
    } else {
      return static_cast<T>(static_cast<uint32_t>(bits));
    }
  } else if constexpr (sizeof(T) == 2U) {
    const uint16_t h = static_cast<uint16_t>(bits);
    if constexpr (std::is_same_v<T, F16T>) {
      return __ushort_as_half(h);
    } else if constexpr (std::is_same_v<T, BF16T>) {
      return __ushort_as_bfloat16(h);
    } else {
      return static_cast<T>(h);
    }
  } else {
    return static_cast<T>(static_cast<uint8_t>(bits));
  }
}

/**
 * @brief Loads @p W elements from @p p through whole 16B transactions.
 *
 * One grid-stride iteration moves a full chunk through one unrolled load,
 * one unrolled conversion run and one unrolled store. Each helper touches
 * only 16B units on the side it owns; callers pair it with the counterpart
 * width (plain: both sides 16B; unpack: 8B load with storeChunk stores;
 * pack: loadChunk loads with a kOut-byte store).
 *
 * @tparam ST  Source storage type.
 * @tparam W   Number of elements per chunk.
 * @param[in]  p     Start of the 16B-aligned source chunk.
 * @param[out] vals  Receives the @p W decoded elements.
 */
template <typename ST, uint32_t W>
__device__ inline void loadChunk(const unsigned char *restrict p, ST *vals) {
  constexpr uint32_t kWords = (W * static_cast<uint32_t>(sizeof(ST))) / 4U;
  static_assert(kWords % 4U == 0U, "chunks fill whole 16B loads");
  uint32_t w[kWords];
#pragma unroll
  for (uint32_t t = 0U; t < kWords; t += 4U) {
    const uint4 raw = *reinterpret_cast<const uint4 *>(p + ((t / 4U) * 16U));
    w[t + 0U] = raw.x;
    w[t + 1U] = raw.y;
    w[t + 2U] = raw.z;
    w[t + 3U] = raw.w;
  }
#pragma unroll
  for (uint32_t k = 0U; k < W; ++k) {
    uint64_t bits = 0U;
    if constexpr (sizeof(ST) == 1U) {
      bits = static_cast<uint64_t>((w[k >> 2U] >> ((k & 3U) * 8U)) & 0xFFU);
    } else if constexpr (sizeof(ST) == 2U) {
      bits = static_cast<uint64_t>((w[k >> 1U] >> ((k & 1U) * 16U)) & 0xFFFFU);
    } else if constexpr (sizeof(ST) == 4U) {
      bits = static_cast<uint64_t>(w[k]);
    } else {
      bits = static_cast<uint64_t>(w[k << 1U]) |
             (static_cast<uint64_t>(w[(k << 1U) + 1U]) << 32U);
    }
    vals[k] = fromBits<ST>(bits);
  }
}

/**
 * @brief Pushes @p W elements to @p p through whole 16B transactions.
 *
 * @tparam DT  Destination storage type.
 * @tparam W   Number of elements per chunk.
 * @param[out] p     Start of the 16B-aligned destination chunk.
 * @param[in]  vals  Elements to store.
 */
template <typename DT, uint32_t W>
__device__ inline void storeChunk(unsigned char *restrict p, const DT *vals) {
  constexpr uint32_t kWords = (W * static_cast<uint32_t>(sizeof(DT))) / 4U;
  static_assert(kWords % 4U == 0U, "chunks fill whole 16B stores");
  uint32_t w[kWords] = {};
#pragma unroll
  for (uint32_t k = 0U; k < W; ++k) {
    const uint64_t bits = bitsOf(vals[k]);
    if constexpr (sizeof(DT) == 1U) {
      w[k >> 2U] |= static_cast<uint32_t>(bits & 0xFFU) << ((k & 3U) * 8U);
    } else if constexpr (sizeof(DT) == 2U) {
      w[k >> 1U] |= static_cast<uint32_t>(bits & 0xFFFFU) << ((k & 1U) * 16U);
    } else if constexpr (sizeof(DT) == 4U) {
      w[k] = static_cast<uint32_t>(bits);
    } else {
      w[k << 1U] = static_cast<uint32_t>(bits);
      w[(k << 1U) + 1U] = static_cast<uint32_t>(bits >> 32U);
    }
  }
#pragma unroll
  for (uint32_t t = 0U; t < kWords; t += 4U) {
    const uint4 packed = make_uint4(w[t + 0U], w[t + 1U], w[t + 2U], w[t + 3U]);
    *reinterpret_cast<uint4 *>(p + ((t / 4U) * 16U)) = packed;
  }
}

/**
 * @brief Casts one dtype pair element by element.
 *
 * @details
 * 16B vector chunks when both pointers prove a 16B-aligned run
 * (W = 16 / narrower item elements per chunk); a scalar coarsened
 * grid stride loop covers tails and misaligned pointers, so any grid
 * size and any pointer stay correct.
 *
 * @tparam S   Source dtype tag.
 * @tparam D   Destination dtype tag.
 * @tparam ST  Source storage type.
 * @tparam DT  Destination storage type.
 * @param[in]  src  Dense source array.
 * @param[out] dst  Dense destination array.
 * @param[in]  n    Number of elements to convert.
 */
template <DTypeTag S, DTypeTag D, typename ST, typename DT>
__global__ void castPlainKernel(const ST *restrict src, DT *restrict dst,
                                size_t n) {
  constexpr uint32_t kMin = sizeof(ST) < sizeof(DT) ? sizeof(ST) : sizeof(DT);
  constexpr uint32_t W = 16U / kMin;
  constexpr uint32_t kIn = W * static_cast<uint32_t>(sizeof(ST));
  constexpr uint32_t kOut = W * static_cast<uint32_t>(sizeof(DT));
  static_assert(kIn % 16U == 0U && kOut % 16U == 0U,
                "plain chunks fill whole transactions");

  const bool vec = (reinterpret_cast<uintptr_t>(src) % 16U == 0U) &&
                   (reinterpret_cast<uintptr_t>(dst) % 16U == 0U) &&
                   (n >= static_cast<size_t>(W));
  const size_t tid =
      static_cast<size_t>(threadIdx.x) +
      (static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x));
  const size_t stride =
      static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
  if (vec) {
    const size_t nVec = n / static_cast<size_t>(W);
    const auto *sb = reinterpret_cast<const unsigned char *>(src);
    auto *db = reinterpret_cast<unsigned char *>(dst);
    for (size_t c = tid; c < nVec; c += stride) {
      ST vals[W];
      loadChunk<ST, W>(sb + (c * kIn), vals);
      DT out[W];
#pragma unroll
      for (uint32_t k = 0U; k < W; ++k) {
        out[k] = convertElem<S, D, ST, DT>(vals[k]);
      }
      storeChunk<DT, W>(db + (c * kOut), out);
    }
    for (size_t i = (nVec * static_cast<size_t>(W)) + tid; i < n; i += stride) {
      dst[i] = convertElem<S, D, ST, DT>(src[i]);
    }
    return;
  }
  for (size_t base = tid * 4U; base < n; base += stride * 4U) {
#pragma unroll
    for (uint32_t k = 0U; k < 4U; ++k) {
      const size_t i = base + static_cast<size_t>(k);
      if (i < n) {
        dst[i] = convertElem<S, D, ST, DT>(src[i]);
      }
    }
  }
}

/**
 * @brief Fans each source byte out to two elements.
 *
 * @details
 * The vectorized path expands eight bytes into sixteen elements
 * behind one 8B load and whole 16B stores; the scalar masked loop
 * covers tails and misaligned pointers.
 *
 * @tparam D   Destination dtype tag.
 * @tparam DT  Destination storage type.
 * @param[in]  src  Dense packed FP4 pair bytes.
 * @param[out] dst  Dense destination array.
 * @param[in]  n    Number of packed bytes to unpack.
 */
template <DTypeTag D, typename DT>
__global__ void castUnpackKernel(const uint8_t *restrict src, DT *restrict dst,
                                 size_t n) {
  constexpr uint32_t kIn = 8U;
  constexpr uint32_t W = 16U;
  constexpr uint32_t kOut = 16U * static_cast<uint32_t>(sizeof(DT));
  static_assert(kOut % 16U == 0U, "unpack chunks fill whole stores");

  const bool vec = (reinterpret_cast<uintptr_t>(src) % 8U == 0U) &&
                   (reinterpret_cast<uintptr_t>(dst) % 16U == 0U) && (n >= kIn);
  const size_t tid =
      static_cast<size_t>(threadIdx.x) +
      (static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x));
  const size_t stride =
      static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
  if (vec) {
    const size_t nVec = n / kIn;
    const auto *sb = reinterpret_cast<const unsigned char *>(src);
    auto *db = reinterpret_cast<unsigned char *>(dst);
    for (size_t c = tid; c < nVec; c += stride) {
      const uint2 raw = *reinterpret_cast<const uint2 *>(sb + (c * kIn));
      const uint32_t words[2] = {raw.x, raw.y};
      DT out[W];
#pragma unroll
      for (uint32_t e = 0U; e < W; ++e) {
        const uint32_t byteIdx = e >> 1U;
        const uint32_t shift = ((byteIdx & 3U) * 8U) + ((e & 1U) * 4U);
        const uint32_t nib = (words[byteIdx >> 2U] >> shift) & 0xFU;
        out[e] = FromF32<D, DT>::convert(
            dd::fp4e2m1fn_to_fp32_value(static_cast<uint8_t>(nib)));
      }
      storeChunk<DT, W>(db + (c * kOut), out);
    }
    for (size_t i = (nVec * kIn) + tid; i < n; i += stride) {
      const uint8_t byte = src[i];
      const float lo = dd::fp4e2m1fn_to_fp32_value(
          static_cast<uint8_t>(static_cast<uint32_t>(byte) & 0x0FU));
      const float hi = dd::fp4e2m1fn_to_fp32_value(
          static_cast<uint8_t>((static_cast<uint32_t>(byte) >> 4U) & 0x0FU));
      dst[i * 2U] = FromF32<D, DT>::convert(lo);
      dst[(i * 2U) + 1U] = FromF32<D, DT>::convert(hi);
    }
    return;
  }
  for (size_t base = tid * 4U; base < n; base += stride * 4U) {
#pragma unroll
    for (uint32_t k = 0U; k < 4U; ++k) {
      const size_t i = base + static_cast<size_t>(k);
      if (i < n) {
        const uint8_t byte = src[i];
        const float lo = dd::fp4e2m1fn_to_fp32_value(
            static_cast<uint8_t>(static_cast<uint32_t>(byte) & 0x0FU));
        const float hi = dd::fp4e2m1fn_to_fp32_value(
            static_cast<uint8_t>((static_cast<uint32_t>(byte) >> 4U) & 0x0FU));
        dst[i * 2U] = FromF32<D, DT>::convert(lo);
        dst[(i * 2U) + 1U] = FromF32<D, DT>::convert(hi);
      }
    }
  }
}

/**
 * @brief Folds two elements into one storage byte.
 *
 * @details
 * The vectorized path folds sixteen elements into 8/S bytes behind
 * one 16B load and one narrow store; the scalar masked loop covers
 * tails and misaligned pointers.
 *
 * @tparam S   Source dtype tag.
 * @tparam ST  Source storage type.
 * @param[in]  src  Dense source element array.
 * @param[out] dst  Dense packed FP4 pair bytes.
 * @param[in]  n    Number of packed bytes to produce.
 */
template <DTypeTag S, typename ST>
__global__ void castPackKernel(const ST *restrict src, uint8_t *restrict dst,
                               size_t n) {
  constexpr uint32_t kOut = 8U / static_cast<uint32_t>(sizeof(ST));
  constexpr uint32_t W = kOut * 2U;
  constexpr uint32_t kIn = 16U;

  const bool vec = (reinterpret_cast<uintptr_t>(src) % 16U == 0U) &&
                   (reinterpret_cast<uintptr_t>(dst) % kOut == 0U) &&
                   (n >= kOut);
  const size_t tid =
      static_cast<size_t>(threadIdx.x) +
      (static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x));
  const size_t stride =
      static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
  if (vec) {
    const size_t nVec = n / kOut;
    const auto *sb = reinterpret_cast<const unsigned char *>(src);
    auto *db = reinterpret_cast<unsigned char *>(dst);
    for (size_t c = tid; c < nVec; c += stride) {
      ST vals[W];
      loadChunk<ST, W>(sb + (c * kIn), vals);
      uint8_t nib[W];
#pragma unroll
      for (uint32_t k = 0U; k < W; ++k) {
        nib[k] = dd::fp4e2m1fn_from_fp32_value(ToF32<S, ST>::convert(vals[k]));
      }
      uint8_t bytes[kOut];
#pragma unroll
      for (uint32_t b = 0U; b < kOut; ++b) {
        bytes[b] =
            static_cast<uint8_t>((nib[(b << 1U) + 1U] << 4U) | nib[b << 1U]);
      }
      if constexpr (kOut == 8U) {
        const uint2 packed =
            make_uint2(static_cast<uint32_t>(bytes[0]) |
                           (static_cast<uint32_t>(bytes[1]) << 8U) |
                           (static_cast<uint32_t>(bytes[2]) << 16U) |
                           (static_cast<uint32_t>(bytes[3]) << 24U),
                       static_cast<uint32_t>(bytes[4]) |
                           (static_cast<uint32_t>(bytes[5]) << 8U) |
                           (static_cast<uint32_t>(bytes[6]) << 16U) |
                           (static_cast<uint32_t>(bytes[7]) << 24U));
        *reinterpret_cast<uint2 *>(db + (c * kOut)) = packed;
      } else if constexpr (kOut == 4U) {
        const uint32_t packed = static_cast<uint32_t>(bytes[0]) |
                                (static_cast<uint32_t>(bytes[1]) << 8U) |
                                (static_cast<uint32_t>(bytes[2]) << 16U) |
                                (static_cast<uint32_t>(bytes[3]) << 24U);
        *reinterpret_cast<uint32_t *>(db + (c * kOut)) = packed;
      } else if constexpr (kOut == 2U) {
        const uint16_t packed =
            static_cast<uint16_t>(static_cast<uint16_t>(bytes[0]) |
                                  (static_cast<uint16_t>(bytes[1]) << 8U));
        *reinterpret_cast<uint16_t *>(db + (c * kOut)) = packed;
      } else {
        *(db + (c * kOut)) = bytes[0];
      }
    }
    for (size_t i = (nVec * kOut) + tid; i < n; i += stride) {
      const float lo = ToF32<S, ST>::convert(src[i * 2U]);
      const float hi = ToF32<S, ST>::convert(src[(i * 2U) + 1U]);
      const uint8_t loNib = dd::fp4e2m1fn_from_fp32_value(lo);
      const uint8_t hiNib = dd::fp4e2m1fn_from_fp32_value(hi);
      dst[i] = static_cast<uint8_t>((hiNib << 4U) | loNib);
    }
    return;
  }
  for (size_t base = tid * 4U; base < n; base += stride * 4U) {
#pragma unroll
    for (uint32_t k = 0U; k < 4U; ++k) {
      const size_t i = base + static_cast<size_t>(k);
      if (i < n) {
        const float lo = ToF32<S, ST>::convert(src[i * 2U]);
        const float hi = ToF32<S, ST>::convert(src[(i * 2U) + 1U]);
        const uint8_t loNib = dd::fp4e2m1fn_from_fp32_value(lo);
        const uint8_t hiNib = dd::fp4e2m1fn_from_fp32_value(hi);
        dst[i] = static_cast<uint8_t>((hiNib << 4U) | loNib);
      }
    }
  }
}

/// @brief Active source rank accepted by the multiply-shift strided kernel.
constexpr uint32_t kCastMagicMaxRank = 4U;

/**
 * @struct CastStrided32Params
 * @brief Collapsed source shape and byte strides for a 32-bit N-D cast.
 */
struct CastStrided32Params {
  uint32_t shape[kCastMagicMaxRank] = {}; ///< Active extents, outermost first.
  size_t stride[kCastMagicMaxRank] = {};  ///< Byte strides per extent.
  uint32_t rank = 0U;                     ///< Active rank in [2, 4].
  uint32_t count = 0U;                    ///< Logical source units to visit.
};

/**
 * @brief Loads one element from an arbitrary byte address.
 *
 * @tparam T  Element storage type.
 * @param[in] p  Byte address of the element.
 * @return Loaded element value.
 */
template <typename T>
__device__ __forceinline__ T loadCastElement(const unsigned char *p) {
  if constexpr (sizeof(T) == 1U) {
    return fromBits<T>(static_cast<uint64_t>(p[0]));
  } else if ((reinterpret_cast<uintptr_t>(p) & (sizeof(T) - 1U)) == 0U) {
    return *reinterpret_cast<const T *>(p);
  } else {
    uint64_t bits = 0U;
    const volatile unsigned char *vp = p;
#pragma unroll
    for (uint32_t i = 0U; i < static_cast<uint32_t>(sizeof(T)); ++i) {
      bits |= static_cast<uint64_t>(vp[i]) << (8U * i);
    }
    return fromBits<T>(bits);
  }
}

/**
 * @brief Convert and store one strided source unit.
 *
 * @tparam S   Source dtype tag.
 * @tparam D   Destination dtype tag.
 * @tparam ST  Source storage type.
 * @tparam DT  Destination storage type.
 * @tparam K   Kernel shape of the pair.
 * @param[in]  src_base  Offset-adjusted source byte base.
 * @param[out] dst_base  Dense destination byte base.
 * @param[in]  index     Destination storage-unit index.
 * @param[in]  src_off0  Source byte offset of the unit (or its first element).
 * @param[in]  src_off1  Source byte offset of the second packed element.
 */
template <DTypeTag S, DTypeTag D, typename ST, typename DT, CastKind K>
__device__ __forceinline__ void
castStridedElement(const unsigned char *src_base, unsigned char *dst_base,
                   size_t index, size_t src_off0, size_t src_off1) {
  (void)src_off1;
  if constexpr (K == CastKind::kPlain) {
    const ST value = loadCastElement<ST>(src_base + src_off0);
    reinterpret_cast<DT *>(dst_base)[index] = convertElem<S, D, ST, DT>(value);
  } else if constexpr (K == CastKind::kUnpack) {
    const uint8_t byte = src_base[src_off0];
    const float lo = dd::fp4e2m1fn_to_fp32_value(
        static_cast<uint8_t>(static_cast<uint32_t>(byte) & 0x0FU));
    const float hi = dd::fp4e2m1fn_to_fp32_value(
        static_cast<uint8_t>((static_cast<uint32_t>(byte) >> 4U) & 0x0FU));
    DT *out = reinterpret_cast<DT *>(dst_base);
    out[index * 2U] = FromF32<D, DT>::convert(lo);
    out[(index * 2U) + 1U] = FromF32<D, DT>::convert(hi);
  } else {
    const ST lo_raw = loadCastElement<ST>(src_base + src_off0);
    const ST hi_raw = loadCastElement<ST>(src_base + src_off1);
    const float lo = ToF32<S, ST>::convert(lo_raw);
    const float hi = ToF32<S, ST>::convert(hi_raw);
    const uint8_t lo_nib = dd::fp4e2m1fn_from_fp32_value(lo);
    const uint8_t hi_nib = dd::fp4e2m1fn_from_fp32_value(hi);
    dst_base[index] = static_cast<uint8_t>((hi_nib << 4U) | lo_nib);
  }
}

/**
 * @brief Decodes a 1-D strided source offset.
 *
 * @param[in] index   Logical source element index.
 * @param[in] stride  Source byte stride.
 * @return Byte offset of the source element.
 */
__device__ __forceinline__ size_t castOffset1D(size_t index, size_t stride) {
  return index * stride;
}

/**
 * @brief Decodes an N-D source offset with multiply-shift reciprocals.
 *
 * @param[in] params  Collapsed source shape and byte strides.
 * @param[in] magic   Precomputed divisor reciprocals.
 * @param[in] index   Logical source element index.
 * @return Byte offset of the source element.
 */
__device__ __forceinline__ size_t
castOffset32(const CastStrided32Params &params, const nm::DivMagicSet &magic,
             uint32_t index) {
  size_t offset = 0U;
  uint32_t x = index;
  for (uint32_t d = params.rank; d-- > 0U;) {
    const uint32_t extent = params.shape[d];
    const uint32_t q =
        nm::packed_div32(magic.mul[d], magic.shift[d], magic.wide[d], x);
    const uint32_t coord = x - (q * extent);
    x = q;
    offset += static_cast<size_t>(coord) * params.stride[d];
  }
  return offset;
}

/**
 * @brief Decodes an N-D source offset with native size_t division.
 *
 * @param[in] view   Collapsed source shape and byte strides.
 * @param[in] index  Logical source element index.
 * @return Byte offset of the source element.
 */
__device__ __forceinline__ size_t castOffsetGeneric(const CollapsedView &view,
                                                    size_t index) {
  size_t rem = index;
  size_t offset = 0U;
  for (size_t d = view.ndims; d-- > 0U;) {
    const size_t extent = view.shape[d];
    const size_t coord = rem % extent;
    rem /= extent;
    offset += coord * view.strides[d];
  }
  return offset;
}

/**
 * @brief 1-D strided cast kernel.
 *
 * @tparam S   Source dtype tag.
 * @tparam D   Destination dtype tag.
 * @tparam ST  Source storage type.
 * @tparam DT  Destination storage type.
 * @tparam K   Kernel shape of the pair.
 * @param[in]  src        Offset-adjusted source byte base.
 * @param[out] dst        Dense destination byte base.
 * @param[in]  count      Number of destination storage units.
 * @param[in]  src_stride Source byte stride between logical elements.
 */
template <DTypeTag S, DTypeTag D, typename ST, typename DT, CastKind K>
__global__ void castStrided1DKernel(const unsigned char *restrict src,
                                    unsigned char *restrict dst, size_t count,
                                    size_t src_stride) {
  const size_t tid =
      static_cast<size_t>(threadIdx.x) +
      (static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x));
  const size_t step =
      static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
  for (size_t i = tid; i < count; i += step) {
    if constexpr (K == CastKind::kPack) {
      const size_t lo_index = i * 2U;
      castStridedElement<S, D, ST, DT, K>(
          src, dst, i, castOffset1D(lo_index, src_stride),
          castOffset1D(lo_index + 1U, src_stride));
    } else {
      castStridedElement<S, D, ST, DT, K>(src, dst, i,
                                          castOffset1D(i, src_stride), 0U);
    }
  }
}

/**
 * @brief N-D strided cast kernel using multiply-shift coordinate decoding.
 *
 * @tparam S   Source dtype tag.
 * @tparam D   Destination dtype tag.
 * @tparam ST  Source storage type.
 * @tparam DT  Destination storage type.
 * @tparam K   Kernel shape of the pair.
 * @param[in]  src     Offset-adjusted source byte base.
 * @param[out] dst     Dense destination byte base.
 * @param[in]  params  Collapsed source shape and byte strides.
 * @param[in]  magic   Precomputed divisor reciprocals.
 */
template <DTypeTag S, DTypeTag D, typename ST, typename DT, CastKind K>
__global__ void castStrided32Kernel(const unsigned char *restrict src,
                                    unsigned char *restrict dst,
                                    CastStrided32Params params,
                                    nm::DivMagicSet magic) {
  const size_t tid =
      static_cast<size_t>(threadIdx.x) +
      (static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x));
  const size_t step =
      static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
  for (size_t idx = tid; idx < static_cast<size_t>(params.count); idx += step) {
    const uint32_t i = static_cast<uint32_t>(idx);
    if constexpr (K == CastKind::kPack) {
      const uint32_t lo_index = i * 2U;
      castStridedElement<S, D, ST, DT, K>(
          src, dst, idx, castOffset32(params, magic, lo_index),
          castOffset32(params, magic, lo_index + 1U));
    } else {
      castStridedElement<S, D, ST, DT, K>(src, dst, idx,
                                          castOffset32(params, magic, i), 0U);
    }
  }
}

/**
 * @brief Generic size_t-division strided cast fallback.
 *
 * @tparam S   Source dtype tag.
 * @tparam D   Destination dtype tag.
 * @tparam ST  Source storage type.
 * @tparam DT  Destination storage type.
 * @tparam K   Kernel shape of the pair.
 * @param[in]  src    Offset-adjusted source byte base.
 * @param[out] dst    Dense destination byte base.
 * @param[in]  view   Collapsed source shape and byte strides.
 * @param[in]  count  Number of destination storage units.
 */
template <DTypeTag S, DTypeTag D, typename ST, typename DT, CastKind K>
__global__ void castStridedGenericKernel(const unsigned char *restrict src,
                                         unsigned char *restrict dst,
                                         CollapsedView view, size_t count) {
  const size_t tid =
      static_cast<size_t>(threadIdx.x) +
      (static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x));
  const size_t step =
      static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
  for (size_t i = tid; i < count; i += step) {
    if constexpr (K == CastKind::kPack) {
      const size_t lo_index = i * 2U;
      castStridedElement<S, D, ST, DT, K>(
          src, dst, i, castOffsetGeneric(view, lo_index),
          castOffsetGeneric(view, lo_index + 1U));
    } else {
      castStridedElement<S, D, ST, DT, K>(src, dst, i,
                                          castOffsetGeneric(view, i), 0U);
    }
  }
}

// Explicit kernel instantiations visible to the device pass.
template __global__ void
castPlainKernel<DTypeTag::Float32, DTypeTag::Float64, float, double>(
    const float *restrict, double *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float32, DTypeTag::Float16, float, F16T>(
    const float *restrict, F16T *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float32, DTypeTag::BFloat16, float, BF16T>(
    const float *restrict, BF16T *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float32, DTypeTag::Float8E4M3fn, float, uint8_t>(
    const float *restrict, uint8_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float32, DTypeTag::Float8E5M2, float, uint8_t>(
    const float *restrict, uint8_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float32, DTypeTag::Signed8, float, int8_t>(
    const float *restrict, int8_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float32, DTypeTag::UnSigned8, float, uint8_t>(
    const float *restrict, uint8_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float32, DTypeTag::Signed16, float, int16_t>(
    const float *restrict, int16_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float32, DTypeTag::UnSigned16, float, uint16_t>(
    const float *restrict, uint16_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float32, DTypeTag::Signed32, float, int32_t>(
    const float *restrict, int32_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float32, DTypeTag::UnSigned32, float, uint32_t>(
    const float *restrict, uint32_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float32, DTypeTag::Signed64, float, int64_t>(
    const float *restrict, int64_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float32, DTypeTag::UnSigned64, float, uint64_t>(
    const float *restrict, uint64_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float64, DTypeTag::Float32, double, float>(
    const double *restrict, float *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float64, DTypeTag::Float16, double, F16T>(
    const double *restrict, F16T *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float64, DTypeTag::BFloat16, double, BF16T>(
    const double *restrict, BF16T *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float64, DTypeTag::Float8E4M3fn, double, uint8_t>(
    const double *restrict, uint8_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float64, DTypeTag::Float8E5M2, double, uint8_t>(
    const double *restrict, uint8_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float64, DTypeTag::Signed8, double, int8_t>(
    const double *restrict, int8_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float64, DTypeTag::UnSigned8, double, uint8_t>(
    const double *restrict, uint8_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float64, DTypeTag::Signed16, double, int16_t>(
    const double *restrict, int16_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float64, DTypeTag::UnSigned16, double, uint16_t>(
    const double *restrict, uint16_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float64, DTypeTag::Signed32, double, int32_t>(
    const double *restrict, int32_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float64, DTypeTag::UnSigned32, double, uint32_t>(
    const double *restrict, uint32_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float64, DTypeTag::Signed64, double, int64_t>(
    const double *restrict, int64_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float64, DTypeTag::UnSigned64, double, uint64_t>(
    const double *restrict, uint64_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float16, DTypeTag::Float32, F16T, float>(
    const F16T *restrict, float *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float16, DTypeTag::Float64, F16T, double>(
    const F16T *restrict, double *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float16, DTypeTag::BFloat16, F16T, BF16T>(
    const F16T *restrict, BF16T *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float16, DTypeTag::Float8E4M3fn, F16T, uint8_t>(
    const F16T *restrict, uint8_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float16, DTypeTag::Float8E5M2, F16T, uint8_t>(
    const F16T *restrict, uint8_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float16, DTypeTag::Signed8, F16T, int8_t>(
    const F16T *restrict, int8_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float16, DTypeTag::UnSigned8, F16T, uint8_t>(
    const F16T *restrict, uint8_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float16, DTypeTag::Signed16, F16T, int16_t>(
    const F16T *restrict, int16_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float16, DTypeTag::UnSigned16, F16T, uint16_t>(
    const F16T *restrict, uint16_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float16, DTypeTag::Signed32, F16T, int32_t>(
    const F16T *restrict, int32_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float16, DTypeTag::UnSigned32, F16T, uint32_t>(
    const F16T *restrict, uint32_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float16, DTypeTag::Signed64, F16T, int64_t>(
    const F16T *restrict, int64_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float16, DTypeTag::UnSigned64, F16T, uint64_t>(
    const F16T *restrict, uint64_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::BFloat16, DTypeTag::Float32, BF16T, float>(
    const BF16T *restrict, float *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::BFloat16, DTypeTag::Float64, BF16T, double>(
    const BF16T *restrict, double *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::BFloat16, DTypeTag::Float16, BF16T, F16T>(
    const BF16T *restrict, F16T *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::BFloat16, DTypeTag::Float8E4M3fn, BF16T, uint8_t>(
    const BF16T *restrict, uint8_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::BFloat16, DTypeTag::Float8E5M2, BF16T, uint8_t>(
    const BF16T *restrict, uint8_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::BFloat16, DTypeTag::Signed8, BF16T, int8_t>(
    const BF16T *restrict, int8_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::BFloat16, DTypeTag::UnSigned8, BF16T, uint8_t>(
    const BF16T *restrict, uint8_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::BFloat16, DTypeTag::Signed16, BF16T, int16_t>(
    const BF16T *restrict, int16_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::BFloat16, DTypeTag::UnSigned16, BF16T, uint16_t>(
    const BF16T *restrict, uint16_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::BFloat16, DTypeTag::Signed32, BF16T, int32_t>(
    const BF16T *restrict, int32_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::BFloat16, DTypeTag::UnSigned32, BF16T, uint32_t>(
    const BF16T *restrict, uint32_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::BFloat16, DTypeTag::Signed64, BF16T, int64_t>(
    const BF16T *restrict, int64_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::BFloat16, DTypeTag::UnSigned64, BF16T, uint64_t>(
    const BF16T *restrict, uint64_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float8E4M3fn, DTypeTag::Float32, uint8_t, float>(
    const uint8_t *restrict, float *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float8E4M3fn, DTypeTag::Float64, uint8_t, double>(
    const uint8_t *restrict, double *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float8E4M3fn, DTypeTag::Float16, uint8_t, F16T>(
    const uint8_t *restrict, F16T *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float8E4M3fn, DTypeTag::BFloat16, uint8_t, BF16T>(
    const uint8_t *restrict, BF16T *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float8E4M3fn, DTypeTag::Float8E5M2, uint8_t, uint8_t>(
    const uint8_t *restrict, uint8_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float8E4M3fn, DTypeTag::Signed8, uint8_t, int8_t>(
    const uint8_t *restrict, int8_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float8E4M3fn, DTypeTag::UnSigned8, uint8_t, uint8_t>(
    const uint8_t *restrict, uint8_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float8E4M3fn, DTypeTag::Signed16, uint8_t, int16_t>(
    const uint8_t *restrict, int16_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float8E4M3fn, DTypeTag::UnSigned16, uint8_t,
                uint16_t>(const uint8_t *restrict, uint16_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float8E4M3fn, DTypeTag::Signed32, uint8_t, int32_t>(
    const uint8_t *restrict, int32_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float8E4M3fn, DTypeTag::UnSigned32, uint8_t,
                uint32_t>(const uint8_t *restrict, uint32_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float8E4M3fn, DTypeTag::Signed64, uint8_t, int64_t>(
    const uint8_t *restrict, int64_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float8E4M3fn, DTypeTag::UnSigned64, uint8_t,
                uint64_t>(const uint8_t *restrict, uint64_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float8E5M2, DTypeTag::Float32, uint8_t, float>(
    const uint8_t *restrict, float *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float8E5M2, DTypeTag::Float64, uint8_t, double>(
    const uint8_t *restrict, double *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float8E5M2, DTypeTag::Float16, uint8_t, F16T>(
    const uint8_t *restrict, F16T *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float8E5M2, DTypeTag::BFloat16, uint8_t, BF16T>(
    const uint8_t *restrict, BF16T *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float8E5M2, DTypeTag::Float8E4M3fn, uint8_t, uint8_t>(
    const uint8_t *restrict, uint8_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float8E5M2, DTypeTag::Signed8, uint8_t, int8_t>(
    const uint8_t *restrict, int8_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float8E5M2, DTypeTag::UnSigned8, uint8_t, uint8_t>(
    const uint8_t *restrict, uint8_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float8E5M2, DTypeTag::Signed16, uint8_t, int16_t>(
    const uint8_t *restrict, int16_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float8E5M2, DTypeTag::UnSigned16, uint8_t, uint16_t>(
    const uint8_t *restrict, uint16_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float8E5M2, DTypeTag::Signed32, uint8_t, int32_t>(
    const uint8_t *restrict, int32_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float8E5M2, DTypeTag::UnSigned32, uint8_t, uint32_t>(
    const uint8_t *restrict, uint32_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float8E5M2, DTypeTag::Signed64, uint8_t, int64_t>(
    const uint8_t *restrict, int64_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float8E5M2, DTypeTag::UnSigned64, uint8_t, uint64_t>(
    const uint8_t *restrict, uint64_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float32, DTypeTag::Float8E8M0fnu, float, uint8_t>(
    const float *restrict, uint8_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Float8E8M0fnu, DTypeTag::Float32, uint8_t, float>(
    const uint8_t *restrict, float *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Signed8, DTypeTag::Float32, int8_t, float>(
    const int8_t *restrict, float *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Signed8, DTypeTag::Float64, int8_t, double>(
    const int8_t *restrict, double *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Signed8, DTypeTag::Float16, int8_t, F16T>(
    const int8_t *restrict, F16T *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Signed8, DTypeTag::BFloat16, int8_t, BF16T>(
    const int8_t *restrict, BF16T *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Signed8, DTypeTag::Float8E4M3fn, int8_t, uint8_t>(
    const int8_t *restrict, uint8_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Signed8, DTypeTag::Float8E5M2, int8_t, uint8_t>(
    const int8_t *restrict, uint8_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Signed8, DTypeTag::UnSigned8, int8_t, uint8_t>(
    const int8_t *restrict, uint8_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Signed8, DTypeTag::Signed16, int8_t, int16_t>(
    const int8_t *restrict, int16_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Signed8, DTypeTag::UnSigned16, int8_t, uint16_t>(
    const int8_t *restrict, uint16_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Signed8, DTypeTag::Signed32, int8_t, int32_t>(
    const int8_t *restrict, int32_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Signed8, DTypeTag::UnSigned32, int8_t, uint32_t>(
    const int8_t *restrict, uint32_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Signed8, DTypeTag::Signed64, int8_t, int64_t>(
    const int8_t *restrict, int64_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Signed8, DTypeTag::UnSigned64, int8_t, uint64_t>(
    const int8_t *restrict, uint64_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::UnSigned8, DTypeTag::Float32, uint8_t, float>(
    const uint8_t *restrict, float *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::UnSigned8, DTypeTag::Float64, uint8_t, double>(
    const uint8_t *restrict, double *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::UnSigned8, DTypeTag::Float16, uint8_t, F16T>(
    const uint8_t *restrict, F16T *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::UnSigned8, DTypeTag::BFloat16, uint8_t, BF16T>(
    const uint8_t *restrict, BF16T *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::UnSigned8, DTypeTag::Float8E4M3fn, uint8_t, uint8_t>(
    const uint8_t *restrict, uint8_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::UnSigned8, DTypeTag::Float8E5M2, uint8_t, uint8_t>(
    const uint8_t *restrict, uint8_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::UnSigned8, DTypeTag::Signed8, uint8_t, int8_t>(
    const uint8_t *restrict, int8_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::UnSigned8, DTypeTag::Signed16, uint8_t, int16_t>(
    const uint8_t *restrict, int16_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::UnSigned8, DTypeTag::UnSigned16, uint8_t, uint16_t>(
    const uint8_t *restrict, uint16_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::UnSigned8, DTypeTag::Signed32, uint8_t, int32_t>(
    const uint8_t *restrict, int32_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::UnSigned8, DTypeTag::UnSigned32, uint8_t, uint32_t>(
    const uint8_t *restrict, uint32_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::UnSigned8, DTypeTag::Signed64, uint8_t, int64_t>(
    const uint8_t *restrict, int64_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::UnSigned8, DTypeTag::UnSigned64, uint8_t, uint64_t>(
    const uint8_t *restrict, uint64_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Signed16, DTypeTag::Float32, int16_t, float>(
    const int16_t *restrict, float *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Signed16, DTypeTag::Float64, int16_t, double>(
    const int16_t *restrict, double *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Signed16, DTypeTag::Float16, int16_t, F16T>(
    const int16_t *restrict, F16T *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Signed16, DTypeTag::BFloat16, int16_t, BF16T>(
    const int16_t *restrict, BF16T *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Signed16, DTypeTag::Float8E4M3fn, int16_t, uint8_t>(
    const int16_t *restrict, uint8_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Signed16, DTypeTag::Float8E5M2, int16_t, uint8_t>(
    const int16_t *restrict, uint8_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Signed16, DTypeTag::Signed8, int16_t, int8_t>(
    const int16_t *restrict, int8_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Signed16, DTypeTag::UnSigned8, int16_t, uint8_t>(
    const int16_t *restrict, uint8_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Signed16, DTypeTag::UnSigned16, int16_t, uint16_t>(
    const int16_t *restrict, uint16_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Signed16, DTypeTag::Signed32, int16_t, int32_t>(
    const int16_t *restrict, int32_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Signed16, DTypeTag::UnSigned32, int16_t, uint32_t>(
    const int16_t *restrict, uint32_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Signed16, DTypeTag::Signed64, int16_t, int64_t>(
    const int16_t *restrict, int64_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Signed16, DTypeTag::UnSigned64, int16_t, uint64_t>(
    const int16_t *restrict, uint64_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::UnSigned16, DTypeTag::Float32, uint16_t, float>(
    const uint16_t *restrict, float *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::UnSigned16, DTypeTag::Float64, uint16_t, double>(
    const uint16_t *restrict, double *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::UnSigned16, DTypeTag::Float16, uint16_t, F16T>(
    const uint16_t *restrict, F16T *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::UnSigned16, DTypeTag::BFloat16, uint16_t, BF16T>(
    const uint16_t *restrict, BF16T *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::UnSigned16, DTypeTag::Float8E4M3fn, uint16_t,
                uint8_t>(const uint16_t *restrict, uint8_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::UnSigned16, DTypeTag::Float8E5M2, uint16_t, uint8_t>(
    const uint16_t *restrict, uint8_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::UnSigned16, DTypeTag::Signed8, uint16_t, int8_t>(
    const uint16_t *restrict, int8_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::UnSigned16, DTypeTag::UnSigned8, uint16_t, uint8_t>(
    const uint16_t *restrict, uint8_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::UnSigned16, DTypeTag::Signed16, uint16_t, int16_t>(
    const uint16_t *restrict, int16_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::UnSigned16, DTypeTag::Signed32, uint16_t, int32_t>(
    const uint16_t *restrict, int32_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::UnSigned16, DTypeTag::UnSigned32, uint16_t, uint32_t>(
    const uint16_t *restrict, uint32_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::UnSigned16, DTypeTag::Signed64, uint16_t, int64_t>(
    const uint16_t *restrict, int64_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::UnSigned16, DTypeTag::UnSigned64, uint16_t, uint64_t>(
    const uint16_t *restrict, uint64_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Signed32, DTypeTag::Float32, int32_t, float>(
    const int32_t *restrict, float *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Signed32, DTypeTag::Float64, int32_t, double>(
    const int32_t *restrict, double *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Signed32, DTypeTag::Float16, int32_t, F16T>(
    const int32_t *restrict, F16T *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Signed32, DTypeTag::BFloat16, int32_t, BF16T>(
    const int32_t *restrict, BF16T *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Signed32, DTypeTag::Float8E4M3fn, int32_t, uint8_t>(
    const int32_t *restrict, uint8_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Signed32, DTypeTag::Float8E5M2, int32_t, uint8_t>(
    const int32_t *restrict, uint8_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Signed32, DTypeTag::Signed8, int32_t, int8_t>(
    const int32_t *restrict, int8_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Signed32, DTypeTag::UnSigned8, int32_t, uint8_t>(
    const int32_t *restrict, uint8_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Signed32, DTypeTag::Signed16, int32_t, int16_t>(
    const int32_t *restrict, int16_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Signed32, DTypeTag::UnSigned16, int32_t, uint16_t>(
    const int32_t *restrict, uint16_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Signed32, DTypeTag::UnSigned32, int32_t, uint32_t>(
    const int32_t *restrict, uint32_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Signed32, DTypeTag::Signed64, int32_t, int64_t>(
    const int32_t *restrict, int64_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Signed32, DTypeTag::UnSigned64, int32_t, uint64_t>(
    const int32_t *restrict, uint64_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::UnSigned32, DTypeTag::Float32, uint32_t, float>(
    const uint32_t *restrict, float *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::UnSigned32, DTypeTag::Float64, uint32_t, double>(
    const uint32_t *restrict, double *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::UnSigned32, DTypeTag::Float16, uint32_t, F16T>(
    const uint32_t *restrict, F16T *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::UnSigned32, DTypeTag::BFloat16, uint32_t, BF16T>(
    const uint32_t *restrict, BF16T *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::UnSigned32, DTypeTag::Float8E4M3fn, uint32_t,
                uint8_t>(const uint32_t *restrict, uint8_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::UnSigned32, DTypeTag::Float8E5M2, uint32_t, uint8_t>(
    const uint32_t *restrict, uint8_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::UnSigned32, DTypeTag::Signed8, uint32_t, int8_t>(
    const uint32_t *restrict, int8_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::UnSigned32, DTypeTag::UnSigned8, uint32_t, uint8_t>(
    const uint32_t *restrict, uint8_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::UnSigned32, DTypeTag::Signed16, uint32_t, int16_t>(
    const uint32_t *restrict, int16_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::UnSigned32, DTypeTag::UnSigned16, uint32_t, uint16_t>(
    const uint32_t *restrict, uint16_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::UnSigned32, DTypeTag::Signed32, uint32_t, int32_t>(
    const uint32_t *restrict, int32_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::UnSigned32, DTypeTag::Signed64, uint32_t, int64_t>(
    const uint32_t *restrict, int64_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::UnSigned32, DTypeTag::UnSigned64, uint32_t, uint64_t>(
    const uint32_t *restrict, uint64_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Signed64, DTypeTag::Float32, int64_t, float>(
    const int64_t *restrict, float *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Signed64, DTypeTag::Float64, int64_t, double>(
    const int64_t *restrict, double *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Signed64, DTypeTag::Float16, int64_t, F16T>(
    const int64_t *restrict, F16T *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Signed64, DTypeTag::BFloat16, int64_t, BF16T>(
    const int64_t *restrict, BF16T *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Signed64, DTypeTag::Float8E4M3fn, int64_t, uint8_t>(
    const int64_t *restrict, uint8_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Signed64, DTypeTag::Float8E5M2, int64_t, uint8_t>(
    const int64_t *restrict, uint8_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Signed64, DTypeTag::Signed8, int64_t, int8_t>(
    const int64_t *restrict, int8_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Signed64, DTypeTag::UnSigned8, int64_t, uint8_t>(
    const int64_t *restrict, uint8_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Signed64, DTypeTag::Signed16, int64_t, int16_t>(
    const int64_t *restrict, int16_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Signed64, DTypeTag::UnSigned16, int64_t, uint16_t>(
    const int64_t *restrict, uint16_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Signed64, DTypeTag::Signed32, int64_t, int32_t>(
    const int64_t *restrict, int32_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Signed64, DTypeTag::UnSigned32, int64_t, uint32_t>(
    const int64_t *restrict, uint32_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::Signed64, DTypeTag::UnSigned64, int64_t, uint64_t>(
    const int64_t *restrict, uint64_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::UnSigned64, DTypeTag::Float32, uint64_t, float>(
    const uint64_t *restrict, float *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::UnSigned64, DTypeTag::Float64, uint64_t, double>(
    const uint64_t *restrict, double *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::UnSigned64, DTypeTag::Float16, uint64_t, F16T>(
    const uint64_t *restrict, F16T *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::UnSigned64, DTypeTag::BFloat16, uint64_t, BF16T>(
    const uint64_t *restrict, BF16T *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::UnSigned64, DTypeTag::Float8E4M3fn, uint64_t,
                uint8_t>(const uint64_t *restrict, uint8_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::UnSigned64, DTypeTag::Float8E5M2, uint64_t, uint8_t>(
    const uint64_t *restrict, uint8_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::UnSigned64, DTypeTag::Signed8, uint64_t, int8_t>(
    const uint64_t *restrict, int8_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::UnSigned64, DTypeTag::UnSigned8, uint64_t, uint8_t>(
    const uint64_t *restrict, uint8_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::UnSigned64, DTypeTag::Signed16, uint64_t, int16_t>(
    const uint64_t *restrict, int16_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::UnSigned64, DTypeTag::UnSigned16, uint64_t, uint16_t>(
    const uint64_t *restrict, uint16_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::UnSigned64, DTypeTag::Signed32, uint64_t, int32_t>(
    const uint64_t *restrict, int32_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::UnSigned64, DTypeTag::UnSigned32, uint64_t, uint32_t>(
    const uint64_t *restrict, uint32_t *restrict, size_t);
template __global__ void
castPlainKernel<DTypeTag::UnSigned64, DTypeTag::Signed64, uint64_t, int64_t>(
    const uint64_t *restrict, int64_t *restrict, size_t);
template __global__ void
castUnpackKernel<DTypeTag::Float32, float>(const uint8_t *restrict,
                                           float *restrict, size_t);
template __global__ void
castUnpackKernel<DTypeTag::Float64, double>(const uint8_t *restrict,
                                            double *restrict, size_t);
template __global__ void
castUnpackKernel<DTypeTag::Float16, F16T>(const uint8_t *restrict,
                                          F16T *restrict, size_t);
template __global__ void
castUnpackKernel<DTypeTag::BFloat16, BF16T>(const uint8_t *restrict,
                                            BF16T *restrict, size_t);
template __global__ void
castUnpackKernel<DTypeTag::Float8E4M3fn, uint8_t>(const uint8_t *restrict,
                                                  uint8_t *restrict, size_t);
template __global__ void
castUnpackKernel<DTypeTag::Float8E5M2, uint8_t>(const uint8_t *restrict,
                                                uint8_t *restrict, size_t);
template __global__ void
castUnpackKernel<DTypeTag::Signed8, int8_t>(const uint8_t *restrict,
                                            int8_t *restrict, size_t);
template __global__ void
castUnpackKernel<DTypeTag::UnSigned8, uint8_t>(const uint8_t *restrict,
                                               uint8_t *restrict, size_t);
template __global__ void
castUnpackKernel<DTypeTag::Signed16, int16_t>(const uint8_t *restrict,
                                              int16_t *restrict, size_t);
template __global__ void
castUnpackKernel<DTypeTag::UnSigned16, uint16_t>(const uint8_t *restrict,
                                                 uint16_t *restrict, size_t);
template __global__ void
castUnpackKernel<DTypeTag::Signed32, int32_t>(const uint8_t *restrict,
                                              int32_t *restrict, size_t);
template __global__ void
castUnpackKernel<DTypeTag::UnSigned32, uint32_t>(const uint8_t *restrict,
                                                 uint32_t *restrict, size_t);
template __global__ void
castUnpackKernel<DTypeTag::Signed64, int64_t>(const uint8_t *restrict,
                                              int64_t *restrict, size_t);
template __global__ void
castUnpackKernel<DTypeTag::UnSigned64, uint64_t>(const uint8_t *restrict,
                                                 uint64_t *restrict, size_t);
template __global__ void
castPackKernel<DTypeTag::Float32, float>(const float *restrict,
                                         uint8_t *restrict, size_t);
template __global__ void
castPackKernel<DTypeTag::Float64, double>(const double *restrict,
                                          uint8_t *restrict, size_t);
template __global__ void
castPackKernel<DTypeTag::Float16, F16T>(const F16T *restrict, uint8_t *restrict,
                                        size_t);
template __global__ void
castPackKernel<DTypeTag::BFloat16, BF16T>(const BF16T *restrict,
                                          uint8_t *restrict, size_t);
template __global__ void
castPackKernel<DTypeTag::Float8E4M3fn, uint8_t>(const uint8_t *restrict,
                                                uint8_t *restrict, size_t);
template __global__ void
castPackKernel<DTypeTag::Float8E5M2, uint8_t>(const uint8_t *restrict,
                                              uint8_t *restrict, size_t);
template __global__ void
castPackKernel<DTypeTag::Signed8, int8_t>(const int8_t *restrict,
                                          uint8_t *restrict, size_t);
template __global__ void
castPackKernel<DTypeTag::UnSigned8, uint8_t>(const uint8_t *restrict,
                                             uint8_t *restrict, size_t);
template __global__ void
castPackKernel<DTypeTag::Signed16, int16_t>(const int16_t *restrict,
                                            uint8_t *restrict, size_t);
template __global__ void
castPackKernel<DTypeTag::UnSigned16, uint16_t>(const uint16_t *restrict,
                                               uint8_t *restrict, size_t);
template __global__ void
castPackKernel<DTypeTag::Signed32, int32_t>(const int32_t *restrict,
                                            uint8_t *restrict, size_t);
template __global__ void
castPackKernel<DTypeTag::UnSigned32, uint32_t>(const uint32_t *restrict,
                                               uint8_t *restrict, size_t);
template __global__ void
castPackKernel<DTypeTag::Signed64, int64_t>(const int64_t *restrict,
                                            uint8_t *restrict, size_t);
template __global__ void
castPackKernel<DTypeTag::UnSigned64, uint64_t>(const uint64_t *restrict,
                                               uint8_t *restrict, size_t);

// Explicit strided kernel instantiations visible to the device pass.
template __global__ void
castStrided1DKernel<DTypeTag::Float4E2M1fn, DTypeTag::Float8E4M3fn, uint8_t,
                    uint8_t, CastKind::kUnpack>(const unsigned char *restrict,
                                                unsigned char *restrict, size_t,
                                                size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float4E2M1fn, DTypeTag::Float8E4M3fn, uint8_t,
                    uint8_t, CastKind::kUnpack>(const unsigned char *restrict,
                                                unsigned char *restrict,
                                                CastStrided32Params,
                                                nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float4E2M1fn, DTypeTag::Float8E4M3fn,
                         uint8_t, uint8_t, CastKind::kUnpack>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float4E2M1fn, DTypeTag::Float8E5M2, uint8_t,
                    uint8_t, CastKind::kUnpack>(const unsigned char *restrict,
                                                unsigned char *restrict, size_t,
                                                size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float4E2M1fn, DTypeTag::Float8E5M2, uint8_t,
                    uint8_t, CastKind::kUnpack>(const unsigned char *restrict,
                                                unsigned char *restrict,
                                                CastStrided32Params,
                                                nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float4E2M1fn, DTypeTag::Float8E5M2, uint8_t,
                         uint8_t, CastKind::kUnpack>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float4E2M1fn, DTypeTag::Float16, uint8_t, F16T,
                    CastKind::kUnpack>(const unsigned char *restrict,
                                       unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float4E2M1fn, DTypeTag::Float16, uint8_t, F16T,
                    CastKind::kUnpack>(const unsigned char *restrict,
                                       unsigned char *restrict,
                                       CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float4E2M1fn, DTypeTag::Float16, uint8_t,
                         F16T, CastKind::kUnpack>(const unsigned char *restrict,
                                                  unsigned char *restrict,
                                                  CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float4E2M1fn, DTypeTag::BFloat16, uint8_t, BF16T,
                    CastKind::kUnpack>(const unsigned char *restrict,
                                       unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float4E2M1fn, DTypeTag::BFloat16, uint8_t, BF16T,
                    CastKind::kUnpack>(const unsigned char *restrict,
                                       unsigned char *restrict,
                                       CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float4E2M1fn, DTypeTag::BFloat16, uint8_t,
                         BF16T, CastKind::kUnpack>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float4E2M1fn, DTypeTag::Float32, uint8_t, float,
                    CastKind::kUnpack>(const unsigned char *restrict,
                                       unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float4E2M1fn, DTypeTag::Float32, uint8_t, float,
                    CastKind::kUnpack>(const unsigned char *restrict,
                                       unsigned char *restrict,
                                       CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float4E2M1fn, DTypeTag::Float32, uint8_t,
                         float, CastKind::kUnpack>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float4E2M1fn, DTypeTag::Float64, uint8_t, double,
                    CastKind::kUnpack>(const unsigned char *restrict,
                                       unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float4E2M1fn, DTypeTag::Float64, uint8_t, double,
                    CastKind::kUnpack>(const unsigned char *restrict,
                                       unsigned char *restrict,
                                       CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float4E2M1fn, DTypeTag::Float64, uint8_t,
                         double, CastKind::kUnpack>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float8E4M3fn, DTypeTag::Float4E2M1fn, uint8_t,
                    uint8_t, CastKind::kPack>(const unsigned char *restrict,
                                              unsigned char *restrict, size_t,
                                              size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float8E4M3fn, DTypeTag::Float4E2M1fn, uint8_t,
                    uint8_t, CastKind::kPack>(const unsigned char *restrict,
                                              unsigned char *restrict,
                                              CastStrided32Params,
                                              nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float8E4M3fn, DTypeTag::Float4E2M1fn,
                         uint8_t, uint8_t, CastKind::kPack>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float8E4M3fn, DTypeTag::Float8E5M2, uint8_t,
                    uint8_t, CastKind::kPlain>(const unsigned char *restrict,
                                               unsigned char *restrict, size_t,
                                               size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float8E4M3fn, DTypeTag::Float8E5M2, uint8_t,
                    uint8_t, CastKind::kPlain>(const unsigned char *restrict,
                                               unsigned char *restrict,
                                               CastStrided32Params,
                                               nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float8E4M3fn, DTypeTag::Float8E5M2, uint8_t,
                         uint8_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float8E4M3fn, DTypeTag::Float16, uint8_t, F16T,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float8E4M3fn, DTypeTag::Float16, uint8_t, F16T,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float8E4M3fn, DTypeTag::Float16, uint8_t,
                         F16T, CastKind::kPlain>(const unsigned char *restrict,
                                                 unsigned char *restrict,
                                                 CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float8E4M3fn, DTypeTag::BFloat16, uint8_t, BF16T,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float8E4M3fn, DTypeTag::BFloat16, uint8_t, BF16T,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float8E4M3fn, DTypeTag::BFloat16, uint8_t,
                         BF16T, CastKind::kPlain>(const unsigned char *restrict,
                                                  unsigned char *restrict,
                                                  CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float8E4M3fn, DTypeTag::Float32, uint8_t, float,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float8E4M3fn, DTypeTag::Float32, uint8_t, float,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float8E4M3fn, DTypeTag::Float32, uint8_t,
                         float, CastKind::kPlain>(const unsigned char *restrict,
                                                  unsigned char *restrict,
                                                  CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float8E4M3fn, DTypeTag::Float64, uint8_t, double,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float8E4M3fn, DTypeTag::Float64, uint8_t, double,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float8E4M3fn, DTypeTag::Float64, uint8_t,
                         double, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float8E5M2, DTypeTag::Float4E2M1fn, uint8_t,
                    uint8_t, CastKind::kPack>(const unsigned char *restrict,
                                              unsigned char *restrict, size_t,
                                              size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float8E5M2, DTypeTag::Float4E2M1fn, uint8_t,
                    uint8_t, CastKind::kPack>(const unsigned char *restrict,
                                              unsigned char *restrict,
                                              CastStrided32Params,
                                              nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float8E5M2, DTypeTag::Float4E2M1fn, uint8_t,
                         uint8_t, CastKind::kPack>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float8E5M2, DTypeTag::Float8E4M3fn, uint8_t,
                    uint8_t, CastKind::kPlain>(const unsigned char *restrict,
                                               unsigned char *restrict, size_t,
                                               size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float8E5M2, DTypeTag::Float8E4M3fn, uint8_t,
                    uint8_t, CastKind::kPlain>(const unsigned char *restrict,
                                               unsigned char *restrict,
                                               CastStrided32Params,
                                               nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float8E5M2, DTypeTag::Float8E4M3fn, uint8_t,
                         uint8_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float8E5M2, DTypeTag::Float16, uint8_t, F16T,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float8E5M2, DTypeTag::Float16, uint8_t, F16T,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float8E5M2, DTypeTag::Float16, uint8_t, F16T,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float8E5M2, DTypeTag::BFloat16, uint8_t, BF16T,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float8E5M2, DTypeTag::BFloat16, uint8_t, BF16T,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float8E5M2, DTypeTag::BFloat16, uint8_t,
                         BF16T, CastKind::kPlain>(const unsigned char *restrict,
                                                  unsigned char *restrict,
                                                  CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float8E5M2, DTypeTag::Float32, uint8_t, float,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float8E5M2, DTypeTag::Float32, uint8_t, float,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float8E5M2, DTypeTag::Float32, uint8_t,
                         float, CastKind::kPlain>(const unsigned char *restrict,
                                                  unsigned char *restrict,
                                                  CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float8E5M2, DTypeTag::Float64, uint8_t, double,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float8E5M2, DTypeTag::Float64, uint8_t, double,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float8E5M2, DTypeTag::Float64, uint8_t,
                         double, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float16, DTypeTag::Float4E2M1fn, F16T, uint8_t,
                    CastKind::kPack>(const unsigned char *restrict,
                                     unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float16, DTypeTag::Float4E2M1fn, F16T, uint8_t,
                    CastKind::kPack>(const unsigned char *restrict,
                                     unsigned char *restrict,
                                     CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float16, DTypeTag::Float4E2M1fn, F16T,
                         uint8_t, CastKind::kPack>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float16, DTypeTag::Float8E4M3fn, F16T, uint8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float16, DTypeTag::Float8E4M3fn, F16T, uint8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float16, DTypeTag::Float8E4M3fn, F16T,
                         uint8_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float16, DTypeTag::Float8E5M2, F16T, uint8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float16, DTypeTag::Float8E5M2, F16T, uint8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float16, DTypeTag::Float8E5M2, F16T, uint8_t,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float16, DTypeTag::Float32, F16T, float,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float16, DTypeTag::Float32, F16T, float,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float16, DTypeTag::Float32, F16T, float,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float16, DTypeTag::Float64, F16T, double,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float16, DTypeTag::Float64, F16T, double,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float16, DTypeTag::Float64, F16T, double,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float16, DTypeTag::BFloat16, F16T, BF16T,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float16, DTypeTag::BFloat16, F16T, BF16T,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float16, DTypeTag::BFloat16, F16T, BF16T,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float32, DTypeTag::Float4E2M1fn, float, uint8_t,
                    CastKind::kPack>(const unsigned char *restrict,
                                     unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float32, DTypeTag::Float4E2M1fn, float, uint8_t,
                    CastKind::kPack>(const unsigned char *restrict,
                                     unsigned char *restrict,
                                     CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float32, DTypeTag::Float4E2M1fn, float,
                         uint8_t, CastKind::kPack>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float32, DTypeTag::Float8E4M3fn, float, uint8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float32, DTypeTag::Float8E4M3fn, float, uint8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float32, DTypeTag::Float8E4M3fn, float,
                         uint8_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float32, DTypeTag::Float8E5M2, float, uint8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float32, DTypeTag::Float8E5M2, float, uint8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float32, DTypeTag::Float8E5M2, float,
                         uint8_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float32, DTypeTag::Float16, float, F16T,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float32, DTypeTag::Float16, float, F16T,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float32, DTypeTag::Float16, float, F16T,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float32, DTypeTag::Float64, float, double,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float32, DTypeTag::Float64, float, double,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float32, DTypeTag::Float64, float, double,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float32, DTypeTag::BFloat16, float, BF16T,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float32, DTypeTag::BFloat16, float, BF16T,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float32, DTypeTag::BFloat16, float, BF16T,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::BFloat16, DTypeTag::Float4E2M1fn, BF16T, uint8_t,
                    CastKind::kPack>(const unsigned char *restrict,
                                     unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::BFloat16, DTypeTag::Float4E2M1fn, BF16T, uint8_t,
                    CastKind::kPack>(const unsigned char *restrict,
                                     unsigned char *restrict,
                                     CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::BFloat16, DTypeTag::Float4E2M1fn, BF16T,
                         uint8_t, CastKind::kPack>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::BFloat16, DTypeTag::Float8E4M3fn, BF16T, uint8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::BFloat16, DTypeTag::Float8E4M3fn, BF16T, uint8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::BFloat16, DTypeTag::Float8E4M3fn, BF16T,
                         uint8_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::BFloat16, DTypeTag::Float8E5M2, BF16T, uint8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::BFloat16, DTypeTag::Float8E5M2, BF16T, uint8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::BFloat16, DTypeTag::Float8E5M2, BF16T,
                         uint8_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::BFloat16, DTypeTag::Float16, BF16T, F16T,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::BFloat16, DTypeTag::Float16, BF16T, F16T,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::BFloat16, DTypeTag::Float16, BF16T, F16T,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::BFloat16, DTypeTag::Float32, BF16T, float,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::BFloat16, DTypeTag::Float32, BF16T, float,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::BFloat16, DTypeTag::Float32, BF16T, float,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::BFloat16, DTypeTag::Float64, BF16T, double,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::BFloat16, DTypeTag::Float64, BF16T, double,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::BFloat16, DTypeTag::Float64, BF16T, double,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float64, DTypeTag::Float4E2M1fn, double, uint8_t,
                    CastKind::kPack>(const unsigned char *restrict,
                                     unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float64, DTypeTag::Float4E2M1fn, double, uint8_t,
                    CastKind::kPack>(const unsigned char *restrict,
                                     unsigned char *restrict,
                                     CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float64, DTypeTag::Float4E2M1fn, double,
                         uint8_t, CastKind::kPack>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float64, DTypeTag::Float8E4M3fn, double, uint8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float64, DTypeTag::Float8E4M3fn, double, uint8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float64, DTypeTag::Float8E4M3fn, double,
                         uint8_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float64, DTypeTag::Float8E5M2, double, uint8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float64, DTypeTag::Float8E5M2, double, uint8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float64, DTypeTag::Float8E5M2, double,
                         uint8_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float64, DTypeTag::Float16, double, F16T,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float64, DTypeTag::Float16, double, F16T,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float64, DTypeTag::Float16, double, F16T,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float64, DTypeTag::Float32, double, float,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float64, DTypeTag::Float32, double, float,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float64, DTypeTag::Float32, double, float,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float64, DTypeTag::BFloat16, double, BF16T,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float64, DTypeTag::BFloat16, double, BF16T,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float64, DTypeTag::BFloat16, double, BF16T,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float32, DTypeTag::Float8E8M0fnu, float, uint8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float32, DTypeTag::Float8E8M0fnu, float, uint8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float32, DTypeTag::Float8E8M0fnu, float,
                         uint8_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float8E8M0fnu, DTypeTag::Float32, uint8_t, float,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float8E8M0fnu, DTypeTag::Float32, uint8_t, float,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float8E8M0fnu, DTypeTag::Float32, uint8_t,
                         float, CastKind::kPlain>(const unsigned char *restrict,
                                                  unsigned char *restrict,
                                                  CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float4E2M1fn, DTypeTag::Signed8, uint8_t, int8_t,
                    CastKind::kUnpack>(const unsigned char *restrict,
                                       unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float4E2M1fn, DTypeTag::Signed8, uint8_t, int8_t,
                    CastKind::kUnpack>(const unsigned char *restrict,
                                       unsigned char *restrict,
                                       CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float4E2M1fn, DTypeTag::Signed8, uint8_t,
                         int8_t, CastKind::kUnpack>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float4E2M1fn, DTypeTag::Signed16, uint8_t,
                    int16_t, CastKind::kUnpack>(const unsigned char *restrict,
                                                unsigned char *restrict, size_t,
                                                size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float4E2M1fn, DTypeTag::Signed16, uint8_t,
                    int16_t, CastKind::kUnpack>(const unsigned char *restrict,
                                                unsigned char *restrict,
                                                CastStrided32Params,
                                                nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float4E2M1fn, DTypeTag::Signed16, uint8_t,
                         int16_t, CastKind::kUnpack>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float4E2M1fn, DTypeTag::Signed32, uint8_t,
                    int32_t, CastKind::kUnpack>(const unsigned char *restrict,
                                                unsigned char *restrict, size_t,
                                                size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float4E2M1fn, DTypeTag::Signed32, uint8_t,
                    int32_t, CastKind::kUnpack>(const unsigned char *restrict,
                                                unsigned char *restrict,
                                                CastStrided32Params,
                                                nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float4E2M1fn, DTypeTag::Signed32, uint8_t,
                         int32_t, CastKind::kUnpack>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float4E2M1fn, DTypeTag::Signed64, uint8_t,
                    int64_t, CastKind::kUnpack>(const unsigned char *restrict,
                                                unsigned char *restrict, size_t,
                                                size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float4E2M1fn, DTypeTag::Signed64, uint8_t,
                    int64_t, CastKind::kUnpack>(const unsigned char *restrict,
                                                unsigned char *restrict,
                                                CastStrided32Params,
                                                nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float4E2M1fn, DTypeTag::Signed64, uint8_t,
                         int64_t, CastKind::kUnpack>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float8E4M3fn, DTypeTag::Signed8, uint8_t, int8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float8E4M3fn, DTypeTag::Signed8, uint8_t, int8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float8E4M3fn, DTypeTag::Signed8, uint8_t,
                         int8_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float8E4M3fn, DTypeTag::Signed16, uint8_t,
                    int16_t, CastKind::kPlain>(const unsigned char *restrict,
                                               unsigned char *restrict, size_t,
                                               size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float8E4M3fn, DTypeTag::Signed16, uint8_t,
                    int16_t, CastKind::kPlain>(const unsigned char *restrict,
                                               unsigned char *restrict,
                                               CastStrided32Params,
                                               nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float8E4M3fn, DTypeTag::Signed16, uint8_t,
                         int16_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float8E4M3fn, DTypeTag::Signed32, uint8_t,
                    int32_t, CastKind::kPlain>(const unsigned char *restrict,
                                               unsigned char *restrict, size_t,
                                               size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float8E4M3fn, DTypeTag::Signed32, uint8_t,
                    int32_t, CastKind::kPlain>(const unsigned char *restrict,
                                               unsigned char *restrict,
                                               CastStrided32Params,
                                               nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float8E4M3fn, DTypeTag::Signed32, uint8_t,
                         int32_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float8E4M3fn, DTypeTag::Signed64, uint8_t,
                    int64_t, CastKind::kPlain>(const unsigned char *restrict,
                                               unsigned char *restrict, size_t,
                                               size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float8E4M3fn, DTypeTag::Signed64, uint8_t,
                    int64_t, CastKind::kPlain>(const unsigned char *restrict,
                                               unsigned char *restrict,
                                               CastStrided32Params,
                                               nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float8E4M3fn, DTypeTag::Signed64, uint8_t,
                         int64_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float8E5M2, DTypeTag::Signed8, uint8_t, int8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float8E5M2, DTypeTag::Signed8, uint8_t, int8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float8E5M2, DTypeTag::Signed8, uint8_t,
                         int8_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float8E5M2, DTypeTag::Signed16, uint8_t, int16_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float8E5M2, DTypeTag::Signed16, uint8_t, int16_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float8E5M2, DTypeTag::Signed16, uint8_t,
                         int16_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float8E5M2, DTypeTag::Signed32, uint8_t, int32_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float8E5M2, DTypeTag::Signed32, uint8_t, int32_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float8E5M2, DTypeTag::Signed32, uint8_t,
                         int32_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float8E5M2, DTypeTag::Signed64, uint8_t, int64_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float8E5M2, DTypeTag::Signed64, uint8_t, int64_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float8E5M2, DTypeTag::Signed64, uint8_t,
                         int64_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float16, DTypeTag::Signed8, F16T, int8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float16, DTypeTag::Signed8, F16T, int8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float16, DTypeTag::Signed8, F16T, int8_t,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float16, DTypeTag::Signed16, F16T, int16_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float16, DTypeTag::Signed16, F16T, int16_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float16, DTypeTag::Signed16, F16T, int16_t,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float16, DTypeTag::Signed32, F16T, int32_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float16, DTypeTag::Signed32, F16T, int32_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float16, DTypeTag::Signed32, F16T, int32_t,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float16, DTypeTag::Signed64, F16T, int64_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float16, DTypeTag::Signed64, F16T, int64_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float16, DTypeTag::Signed64, F16T, int64_t,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float32, DTypeTag::Signed8, float, int8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float32, DTypeTag::Signed8, float, int8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float32, DTypeTag::Signed8, float, int8_t,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float32, DTypeTag::Signed16, float, int16_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float32, DTypeTag::Signed16, float, int16_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float32, DTypeTag::Signed16, float, int16_t,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float32, DTypeTag::Signed32, float, int32_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float32, DTypeTag::Signed32, float, int32_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float32, DTypeTag::Signed32, float, int32_t,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float32, DTypeTag::Signed64, float, int64_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float32, DTypeTag::Signed64, float, int64_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float32, DTypeTag::Signed64, float, int64_t,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::BFloat16, DTypeTag::Signed8, BF16T, int8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::BFloat16, DTypeTag::Signed8, BF16T, int8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::BFloat16, DTypeTag::Signed8, BF16T, int8_t,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::BFloat16, DTypeTag::Signed16, BF16T, int16_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::BFloat16, DTypeTag::Signed16, BF16T, int16_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::BFloat16, DTypeTag::Signed16, BF16T, int16_t,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::BFloat16, DTypeTag::Signed32, BF16T, int32_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::BFloat16, DTypeTag::Signed32, BF16T, int32_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::BFloat16, DTypeTag::Signed32, BF16T, int32_t,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::BFloat16, DTypeTag::Signed64, BF16T, int64_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::BFloat16, DTypeTag::Signed64, BF16T, int64_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::BFloat16, DTypeTag::Signed64, BF16T, int64_t,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float64, DTypeTag::Signed8, double, int8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float64, DTypeTag::Signed8, double, int8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float64, DTypeTag::Signed8, double, int8_t,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float64, DTypeTag::Signed16, double, int16_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float64, DTypeTag::Signed16, double, int16_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float64, DTypeTag::Signed16, double, int16_t,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float64, DTypeTag::Signed32, double, int32_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float64, DTypeTag::Signed32, double, int32_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float64, DTypeTag::Signed32, double, int32_t,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float64, DTypeTag::Signed64, double, int64_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float64, DTypeTag::Signed64, double, int64_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float64, DTypeTag::Signed64, double, int64_t,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float4E2M1fn, DTypeTag::UnSigned8, uint8_t,
                    uint8_t, CastKind::kUnpack>(const unsigned char *restrict,
                                                unsigned char *restrict, size_t,
                                                size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float4E2M1fn, DTypeTag::UnSigned8, uint8_t,
                    uint8_t, CastKind::kUnpack>(const unsigned char *restrict,
                                                unsigned char *restrict,
                                                CastStrided32Params,
                                                nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float4E2M1fn, DTypeTag::UnSigned8, uint8_t,
                         uint8_t, CastKind::kUnpack>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float4E2M1fn, DTypeTag::UnSigned16, uint8_t,
                    uint16_t, CastKind::kUnpack>(const unsigned char *restrict,
                                                 unsigned char *restrict,
                                                 size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float4E2M1fn, DTypeTag::UnSigned16, uint8_t,
                    uint16_t, CastKind::kUnpack>(const unsigned char *restrict,
                                                 unsigned char *restrict,
                                                 CastStrided32Params,
                                                 nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float4E2M1fn, DTypeTag::UnSigned16, uint8_t,
                         uint16_t, CastKind::kUnpack>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float4E2M1fn, DTypeTag::UnSigned32, uint8_t,
                    uint32_t, CastKind::kUnpack>(const unsigned char *restrict,
                                                 unsigned char *restrict,
                                                 size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float4E2M1fn, DTypeTag::UnSigned32, uint8_t,
                    uint32_t, CastKind::kUnpack>(const unsigned char *restrict,
                                                 unsigned char *restrict,
                                                 CastStrided32Params,
                                                 nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float4E2M1fn, DTypeTag::UnSigned32, uint8_t,
                         uint32_t, CastKind::kUnpack>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float4E2M1fn, DTypeTag::UnSigned64, uint8_t,
                    uint64_t, CastKind::kUnpack>(const unsigned char *restrict,
                                                 unsigned char *restrict,
                                                 size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float4E2M1fn, DTypeTag::UnSigned64, uint8_t,
                    uint64_t, CastKind::kUnpack>(const unsigned char *restrict,
                                                 unsigned char *restrict,
                                                 CastStrided32Params,
                                                 nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float4E2M1fn, DTypeTag::UnSigned64, uint8_t,
                         uint64_t, CastKind::kUnpack>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float8E4M3fn, DTypeTag::UnSigned8, uint8_t,
                    uint8_t, CastKind::kPlain>(const unsigned char *restrict,
                                               unsigned char *restrict, size_t,
                                               size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float8E4M3fn, DTypeTag::UnSigned8, uint8_t,
                    uint8_t, CastKind::kPlain>(const unsigned char *restrict,
                                               unsigned char *restrict,
                                               CastStrided32Params,
                                               nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float8E4M3fn, DTypeTag::UnSigned8, uint8_t,
                         uint8_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float8E4M3fn, DTypeTag::UnSigned16, uint8_t,
                    uint16_t, CastKind::kPlain>(const unsigned char *restrict,
                                                unsigned char *restrict, size_t,
                                                size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float8E4M3fn, DTypeTag::UnSigned16, uint8_t,
                    uint16_t, CastKind::kPlain>(const unsigned char *restrict,
                                                unsigned char *restrict,
                                                CastStrided32Params,
                                                nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float8E4M3fn, DTypeTag::UnSigned16, uint8_t,
                         uint16_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float8E4M3fn, DTypeTag::UnSigned32, uint8_t,
                    uint32_t, CastKind::kPlain>(const unsigned char *restrict,
                                                unsigned char *restrict, size_t,
                                                size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float8E4M3fn, DTypeTag::UnSigned32, uint8_t,
                    uint32_t, CastKind::kPlain>(const unsigned char *restrict,
                                                unsigned char *restrict,
                                                CastStrided32Params,
                                                nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float8E4M3fn, DTypeTag::UnSigned32, uint8_t,
                         uint32_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float8E4M3fn, DTypeTag::UnSigned64, uint8_t,
                    uint64_t, CastKind::kPlain>(const unsigned char *restrict,
                                                unsigned char *restrict, size_t,
                                                size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float8E4M3fn, DTypeTag::UnSigned64, uint8_t,
                    uint64_t, CastKind::kPlain>(const unsigned char *restrict,
                                                unsigned char *restrict,
                                                CastStrided32Params,
                                                nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float8E4M3fn, DTypeTag::UnSigned64, uint8_t,
                         uint64_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float8E5M2, DTypeTag::UnSigned8, uint8_t, uint8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float8E5M2, DTypeTag::UnSigned8, uint8_t, uint8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float8E5M2, DTypeTag::UnSigned8, uint8_t,
                         uint8_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float8E5M2, DTypeTag::UnSigned16, uint8_t,
                    uint16_t, CastKind::kPlain>(const unsigned char *restrict,
                                                unsigned char *restrict, size_t,
                                                size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float8E5M2, DTypeTag::UnSigned16, uint8_t,
                    uint16_t, CastKind::kPlain>(const unsigned char *restrict,
                                                unsigned char *restrict,
                                                CastStrided32Params,
                                                nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float8E5M2, DTypeTag::UnSigned16, uint8_t,
                         uint16_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float8E5M2, DTypeTag::UnSigned32, uint8_t,
                    uint32_t, CastKind::kPlain>(const unsigned char *restrict,
                                                unsigned char *restrict, size_t,
                                                size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float8E5M2, DTypeTag::UnSigned32, uint8_t,
                    uint32_t, CastKind::kPlain>(const unsigned char *restrict,
                                                unsigned char *restrict,
                                                CastStrided32Params,
                                                nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float8E5M2, DTypeTag::UnSigned32, uint8_t,
                         uint32_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float8E5M2, DTypeTag::UnSigned64, uint8_t,
                    uint64_t, CastKind::kPlain>(const unsigned char *restrict,
                                                unsigned char *restrict, size_t,
                                                size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float8E5M2, DTypeTag::UnSigned64, uint8_t,
                    uint64_t, CastKind::kPlain>(const unsigned char *restrict,
                                                unsigned char *restrict,
                                                CastStrided32Params,
                                                nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float8E5M2, DTypeTag::UnSigned64, uint8_t,
                         uint64_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float16, DTypeTag::UnSigned8, F16T, uint8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float16, DTypeTag::UnSigned8, F16T, uint8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float16, DTypeTag::UnSigned8, F16T, uint8_t,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float16, DTypeTag::UnSigned16, F16T, uint16_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float16, DTypeTag::UnSigned16, F16T, uint16_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float16, DTypeTag::UnSigned16, F16T,
                         uint16_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float16, DTypeTag::UnSigned32, F16T, uint32_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float16, DTypeTag::UnSigned32, F16T, uint32_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float16, DTypeTag::UnSigned32, F16T,
                         uint32_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float16, DTypeTag::UnSigned64, F16T, uint64_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float16, DTypeTag::UnSigned64, F16T, uint64_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float16, DTypeTag::UnSigned64, F16T,
                         uint64_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float32, DTypeTag::UnSigned8, float, uint8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float32, DTypeTag::UnSigned8, float, uint8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float32, DTypeTag::UnSigned8, float, uint8_t,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float32, DTypeTag::UnSigned16, float, uint16_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float32, DTypeTag::UnSigned16, float, uint16_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float32, DTypeTag::UnSigned16, float,
                         uint16_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float32, DTypeTag::UnSigned32, float, uint32_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float32, DTypeTag::UnSigned32, float, uint32_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float32, DTypeTag::UnSigned32, float,
                         uint32_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float32, DTypeTag::UnSigned64, float, uint64_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float32, DTypeTag::UnSigned64, float, uint64_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float32, DTypeTag::UnSigned64, float,
                         uint64_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::BFloat16, DTypeTag::UnSigned8, BF16T, uint8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::BFloat16, DTypeTag::UnSigned8, BF16T, uint8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::BFloat16, DTypeTag::UnSigned8, BF16T,
                         uint8_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::BFloat16, DTypeTag::UnSigned16, BF16T, uint16_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::BFloat16, DTypeTag::UnSigned16, BF16T, uint16_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::BFloat16, DTypeTag::UnSigned16, BF16T,
                         uint16_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::BFloat16, DTypeTag::UnSigned32, BF16T, uint32_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::BFloat16, DTypeTag::UnSigned32, BF16T, uint32_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::BFloat16, DTypeTag::UnSigned32, BF16T,
                         uint32_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::BFloat16, DTypeTag::UnSigned64, BF16T, uint64_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::BFloat16, DTypeTag::UnSigned64, BF16T, uint64_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::BFloat16, DTypeTag::UnSigned64, BF16T,
                         uint64_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float64, DTypeTag::UnSigned8, double, uint8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float64, DTypeTag::UnSigned8, double, uint8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float64, DTypeTag::UnSigned8, double,
                         uint8_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float64, DTypeTag::UnSigned16, double, uint16_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float64, DTypeTag::UnSigned16, double, uint16_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float64, DTypeTag::UnSigned16, double,
                         uint16_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float64, DTypeTag::UnSigned32, double, uint32_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float64, DTypeTag::UnSigned32, double, uint32_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float64, DTypeTag::UnSigned32, double,
                         uint32_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Float64, DTypeTag::UnSigned64, double, uint64_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Float64, DTypeTag::UnSigned64, double, uint64_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Float64, DTypeTag::UnSigned64, double,
                         uint64_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed8, DTypeTag::Float4E2M1fn, int8_t, uint8_t,
                    CastKind::kPack>(const unsigned char *restrict,
                                     unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed8, DTypeTag::Float4E2M1fn, int8_t, uint8_t,
                    CastKind::kPack>(const unsigned char *restrict,
                                     unsigned char *restrict,
                                     CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed8, DTypeTag::Float4E2M1fn, int8_t,
                         uint8_t, CastKind::kPack>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed8, DTypeTag::Float8E4M3fn, int8_t, uint8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed8, DTypeTag::Float8E4M3fn, int8_t, uint8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed8, DTypeTag::Float8E4M3fn, int8_t,
                         uint8_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed8, DTypeTag::Float8E5M2, int8_t, uint8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed8, DTypeTag::Float8E5M2, int8_t, uint8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed8, DTypeTag::Float8E5M2, int8_t,
                         uint8_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed8, DTypeTag::Float16, int8_t, F16T,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed8, DTypeTag::Float16, int8_t, F16T,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed8, DTypeTag::Float16, int8_t, F16T,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed8, DTypeTag::BFloat16, int8_t, BF16T,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed8, DTypeTag::BFloat16, int8_t, BF16T,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed8, DTypeTag::BFloat16, int8_t, BF16T,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed8, DTypeTag::Float32, int8_t, float,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed8, DTypeTag::Float32, int8_t, float,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed8, DTypeTag::Float32, int8_t, float,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed8, DTypeTag::Float64, int8_t, double,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed8, DTypeTag::Float64, int8_t, double,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed8, DTypeTag::Float64, int8_t, double,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed16, DTypeTag::Float4E2M1fn, int16_t,
                    uint8_t, CastKind::kPack>(const unsigned char *restrict,
                                              unsigned char *restrict, size_t,
                                              size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed16, DTypeTag::Float4E2M1fn, int16_t,
                    uint8_t, CastKind::kPack>(const unsigned char *restrict,
                                              unsigned char *restrict,
                                              CastStrided32Params,
                                              nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed16, DTypeTag::Float4E2M1fn, int16_t,
                         uint8_t, CastKind::kPack>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed16, DTypeTag::Float8E4M3fn, int16_t,
                    uint8_t, CastKind::kPlain>(const unsigned char *restrict,
                                               unsigned char *restrict, size_t,
                                               size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed16, DTypeTag::Float8E4M3fn, int16_t,
                    uint8_t, CastKind::kPlain>(const unsigned char *restrict,
                                               unsigned char *restrict,
                                               CastStrided32Params,
                                               nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed16, DTypeTag::Float8E4M3fn, int16_t,
                         uint8_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed16, DTypeTag::Float8E5M2, int16_t, uint8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed16, DTypeTag::Float8E5M2, int16_t, uint8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed16, DTypeTag::Float8E5M2, int16_t,
                         uint8_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed16, DTypeTag::Float16, int16_t, F16T,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed16, DTypeTag::Float16, int16_t, F16T,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed16, DTypeTag::Float16, int16_t, F16T,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed16, DTypeTag::BFloat16, int16_t, BF16T,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed16, DTypeTag::BFloat16, int16_t, BF16T,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed16, DTypeTag::BFloat16, int16_t, BF16T,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed16, DTypeTag::Float32, int16_t, float,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed16, DTypeTag::Float32, int16_t, float,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed16, DTypeTag::Float32, int16_t, float,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed16, DTypeTag::Float64, int16_t, double,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed16, DTypeTag::Float64, int16_t, double,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed16, DTypeTag::Float64, int16_t, double,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed32, DTypeTag::Float4E2M1fn, int32_t,
                    uint8_t, CastKind::kPack>(const unsigned char *restrict,
                                              unsigned char *restrict, size_t,
                                              size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed32, DTypeTag::Float4E2M1fn, int32_t,
                    uint8_t, CastKind::kPack>(const unsigned char *restrict,
                                              unsigned char *restrict,
                                              CastStrided32Params,
                                              nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed32, DTypeTag::Float4E2M1fn, int32_t,
                         uint8_t, CastKind::kPack>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed32, DTypeTag::Float8E4M3fn, int32_t,
                    uint8_t, CastKind::kPlain>(const unsigned char *restrict,
                                               unsigned char *restrict, size_t,
                                               size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed32, DTypeTag::Float8E4M3fn, int32_t,
                    uint8_t, CastKind::kPlain>(const unsigned char *restrict,
                                               unsigned char *restrict,
                                               CastStrided32Params,
                                               nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed32, DTypeTag::Float8E4M3fn, int32_t,
                         uint8_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed32, DTypeTag::Float8E5M2, int32_t, uint8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed32, DTypeTag::Float8E5M2, int32_t, uint8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed32, DTypeTag::Float8E5M2, int32_t,
                         uint8_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed32, DTypeTag::Float16, int32_t, F16T,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed32, DTypeTag::Float16, int32_t, F16T,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed32, DTypeTag::Float16, int32_t, F16T,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed32, DTypeTag::BFloat16, int32_t, BF16T,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed32, DTypeTag::BFloat16, int32_t, BF16T,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed32, DTypeTag::BFloat16, int32_t, BF16T,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed32, DTypeTag::Float32, int32_t, float,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed32, DTypeTag::Float32, int32_t, float,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed32, DTypeTag::Float32, int32_t, float,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed32, DTypeTag::Float64, int32_t, double,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed32, DTypeTag::Float64, int32_t, double,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed32, DTypeTag::Float64, int32_t, double,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed64, DTypeTag::Float4E2M1fn, int64_t,
                    uint8_t, CastKind::kPack>(const unsigned char *restrict,
                                              unsigned char *restrict, size_t,
                                              size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed64, DTypeTag::Float4E2M1fn, int64_t,
                    uint8_t, CastKind::kPack>(const unsigned char *restrict,
                                              unsigned char *restrict,
                                              CastStrided32Params,
                                              nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed64, DTypeTag::Float4E2M1fn, int64_t,
                         uint8_t, CastKind::kPack>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed64, DTypeTag::Float8E4M3fn, int64_t,
                    uint8_t, CastKind::kPlain>(const unsigned char *restrict,
                                               unsigned char *restrict, size_t,
                                               size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed64, DTypeTag::Float8E4M3fn, int64_t,
                    uint8_t, CastKind::kPlain>(const unsigned char *restrict,
                                               unsigned char *restrict,
                                               CastStrided32Params,
                                               nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed64, DTypeTag::Float8E4M3fn, int64_t,
                         uint8_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed64, DTypeTag::Float8E5M2, int64_t, uint8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed64, DTypeTag::Float8E5M2, int64_t, uint8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed64, DTypeTag::Float8E5M2, int64_t,
                         uint8_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed64, DTypeTag::Float16, int64_t, F16T,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed64, DTypeTag::Float16, int64_t, F16T,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed64, DTypeTag::Float16, int64_t, F16T,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed64, DTypeTag::BFloat16, int64_t, BF16T,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed64, DTypeTag::BFloat16, int64_t, BF16T,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed64, DTypeTag::BFloat16, int64_t, BF16T,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed64, DTypeTag::Float32, int64_t, float,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed64, DTypeTag::Float32, int64_t, float,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed64, DTypeTag::Float32, int64_t, float,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed64, DTypeTag::Float64, int64_t, double,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed64, DTypeTag::Float64, int64_t, double,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed64, DTypeTag::Float64, int64_t, double,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed8, DTypeTag::Signed16, int8_t, int16_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed8, DTypeTag::Signed16, int8_t, int16_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed8, DTypeTag::Signed16, int8_t, int16_t,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed8, DTypeTag::Signed32, int8_t, int32_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed8, DTypeTag::Signed32, int8_t, int32_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed8, DTypeTag::Signed32, int8_t, int32_t,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed8, DTypeTag::Signed64, int8_t, int64_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed8, DTypeTag::Signed64, int8_t, int64_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed8, DTypeTag::Signed64, int8_t, int64_t,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed16, DTypeTag::Signed8, int16_t, int8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed16, DTypeTag::Signed8, int16_t, int8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed16, DTypeTag::Signed8, int16_t, int8_t,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed16, DTypeTag::Signed32, int16_t, int32_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed16, DTypeTag::Signed32, int16_t, int32_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed16, DTypeTag::Signed32, int16_t,
                         int32_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed16, DTypeTag::Signed64, int16_t, int64_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed16, DTypeTag::Signed64, int16_t, int64_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed16, DTypeTag::Signed64, int16_t,
                         int64_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed32, DTypeTag::Signed8, int32_t, int8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed32, DTypeTag::Signed8, int32_t, int8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed32, DTypeTag::Signed8, int32_t, int8_t,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed32, DTypeTag::Signed16, int32_t, int16_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed32, DTypeTag::Signed16, int32_t, int16_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed32, DTypeTag::Signed16, int32_t,
                         int16_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed32, DTypeTag::Signed64, int32_t, int64_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed32, DTypeTag::Signed64, int32_t, int64_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed32, DTypeTag::Signed64, int32_t,
                         int64_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed64, DTypeTag::Signed8, int64_t, int8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed64, DTypeTag::Signed8, int64_t, int8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed64, DTypeTag::Signed8, int64_t, int8_t,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed64, DTypeTag::Signed16, int64_t, int16_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed64, DTypeTag::Signed16, int64_t, int16_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed64, DTypeTag::Signed16, int64_t,
                         int16_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed64, DTypeTag::Signed32, int64_t, int32_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed64, DTypeTag::Signed32, int64_t, int32_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed64, DTypeTag::Signed32, int64_t,
                         int32_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed8, DTypeTag::UnSigned8, int8_t, uint8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed8, DTypeTag::UnSigned8, int8_t, uint8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed8, DTypeTag::UnSigned8, int8_t,
                         uint8_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed8, DTypeTag::UnSigned16, int8_t, uint16_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed8, DTypeTag::UnSigned16, int8_t, uint16_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed8, DTypeTag::UnSigned16, int8_t,
                         uint16_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed8, DTypeTag::UnSigned32, int8_t, uint32_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed8, DTypeTag::UnSigned32, int8_t, uint32_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed8, DTypeTag::UnSigned32, int8_t,
                         uint32_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed8, DTypeTag::UnSigned64, int8_t, uint64_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed8, DTypeTag::UnSigned64, int8_t, uint64_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed8, DTypeTag::UnSigned64, int8_t,
                         uint64_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed16, DTypeTag::UnSigned8, int16_t, uint8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed16, DTypeTag::UnSigned8, int16_t, uint8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed16, DTypeTag::UnSigned8, int16_t,
                         uint8_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed16, DTypeTag::UnSigned16, int16_t, uint16_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed16, DTypeTag::UnSigned16, int16_t, uint16_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed16, DTypeTag::UnSigned16, int16_t,
                         uint16_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed16, DTypeTag::UnSigned32, int16_t, uint32_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed16, DTypeTag::UnSigned32, int16_t, uint32_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed16, DTypeTag::UnSigned32, int16_t,
                         uint32_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed16, DTypeTag::UnSigned64, int16_t, uint64_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed16, DTypeTag::UnSigned64, int16_t, uint64_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed16, DTypeTag::UnSigned64, int16_t,
                         uint64_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed32, DTypeTag::UnSigned8, int32_t, uint8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed32, DTypeTag::UnSigned8, int32_t, uint8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed32, DTypeTag::UnSigned8, int32_t,
                         uint8_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed32, DTypeTag::UnSigned16, int32_t, uint16_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed32, DTypeTag::UnSigned16, int32_t, uint16_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed32, DTypeTag::UnSigned16, int32_t,
                         uint16_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed32, DTypeTag::UnSigned32, int32_t, uint32_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed32, DTypeTag::UnSigned32, int32_t, uint32_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed32, DTypeTag::UnSigned32, int32_t,
                         uint32_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed32, DTypeTag::UnSigned64, int32_t, uint64_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed32, DTypeTag::UnSigned64, int32_t, uint64_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed32, DTypeTag::UnSigned64, int32_t,
                         uint64_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed64, DTypeTag::UnSigned8, int64_t, uint8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed64, DTypeTag::UnSigned8, int64_t, uint8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed64, DTypeTag::UnSigned8, int64_t,
                         uint8_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed64, DTypeTag::UnSigned16, int64_t, uint16_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed64, DTypeTag::UnSigned16, int64_t, uint16_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed64, DTypeTag::UnSigned16, int64_t,
                         uint16_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed64, DTypeTag::UnSigned32, int64_t, uint32_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed64, DTypeTag::UnSigned32, int64_t, uint32_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed64, DTypeTag::UnSigned32, int64_t,
                         uint32_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::Signed64, DTypeTag::UnSigned64, int64_t, uint64_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::Signed64, DTypeTag::UnSigned64, int64_t, uint64_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::Signed64, DTypeTag::UnSigned64, int64_t,
                         uint64_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned8, DTypeTag::Float4E2M1fn, uint8_t,
                    uint8_t, CastKind::kPack>(const unsigned char *restrict,
                                              unsigned char *restrict, size_t,
                                              size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned8, DTypeTag::Float4E2M1fn, uint8_t,
                    uint8_t, CastKind::kPack>(const unsigned char *restrict,
                                              unsigned char *restrict,
                                              CastStrided32Params,
                                              nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned8, DTypeTag::Float4E2M1fn, uint8_t,
                         uint8_t, CastKind::kPack>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned8, DTypeTag::Float8E4M3fn, uint8_t,
                    uint8_t, CastKind::kPlain>(const unsigned char *restrict,
                                               unsigned char *restrict, size_t,
                                               size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned8, DTypeTag::Float8E4M3fn, uint8_t,
                    uint8_t, CastKind::kPlain>(const unsigned char *restrict,
                                               unsigned char *restrict,
                                               CastStrided32Params,
                                               nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned8, DTypeTag::Float8E4M3fn, uint8_t,
                         uint8_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned8, DTypeTag::Float8E5M2, uint8_t, uint8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned8, DTypeTag::Float8E5M2, uint8_t, uint8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned8, DTypeTag::Float8E5M2, uint8_t,
                         uint8_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned8, DTypeTag::Float16, uint8_t, F16T,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned8, DTypeTag::Float16, uint8_t, F16T,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned8, DTypeTag::Float16, uint8_t, F16T,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned8, DTypeTag::BFloat16, uint8_t, BF16T,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned8, DTypeTag::BFloat16, uint8_t, BF16T,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned8, DTypeTag::BFloat16, uint8_t,
                         BF16T, CastKind::kPlain>(const unsigned char *restrict,
                                                  unsigned char *restrict,
                                                  CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned8, DTypeTag::Float32, uint8_t, float,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned8, DTypeTag::Float32, uint8_t, float,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned8, DTypeTag::Float32, uint8_t, float,
                         CastKind::kPlain>(const unsigned char *restrict,
                                           unsigned char *restrict,
                                           CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned8, DTypeTag::Float64, uint8_t, double,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned8, DTypeTag::Float64, uint8_t, double,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned8, DTypeTag::Float64, uint8_t,
                         double, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned16, DTypeTag::Float4E2M1fn, uint16_t,
                    uint8_t, CastKind::kPack>(const unsigned char *restrict,
                                              unsigned char *restrict, size_t,
                                              size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned16, DTypeTag::Float4E2M1fn, uint16_t,
                    uint8_t, CastKind::kPack>(const unsigned char *restrict,
                                              unsigned char *restrict,
                                              CastStrided32Params,
                                              nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned16, DTypeTag::Float4E2M1fn, uint16_t,
                         uint8_t, CastKind::kPack>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned16, DTypeTag::Float8E4M3fn, uint16_t,
                    uint8_t, CastKind::kPlain>(const unsigned char *restrict,
                                               unsigned char *restrict, size_t,
                                               size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned16, DTypeTag::Float8E4M3fn, uint16_t,
                    uint8_t, CastKind::kPlain>(const unsigned char *restrict,
                                               unsigned char *restrict,
                                               CastStrided32Params,
                                               nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned16, DTypeTag::Float8E4M3fn, uint16_t,
                         uint8_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned16, DTypeTag::Float8E5M2, uint16_t,
                    uint8_t, CastKind::kPlain>(const unsigned char *restrict,
                                               unsigned char *restrict, size_t,
                                               size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned16, DTypeTag::Float8E5M2, uint16_t,
                    uint8_t, CastKind::kPlain>(const unsigned char *restrict,
                                               unsigned char *restrict,
                                               CastStrided32Params,
                                               nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned16, DTypeTag::Float8E5M2, uint16_t,
                         uint8_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned16, DTypeTag::Float16, uint16_t, F16T,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned16, DTypeTag::Float16, uint16_t, F16T,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned16, DTypeTag::Float16, uint16_t,
                         F16T, CastKind::kPlain>(const unsigned char *restrict,
                                                 unsigned char *restrict,
                                                 CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned16, DTypeTag::BFloat16, uint16_t, BF16T,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned16, DTypeTag::BFloat16, uint16_t, BF16T,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned16, DTypeTag::BFloat16, uint16_t,
                         BF16T, CastKind::kPlain>(const unsigned char *restrict,
                                                  unsigned char *restrict,
                                                  CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned16, DTypeTag::Float32, uint16_t, float,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned16, DTypeTag::Float32, uint16_t, float,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned16, DTypeTag::Float32, uint16_t,
                         float, CastKind::kPlain>(const unsigned char *restrict,
                                                  unsigned char *restrict,
                                                  CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned16, DTypeTag::Float64, uint16_t, double,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned16, DTypeTag::Float64, uint16_t, double,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned16, DTypeTag::Float64, uint16_t,
                         double, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned32, DTypeTag::Float4E2M1fn, uint32_t,
                    uint8_t, CastKind::kPack>(const unsigned char *restrict,
                                              unsigned char *restrict, size_t,
                                              size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned32, DTypeTag::Float4E2M1fn, uint32_t,
                    uint8_t, CastKind::kPack>(const unsigned char *restrict,
                                              unsigned char *restrict,
                                              CastStrided32Params,
                                              nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned32, DTypeTag::Float4E2M1fn, uint32_t,
                         uint8_t, CastKind::kPack>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned32, DTypeTag::Float8E4M3fn, uint32_t,
                    uint8_t, CastKind::kPlain>(const unsigned char *restrict,
                                               unsigned char *restrict, size_t,
                                               size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned32, DTypeTag::Float8E4M3fn, uint32_t,
                    uint8_t, CastKind::kPlain>(const unsigned char *restrict,
                                               unsigned char *restrict,
                                               CastStrided32Params,
                                               nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned32, DTypeTag::Float8E4M3fn, uint32_t,
                         uint8_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned32, DTypeTag::Float8E5M2, uint32_t,
                    uint8_t, CastKind::kPlain>(const unsigned char *restrict,
                                               unsigned char *restrict, size_t,
                                               size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned32, DTypeTag::Float8E5M2, uint32_t,
                    uint8_t, CastKind::kPlain>(const unsigned char *restrict,
                                               unsigned char *restrict,
                                               CastStrided32Params,
                                               nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned32, DTypeTag::Float8E5M2, uint32_t,
                         uint8_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned32, DTypeTag::Float16, uint32_t, F16T,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned32, DTypeTag::Float16, uint32_t, F16T,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned32, DTypeTag::Float16, uint32_t,
                         F16T, CastKind::kPlain>(const unsigned char *restrict,
                                                 unsigned char *restrict,
                                                 CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned32, DTypeTag::BFloat16, uint32_t, BF16T,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned32, DTypeTag::BFloat16, uint32_t, BF16T,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned32, DTypeTag::BFloat16, uint32_t,
                         BF16T, CastKind::kPlain>(const unsigned char *restrict,
                                                  unsigned char *restrict,
                                                  CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned32, DTypeTag::Float32, uint32_t, float,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned32, DTypeTag::Float32, uint32_t, float,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned32, DTypeTag::Float32, uint32_t,
                         float, CastKind::kPlain>(const unsigned char *restrict,
                                                  unsigned char *restrict,
                                                  CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned32, DTypeTag::Float64, uint32_t, double,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned32, DTypeTag::Float64, uint32_t, double,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned32, DTypeTag::Float64, uint32_t,
                         double, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned64, DTypeTag::Float4E2M1fn, uint64_t,
                    uint8_t, CastKind::kPack>(const unsigned char *restrict,
                                              unsigned char *restrict, size_t,
                                              size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned64, DTypeTag::Float4E2M1fn, uint64_t,
                    uint8_t, CastKind::kPack>(const unsigned char *restrict,
                                              unsigned char *restrict,
                                              CastStrided32Params,
                                              nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned64, DTypeTag::Float4E2M1fn, uint64_t,
                         uint8_t, CastKind::kPack>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned64, DTypeTag::Float8E4M3fn, uint64_t,
                    uint8_t, CastKind::kPlain>(const unsigned char *restrict,
                                               unsigned char *restrict, size_t,
                                               size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned64, DTypeTag::Float8E4M3fn, uint64_t,
                    uint8_t, CastKind::kPlain>(const unsigned char *restrict,
                                               unsigned char *restrict,
                                               CastStrided32Params,
                                               nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned64, DTypeTag::Float8E4M3fn, uint64_t,
                         uint8_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned64, DTypeTag::Float8E5M2, uint64_t,
                    uint8_t, CastKind::kPlain>(const unsigned char *restrict,
                                               unsigned char *restrict, size_t,
                                               size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned64, DTypeTag::Float8E5M2, uint64_t,
                    uint8_t, CastKind::kPlain>(const unsigned char *restrict,
                                               unsigned char *restrict,
                                               CastStrided32Params,
                                               nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned64, DTypeTag::Float8E5M2, uint64_t,
                         uint8_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned64, DTypeTag::Float16, uint64_t, F16T,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned64, DTypeTag::Float16, uint64_t, F16T,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned64, DTypeTag::Float16, uint64_t,
                         F16T, CastKind::kPlain>(const unsigned char *restrict,
                                                 unsigned char *restrict,
                                                 CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned64, DTypeTag::BFloat16, uint64_t, BF16T,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned64, DTypeTag::BFloat16, uint64_t, BF16T,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned64, DTypeTag::BFloat16, uint64_t,
                         BF16T, CastKind::kPlain>(const unsigned char *restrict,
                                                  unsigned char *restrict,
                                                  CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned64, DTypeTag::Float32, uint64_t, float,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned64, DTypeTag::Float32, uint64_t, float,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned64, DTypeTag::Float32, uint64_t,
                         float, CastKind::kPlain>(const unsigned char *restrict,
                                                  unsigned char *restrict,
                                                  CollapsedView, size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned64, DTypeTag::Float64, uint64_t, double,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned64, DTypeTag::Float64, uint64_t, double,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned64, DTypeTag::Float64, uint64_t,
                         double, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned8, DTypeTag::Signed8, uint8_t, int8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned8, DTypeTag::Signed8, uint8_t, int8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned8, DTypeTag::Signed8, uint8_t,
                         int8_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned8, DTypeTag::Signed16, uint8_t, int16_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned8, DTypeTag::Signed16, uint8_t, int16_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned8, DTypeTag::Signed16, uint8_t,
                         int16_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned8, DTypeTag::Signed32, uint8_t, int32_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned8, DTypeTag::Signed32, uint8_t, int32_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned8, DTypeTag::Signed32, uint8_t,
                         int32_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned8, DTypeTag::Signed64, uint8_t, int64_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned8, DTypeTag::Signed64, uint8_t, int64_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned8, DTypeTag::Signed64, uint8_t,
                         int64_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned16, DTypeTag::Signed8, uint16_t, int8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned16, DTypeTag::Signed8, uint16_t, int8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned16, DTypeTag::Signed8, uint16_t,
                         int8_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned16, DTypeTag::Signed16, uint16_t, int16_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned16, DTypeTag::Signed16, uint16_t, int16_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned16, DTypeTag::Signed16, uint16_t,
                         int16_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned16, DTypeTag::Signed32, uint16_t, int32_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned16, DTypeTag::Signed32, uint16_t, int32_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned16, DTypeTag::Signed32, uint16_t,
                         int32_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned16, DTypeTag::Signed64, uint16_t, int64_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned16, DTypeTag::Signed64, uint16_t, int64_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned16, DTypeTag::Signed64, uint16_t,
                         int64_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned32, DTypeTag::Signed8, uint32_t, int8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned32, DTypeTag::Signed8, uint32_t, int8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned32, DTypeTag::Signed8, uint32_t,
                         int8_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned32, DTypeTag::Signed16, uint32_t, int16_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned32, DTypeTag::Signed16, uint32_t, int16_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned32, DTypeTag::Signed16, uint32_t,
                         int16_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned32, DTypeTag::Signed32, uint32_t, int32_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned32, DTypeTag::Signed32, uint32_t, int32_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned32, DTypeTag::Signed32, uint32_t,
                         int32_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned32, DTypeTag::Signed64, uint32_t, int64_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned32, DTypeTag::Signed64, uint32_t, int64_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned32, DTypeTag::Signed64, uint32_t,
                         int64_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned64, DTypeTag::Signed8, uint64_t, int8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned64, DTypeTag::Signed8, uint64_t, int8_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned64, DTypeTag::Signed8, uint64_t,
                         int8_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned64, DTypeTag::Signed16, uint64_t, int16_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned64, DTypeTag::Signed16, uint64_t, int16_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned64, DTypeTag::Signed16, uint64_t,
                         int16_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned64, DTypeTag::Signed32, uint64_t, int32_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned64, DTypeTag::Signed32, uint64_t, int32_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned64, DTypeTag::Signed32, uint64_t,
                         int32_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned64, DTypeTag::Signed64, uint64_t, int64_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict, size_t, size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned64, DTypeTag::Signed64, uint64_t, int64_t,
                    CastKind::kPlain>(const unsigned char *restrict,
                                      unsigned char *restrict,
                                      CastStrided32Params, nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned64, DTypeTag::Signed64, uint64_t,
                         int64_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned8, DTypeTag::UnSigned16, uint8_t,
                    uint16_t, CastKind::kPlain>(const unsigned char *restrict,
                                                unsigned char *restrict, size_t,
                                                size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned8, DTypeTag::UnSigned16, uint8_t,
                    uint16_t, CastKind::kPlain>(const unsigned char *restrict,
                                                unsigned char *restrict,
                                                CastStrided32Params,
                                                nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned8, DTypeTag::UnSigned16, uint8_t,
                         uint16_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned8, DTypeTag::UnSigned32, uint8_t,
                    uint32_t, CastKind::kPlain>(const unsigned char *restrict,
                                                unsigned char *restrict, size_t,
                                                size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned8, DTypeTag::UnSigned32, uint8_t,
                    uint32_t, CastKind::kPlain>(const unsigned char *restrict,
                                                unsigned char *restrict,
                                                CastStrided32Params,
                                                nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned8, DTypeTag::UnSigned32, uint8_t,
                         uint32_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned8, DTypeTag::UnSigned64, uint8_t,
                    uint64_t, CastKind::kPlain>(const unsigned char *restrict,
                                                unsigned char *restrict, size_t,
                                                size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned8, DTypeTag::UnSigned64, uint8_t,
                    uint64_t, CastKind::kPlain>(const unsigned char *restrict,
                                                unsigned char *restrict,
                                                CastStrided32Params,
                                                nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned8, DTypeTag::UnSigned64, uint8_t,
                         uint64_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned16, DTypeTag::UnSigned8, uint16_t,
                    uint8_t, CastKind::kPlain>(const unsigned char *restrict,
                                               unsigned char *restrict, size_t,
                                               size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned16, DTypeTag::UnSigned8, uint16_t,
                    uint8_t, CastKind::kPlain>(const unsigned char *restrict,
                                               unsigned char *restrict,
                                               CastStrided32Params,
                                               nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned16, DTypeTag::UnSigned8, uint16_t,
                         uint8_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned16, DTypeTag::UnSigned32, uint16_t,
                    uint32_t, CastKind::kPlain>(const unsigned char *restrict,
                                                unsigned char *restrict, size_t,
                                                size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned16, DTypeTag::UnSigned32, uint16_t,
                    uint32_t, CastKind::kPlain>(const unsigned char *restrict,
                                                unsigned char *restrict,
                                                CastStrided32Params,
                                                nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned16, DTypeTag::UnSigned32, uint16_t,
                         uint32_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned16, DTypeTag::UnSigned64, uint16_t,
                    uint64_t, CastKind::kPlain>(const unsigned char *restrict,
                                                unsigned char *restrict, size_t,
                                                size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned16, DTypeTag::UnSigned64, uint16_t,
                    uint64_t, CastKind::kPlain>(const unsigned char *restrict,
                                                unsigned char *restrict,
                                                CastStrided32Params,
                                                nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned16, DTypeTag::UnSigned64, uint16_t,
                         uint64_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned32, DTypeTag::UnSigned8, uint32_t,
                    uint8_t, CastKind::kPlain>(const unsigned char *restrict,
                                               unsigned char *restrict, size_t,
                                               size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned32, DTypeTag::UnSigned8, uint32_t,
                    uint8_t, CastKind::kPlain>(const unsigned char *restrict,
                                               unsigned char *restrict,
                                               CastStrided32Params,
                                               nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned32, DTypeTag::UnSigned8, uint32_t,
                         uint8_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned32, DTypeTag::UnSigned16, uint32_t,
                    uint16_t, CastKind::kPlain>(const unsigned char *restrict,
                                                unsigned char *restrict, size_t,
                                                size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned32, DTypeTag::UnSigned16, uint32_t,
                    uint16_t, CastKind::kPlain>(const unsigned char *restrict,
                                                unsigned char *restrict,
                                                CastStrided32Params,
                                                nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned32, DTypeTag::UnSigned16, uint32_t,
                         uint16_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned32, DTypeTag::UnSigned64, uint32_t,
                    uint64_t, CastKind::kPlain>(const unsigned char *restrict,
                                                unsigned char *restrict, size_t,
                                                size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned32, DTypeTag::UnSigned64, uint32_t,
                    uint64_t, CastKind::kPlain>(const unsigned char *restrict,
                                                unsigned char *restrict,
                                                CastStrided32Params,
                                                nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned32, DTypeTag::UnSigned64, uint32_t,
                         uint64_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned64, DTypeTag::UnSigned8, uint64_t,
                    uint8_t, CastKind::kPlain>(const unsigned char *restrict,
                                               unsigned char *restrict, size_t,
                                               size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned64, DTypeTag::UnSigned8, uint64_t,
                    uint8_t, CastKind::kPlain>(const unsigned char *restrict,
                                               unsigned char *restrict,
                                               CastStrided32Params,
                                               nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned64, DTypeTag::UnSigned8, uint64_t,
                         uint8_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned64, DTypeTag::UnSigned16, uint64_t,
                    uint16_t, CastKind::kPlain>(const unsigned char *restrict,
                                                unsigned char *restrict, size_t,
                                                size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned64, DTypeTag::UnSigned16, uint64_t,
                    uint16_t, CastKind::kPlain>(const unsigned char *restrict,
                                                unsigned char *restrict,
                                                CastStrided32Params,
                                                nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned64, DTypeTag::UnSigned16, uint64_t,
                         uint16_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);
template __global__ void
castStrided1DKernel<DTypeTag::UnSigned64, DTypeTag::UnSigned32, uint64_t,
                    uint32_t, CastKind::kPlain>(const unsigned char *restrict,
                                                unsigned char *restrict, size_t,
                                                size_t);
template __global__ void
castStrided32Kernel<DTypeTag::UnSigned64, DTypeTag::UnSigned32, uint64_t,
                    uint32_t, CastKind::kPlain>(const unsigned char *restrict,
                                                unsigned char *restrict,
                                                CastStrided32Params,
                                                nm::DivMagicSet);
template __global__ void
castStridedGenericKernel<DTypeTag::UnSigned64, DTypeTag::UnSigned32, uint64_t,
                         uint32_t, CastKind::kPlain>(
    const unsigned char *restrict, unsigned char *restrict, CollapsedView,
    size_t);

#ifndef __CUDA_ARCH__

/// @brief Backend launcher stored in the dense cast dispatch table.
using Launcher = novaStatus_t (*)(const Tensor *restrict, Tensor *restrict,
                                  cudaStream_t);

/**
 * @brief Queries compiled facts of one concrete cast kernel.
 *
 * @param[in] fn  Device function pointer to query.
 * @return Compiled register, shared-memory and thread-limit facts.
 */
inline hk::KernelAttrs queryKernelAttrs(const void *fn) {
  hk::KernelAttrs attrs{};
  cudaFuncAttributes query{};
  if (cudaFuncGetAttributes(&query, fn) == cudaSuccess) {
    attrs.regsPerThread = static_cast<uint32_t>(query.numRegs);
    attrs.staticSmemBytes = query.sharedSizeBytes;
    attrs.maxThreadsPerBlockKernel =
        static_cast<uint32_t>(query.maxThreadsPerBlock);
  }
  return attrs;
}

/// @brief One persistent per-pair kernel-attribute cache slot.
struct KernelAttrSlot {
  hk::KernelAttrs attrs{}; ///< Cached compiled facts.
  int32_t device = -1;     ///< Ordinal the facts were queried on.
  bool ready = false;      ///< True after the first successful query.
};

/**
 * @brief Resolves the active GPU ordinal with the historical zero fallback.
 *
 * @return Active GPU ordinal, or @c 0 when none is selected.
 */
inline int32_t activeCastDevice() {
  const int32_t device = get_device_id();
  return device >= 0 ? device : 0;
}

/**
 * @brief Returns cached kernel attributes, refreshing when @p slot is stale.
 *
 * @param[in]     fn      Device function pointer to query on refresh.
 * @param[in,out] slot    Per-thread cache slot.
 * @param[in]     device  Active GPU ordinal the attributes apply to.
 * @return Cached or refreshed kernel attributes.
 */
inline hk::KernelAttrs cachedKernelAttrs(const void *fn, KernelAttrSlot &slot,
                                         int32_t device) {
  if (!slot.ready || slot.device != device) {
    slot.attrs = queryKernelAttrs(fn);
    slot.device = device;
    slot.ready = true;
  }
  return slot.attrs;
}

/**
 * @brief Maps the pending CUDA launch error into a cast status.
 *
 * @return @ref novaSuccess when no launch error is pending, otherwise
 *         @ref novaKernelLaunchError with the runtime message.
 */
inline novaStatus_t checkCastLaunch() {
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    return error(novaKernelLaunchError, cudaGetErrorString(err));
  }
  return ok();
}

/**
 * @brief Collapses the source layout and drops non-contributing size-one dims.
 *
 * @param[in] src  Source tensor whose layout is inspected.
 * @return Collapsed source layout without size-one dimensions.
 */
inline CollapsedView activeCastLayout(const Tensor *src) {
  const CollapsedView raw = collapse(src);
  CollapsedView view{};
  for (size_t i = 0U; i < raw.ndims; ++i) {
    if (raw.shape[i] == 1U) {
      continue;
    }
    view.shape[view.ndims] = raw.shape[i];
    view.strides[view.ndims] = raw.strides[i];
    view.ndims += 1U;
  }
  return view;
}

/**
 * @brief Per-pair launcher for a dense source.
 *
 * @tparam S   Source dtype tag.
 * @tparam D   Destination dtype tag.
 * @tparam ST  Source storage type.
 * @tparam DT  Destination storage type.
 * @tparam K   Kernel shape of the pair.
 * @param[in]  src      Dense source tensor.
 * @param[out] dst      Dense destination tensor.
 * @param[in]  stream   CUDA stream receiving the launch.
 * @return @ref novaSuccess or the launch failure status.
 */
template <DTypeTag S, DTypeTag D, typename ST, typename DT, CastKind K>
novaStatus_t launchCast(const Tensor *restrict src, Tensor *restrict dst,
                        cudaStream_t stream) {
  size_t n = 0U;
  if constexpr (K == CastKind::kPlain || K == CastKind::kUnpack) {
    n = src->size;
  } else {
    n = dst->size;
  }

  const int32_t device = activeCastDevice();
  novaStatus_t status{};
  auto properties = getCudaDeviceProperties(device, &status);
  if (status.err != novaSuccess) {
    return status;
  }
  hk::ElementWiseParams hp{};
  hp.device = hk::capsFromDetected(properties);
  if constexpr (K == CastKind::kPlain) {
    hp.numElements = static_cast<uint64_t>(n);
    hp.packedElemsPerUnit = 1U;
  } else {
    hp.numElements = static_cast<uint64_t>(n * 2U);
    hp.packedElemsPerUnit = 2U;
  }
  hp.inputItemSize = static_cast<uint32_t>(src->item_size);
  hp.outputItemSize = static_cast<uint32_t>(dst->item_size);
  hp.inputAlignBytes = hk::pointerAlign(src->data.data + src->offset);
  hp.outputAlignBytes = hk::pointerAlign(dst->data.data);
  hp.inputContiguous = true;
  hp.outputContiguous = true;
  hp.numInputs = 1U;
  hp.arithmeticIntensity = 0.0F;
  hp.reuseAfter = false;
  const void *kernelPtr = nullptr;
  if constexpr (K == CastKind::kPlain) {
    kernelPtr = reinterpret_cast<const void *>(&castPlainKernel<S, D, ST, DT>);
  } else if constexpr (K == CastKind::kUnpack) {
    kernelPtr = reinterpret_cast<const void *>(&castUnpackKernel<D, DT>);
  } else {
    kernelPtr = reinterpret_cast<const void *>(&castPackKernel<S, ST>);
  }
  thread_local KernelAttrSlot attrSlot;
  hp.kernel = cachedKernelAttrs(kernelPtr, attrSlot, device);
  thread_local hk::FullConfigCache cache;
  const hk::LaunchConfig cfg = hk::resolveLaunchConfig(hp, &cache);

  const dim3 threads(cfg.threads.x, cfg.threads.y, cfg.threads.z);
  const dim3 grid(cfg.blocks.x, cfg.blocks.y, cfg.blocks.z);

  const auto *s = reinterpret_cast<const ST *>(src->data.data + src->offset);
  auto *d = reinterpret_cast<DT *>(dst->data.data);
  if constexpr (K == CastKind::kPlain) {
    castPlainKernel<S, D, ST, DT><<<grid, threads, 0, stream>>>(s, d, n);
  } else if constexpr (K == CastKind::kUnpack) {
    castUnpackKernel<D, DT><<<grid, threads, 0, stream>>>(s, d, n);
  } else {
    castPackKernel<S, ST><<<grid, threads, 0, stream>>>(s, d, n);
  }
  return checkCastLaunch();
}

/**
 * @brief Per-pair launcher for a strided source.
 *
 * @tparam S   Source dtype tag.
 * @tparam D   Destination dtype tag.
 * @tparam ST  Source storage type.
 * @tparam DT  Destination storage type.
 * @tparam K   Kernel shape of the pair.
 * @param[in]  src      Source tensor with arbitrary layout.
 * @param[out] dst      Dense destination tensor.
 * @param[in]  stream   CUDA stream receiving the launch.
 * @return @ref novaSuccess or the launch failure status.
 */
template <DTypeTag S, DTypeTag D, typename ST, typename DT, CastKind K>
novaStatus_t launchStridedCast(const Tensor *restrict src, Tensor *restrict dst,
                               cudaStream_t stream) {
  const CollapsedView view = activeCastLayout(src);
  const size_t count = (K == CastKind::kPack) ? dst->size : src->size;
  const unsigned char *srcBase = src->data.data + src->offset;
  unsigned char *dstBase = dst->data.data;

  const int32_t device = activeCastDevice();
  novaStatus_t status{};
  auto properties = getCudaDeviceProperties(device, &status);
  if (status.err != novaSuccess) {
    return status;
  }
  hk::ElementWiseParams hp{};
  hp.device = hk::capsFromDetected(properties);
  hp.numElements = static_cast<uint64_t>(count);
  hp.packedElemsPerUnit = (K == CastKind::kPlain) ? 1U : 2U;
  hp.inputItemSize = static_cast<uint32_t>(src->item_size);
  hp.outputItemSize = static_cast<uint32_t>(dst->item_size);
  hp.inputAlignBytes = hk::pointerAlign(srcBase);
  hp.outputAlignBytes = hk::pointerAlign(dstBase);
  hp.inputContiguous = false;
  hp.outputContiguous = true;
  hp.numInputs = 1U;
  hp.arithmeticIntensity = 0.0F;
  hp.reuseAfter = false;
  thread_local hk::FullConfigCache cache;

  if (view.ndims == 1U) {
    thread_local KernelAttrSlot slot1d;
    hk::ElementWiseParams p = hp;
    p.kernel = cachedKernelAttrs(
        reinterpret_cast<const void *>(&castStrided1DKernel<S, D, ST, DT, K>),
        slot1d, device);
    const hk::LaunchConfig cfg = hk::resolveLaunchConfig(p, &cache);
    castStrided1DKernel<S, D, ST, DT, K>
        <<<dim3(cfg.blocks.x, 1U, 1U), dim3(cfg.threads.x, 1U, 1U), 0,
           stream>>>(srcBase, dstBase, count, view.strides[0]);
    return checkCastLaunch();
  }

  bool magicOk = view.ndims >= 2U && view.ndims <= kCastMagicMaxRank &&
                 src->size < (1ULL << 32U) && count < (1ULL << 32U);
  CastStrided32Params params{};
  nm::DivMagicSet magic{};
  if (magicOk) {
    nm::DivMagic table[nm::MAGIC_MAX_NDIMS] = {};
    for (size_t i = 0U; i < view.ndims; ++i) {
      if (view.shape[i] >= (1ULL << 32U)) {
        magicOk = false;
        break;
      }
      table[i] = nm::make_magic_divisor(static_cast<uint32_t>(view.shape[i]));
      if (table[i].valid == 0U) {
        magicOk = false;
        break;
      }
      params.shape[i] = static_cast<uint32_t>(view.shape[i]);
      params.stride[i] = view.strides[i];
    }
    if (magicOk) {
      params.rank = static_cast<uint32_t>(view.ndims);
      params.count = static_cast<uint32_t>(count);
      magicOk = nm::pack_magic_set(&magic, table, params.rank);
    }
  }
  if (magicOk) {
    thread_local KernelAttrSlot slot32;
    hk::ElementWiseParams p = hp;
    p.kernel = cachedKernelAttrs(
        reinterpret_cast<const void *>(&castStrided32Kernel<S, D, ST, DT, K>),
        slot32, device);
    const hk::LaunchConfig cfg = hk::resolveLaunchConfig(p, &cache);
    castStrided32Kernel<S, D, ST, DT, K>
        <<<dim3(cfg.blocks.x, 1U, 1U), dim3(cfg.threads.x, 1U, 1U), 0,
           stream>>>(srcBase, dstBase, params, magic);
    return checkCastLaunch();
  }

  thread_local KernelAttrSlot slotGeneric;
  hk::ElementWiseParams p = hp;
  p.kernel = cachedKernelAttrs(reinterpret_cast<const void *>(
                                   &castStridedGenericKernel<S, D, ST, DT, K>),
                               slotGeneric, device);
  const hk::LaunchConfig cfg = hk::resolveLaunchConfig(p, &cache);
  castStridedGenericKernel<S, D, ST, DT, K>
      <<<dim3(cfg.blocks.x, 1U, 1U), dim3(cfg.threads.x, 1U, 1U), 0, stream>>>(
          srcBase, dstBase, view, count);
  return checkCastLaunch();
}

/// @brief One dense device dispatch entry.
struct CastEntry {
  Launcher dense = nullptr;         ///< Dense-source launcher.
  Launcher strided = nullptr;       ///< Strided-source launcher.
  CastKind kind = CastKind::kPlain; ///< Kernel shape of the pair.
};

/// @brief Dense `[src][dst]` cast launcher table.
using CastTable = std::array<std::array<CastEntry, NUM_DTYPES>, NUM_DTYPES>;

/// @brief Return the static dense cast launcher table.
const CastTable &castTable() {
  static const CastTable kTable = [] {
    CastTable table{};
    auto set = [&table](DTypeTag src, DTypeTag dst, CastKind kind,
                        Launcher dense, Launcher strided) {
      table[static_cast<size_t>(src)][static_cast<size_t>(dst)] =
          CastEntry{.dense = dense, .strided = strided, .kind = kind};
    };
    set(DTypeTag::Float4E2M1fn, DTypeTag::Float8E4M3fn, CastKind::kUnpack,
        &launchCast<DTypeTag::Float4E2M1fn, DTypeTag::Float8E4M3fn, uint8_t,
                    uint8_t, CastKind::kUnpack>,
        &launchStridedCast<DTypeTag::Float4E2M1fn, DTypeTag::Float8E4M3fn,
                           uint8_t, uint8_t, CastKind::kUnpack>);
    set(DTypeTag::Float4E2M1fn, DTypeTag::Float8E5M2, CastKind::kUnpack,
        &launchCast<DTypeTag::Float4E2M1fn, DTypeTag::Float8E5M2, uint8_t,
                    uint8_t, CastKind::kUnpack>,
        &launchStridedCast<DTypeTag::Float4E2M1fn, DTypeTag::Float8E5M2,
                           uint8_t, uint8_t, CastKind::kUnpack>);
    set(DTypeTag::Float4E2M1fn, DTypeTag::Float16, CastKind::kUnpack,
        &launchCast<DTypeTag::Float4E2M1fn, DTypeTag::Float16, uint8_t, F16T,
                    CastKind::kUnpack>,
        &launchStridedCast<DTypeTag::Float4E2M1fn, DTypeTag::Float16, uint8_t,
                           F16T, CastKind::kUnpack>);
    set(DTypeTag::Float4E2M1fn, DTypeTag::BFloat16, CastKind::kUnpack,
        &launchCast<DTypeTag::Float4E2M1fn, DTypeTag::BFloat16, uint8_t, BF16T,
                    CastKind::kUnpack>,
        &launchStridedCast<DTypeTag::Float4E2M1fn, DTypeTag::BFloat16, uint8_t,
                           BF16T, CastKind::kUnpack>);
    set(DTypeTag::Float4E2M1fn, DTypeTag::Float32, CastKind::kUnpack,
        &launchCast<DTypeTag::Float4E2M1fn, DTypeTag::Float32, uint8_t, float,
                    CastKind::kUnpack>,
        &launchStridedCast<DTypeTag::Float4E2M1fn, DTypeTag::Float32, uint8_t,
                           float, CastKind::kUnpack>);
    set(DTypeTag::Float4E2M1fn, DTypeTag::Float64, CastKind::kUnpack,
        &launchCast<DTypeTag::Float4E2M1fn, DTypeTag::Float64, uint8_t, double,
                    CastKind::kUnpack>,
        &launchStridedCast<DTypeTag::Float4E2M1fn, DTypeTag::Float64, uint8_t,
                           double, CastKind::kUnpack>);
    set(DTypeTag::Float8E4M3fn, DTypeTag::Float4E2M1fn, CastKind::kPack,
        &launchCast<DTypeTag::Float8E4M3fn, DTypeTag::Float4E2M1fn, uint8_t,
                    uint8_t, CastKind::kPack>,
        &launchStridedCast<DTypeTag::Float8E4M3fn, DTypeTag::Float4E2M1fn,
                           uint8_t, uint8_t, CastKind::kPack>);
    set(DTypeTag::Float8E4M3fn, DTypeTag::Float8E5M2, CastKind::kPlain,
        &launchCast<DTypeTag::Float8E4M3fn, DTypeTag::Float8E5M2, uint8_t,
                    uint8_t, CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float8E4M3fn, DTypeTag::Float8E5M2,
                           uint8_t, uint8_t, CastKind::kPlain>);
    set(DTypeTag::Float8E4M3fn, DTypeTag::Float16, CastKind::kPlain,
        &launchCast<DTypeTag::Float8E4M3fn, DTypeTag::Float16, uint8_t, F16T,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float8E4M3fn, DTypeTag::Float16, uint8_t,
                           F16T, CastKind::kPlain>);
    set(DTypeTag::Float8E4M3fn, DTypeTag::BFloat16, CastKind::kPlain,
        &launchCast<DTypeTag::Float8E4M3fn, DTypeTag::BFloat16, uint8_t, BF16T,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float8E4M3fn, DTypeTag::BFloat16, uint8_t,
                           BF16T, CastKind::kPlain>);
    set(DTypeTag::Float8E4M3fn, DTypeTag::Float32, CastKind::kPlain,
        &launchCast<DTypeTag::Float8E4M3fn, DTypeTag::Float32, uint8_t, float,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float8E4M3fn, DTypeTag::Float32, uint8_t,
                           float, CastKind::kPlain>);
    set(DTypeTag::Float8E4M3fn, DTypeTag::Float64, CastKind::kPlain,
        &launchCast<DTypeTag::Float8E4M3fn, DTypeTag::Float64, uint8_t, double,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float8E4M3fn, DTypeTag::Float64, uint8_t,
                           double, CastKind::kPlain>);
    set(DTypeTag::Float8E5M2, DTypeTag::Float4E2M1fn, CastKind::kPack,
        &launchCast<DTypeTag::Float8E5M2, DTypeTag::Float4E2M1fn, uint8_t,
                    uint8_t, CastKind::kPack>,
        &launchStridedCast<DTypeTag::Float8E5M2, DTypeTag::Float4E2M1fn,
                           uint8_t, uint8_t, CastKind::kPack>);
    set(DTypeTag::Float8E5M2, DTypeTag::Float8E4M3fn, CastKind::kPlain,
        &launchCast<DTypeTag::Float8E5M2, DTypeTag::Float8E4M3fn, uint8_t,
                    uint8_t, CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float8E5M2, DTypeTag::Float8E4M3fn,
                           uint8_t, uint8_t, CastKind::kPlain>);
    set(DTypeTag::Float8E5M2, DTypeTag::Float16, CastKind::kPlain,
        &launchCast<DTypeTag::Float8E5M2, DTypeTag::Float16, uint8_t, F16T,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float8E5M2, DTypeTag::Float16, uint8_t,
                           F16T, CastKind::kPlain>);
    set(DTypeTag::Float8E5M2, DTypeTag::BFloat16, CastKind::kPlain,
        &launchCast<DTypeTag::Float8E5M2, DTypeTag::BFloat16, uint8_t, BF16T,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float8E5M2, DTypeTag::BFloat16, uint8_t,
                           BF16T, CastKind::kPlain>);
    set(DTypeTag::Float8E5M2, DTypeTag::Float32, CastKind::kPlain,
        &launchCast<DTypeTag::Float8E5M2, DTypeTag::Float32, uint8_t, float,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float8E5M2, DTypeTag::Float32, uint8_t,
                           float, CastKind::kPlain>);
    set(DTypeTag::Float8E5M2, DTypeTag::Float64, CastKind::kPlain,
        &launchCast<DTypeTag::Float8E5M2, DTypeTag::Float64, uint8_t, double,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float8E5M2, DTypeTag::Float64, uint8_t,
                           double, CastKind::kPlain>);
    set(DTypeTag::Float16, DTypeTag::Float4E2M1fn, CastKind::kPack,
        &launchCast<DTypeTag::Float16, DTypeTag::Float4E2M1fn, F16T, uint8_t,
                    CastKind::kPack>,
        &launchStridedCast<DTypeTag::Float16, DTypeTag::Float4E2M1fn, F16T,
                           uint8_t, CastKind::kPack>);
    set(DTypeTag::Float16, DTypeTag::Float8E4M3fn, CastKind::kPlain,
        &launchCast<DTypeTag::Float16, DTypeTag::Float8E4M3fn, F16T, uint8_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float16, DTypeTag::Float8E4M3fn, F16T,
                           uint8_t, CastKind::kPlain>);
    set(DTypeTag::Float16, DTypeTag::Float8E5M2, CastKind::kPlain,
        &launchCast<DTypeTag::Float16, DTypeTag::Float8E5M2, F16T, uint8_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float16, DTypeTag::Float8E5M2, F16T,
                           uint8_t, CastKind::kPlain>);
    set(DTypeTag::Float16, DTypeTag::Float32, CastKind::kPlain,
        &launchCast<DTypeTag::Float16, DTypeTag::Float32, F16T, float,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float16, DTypeTag::Float32, F16T, float,
                           CastKind::kPlain>);
    set(DTypeTag::Float16, DTypeTag::Float64, CastKind::kPlain,
        &launchCast<DTypeTag::Float16, DTypeTag::Float64, F16T, double,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float16, DTypeTag::Float64, F16T, double,
                           CastKind::kPlain>);
    set(DTypeTag::Float16, DTypeTag::BFloat16, CastKind::kPlain,
        &launchCast<DTypeTag::Float16, DTypeTag::BFloat16, F16T, BF16T,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float16, DTypeTag::BFloat16, F16T, BF16T,
                           CastKind::kPlain>);
    set(DTypeTag::Float32, DTypeTag::Float4E2M1fn, CastKind::kPack,
        &launchCast<DTypeTag::Float32, DTypeTag::Float4E2M1fn, float, uint8_t,
                    CastKind::kPack>,
        &launchStridedCast<DTypeTag::Float32, DTypeTag::Float4E2M1fn, float,
                           uint8_t, CastKind::kPack>);
    set(DTypeTag::Float32, DTypeTag::Float8E4M3fn, CastKind::kPlain,
        &launchCast<DTypeTag::Float32, DTypeTag::Float8E4M3fn, float, uint8_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float32, DTypeTag::Float8E4M3fn, float,
                           uint8_t, CastKind::kPlain>);
    set(DTypeTag::Float32, DTypeTag::Float8E5M2, CastKind::kPlain,
        &launchCast<DTypeTag::Float32, DTypeTag::Float8E5M2, float, uint8_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float32, DTypeTag::Float8E5M2, float,
                           uint8_t, CastKind::kPlain>);
    set(DTypeTag::Float32, DTypeTag::Float16, CastKind::kPlain,
        &launchCast<DTypeTag::Float32, DTypeTag::Float16, float, F16T,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float32, DTypeTag::Float16, float, F16T,
                           CastKind::kPlain>);
    set(DTypeTag::Float32, DTypeTag::Float64, CastKind::kPlain,
        &launchCast<DTypeTag::Float32, DTypeTag::Float64, float, double,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float32, DTypeTag::Float64, float, double,
                           CastKind::kPlain>);
    set(DTypeTag::Float32, DTypeTag::BFloat16, CastKind::kPlain,
        &launchCast<DTypeTag::Float32, DTypeTag::BFloat16, float, BF16T,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float32, DTypeTag::BFloat16, float, BF16T,
                           CastKind::kPlain>);
    set(DTypeTag::BFloat16, DTypeTag::Float4E2M1fn, CastKind::kPack,
        &launchCast<DTypeTag::BFloat16, DTypeTag::Float4E2M1fn, BF16T, uint8_t,
                    CastKind::kPack>,
        &launchStridedCast<DTypeTag::BFloat16, DTypeTag::Float4E2M1fn, BF16T,
                           uint8_t, CastKind::kPack>);
    set(DTypeTag::BFloat16, DTypeTag::Float8E4M3fn, CastKind::kPlain,
        &launchCast<DTypeTag::BFloat16, DTypeTag::Float8E4M3fn, BF16T, uint8_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::BFloat16, DTypeTag::Float8E4M3fn, BF16T,
                           uint8_t, CastKind::kPlain>);
    set(DTypeTag::BFloat16, DTypeTag::Float8E5M2, CastKind::kPlain,
        &launchCast<DTypeTag::BFloat16, DTypeTag::Float8E5M2, BF16T, uint8_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::BFloat16, DTypeTag::Float8E5M2, BF16T,
                           uint8_t, CastKind::kPlain>);
    set(DTypeTag::BFloat16, DTypeTag::Float16, CastKind::kPlain,
        &launchCast<DTypeTag::BFloat16, DTypeTag::Float16, BF16T, F16T,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::BFloat16, DTypeTag::Float16, BF16T, F16T,
                           CastKind::kPlain>);
    set(DTypeTag::BFloat16, DTypeTag::Float32, CastKind::kPlain,
        &launchCast<DTypeTag::BFloat16, DTypeTag::Float32, BF16T, float,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::BFloat16, DTypeTag::Float32, BF16T, float,
                           CastKind::kPlain>);
    set(DTypeTag::BFloat16, DTypeTag::Float64, CastKind::kPlain,
        &launchCast<DTypeTag::BFloat16, DTypeTag::Float64, BF16T, double,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::BFloat16, DTypeTag::Float64, BF16T, double,
                           CastKind::kPlain>);
    set(DTypeTag::Float64, DTypeTag::Float4E2M1fn, CastKind::kPack,
        &launchCast<DTypeTag::Float64, DTypeTag::Float4E2M1fn, double, uint8_t,
                    CastKind::kPack>,
        &launchStridedCast<DTypeTag::Float64, DTypeTag::Float4E2M1fn, double,
                           uint8_t, CastKind::kPack>);
    set(DTypeTag::Float64, DTypeTag::Float8E4M3fn, CastKind::kPlain,
        &launchCast<DTypeTag::Float64, DTypeTag::Float8E4M3fn, double, uint8_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float64, DTypeTag::Float8E4M3fn, double,
                           uint8_t, CastKind::kPlain>);
    set(DTypeTag::Float64, DTypeTag::Float8E5M2, CastKind::kPlain,
        &launchCast<DTypeTag::Float64, DTypeTag::Float8E5M2, double, uint8_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float64, DTypeTag::Float8E5M2, double,
                           uint8_t, CastKind::kPlain>);
    set(DTypeTag::Float64, DTypeTag::Float16, CastKind::kPlain,
        &launchCast<DTypeTag::Float64, DTypeTag::Float16, double, F16T,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float64, DTypeTag::Float16, double, F16T,
                           CastKind::kPlain>);
    set(DTypeTag::Float64, DTypeTag::Float32, CastKind::kPlain,
        &launchCast<DTypeTag::Float64, DTypeTag::Float32, double, float,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float64, DTypeTag::Float32, double, float,
                           CastKind::kPlain>);
    set(DTypeTag::Float64, DTypeTag::BFloat16, CastKind::kPlain,
        &launchCast<DTypeTag::Float64, DTypeTag::BFloat16, double, BF16T,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float64, DTypeTag::BFloat16, double, BF16T,
                           CastKind::kPlain>);
    set(DTypeTag::Float32, DTypeTag::Float8E8M0fnu, CastKind::kPlain,
        &launchCast<DTypeTag::Float32, DTypeTag::Float8E8M0fnu, float, uint8_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float32, DTypeTag::Float8E8M0fnu, float,
                           uint8_t, CastKind::kPlain>);
    set(DTypeTag::Float8E8M0fnu, DTypeTag::Float32, CastKind::kPlain,
        &launchCast<DTypeTag::Float8E8M0fnu, DTypeTag::Float32, uint8_t, float,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float8E8M0fnu, DTypeTag::Float32, uint8_t,
                           float, CastKind::kPlain>);
    set(DTypeTag::Float4E2M1fn, DTypeTag::Signed8, CastKind::kUnpack,
        &launchCast<DTypeTag::Float4E2M1fn, DTypeTag::Signed8, uint8_t, int8_t,
                    CastKind::kUnpack>,
        &launchStridedCast<DTypeTag::Float4E2M1fn, DTypeTag::Signed8, uint8_t,
                           int8_t, CastKind::kUnpack>);
    set(DTypeTag::Float4E2M1fn, DTypeTag::Signed16, CastKind::kUnpack,
        &launchCast<DTypeTag::Float4E2M1fn, DTypeTag::Signed16, uint8_t,
                    int16_t, CastKind::kUnpack>,
        &launchStridedCast<DTypeTag::Float4E2M1fn, DTypeTag::Signed16, uint8_t,
                           int16_t, CastKind::kUnpack>);
    set(DTypeTag::Float4E2M1fn, DTypeTag::Signed32, CastKind::kUnpack,
        &launchCast<DTypeTag::Float4E2M1fn, DTypeTag::Signed32, uint8_t,
                    int32_t, CastKind::kUnpack>,
        &launchStridedCast<DTypeTag::Float4E2M1fn, DTypeTag::Signed32, uint8_t,
                           int32_t, CastKind::kUnpack>);
    set(DTypeTag::Float4E2M1fn, DTypeTag::Signed64, CastKind::kUnpack,
        &launchCast<DTypeTag::Float4E2M1fn, DTypeTag::Signed64, uint8_t,
                    int64_t, CastKind::kUnpack>,
        &launchStridedCast<DTypeTag::Float4E2M1fn, DTypeTag::Signed64, uint8_t,
                           int64_t, CastKind::kUnpack>);
    set(DTypeTag::Float8E4M3fn, DTypeTag::Signed8, CastKind::kPlain,
        &launchCast<DTypeTag::Float8E4M3fn, DTypeTag::Signed8, uint8_t, int8_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float8E4M3fn, DTypeTag::Signed8, uint8_t,
                           int8_t, CastKind::kPlain>);
    set(DTypeTag::Float8E4M3fn, DTypeTag::Signed16, CastKind::kPlain,
        &launchCast<DTypeTag::Float8E4M3fn, DTypeTag::Signed16, uint8_t,
                    int16_t, CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float8E4M3fn, DTypeTag::Signed16, uint8_t,
                           int16_t, CastKind::kPlain>);
    set(DTypeTag::Float8E4M3fn, DTypeTag::Signed32, CastKind::kPlain,
        &launchCast<DTypeTag::Float8E4M3fn, DTypeTag::Signed32, uint8_t,
                    int32_t, CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float8E4M3fn, DTypeTag::Signed32, uint8_t,
                           int32_t, CastKind::kPlain>);
    set(DTypeTag::Float8E4M3fn, DTypeTag::Signed64, CastKind::kPlain,
        &launchCast<DTypeTag::Float8E4M3fn, DTypeTag::Signed64, uint8_t,
                    int64_t, CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float8E4M3fn, DTypeTag::Signed64, uint8_t,
                           int64_t, CastKind::kPlain>);
    set(DTypeTag::Float8E5M2, DTypeTag::Signed8, CastKind::kPlain,
        &launchCast<DTypeTag::Float8E5M2, DTypeTag::Signed8, uint8_t, int8_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float8E5M2, DTypeTag::Signed8, uint8_t,
                           int8_t, CastKind::kPlain>);
    set(DTypeTag::Float8E5M2, DTypeTag::Signed16, CastKind::kPlain,
        &launchCast<DTypeTag::Float8E5M2, DTypeTag::Signed16, uint8_t, int16_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float8E5M2, DTypeTag::Signed16, uint8_t,
                           int16_t, CastKind::kPlain>);
    set(DTypeTag::Float8E5M2, DTypeTag::Signed32, CastKind::kPlain,
        &launchCast<DTypeTag::Float8E5M2, DTypeTag::Signed32, uint8_t, int32_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float8E5M2, DTypeTag::Signed32, uint8_t,
                           int32_t, CastKind::kPlain>);
    set(DTypeTag::Float8E5M2, DTypeTag::Signed64, CastKind::kPlain,
        &launchCast<DTypeTag::Float8E5M2, DTypeTag::Signed64, uint8_t, int64_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float8E5M2, DTypeTag::Signed64, uint8_t,
                           int64_t, CastKind::kPlain>);
    set(DTypeTag::Float16, DTypeTag::Signed8, CastKind::kPlain,
        &launchCast<DTypeTag::Float16, DTypeTag::Signed8, F16T, int8_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float16, DTypeTag::Signed8, F16T, int8_t,
                           CastKind::kPlain>);
    set(DTypeTag::Float16, DTypeTag::Signed16, CastKind::kPlain,
        &launchCast<DTypeTag::Float16, DTypeTag::Signed16, F16T, int16_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float16, DTypeTag::Signed16, F16T, int16_t,
                           CastKind::kPlain>);
    set(DTypeTag::Float16, DTypeTag::Signed32, CastKind::kPlain,
        &launchCast<DTypeTag::Float16, DTypeTag::Signed32, F16T, int32_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float16, DTypeTag::Signed32, F16T, int32_t,
                           CastKind::kPlain>);
    set(DTypeTag::Float16, DTypeTag::Signed64, CastKind::kPlain,
        &launchCast<DTypeTag::Float16, DTypeTag::Signed64, F16T, int64_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float16, DTypeTag::Signed64, F16T, int64_t,
                           CastKind::kPlain>);
    set(DTypeTag::Float32, DTypeTag::Signed8, CastKind::kPlain,
        &launchCast<DTypeTag::Float32, DTypeTag::Signed8, float, int8_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float32, DTypeTag::Signed8, float, int8_t,
                           CastKind::kPlain>);
    set(DTypeTag::Float32, DTypeTag::Signed16, CastKind::kPlain,
        &launchCast<DTypeTag::Float32, DTypeTag::Signed16, float, int16_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float32, DTypeTag::Signed16, float,
                           int16_t, CastKind::kPlain>);
    set(DTypeTag::Float32, DTypeTag::Signed32, CastKind::kPlain,
        &launchCast<DTypeTag::Float32, DTypeTag::Signed32, float, int32_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float32, DTypeTag::Signed32, float,
                           int32_t, CastKind::kPlain>);
    set(DTypeTag::Float32, DTypeTag::Signed64, CastKind::kPlain,
        &launchCast<DTypeTag::Float32, DTypeTag::Signed64, float, int64_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float32, DTypeTag::Signed64, float,
                           int64_t, CastKind::kPlain>);
    set(DTypeTag::BFloat16, DTypeTag::Signed8, CastKind::kPlain,
        &launchCast<DTypeTag::BFloat16, DTypeTag::Signed8, BF16T, int8_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::BFloat16, DTypeTag::Signed8, BF16T, int8_t,
                           CastKind::kPlain>);
    set(DTypeTag::BFloat16, DTypeTag::Signed16, CastKind::kPlain,
        &launchCast<DTypeTag::BFloat16, DTypeTag::Signed16, BF16T, int16_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::BFloat16, DTypeTag::Signed16, BF16T,
                           int16_t, CastKind::kPlain>);
    set(DTypeTag::BFloat16, DTypeTag::Signed32, CastKind::kPlain,
        &launchCast<DTypeTag::BFloat16, DTypeTag::Signed32, BF16T, int32_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::BFloat16, DTypeTag::Signed32, BF16T,
                           int32_t, CastKind::kPlain>);
    set(DTypeTag::BFloat16, DTypeTag::Signed64, CastKind::kPlain,
        &launchCast<DTypeTag::BFloat16, DTypeTag::Signed64, BF16T, int64_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::BFloat16, DTypeTag::Signed64, BF16T,
                           int64_t, CastKind::kPlain>);
    set(DTypeTag::Float64, DTypeTag::Signed8, CastKind::kPlain,
        &launchCast<DTypeTag::Float64, DTypeTag::Signed8, double, int8_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float64, DTypeTag::Signed8, double, int8_t,
                           CastKind::kPlain>);
    set(DTypeTag::Float64, DTypeTag::Signed16, CastKind::kPlain,
        &launchCast<DTypeTag::Float64, DTypeTag::Signed16, double, int16_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float64, DTypeTag::Signed16, double,
                           int16_t, CastKind::kPlain>);
    set(DTypeTag::Float64, DTypeTag::Signed32, CastKind::kPlain,
        &launchCast<DTypeTag::Float64, DTypeTag::Signed32, double, int32_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float64, DTypeTag::Signed32, double,
                           int32_t, CastKind::kPlain>);
    set(DTypeTag::Float64, DTypeTag::Signed64, CastKind::kPlain,
        &launchCast<DTypeTag::Float64, DTypeTag::Signed64, double, int64_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float64, DTypeTag::Signed64, double,
                           int64_t, CastKind::kPlain>);
    set(DTypeTag::Float4E2M1fn, DTypeTag::UnSigned8, CastKind::kUnpack,
        &launchCast<DTypeTag::Float4E2M1fn, DTypeTag::UnSigned8, uint8_t,
                    uint8_t, CastKind::kUnpack>,
        &launchStridedCast<DTypeTag::Float4E2M1fn, DTypeTag::UnSigned8, uint8_t,
                           uint8_t, CastKind::kUnpack>);
    set(DTypeTag::Float4E2M1fn, DTypeTag::UnSigned16, CastKind::kUnpack,
        &launchCast<DTypeTag::Float4E2M1fn, DTypeTag::UnSigned16, uint8_t,
                    uint16_t, CastKind::kUnpack>,
        &launchStridedCast<DTypeTag::Float4E2M1fn, DTypeTag::UnSigned16,
                           uint8_t, uint16_t, CastKind::kUnpack>);
    set(DTypeTag::Float4E2M1fn, DTypeTag::UnSigned32, CastKind::kUnpack,
        &launchCast<DTypeTag::Float4E2M1fn, DTypeTag::UnSigned32, uint8_t,
                    uint32_t, CastKind::kUnpack>,
        &launchStridedCast<DTypeTag::Float4E2M1fn, DTypeTag::UnSigned32,
                           uint8_t, uint32_t, CastKind::kUnpack>);
    set(DTypeTag::Float4E2M1fn, DTypeTag::UnSigned64, CastKind::kUnpack,
        &launchCast<DTypeTag::Float4E2M1fn, DTypeTag::UnSigned64, uint8_t,
                    uint64_t, CastKind::kUnpack>,
        &launchStridedCast<DTypeTag::Float4E2M1fn, DTypeTag::UnSigned64,
                           uint8_t, uint64_t, CastKind::kUnpack>);
    set(DTypeTag::Float8E4M3fn, DTypeTag::UnSigned8, CastKind::kPlain,
        &launchCast<DTypeTag::Float8E4M3fn, DTypeTag::UnSigned8, uint8_t,
                    uint8_t, CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float8E4M3fn, DTypeTag::UnSigned8, uint8_t,
                           uint8_t, CastKind::kPlain>);
    set(DTypeTag::Float8E4M3fn, DTypeTag::UnSigned16, CastKind::kPlain,
        &launchCast<DTypeTag::Float8E4M3fn, DTypeTag::UnSigned16, uint8_t,
                    uint16_t, CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float8E4M3fn, DTypeTag::UnSigned16,
                           uint8_t, uint16_t, CastKind::kPlain>);
    set(DTypeTag::Float8E4M3fn, DTypeTag::UnSigned32, CastKind::kPlain,
        &launchCast<DTypeTag::Float8E4M3fn, DTypeTag::UnSigned32, uint8_t,
                    uint32_t, CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float8E4M3fn, DTypeTag::UnSigned32,
                           uint8_t, uint32_t, CastKind::kPlain>);
    set(DTypeTag::Float8E4M3fn, DTypeTag::UnSigned64, CastKind::kPlain,
        &launchCast<DTypeTag::Float8E4M3fn, DTypeTag::UnSigned64, uint8_t,
                    uint64_t, CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float8E4M3fn, DTypeTag::UnSigned64,
                           uint8_t, uint64_t, CastKind::kPlain>);
    set(DTypeTag::Float8E5M2, DTypeTag::UnSigned8, CastKind::kPlain,
        &launchCast<DTypeTag::Float8E5M2, DTypeTag::UnSigned8, uint8_t, uint8_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float8E5M2, DTypeTag::UnSigned8, uint8_t,
                           uint8_t, CastKind::kPlain>);
    set(DTypeTag::Float8E5M2, DTypeTag::UnSigned16, CastKind::kPlain,
        &launchCast<DTypeTag::Float8E5M2, DTypeTag::UnSigned16, uint8_t,
                    uint16_t, CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float8E5M2, DTypeTag::UnSigned16, uint8_t,
                           uint16_t, CastKind::kPlain>);
    set(DTypeTag::Float8E5M2, DTypeTag::UnSigned32, CastKind::kPlain,
        &launchCast<DTypeTag::Float8E5M2, DTypeTag::UnSigned32, uint8_t,
                    uint32_t, CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float8E5M2, DTypeTag::UnSigned32, uint8_t,
                           uint32_t, CastKind::kPlain>);
    set(DTypeTag::Float8E5M2, DTypeTag::UnSigned64, CastKind::kPlain,
        &launchCast<DTypeTag::Float8E5M2, DTypeTag::UnSigned64, uint8_t,
                    uint64_t, CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float8E5M2, DTypeTag::UnSigned64, uint8_t,
                           uint64_t, CastKind::kPlain>);
    set(DTypeTag::Float16, DTypeTag::UnSigned8, CastKind::kPlain,
        &launchCast<DTypeTag::Float16, DTypeTag::UnSigned8, F16T, uint8_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float16, DTypeTag::UnSigned8, F16T,
                           uint8_t, CastKind::kPlain>);
    set(DTypeTag::Float16, DTypeTag::UnSigned16, CastKind::kPlain,
        &launchCast<DTypeTag::Float16, DTypeTag::UnSigned16, F16T, uint16_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float16, DTypeTag::UnSigned16, F16T,
                           uint16_t, CastKind::kPlain>);
    set(DTypeTag::Float16, DTypeTag::UnSigned32, CastKind::kPlain,
        &launchCast<DTypeTag::Float16, DTypeTag::UnSigned32, F16T, uint32_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float16, DTypeTag::UnSigned32, F16T,
                           uint32_t, CastKind::kPlain>);
    set(DTypeTag::Float16, DTypeTag::UnSigned64, CastKind::kPlain,
        &launchCast<DTypeTag::Float16, DTypeTag::UnSigned64, F16T, uint64_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float16, DTypeTag::UnSigned64, F16T,
                           uint64_t, CastKind::kPlain>);
    set(DTypeTag::Float32, DTypeTag::UnSigned8, CastKind::kPlain,
        &launchCast<DTypeTag::Float32, DTypeTag::UnSigned8, float, uint8_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float32, DTypeTag::UnSigned8, float,
                           uint8_t, CastKind::kPlain>);
    set(DTypeTag::Float32, DTypeTag::UnSigned16, CastKind::kPlain,
        &launchCast<DTypeTag::Float32, DTypeTag::UnSigned16, float, uint16_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float32, DTypeTag::UnSigned16, float,
                           uint16_t, CastKind::kPlain>);
    set(DTypeTag::Float32, DTypeTag::UnSigned32, CastKind::kPlain,
        &launchCast<DTypeTag::Float32, DTypeTag::UnSigned32, float, uint32_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float32, DTypeTag::UnSigned32, float,
                           uint32_t, CastKind::kPlain>);
    set(DTypeTag::Float32, DTypeTag::UnSigned64, CastKind::kPlain,
        &launchCast<DTypeTag::Float32, DTypeTag::UnSigned64, float, uint64_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float32, DTypeTag::UnSigned64, float,
                           uint64_t, CastKind::kPlain>);
    set(DTypeTag::BFloat16, DTypeTag::UnSigned8, CastKind::kPlain,
        &launchCast<DTypeTag::BFloat16, DTypeTag::UnSigned8, BF16T, uint8_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::BFloat16, DTypeTag::UnSigned8, BF16T,
                           uint8_t, CastKind::kPlain>);
    set(DTypeTag::BFloat16, DTypeTag::UnSigned16, CastKind::kPlain,
        &launchCast<DTypeTag::BFloat16, DTypeTag::UnSigned16, BF16T, uint16_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::BFloat16, DTypeTag::UnSigned16, BF16T,
                           uint16_t, CastKind::kPlain>);
    set(DTypeTag::BFloat16, DTypeTag::UnSigned32, CastKind::kPlain,
        &launchCast<DTypeTag::BFloat16, DTypeTag::UnSigned32, BF16T, uint32_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::BFloat16, DTypeTag::UnSigned32, BF16T,
                           uint32_t, CastKind::kPlain>);
    set(DTypeTag::BFloat16, DTypeTag::UnSigned64, CastKind::kPlain,
        &launchCast<DTypeTag::BFloat16, DTypeTag::UnSigned64, BF16T, uint64_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::BFloat16, DTypeTag::UnSigned64, BF16T,
                           uint64_t, CastKind::kPlain>);
    set(DTypeTag::Float64, DTypeTag::UnSigned8, CastKind::kPlain,
        &launchCast<DTypeTag::Float64, DTypeTag::UnSigned8, double, uint8_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float64, DTypeTag::UnSigned8, double,
                           uint8_t, CastKind::kPlain>);
    set(DTypeTag::Float64, DTypeTag::UnSigned16, CastKind::kPlain,
        &launchCast<DTypeTag::Float64, DTypeTag::UnSigned16, double, uint16_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float64, DTypeTag::UnSigned16, double,
                           uint16_t, CastKind::kPlain>);
    set(DTypeTag::Float64, DTypeTag::UnSigned32, CastKind::kPlain,
        &launchCast<DTypeTag::Float64, DTypeTag::UnSigned32, double, uint32_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float64, DTypeTag::UnSigned32, double,
                           uint32_t, CastKind::kPlain>);
    set(DTypeTag::Float64, DTypeTag::UnSigned64, CastKind::kPlain,
        &launchCast<DTypeTag::Float64, DTypeTag::UnSigned64, double, uint64_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Float64, DTypeTag::UnSigned64, double,
                           uint64_t, CastKind::kPlain>);
    set(DTypeTag::Signed8, DTypeTag::Float4E2M1fn, CastKind::kPack,
        &launchCast<DTypeTag::Signed8, DTypeTag::Float4E2M1fn, int8_t, uint8_t,
                    CastKind::kPack>,
        &launchStridedCast<DTypeTag::Signed8, DTypeTag::Float4E2M1fn, int8_t,
                           uint8_t, CastKind::kPack>);
    set(DTypeTag::Signed8, DTypeTag::Float8E4M3fn, CastKind::kPlain,
        &launchCast<DTypeTag::Signed8, DTypeTag::Float8E4M3fn, int8_t, uint8_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Signed8, DTypeTag::Float8E4M3fn, int8_t,
                           uint8_t, CastKind::kPlain>);
    set(DTypeTag::Signed8, DTypeTag::Float8E5M2, CastKind::kPlain,
        &launchCast<DTypeTag::Signed8, DTypeTag::Float8E5M2, int8_t, uint8_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Signed8, DTypeTag::Float8E5M2, int8_t,
                           uint8_t, CastKind::kPlain>);
    set(DTypeTag::Signed8, DTypeTag::Float16, CastKind::kPlain,
        &launchCast<DTypeTag::Signed8, DTypeTag::Float16, int8_t, F16T,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Signed8, DTypeTag::Float16, int8_t, F16T,
                           CastKind::kPlain>);
    set(DTypeTag::Signed8, DTypeTag::BFloat16, CastKind::kPlain,
        &launchCast<DTypeTag::Signed8, DTypeTag::BFloat16, int8_t, BF16T,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Signed8, DTypeTag::BFloat16, int8_t, BF16T,
                           CastKind::kPlain>);
    set(DTypeTag::Signed8, DTypeTag::Float32, CastKind::kPlain,
        &launchCast<DTypeTag::Signed8, DTypeTag::Float32, int8_t, float,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Signed8, DTypeTag::Float32, int8_t, float,
                           CastKind::kPlain>);
    set(DTypeTag::Signed8, DTypeTag::Float64, CastKind::kPlain,
        &launchCast<DTypeTag::Signed8, DTypeTag::Float64, int8_t, double,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Signed8, DTypeTag::Float64, int8_t, double,
                           CastKind::kPlain>);
    set(DTypeTag::Signed16, DTypeTag::Float4E2M1fn, CastKind::kPack,
        &launchCast<DTypeTag::Signed16, DTypeTag::Float4E2M1fn, int16_t,
                    uint8_t, CastKind::kPack>,
        &launchStridedCast<DTypeTag::Signed16, DTypeTag::Float4E2M1fn, int16_t,
                           uint8_t, CastKind::kPack>);
    set(DTypeTag::Signed16, DTypeTag::Float8E4M3fn, CastKind::kPlain,
        &launchCast<DTypeTag::Signed16, DTypeTag::Float8E4M3fn, int16_t,
                    uint8_t, CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Signed16, DTypeTag::Float8E4M3fn, int16_t,
                           uint8_t, CastKind::kPlain>);
    set(DTypeTag::Signed16, DTypeTag::Float8E5M2, CastKind::kPlain,
        &launchCast<DTypeTag::Signed16, DTypeTag::Float8E5M2, int16_t, uint8_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Signed16, DTypeTag::Float8E5M2, int16_t,
                           uint8_t, CastKind::kPlain>);
    set(DTypeTag::Signed16, DTypeTag::Float16, CastKind::kPlain,
        &launchCast<DTypeTag::Signed16, DTypeTag::Float16, int16_t, F16T,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Signed16, DTypeTag::Float16, int16_t, F16T,
                           CastKind::kPlain>);
    set(DTypeTag::Signed16, DTypeTag::BFloat16, CastKind::kPlain,
        &launchCast<DTypeTag::Signed16, DTypeTag::BFloat16, int16_t, BF16T,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Signed16, DTypeTag::BFloat16, int16_t,
                           BF16T, CastKind::kPlain>);
    set(DTypeTag::Signed16, DTypeTag::Float32, CastKind::kPlain,
        &launchCast<DTypeTag::Signed16, DTypeTag::Float32, int16_t, float,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Signed16, DTypeTag::Float32, int16_t,
                           float, CastKind::kPlain>);
    set(DTypeTag::Signed16, DTypeTag::Float64, CastKind::kPlain,
        &launchCast<DTypeTag::Signed16, DTypeTag::Float64, int16_t, double,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Signed16, DTypeTag::Float64, int16_t,
                           double, CastKind::kPlain>);
    set(DTypeTag::Signed32, DTypeTag::Float4E2M1fn, CastKind::kPack,
        &launchCast<DTypeTag::Signed32, DTypeTag::Float4E2M1fn, int32_t,
                    uint8_t, CastKind::kPack>,
        &launchStridedCast<DTypeTag::Signed32, DTypeTag::Float4E2M1fn, int32_t,
                           uint8_t, CastKind::kPack>);
    set(DTypeTag::Signed32, DTypeTag::Float8E4M3fn, CastKind::kPlain,
        &launchCast<DTypeTag::Signed32, DTypeTag::Float8E4M3fn, int32_t,
                    uint8_t, CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Signed32, DTypeTag::Float8E4M3fn, int32_t,
                           uint8_t, CastKind::kPlain>);
    set(DTypeTag::Signed32, DTypeTag::Float8E5M2, CastKind::kPlain,
        &launchCast<DTypeTag::Signed32, DTypeTag::Float8E5M2, int32_t, uint8_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Signed32, DTypeTag::Float8E5M2, int32_t,
                           uint8_t, CastKind::kPlain>);
    set(DTypeTag::Signed32, DTypeTag::Float16, CastKind::kPlain,
        &launchCast<DTypeTag::Signed32, DTypeTag::Float16, int32_t, F16T,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Signed32, DTypeTag::Float16, int32_t, F16T,
                           CastKind::kPlain>);
    set(DTypeTag::Signed32, DTypeTag::BFloat16, CastKind::kPlain,
        &launchCast<DTypeTag::Signed32, DTypeTag::BFloat16, int32_t, BF16T,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Signed32, DTypeTag::BFloat16, int32_t,
                           BF16T, CastKind::kPlain>);
    set(DTypeTag::Signed32, DTypeTag::Float32, CastKind::kPlain,
        &launchCast<DTypeTag::Signed32, DTypeTag::Float32, int32_t, float,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Signed32, DTypeTag::Float32, int32_t,
                           float, CastKind::kPlain>);
    set(DTypeTag::Signed32, DTypeTag::Float64, CastKind::kPlain,
        &launchCast<DTypeTag::Signed32, DTypeTag::Float64, int32_t, double,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Signed32, DTypeTag::Float64, int32_t,
                           double, CastKind::kPlain>);
    set(DTypeTag::Signed64, DTypeTag::Float4E2M1fn, CastKind::kPack,
        &launchCast<DTypeTag::Signed64, DTypeTag::Float4E2M1fn, int64_t,
                    uint8_t, CastKind::kPack>,
        &launchStridedCast<DTypeTag::Signed64, DTypeTag::Float4E2M1fn, int64_t,
                           uint8_t, CastKind::kPack>);
    set(DTypeTag::Signed64, DTypeTag::Float8E4M3fn, CastKind::kPlain,
        &launchCast<DTypeTag::Signed64, DTypeTag::Float8E4M3fn, int64_t,
                    uint8_t, CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Signed64, DTypeTag::Float8E4M3fn, int64_t,
                           uint8_t, CastKind::kPlain>);
    set(DTypeTag::Signed64, DTypeTag::Float8E5M2, CastKind::kPlain,
        &launchCast<DTypeTag::Signed64, DTypeTag::Float8E5M2, int64_t, uint8_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Signed64, DTypeTag::Float8E5M2, int64_t,
                           uint8_t, CastKind::kPlain>);
    set(DTypeTag::Signed64, DTypeTag::Float16, CastKind::kPlain,
        &launchCast<DTypeTag::Signed64, DTypeTag::Float16, int64_t, F16T,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Signed64, DTypeTag::Float16, int64_t, F16T,
                           CastKind::kPlain>);
    set(DTypeTag::Signed64, DTypeTag::BFloat16, CastKind::kPlain,
        &launchCast<DTypeTag::Signed64, DTypeTag::BFloat16, int64_t, BF16T,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Signed64, DTypeTag::BFloat16, int64_t,
                           BF16T, CastKind::kPlain>);
    set(DTypeTag::Signed64, DTypeTag::Float32, CastKind::kPlain,
        &launchCast<DTypeTag::Signed64, DTypeTag::Float32, int64_t, float,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Signed64, DTypeTag::Float32, int64_t,
                           float, CastKind::kPlain>);
    set(DTypeTag::Signed64, DTypeTag::Float64, CastKind::kPlain,
        &launchCast<DTypeTag::Signed64, DTypeTag::Float64, int64_t, double,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Signed64, DTypeTag::Float64, int64_t,
                           double, CastKind::kPlain>);
    set(DTypeTag::Signed8, DTypeTag::Signed16, CastKind::kPlain,
        &launchCast<DTypeTag::Signed8, DTypeTag::Signed16, int8_t, int16_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Signed8, DTypeTag::Signed16, int8_t,
                           int16_t, CastKind::kPlain>);
    set(DTypeTag::Signed8, DTypeTag::Signed32, CastKind::kPlain,
        &launchCast<DTypeTag::Signed8, DTypeTag::Signed32, int8_t, int32_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Signed8, DTypeTag::Signed32, int8_t,
                           int32_t, CastKind::kPlain>);
    set(DTypeTag::Signed8, DTypeTag::Signed64, CastKind::kPlain,
        &launchCast<DTypeTag::Signed8, DTypeTag::Signed64, int8_t, int64_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Signed8, DTypeTag::Signed64, int8_t,
                           int64_t, CastKind::kPlain>);
    set(DTypeTag::Signed16, DTypeTag::Signed8, CastKind::kPlain,
        &launchCast<DTypeTag::Signed16, DTypeTag::Signed8, int16_t, int8_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Signed16, DTypeTag::Signed8, int16_t,
                           int8_t, CastKind::kPlain>);
    set(DTypeTag::Signed16, DTypeTag::Signed32, CastKind::kPlain,
        &launchCast<DTypeTag::Signed16, DTypeTag::Signed32, int16_t, int32_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Signed16, DTypeTag::Signed32, int16_t,
                           int32_t, CastKind::kPlain>);
    set(DTypeTag::Signed16, DTypeTag::Signed64, CastKind::kPlain,
        &launchCast<DTypeTag::Signed16, DTypeTag::Signed64, int16_t, int64_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Signed16, DTypeTag::Signed64, int16_t,
                           int64_t, CastKind::kPlain>);
    set(DTypeTag::Signed32, DTypeTag::Signed8, CastKind::kPlain,
        &launchCast<DTypeTag::Signed32, DTypeTag::Signed8, int32_t, int8_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Signed32, DTypeTag::Signed8, int32_t,
                           int8_t, CastKind::kPlain>);
    set(DTypeTag::Signed32, DTypeTag::Signed16, CastKind::kPlain,
        &launchCast<DTypeTag::Signed32, DTypeTag::Signed16, int32_t, int16_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Signed32, DTypeTag::Signed16, int32_t,
                           int16_t, CastKind::kPlain>);
    set(DTypeTag::Signed32, DTypeTag::Signed64, CastKind::kPlain,
        &launchCast<DTypeTag::Signed32, DTypeTag::Signed64, int32_t, int64_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Signed32, DTypeTag::Signed64, int32_t,
                           int64_t, CastKind::kPlain>);
    set(DTypeTag::Signed64, DTypeTag::Signed8, CastKind::kPlain,
        &launchCast<DTypeTag::Signed64, DTypeTag::Signed8, int64_t, int8_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Signed64, DTypeTag::Signed8, int64_t,
                           int8_t, CastKind::kPlain>);
    set(DTypeTag::Signed64, DTypeTag::Signed16, CastKind::kPlain,
        &launchCast<DTypeTag::Signed64, DTypeTag::Signed16, int64_t, int16_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Signed64, DTypeTag::Signed16, int64_t,
                           int16_t, CastKind::kPlain>);
    set(DTypeTag::Signed64, DTypeTag::Signed32, CastKind::kPlain,
        &launchCast<DTypeTag::Signed64, DTypeTag::Signed32, int64_t, int32_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Signed64, DTypeTag::Signed32, int64_t,
                           int32_t, CastKind::kPlain>);
    set(DTypeTag::Signed8, DTypeTag::UnSigned8, CastKind::kPlain,
        &launchCast<DTypeTag::Signed8, DTypeTag::UnSigned8, int8_t, uint8_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Signed8, DTypeTag::UnSigned8, int8_t,
                           uint8_t, CastKind::kPlain>);
    set(DTypeTag::Signed8, DTypeTag::UnSigned16, CastKind::kPlain,
        &launchCast<DTypeTag::Signed8, DTypeTag::UnSigned16, int8_t, uint16_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Signed8, DTypeTag::UnSigned16, int8_t,
                           uint16_t, CastKind::kPlain>);
    set(DTypeTag::Signed8, DTypeTag::UnSigned32, CastKind::kPlain,
        &launchCast<DTypeTag::Signed8, DTypeTag::UnSigned32, int8_t, uint32_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Signed8, DTypeTag::UnSigned32, int8_t,
                           uint32_t, CastKind::kPlain>);
    set(DTypeTag::Signed8, DTypeTag::UnSigned64, CastKind::kPlain,
        &launchCast<DTypeTag::Signed8, DTypeTag::UnSigned64, int8_t, uint64_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Signed8, DTypeTag::UnSigned64, int8_t,
                           uint64_t, CastKind::kPlain>);
    set(DTypeTag::Signed16, DTypeTag::UnSigned8, CastKind::kPlain,
        &launchCast<DTypeTag::Signed16, DTypeTag::UnSigned8, int16_t, uint8_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Signed16, DTypeTag::UnSigned8, int16_t,
                           uint8_t, CastKind::kPlain>);
    set(DTypeTag::Signed16, DTypeTag::UnSigned16, CastKind::kPlain,
        &launchCast<DTypeTag::Signed16, DTypeTag::UnSigned16, int16_t, uint16_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Signed16, DTypeTag::UnSigned16, int16_t,
                           uint16_t, CastKind::kPlain>);
    set(DTypeTag::Signed16, DTypeTag::UnSigned32, CastKind::kPlain,
        &launchCast<DTypeTag::Signed16, DTypeTag::UnSigned32, int16_t, uint32_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Signed16, DTypeTag::UnSigned32, int16_t,
                           uint32_t, CastKind::kPlain>);
    set(DTypeTag::Signed16, DTypeTag::UnSigned64, CastKind::kPlain,
        &launchCast<DTypeTag::Signed16, DTypeTag::UnSigned64, int16_t, uint64_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Signed16, DTypeTag::UnSigned64, int16_t,
                           uint64_t, CastKind::kPlain>);
    set(DTypeTag::Signed32, DTypeTag::UnSigned8, CastKind::kPlain,
        &launchCast<DTypeTag::Signed32, DTypeTag::UnSigned8, int32_t, uint8_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Signed32, DTypeTag::UnSigned8, int32_t,
                           uint8_t, CastKind::kPlain>);
    set(DTypeTag::Signed32, DTypeTag::UnSigned16, CastKind::kPlain,
        &launchCast<DTypeTag::Signed32, DTypeTag::UnSigned16, int32_t, uint16_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Signed32, DTypeTag::UnSigned16, int32_t,
                           uint16_t, CastKind::kPlain>);
    set(DTypeTag::Signed32, DTypeTag::UnSigned32, CastKind::kPlain,
        &launchCast<DTypeTag::Signed32, DTypeTag::UnSigned32, int32_t, uint32_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Signed32, DTypeTag::UnSigned32, int32_t,
                           uint32_t, CastKind::kPlain>);
    set(DTypeTag::Signed32, DTypeTag::UnSigned64, CastKind::kPlain,
        &launchCast<DTypeTag::Signed32, DTypeTag::UnSigned64, int32_t, uint64_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Signed32, DTypeTag::UnSigned64, int32_t,
                           uint64_t, CastKind::kPlain>);
    set(DTypeTag::Signed64, DTypeTag::UnSigned8, CastKind::kPlain,
        &launchCast<DTypeTag::Signed64, DTypeTag::UnSigned8, int64_t, uint8_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Signed64, DTypeTag::UnSigned8, int64_t,
                           uint8_t, CastKind::kPlain>);
    set(DTypeTag::Signed64, DTypeTag::UnSigned16, CastKind::kPlain,
        &launchCast<DTypeTag::Signed64, DTypeTag::UnSigned16, int64_t, uint16_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Signed64, DTypeTag::UnSigned16, int64_t,
                           uint16_t, CastKind::kPlain>);
    set(DTypeTag::Signed64, DTypeTag::UnSigned32, CastKind::kPlain,
        &launchCast<DTypeTag::Signed64, DTypeTag::UnSigned32, int64_t, uint32_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Signed64, DTypeTag::UnSigned32, int64_t,
                           uint32_t, CastKind::kPlain>);
    set(DTypeTag::Signed64, DTypeTag::UnSigned64, CastKind::kPlain,
        &launchCast<DTypeTag::Signed64, DTypeTag::UnSigned64, int64_t, uint64_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::Signed64, DTypeTag::UnSigned64, int64_t,
                           uint64_t, CastKind::kPlain>);
    set(DTypeTag::UnSigned8, DTypeTag::Float4E2M1fn, CastKind::kPack,
        &launchCast<DTypeTag::UnSigned8, DTypeTag::Float4E2M1fn, uint8_t,
                    uint8_t, CastKind::kPack>,
        &launchStridedCast<DTypeTag::UnSigned8, DTypeTag::Float4E2M1fn, uint8_t,
                           uint8_t, CastKind::kPack>);
    set(DTypeTag::UnSigned8, DTypeTag::Float8E4M3fn, CastKind::kPlain,
        &launchCast<DTypeTag::UnSigned8, DTypeTag::Float8E4M3fn, uint8_t,
                    uint8_t, CastKind::kPlain>,
        &launchStridedCast<DTypeTag::UnSigned8, DTypeTag::Float8E4M3fn, uint8_t,
                           uint8_t, CastKind::kPlain>);
    set(DTypeTag::UnSigned8, DTypeTag::Float8E5M2, CastKind::kPlain,
        &launchCast<DTypeTag::UnSigned8, DTypeTag::Float8E5M2, uint8_t, uint8_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::UnSigned8, DTypeTag::Float8E5M2, uint8_t,
                           uint8_t, CastKind::kPlain>);
    set(DTypeTag::UnSigned8, DTypeTag::Float16, CastKind::kPlain,
        &launchCast<DTypeTag::UnSigned8, DTypeTag::Float16, uint8_t, F16T,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::UnSigned8, DTypeTag::Float16, uint8_t,
                           F16T, CastKind::kPlain>);
    set(DTypeTag::UnSigned8, DTypeTag::BFloat16, CastKind::kPlain,
        &launchCast<DTypeTag::UnSigned8, DTypeTag::BFloat16, uint8_t, BF16T,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::UnSigned8, DTypeTag::BFloat16, uint8_t,
                           BF16T, CastKind::kPlain>);
    set(DTypeTag::UnSigned8, DTypeTag::Float32, CastKind::kPlain,
        &launchCast<DTypeTag::UnSigned8, DTypeTag::Float32, uint8_t, float,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::UnSigned8, DTypeTag::Float32, uint8_t,
                           float, CastKind::kPlain>);
    set(DTypeTag::UnSigned8, DTypeTag::Float64, CastKind::kPlain,
        &launchCast<DTypeTag::UnSigned8, DTypeTag::Float64, uint8_t, double,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::UnSigned8, DTypeTag::Float64, uint8_t,
                           double, CastKind::kPlain>);
    set(DTypeTag::UnSigned16, DTypeTag::Float4E2M1fn, CastKind::kPack,
        &launchCast<DTypeTag::UnSigned16, DTypeTag::Float4E2M1fn, uint16_t,
                    uint8_t, CastKind::kPack>,
        &launchStridedCast<DTypeTag::UnSigned16, DTypeTag::Float4E2M1fn,
                           uint16_t, uint8_t, CastKind::kPack>);
    set(DTypeTag::UnSigned16, DTypeTag::Float8E4M3fn, CastKind::kPlain,
        &launchCast<DTypeTag::UnSigned16, DTypeTag::Float8E4M3fn, uint16_t,
                    uint8_t, CastKind::kPlain>,
        &launchStridedCast<DTypeTag::UnSigned16, DTypeTag::Float8E4M3fn,
                           uint16_t, uint8_t, CastKind::kPlain>);
    set(DTypeTag::UnSigned16, DTypeTag::Float8E5M2, CastKind::kPlain,
        &launchCast<DTypeTag::UnSigned16, DTypeTag::Float8E5M2, uint16_t,
                    uint8_t, CastKind::kPlain>,
        &launchStridedCast<DTypeTag::UnSigned16, DTypeTag::Float8E5M2, uint16_t,
                           uint8_t, CastKind::kPlain>);
    set(DTypeTag::UnSigned16, DTypeTag::Float16, CastKind::kPlain,
        &launchCast<DTypeTag::UnSigned16, DTypeTag::Float16, uint16_t, F16T,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::UnSigned16, DTypeTag::Float16, uint16_t,
                           F16T, CastKind::kPlain>);
    set(DTypeTag::UnSigned16, DTypeTag::BFloat16, CastKind::kPlain,
        &launchCast<DTypeTag::UnSigned16, DTypeTag::BFloat16, uint16_t, BF16T,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::UnSigned16, DTypeTag::BFloat16, uint16_t,
                           BF16T, CastKind::kPlain>);
    set(DTypeTag::UnSigned16, DTypeTag::Float32, CastKind::kPlain,
        &launchCast<DTypeTag::UnSigned16, DTypeTag::Float32, uint16_t, float,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::UnSigned16, DTypeTag::Float32, uint16_t,
                           float, CastKind::kPlain>);
    set(DTypeTag::UnSigned16, DTypeTag::Float64, CastKind::kPlain,
        &launchCast<DTypeTag::UnSigned16, DTypeTag::Float64, uint16_t, double,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::UnSigned16, DTypeTag::Float64, uint16_t,
                           double, CastKind::kPlain>);
    set(DTypeTag::UnSigned32, DTypeTag::Float4E2M1fn, CastKind::kPack,
        &launchCast<DTypeTag::UnSigned32, DTypeTag::Float4E2M1fn, uint32_t,
                    uint8_t, CastKind::kPack>,
        &launchStridedCast<DTypeTag::UnSigned32, DTypeTag::Float4E2M1fn,
                           uint32_t, uint8_t, CastKind::kPack>);
    set(DTypeTag::UnSigned32, DTypeTag::Float8E4M3fn, CastKind::kPlain,
        &launchCast<DTypeTag::UnSigned32, DTypeTag::Float8E4M3fn, uint32_t,
                    uint8_t, CastKind::kPlain>,
        &launchStridedCast<DTypeTag::UnSigned32, DTypeTag::Float8E4M3fn,
                           uint32_t, uint8_t, CastKind::kPlain>);
    set(DTypeTag::UnSigned32, DTypeTag::Float8E5M2, CastKind::kPlain,
        &launchCast<DTypeTag::UnSigned32, DTypeTag::Float8E5M2, uint32_t,
                    uint8_t, CastKind::kPlain>,
        &launchStridedCast<DTypeTag::UnSigned32, DTypeTag::Float8E5M2, uint32_t,
                           uint8_t, CastKind::kPlain>);
    set(DTypeTag::UnSigned32, DTypeTag::Float16, CastKind::kPlain,
        &launchCast<DTypeTag::UnSigned32, DTypeTag::Float16, uint32_t, F16T,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::UnSigned32, DTypeTag::Float16, uint32_t,
                           F16T, CastKind::kPlain>);
    set(DTypeTag::UnSigned32, DTypeTag::BFloat16, CastKind::kPlain,
        &launchCast<DTypeTag::UnSigned32, DTypeTag::BFloat16, uint32_t, BF16T,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::UnSigned32, DTypeTag::BFloat16, uint32_t,
                           BF16T, CastKind::kPlain>);
    set(DTypeTag::UnSigned32, DTypeTag::Float32, CastKind::kPlain,
        &launchCast<DTypeTag::UnSigned32, DTypeTag::Float32, uint32_t, float,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::UnSigned32, DTypeTag::Float32, uint32_t,
                           float, CastKind::kPlain>);
    set(DTypeTag::UnSigned32, DTypeTag::Float64, CastKind::kPlain,
        &launchCast<DTypeTag::UnSigned32, DTypeTag::Float64, uint32_t, double,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::UnSigned32, DTypeTag::Float64, uint32_t,
                           double, CastKind::kPlain>);
    set(DTypeTag::UnSigned64, DTypeTag::Float4E2M1fn, CastKind::kPack,
        &launchCast<DTypeTag::UnSigned64, DTypeTag::Float4E2M1fn, uint64_t,
                    uint8_t, CastKind::kPack>,
        &launchStridedCast<DTypeTag::UnSigned64, DTypeTag::Float4E2M1fn,
                           uint64_t, uint8_t, CastKind::kPack>);
    set(DTypeTag::UnSigned64, DTypeTag::Float8E4M3fn, CastKind::kPlain,
        &launchCast<DTypeTag::UnSigned64, DTypeTag::Float8E4M3fn, uint64_t,
                    uint8_t, CastKind::kPlain>,
        &launchStridedCast<DTypeTag::UnSigned64, DTypeTag::Float8E4M3fn,
                           uint64_t, uint8_t, CastKind::kPlain>);
    set(DTypeTag::UnSigned64, DTypeTag::Float8E5M2, CastKind::kPlain,
        &launchCast<DTypeTag::UnSigned64, DTypeTag::Float8E5M2, uint64_t,
                    uint8_t, CastKind::kPlain>,
        &launchStridedCast<DTypeTag::UnSigned64, DTypeTag::Float8E5M2, uint64_t,
                           uint8_t, CastKind::kPlain>);
    set(DTypeTag::UnSigned64, DTypeTag::Float16, CastKind::kPlain,
        &launchCast<DTypeTag::UnSigned64, DTypeTag::Float16, uint64_t, F16T,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::UnSigned64, DTypeTag::Float16, uint64_t,
                           F16T, CastKind::kPlain>);
    set(DTypeTag::UnSigned64, DTypeTag::BFloat16, CastKind::kPlain,
        &launchCast<DTypeTag::UnSigned64, DTypeTag::BFloat16, uint64_t, BF16T,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::UnSigned64, DTypeTag::BFloat16, uint64_t,
                           BF16T, CastKind::kPlain>);
    set(DTypeTag::UnSigned64, DTypeTag::Float32, CastKind::kPlain,
        &launchCast<DTypeTag::UnSigned64, DTypeTag::Float32, uint64_t, float,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::UnSigned64, DTypeTag::Float32, uint64_t,
                           float, CastKind::kPlain>);
    set(DTypeTag::UnSigned64, DTypeTag::Float64, CastKind::kPlain,
        &launchCast<DTypeTag::UnSigned64, DTypeTag::Float64, uint64_t, double,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::UnSigned64, DTypeTag::Float64, uint64_t,
                           double, CastKind::kPlain>);
    set(DTypeTag::UnSigned8, DTypeTag::Signed8, CastKind::kPlain,
        &launchCast<DTypeTag::UnSigned8, DTypeTag::Signed8, uint8_t, int8_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::UnSigned8, DTypeTag::Signed8, uint8_t,
                           int8_t, CastKind::kPlain>);
    set(DTypeTag::UnSigned8, DTypeTag::Signed16, CastKind::kPlain,
        &launchCast<DTypeTag::UnSigned8, DTypeTag::Signed16, uint8_t, int16_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::UnSigned8, DTypeTag::Signed16, uint8_t,
                           int16_t, CastKind::kPlain>);
    set(DTypeTag::UnSigned8, DTypeTag::Signed32, CastKind::kPlain,
        &launchCast<DTypeTag::UnSigned8, DTypeTag::Signed32, uint8_t, int32_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::UnSigned8, DTypeTag::Signed32, uint8_t,
                           int32_t, CastKind::kPlain>);
    set(DTypeTag::UnSigned8, DTypeTag::Signed64, CastKind::kPlain,
        &launchCast<DTypeTag::UnSigned8, DTypeTag::Signed64, uint8_t, int64_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::UnSigned8, DTypeTag::Signed64, uint8_t,
                           int64_t, CastKind::kPlain>);
    set(DTypeTag::UnSigned16, DTypeTag::Signed8, CastKind::kPlain,
        &launchCast<DTypeTag::UnSigned16, DTypeTag::Signed8, uint16_t, int8_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::UnSigned16, DTypeTag::Signed8, uint16_t,
                           int8_t, CastKind::kPlain>);
    set(DTypeTag::UnSigned16, DTypeTag::Signed16, CastKind::kPlain,
        &launchCast<DTypeTag::UnSigned16, DTypeTag::Signed16, uint16_t, int16_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::UnSigned16, DTypeTag::Signed16, uint16_t,
                           int16_t, CastKind::kPlain>);
    set(DTypeTag::UnSigned16, DTypeTag::Signed32, CastKind::kPlain,
        &launchCast<DTypeTag::UnSigned16, DTypeTag::Signed32, uint16_t, int32_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::UnSigned16, DTypeTag::Signed32, uint16_t,
                           int32_t, CastKind::kPlain>);
    set(DTypeTag::UnSigned16, DTypeTag::Signed64, CastKind::kPlain,
        &launchCast<DTypeTag::UnSigned16, DTypeTag::Signed64, uint16_t, int64_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::UnSigned16, DTypeTag::Signed64, uint16_t,
                           int64_t, CastKind::kPlain>);
    set(DTypeTag::UnSigned32, DTypeTag::Signed8, CastKind::kPlain,
        &launchCast<DTypeTag::UnSigned32, DTypeTag::Signed8, uint32_t, int8_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::UnSigned32, DTypeTag::Signed8, uint32_t,
                           int8_t, CastKind::kPlain>);
    set(DTypeTag::UnSigned32, DTypeTag::Signed16, CastKind::kPlain,
        &launchCast<DTypeTag::UnSigned32, DTypeTag::Signed16, uint32_t, int16_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::UnSigned32, DTypeTag::Signed16, uint32_t,
                           int16_t, CastKind::kPlain>);
    set(DTypeTag::UnSigned32, DTypeTag::Signed32, CastKind::kPlain,
        &launchCast<DTypeTag::UnSigned32, DTypeTag::Signed32, uint32_t, int32_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::UnSigned32, DTypeTag::Signed32, uint32_t,
                           int32_t, CastKind::kPlain>);
    set(DTypeTag::UnSigned32, DTypeTag::Signed64, CastKind::kPlain,
        &launchCast<DTypeTag::UnSigned32, DTypeTag::Signed64, uint32_t, int64_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::UnSigned32, DTypeTag::Signed64, uint32_t,
                           int64_t, CastKind::kPlain>);
    set(DTypeTag::UnSigned64, DTypeTag::Signed8, CastKind::kPlain,
        &launchCast<DTypeTag::UnSigned64, DTypeTag::Signed8, uint64_t, int8_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::UnSigned64, DTypeTag::Signed8, uint64_t,
                           int8_t, CastKind::kPlain>);
    set(DTypeTag::UnSigned64, DTypeTag::Signed16, CastKind::kPlain,
        &launchCast<DTypeTag::UnSigned64, DTypeTag::Signed16, uint64_t, int16_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::UnSigned64, DTypeTag::Signed16, uint64_t,
                           int16_t, CastKind::kPlain>);
    set(DTypeTag::UnSigned64, DTypeTag::Signed32, CastKind::kPlain,
        &launchCast<DTypeTag::UnSigned64, DTypeTag::Signed32, uint64_t, int32_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::UnSigned64, DTypeTag::Signed32, uint64_t,
                           int32_t, CastKind::kPlain>);
    set(DTypeTag::UnSigned64, DTypeTag::Signed64, CastKind::kPlain,
        &launchCast<DTypeTag::UnSigned64, DTypeTag::Signed64, uint64_t, int64_t,
                    CastKind::kPlain>,
        &launchStridedCast<DTypeTag::UnSigned64, DTypeTag::Signed64, uint64_t,
                           int64_t, CastKind::kPlain>);
    set(DTypeTag::UnSigned8, DTypeTag::UnSigned16, CastKind::kPlain,
        &launchCast<DTypeTag::UnSigned8, DTypeTag::UnSigned16, uint8_t,
                    uint16_t, CastKind::kPlain>,
        &launchStridedCast<DTypeTag::UnSigned8, DTypeTag::UnSigned16, uint8_t,
                           uint16_t, CastKind::kPlain>);
    set(DTypeTag::UnSigned8, DTypeTag::UnSigned32, CastKind::kPlain,
        &launchCast<DTypeTag::UnSigned8, DTypeTag::UnSigned32, uint8_t,
                    uint32_t, CastKind::kPlain>,
        &launchStridedCast<DTypeTag::UnSigned8, DTypeTag::UnSigned32, uint8_t,
                           uint32_t, CastKind::kPlain>);
    set(DTypeTag::UnSigned8, DTypeTag::UnSigned64, CastKind::kPlain,
        &launchCast<DTypeTag::UnSigned8, DTypeTag::UnSigned64, uint8_t,
                    uint64_t, CastKind::kPlain>,
        &launchStridedCast<DTypeTag::UnSigned8, DTypeTag::UnSigned64, uint8_t,
                           uint64_t, CastKind::kPlain>);
    set(DTypeTag::UnSigned16, DTypeTag::UnSigned8, CastKind::kPlain,
        &launchCast<DTypeTag::UnSigned16, DTypeTag::UnSigned8, uint16_t,
                    uint8_t, CastKind::kPlain>,
        &launchStridedCast<DTypeTag::UnSigned16, DTypeTag::UnSigned8, uint16_t,
                           uint8_t, CastKind::kPlain>);
    set(DTypeTag::UnSigned16, DTypeTag::UnSigned32, CastKind::kPlain,
        &launchCast<DTypeTag::UnSigned16, DTypeTag::UnSigned32, uint16_t,
                    uint32_t, CastKind::kPlain>,
        &launchStridedCast<DTypeTag::UnSigned16, DTypeTag::UnSigned32, uint16_t,
                           uint32_t, CastKind::kPlain>);
    set(DTypeTag::UnSigned16, DTypeTag::UnSigned64, CastKind::kPlain,
        &launchCast<DTypeTag::UnSigned16, DTypeTag::UnSigned64, uint16_t,
                    uint64_t, CastKind::kPlain>,
        &launchStridedCast<DTypeTag::UnSigned16, DTypeTag::UnSigned64, uint16_t,
                           uint64_t, CastKind::kPlain>);
    set(DTypeTag::UnSigned32, DTypeTag::UnSigned8, CastKind::kPlain,
        &launchCast<DTypeTag::UnSigned32, DTypeTag::UnSigned8, uint32_t,
                    uint8_t, CastKind::kPlain>,
        &launchStridedCast<DTypeTag::UnSigned32, DTypeTag::UnSigned8, uint32_t,
                           uint8_t, CastKind::kPlain>);
    set(DTypeTag::UnSigned32, DTypeTag::UnSigned16, CastKind::kPlain,
        &launchCast<DTypeTag::UnSigned32, DTypeTag::UnSigned16, uint32_t,
                    uint16_t, CastKind::kPlain>,
        &launchStridedCast<DTypeTag::UnSigned32, DTypeTag::UnSigned16, uint32_t,
                           uint16_t, CastKind::kPlain>);
    set(DTypeTag::UnSigned32, DTypeTag::UnSigned64, CastKind::kPlain,
        &launchCast<DTypeTag::UnSigned32, DTypeTag::UnSigned64, uint32_t,
                    uint64_t, CastKind::kPlain>,
        &launchStridedCast<DTypeTag::UnSigned32, DTypeTag::UnSigned64, uint32_t,
                           uint64_t, CastKind::kPlain>);
    set(DTypeTag::UnSigned64, DTypeTag::UnSigned8, CastKind::kPlain,
        &launchCast<DTypeTag::UnSigned64, DTypeTag::UnSigned8, uint64_t,
                    uint8_t, CastKind::kPlain>,
        &launchStridedCast<DTypeTag::UnSigned64, DTypeTag::UnSigned8, uint64_t,
                           uint8_t, CastKind::kPlain>);
    set(DTypeTag::UnSigned64, DTypeTag::UnSigned16, CastKind::kPlain,
        &launchCast<DTypeTag::UnSigned64, DTypeTag::UnSigned16, uint64_t,
                    uint16_t, CastKind::kPlain>,
        &launchStridedCast<DTypeTag::UnSigned64, DTypeTag::UnSigned16, uint64_t,
                           uint16_t, CastKind::kPlain>);
    set(DTypeTag::UnSigned64, DTypeTag::UnSigned32, CastKind::kPlain,
        &launchCast<DTypeTag::UnSigned64, DTypeTag::UnSigned32, uint64_t,
                    uint32_t, CastKind::kPlain>,
        &launchStridedCast<DTypeTag::UnSigned64, DTypeTag::UnSigned32, uint64_t,
                           uint32_t, CastKind::kPlain>);
    return table;
  }();
  return kTable;
}

#endif

} // namespace

#ifndef __CUDA_ARCH__
/**
 * @brief Launch a dtype casting kernel on the CUDA device.
 *
 * @details
 * Backend-specific entry point called by @ref launchDtypeCastingKernel.
 * Selects the conversion from the runtime dtype pair through a dense
 * `[src][dst]` table covering all 212 supported pairs, chooses the dense
 * or strided source launcher, sizes the grid with
 * @ref ncore::heuristics::kernels::resolveLaunchConfig() from the
 * detected device properties, then launches the respective kernel.
 * Grid-stride loops keep every grid size correct; the helper only
 * tunes how the work spreads across the machine.
 *
 * @param[in]  src  Source tensor.  Must reside in CUDA device memory
 *                  with a supported source dtype; may be strided, a
 *                  broadcast view, or carry a byte offset.
 * @param[in,out] dst  Dense row-major destination tensor.  Must reside
 *                     in CUDA device memory, have the target dtype, and
 *                     match @p src in logical shape.
 * @param[in]     stream  CUDA stream that receives the launch, normally
 *                        the device engine stream.
 *
 * @return @ref novaSuccess on success, or an error status if the shape
 *         or device properties cannot be resolved.
 *
 * @pre  Both @p src and @p dst must be allocated on the CUDA device.
 * @pre  The source and destination dtype pair must be supported.
 * @pre  @p dst must be dense, contiguous, and have no byte offset.
 * @post On success, @p dst contains the casted elements.
 *
 * @see launchDtypeCastingKernel()  Device-agnostic dispatch entry point.
 */
novaStatus_t launchCudaDtypeCastingKernel(const Tensor *src, Tensor *dst,
                                          cudaStream_t stream) {
  const unsigned srcTag = static_cast<unsigned>(src->dtype.tag);
  const unsigned dstTag = static_cast<unsigned>(dst->dtype.tag);
  const CastEntry &entry = castTable()[srcTag][dstTag];
  const bool srcPacked = entry.kind == CastKind::kUnpack;
  const bool dstPacked = entry.kind == CastKind::kPack;
  bool shapeMatches = false;
  if (srcPacked && !dstPacked) {
    shapeMatches = src->size <= std::numeric_limits<size_t>::max() / 2U &&
                   dst->size == src->size * 2U;
  } else if (!srcPacked && dstPacked) {
    shapeMatches = dst->size <= std::numeric_limits<size_t>::max() / 2U &&
                   src->size == dst->size * 2U;
  } else {
    shapeMatches = src->size == dst->size;
  }
  if (!shapeMatches) {
    return error(novaShapeMismatch, nullptr);
  }
  if (src->size == 0U || dst->size == 0U) {
    return ok();
  }
  if (is_contiguous(src) && (src->offset % src->item_size) == 0U) {
    return entry.dense(src, dst, stream);
  }
  return entry.strided(src, dst, stream);
}

#endif

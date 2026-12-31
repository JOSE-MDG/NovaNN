/**
 * @file fill.h
 * @brief CPU fill entry point and per-ISA variant descriptor.
 *
 * @details
 * A fill writes one value into every element of an existing tensor.
 * The storage is neither replaced nor resized. Dispatch picks the
 * contiguous or strided path. Contiguous tables are ISA-tiered and end
 * with a portable scalar fallback; strided tables hold one portable map
 * per dtype, since arbitrary byte strides offer no ISA-specific path.
 *
 * Naming convention:
 *   @c fill_contiguous_map_<dtype>_<isa>() – contiguous ISA variant
 *   @c fill_contiguous_map_<dtype>_scalar() – portable fallback
 *   @c fill_strided_map_<dtype>() – strided map, one per dtype
 *
 * Type abbreviations used in identifiers:
 *   @c f64       = float64          (double-precision)
 *   @c f32       = float32          (single-precision)
 *   @c fp16      = float16          (IEEE 754 half-precision)
 *   @c bf16      = bfloat16         (Brain Float 16)
 *   @c fp8e4m3   = float8_e4m3fn    (FP8 E4M3FN 8-bit)
 *   @c fp8e5m2   = float8_e5m2      (FP8 E5M2 8-bit)
 *   @c s8/s16/s32/s64 = int8 / int16 / int32 / int64
 *   @c u8/u16/u32/u64 = uint8 / uint16 / uint32 / uint64
 *
 * @see simd.h   ISA masks used by the variant descriptor.
 */

#pragma once

#include <ncore/core/status.h>
#include <ncore/simd/simd.h>
#include <ncore/tensor.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Map function behind one fill variant.
 *
 * @details
 * The variant's dtype decides how the value is read. The map reports
 * failures through the caller's status.
 */
typedef void (*FillFunc)(Tensor *, const data_ptr, novaStatus_t *);

/**
 * @struct FillVariant
 *
 * @brief Fill variant pairing an ISA requirement with a map.
 */
typedef struct {
  SimdVariant base; ///< ISA requirement, must stay the first member.
  FillFunc fn;      ///< Map invoked when the requirement is met.
} FillVariant;

/**
 * @struct FillParams
 * @brief Parameters of the CPU fill.
 *
 * @details
 * One struct carries every argument, so every operation entry point
 * keeps the shape @c op(const OpParams *): the dispatch layer builds
 * the struct and calls the operation through it.
 */
typedef struct {
  Tensor *ten;    ///< Destination tensor, filled in place.
  data_ptr value; ///< Value to write, interpreted by the tensor's dtype.
} FillParams;

/**
 * @brief Fill @p params.ten with @p params.value on the CPU.
 *
 * @details
 * The entry point selects a variant from the tensor's dtype table and
 * runs it through the contiguous or strided path. The tensor's version
 * counter advances once on success.
 *
 * @param[in] params Destination tensor and value to write.
 *
 * @pre @p params.ten must not be @c nullptr and hold allocated CPU
 *      storage.
 * @pre @p params.value must reference at least the tensor's item size
 *      readable bytes.
 *
 * @return Status with @c err set to @c novaSuccess on success.
 */
novaStatus_t fill_cpu_impl(const FillParams *params);

#ifdef __cplusplus
}
#endif

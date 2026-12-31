/**
 * @file sum.h
 * @brief Native CPU leaf of the sum reduction and per-ISA variant descriptor.
 *
 * @details
 * The portable implementation selected when no vendor rung serves
 * the call. It consumes the same canonical problem as the vendor
 * leaves (see @c canonical.h): the input is cast to the compute
 * dtype when the call asks for one, empty and size-1 reductions
 * settle directly, and every other problem resolves the map for its
 * canonical profile and runs it.
 *
 * Naming convention:
 *   @c sum_contiguous_map_<dtype>_<isa>() – contiguous ISA variant
 *   @c sum_contiguous_map_<dtype>_scalar() – portable fallback
 *   @c sum_chunked_map_<dtype>() – dense reduced inner run
 *   @c sum_column_map_<dtype>() – dense idle suffix
 *   @c sum_strided_loop_<dtype>() – strided map, one per dtype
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
 * @see simd.h        ISA masks used by the variant descriptor.
 */

#pragma once

#include <ncore/core/status.h>
#include <ncore/headeronly/ops/reduction/canonical.h>
#include <ncore/ops/reduction/punary.h>
#include <ncore/simd/simd.h>
#include <ncore/tensor.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @typedef SumFunc
 * @brief Sum-specific alias of @ref ReduceFunc.
 *
 * @details
 * The sum leaf resolves maps of the generic reduction signature; the
 * alias names them for the sum operation without forking the type.
 * Contiguous maps require the trailing reduced run to be dense;
 * chunked and column maps cover the dense profiles of the remaining
 * forms; strided maps accept any form. Selection lives in the native
 * CPU leaf.
 */
typedef ReduceFunc SumFunc;

/**
 * @struct SumVariant
 * @brief Sum variant pairing an ISA requirement with a map.
 */
typedef struct {
  SimdVariant base; ///< ISA requirement, must stay the first member.
  SumFunc fn;       ///< Map invoked when the requirement is met.
} SumVariant;

/**
 * @brief Run the generic CPU leaf of a sum.
 *
 * @details
 * Called only after dispatch selected this rung, with traversal
 * params whose config already passed validation. An empty output
 * succeeds untouched, and a zero-sized reduced dimension writes
 * the additive identity. The input is cast to the compute dtype
 * when the call asks for one, released on every path out; a
 * reduction of total size 1 then copies the cast operand
 * respecting strides instead of reducing. Everything else resolves
 * the map for its canonical profile and runs it before releasing
 * the cast view.
 *
 * @param[in] params  Traversal sum parameters.
 *
 * @return @ref novaDtypeNotSupported for an unsupported compute dtype,
 *         @ref novaInvalidMemoryLayout when the problem cannot be
 *         canonicalized, @ref novaSuccess when the call is served, or
 *         the fill, cast, copy, or map failure that stopped it.
 */
novaStatus_t sum_cpu_impl(const TraversalSumOpParams *params);

#ifdef __cplusplus
}
#endif

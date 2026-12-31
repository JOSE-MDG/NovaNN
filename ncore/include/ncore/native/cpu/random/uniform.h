/**
 * @file uniform.h
 * @brief CPU uniform operation entry point and per-ISA variants.
 *
 * @details
 * The operation fills a tensor that already exists: the storage is
 * neither replaced nor resized. The public @ref uniform() entry owns
 * parameter, layout and range validation; this CPU leaf receives the
 * resolved execution values and performs the fill computation.
 */

#pragma once

#include <stdbool.h>

#include <ncore/core/status.h>
#include <ncore/headeronly/macros.h>
#include <ncore/headeronly/rand/uniform_math.h>
#include <ncore/headeronly/tensor_utils.h>
#include <ncore/rand/generator.h>
#include <ncore/rand/uniform.h>
#include <ncore/simd/simd.h>
#include <ncore/tensor.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @struct UniformCpuExecParams
 * @brief Validated execution values for one CPU uniform fill.
 */
typedef struct {
  Tensor *ten;                 ///< Validated destination tensor.
  const CollapsedView *layout; ///< Collapsed layout for the scatter path.
  bool contiguous;             ///< Destination storage is row-major contiguous.
  UniformRangeU32 range32;     ///< Resolved range for 32-bit-sourced dtypes.
  double base64;               ///< Lower end for Float64.
  double span64;               ///< Width for Float64.
  Generator_ *generator;       ///< Private generator, or null for the default.
} UniformCpuExecParams;

/**
 * @typedef UniformFunc
 * @brief Signature of a CPU uniform operation.
 *
 * @details
 * The operation fills the destination in place and reports through the
 * status pointer.
 *
 * @param[in]  params Validated execution values.
 * @param[out] st     Caller-owned status. Must not be @c nullptr.
 */
typedef void (*UniformFunc)(const UniformCpuExecParams *params,
                            novaStatus_t *st);

/**
 * @struct UniformVariant
 * @brief Operation entry point paired with the instruction set it needs.
 *
 * @remarks
 * @ref base must stay the first member: @ref SIMD_SELECT scans arrays of
 * this type through the embedded descriptor.
 */
typedef struct {
  SimdVariant base; ///< Instruction-set requirement.
  UniformFunc fn;   ///< Operation entry point.
} UniformVariant;

static_assert(alignof(UniformVariant) == alignof(SimdVariant),
              "UniformVariant must match SimdVariant alignment");

/**
 * @brief Fill @p params->ten with uniform samples.
 *
 * @details
 * The caller provides a live CPU tensor of a floating point type whose
 * parameters, layout and interval were already validated by
 * @ref uniform(). Contiguous layouts use the SIMD variants; strided
 * layouts scatter samples in logical row-major order. Both honor the
 * tensor's byte offset.
 *
 * @param[in] params Validated execution values.
 *
 * @pre @p params and @p params->ten are non-null.
 * @pre @p params->ten is an allocated CPU floating tensor whose layout and
 *      range were validated by @ref uniform().
 *
 * @return Status with @c err set to @c novaSuccess on success.
 */
novaStatus_t uniform_cpu_impl(const UniformCpuExecParams *params);

#ifdef __cplusplus
}
#endif

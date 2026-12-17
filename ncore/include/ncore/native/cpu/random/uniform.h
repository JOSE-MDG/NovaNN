/**
 * @file uniform.h
 * @brief CPU uniform operation entry point and per-ISA variants.
 *
 * @details
 * The operation fills a tensor that already exists: the storage is
 * neither replaced nor resized. The per-ISA variants are declared
 * here so a harness can exercise each instruction set on hosts that
 * do not run it.
 */

#pragma once

#include <ncore/core/status.h>
#include <ncore/headeronly/macros.h>
#include <ncore/rand/generator.h>
#include <ncore/simd/simd.h>
#include <ncore/tensor.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @typedef UniformFunc
 * @brief Signature of a CPU uniform operation.
 *
 * @details
 * The operation fills the destination in place and reports through the
 * status pointer.
 *
 * @param[in]  ten        Destination tensor, filled in place. Must be a
 *                        live CPU tensor of a floating point type whose
 *                        elements are contiguous.
 * @param[in]  low        Lower bound of the sampling interval.
 * @param[in]  high       Exclusive upper bound of the sampling interval.
 * @param[in]  generator  Private generator, or null for the process
 *                        default. Must live on the tensor's device.
 * @param[out] st         Caller-owned status. Must not be @c nullptr.
 */
typedef void (*UniformFunc)(Tensor *, float, float, Generator_ *,
                            novaStatus_t *);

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
 * @struct UniformParams
 * @brief Parameters of the CPU uniform fill.
 *
 * @details
 * One struct carries every argument, so every operation entry point
 * keeps the shape @c op(const OpParams *): the dispatch layer builds
 * the struct and calls the operation through it.
 */
typedef struct {
  Tensor *ten;           ///< Destination tensor, filled in place.
  float low;             ///< Lower bound of the sampling interval.
  float high;            ///< Exclusive upper bound of the interval.
  Generator_ *generator; ///< Private generator, or null for the default.
} UniformParams;

/**
 * @brief Fill @p params.ten with uniform samples drawn from
 *        [@p params.low, @p params.high).
 *
 * @details
 * The samples land in the tensor's own storage, so the call is
 * in-place. Without a private generator the live process default is
 * consumed, which advances the shared stream.
 *
 * The caller provides a live CPU tensor of a floating point type
 * and a generator that lives on the same device.
 *
 * @param[in] params Destination tensor, sampling interval, and
 *                   generator handle.
 *
 * @return Status with @c err set to @c novaSuccess on success.
 */
novaStatus_t uniform_cpu_impl(const UniformParams *params);
#ifdef __cplusplus
}
#endif

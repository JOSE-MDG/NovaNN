/**
 * @file uniform.h
 * @brief Public uniform fill operation and its parameters.
 *
 * @details
 * Declares the placement-independent entry point for uniform fills.
 * Future random operations expose their parameter structs from the same
 * rand header family.
 */

#pragma once

#include <stddef.h>
#include <stdint.h>

#include <ncore/core/device.h>
#include <ncore/core/dtype.h>
#include <ncore/core/status.h>
#include <ncore/headeronly/macros.h>
#include <ncore/rand/generator.h>
#include <ncore/tensor.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @struct UniformParams
 * @brief Parameters of a uniform fill.
 *
 * @details
 * One struct carries every argument, so the public operation keeps the
 * @c op(const OpParams *) shape shared with future random operations.
 */
typedef struct {
  Tensor *ten;           ///< Destination tensor, filled in place.
  float low;             ///< Lower bound of the sampling interval.
  float high;            ///< Exclusive upper bound of the interval.
  Generator_ *generator; ///< Private generator, or null for the default.
} UniformParams;

/**
 * @brief Fill @p params->ten with uniform samples in
 *        [@p params->low, @p params->high).
 *
 * @details
 * The destination is filled in place on its placement. Host tensors use
 * the CPU operation, device tensors launch the native GPU kernel, and
 * META tensors succeed without touching storage while still advancing
 * their version counter. Contiguous and non-overlapping strided layouts
 * are supported, including the tensor's byte offset. Validation of
 * dtype, layout, range, placement and generator happens once here; the
 * version counter advances once on success.
 *
 * @param[in] params Destination tensor, sampling interval, and generator.
 *
 * @pre @p params and @p params->ten are non-null; callers own that
 *      contract.
 *
 * @return Status with @c err set to @c novaSuccess on success, or the
 *         validation, generator, layout, or backend failure.
 */
novaStatus_t uniform(const UniformParams *params);

#ifdef __cplusplus
}
#endif

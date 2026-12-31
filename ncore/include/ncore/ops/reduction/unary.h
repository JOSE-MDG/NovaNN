/**
 * @file unary.h
 * @brief Entry points of the unary reduction operations.
 *
 * Declares the public @c <op>_op() functions of unary reductions.
 */

#pragma once

#include <ncore/core/status.h>

#include "punary.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Sum @p params->input over its axes into @p params->output.
 *
 * @details
 * Dispatches by operand placement: meta tensors confirm the call
 * without touching storage, host tensors run a CPU rung, device
 * tensors a GPU rung.
 * Library constructors must complete before the first call.
 *
 * @param[in] params  Sum parameters.
 *
 * @return @ref novaStatus_t with @ref novaInvalidPointer for null
 *         operands, @ref novaInvalidValue for bad axes,
 *         @ref novaInvalidShape or @ref novaInvalidDtype for a
 *         mismatched output, or the routed rung's status.
 */
novaStatus_t sum_op(const SumOpParams *params);

#ifdef __cplusplus
}
#endif

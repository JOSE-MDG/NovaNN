/**
 * @file sum.h
 * @brief oneDNN leaf of the sum reduction.
 *
 * @details
 * The vendor implementation selected when the oneDNN rung serves
 * the call. It consumes the canonical problem of the dispatch
 * (see @c canonical.h ): the input is cast to the compute dtype
 * when the call asks for one, empty and size-1 reductions settle
 * directly, and every other problem runs its cached primitive
 * (see @c CacheReduce.h ).
 *
 * @see Sum.c  Leaf implementation.
 */

#pragma once

#include <ncore/core/status.h>
#include <ncore/ops/ops.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Run the oneDNN leaf of a sum.
 *
 * @details
 * Called only after dispatch selected this rung. An empty output
 * and a zero-sized reduced dimension settle directly (success,
 * and the additive identity respectively); so do reductions of
 * total size 1, which copy the cast operand respecting strides.
 * Anything else runs the cached primitive; a primitive that
 * cannot be created is reported back for the dispatch to descend.
 *
 * @param[in] params  Traversal sum parameters.
 *
 * @return @ref novaStepDown when oneDNN cannot serve the call
 *         (the dispatch descends); the rung status otherwise.
 */
novaStatus_t sum_dnnl_impl(const TraversalSumOpParams *params);

#ifdef __cplusplus
}
#endif

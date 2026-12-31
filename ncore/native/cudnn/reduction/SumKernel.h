/**
 * @file SumKernel.h
 * @brief cuDNN leaf of the sum reduction.
 *
 * @details
 * The vendor implementation selected when the cuDNN rung serves
 * the call. It consumes the canonical problem of the dispatch
 * (see @c canonical.h) and reports @ref novaStepDown whenever
 * cuDNN cannot serve it, so the ladder descends.
 *
 * @see SumKernel.cpp  Leaf implementation.
 */

#pragma once

#include <ncore/core/status.h>
#include <ncore/core/traversal.h>
#include <ncore/ops/reduction/punary.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Run the cuDNN leaf of a sum.
 *
 * @details
 * Called only after dispatch selected this rung. A plan that
 * cannot be created is reported back for the dispatch to descend.
 *
 * @param[in] params  Traversal sum parameters.
 *
 * @return @ref novaStepDown when cuDNN cannot serve the call
 *         (the dispatch descends); the rung status otherwise.
 */
novaStatus_t launchCuDNNSumKernel(const TraversalSumOpParams *params);

#ifdef __cplusplus
}
#endif

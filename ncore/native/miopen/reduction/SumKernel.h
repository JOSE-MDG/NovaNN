/**
 * @file SumKernel.h
 * @brief MIOpen leaf of the sum reduction.
 *
 * @details
 * The vendor implementation selected when the MIOpen rung serves
 * the call. It consumes the canonical problem of the dispatch
 * (see @c canonical.h) and reports @ref novaStepDown whenever
 * MIOpen cannot serve it, so the ladder descends.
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
 * @brief Run the MIOpen leaf of a sum.
 *
 * @details
 * Called only after dispatch selected this rung. A reduction the
 * library cannot serve is reported back for the dispatch to descend.
 *
 * @param[in] params  Traversal sum parameters.
 *
 * @return @ref novaStepDown when MIOpen cannot serve the call
 *         (the dispatch descends); the rung status otherwise.
 */
novaStatus_t launchMIOpenSumKernel(const TraversalSumOpParams *params);

#ifdef __cplusplus
}
#endif

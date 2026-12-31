/**
 * @file sum.h
 * @brief GPU launch of the sum reduction.
 *
 * @details
 * Device-agnostic launch declared here; the per-backend kernels
 * and vendor rungs implement it behind the dispatch layer. Each
 * selected rung consumes the canonical problem of the dispatch
 * (see @c canonical.h) and reports @ref novaStepDown whenever it
 * cannot serve the call, so the ladder descends.
 *
 * @see SumDispatchImpl.cpp  Launch implementation.
 */

#pragma once

#include <ncore/core/backend.h>
#include <ncore/core/status.h>
#include <ncore/ops/ops.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Launch the GPU sum kernel of one rung.
 *
 * @details
 * Called only after dispatch selected a GPU rung. The per-backend
 * kernels and vendor rungs implement the launch behind dispatch;
 * a rung that cannot serve the call reports @ref novaStepDown so
 * the ladder descends to the next candidate.
 *
 * @param[in] params   Traversal sum parameters.
 * @param[in] backend  Selected GPU rung.
 *
 * @return @ref novaStepDown when the selected rung cannot serve
 *         the call; the rung status otherwise.
 */
novaStatus_t launchSumKernel(const TraversalSumOpParams *params,
                             BackendTag backend);

#ifdef __cplusplus
}
#endif

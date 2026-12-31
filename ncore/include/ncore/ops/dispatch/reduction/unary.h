/**
 * @file unary.h
 * @brief CPU and GPU dispatch of the unary reduction operations.
 *
 * Each dispatch evaluates the rung ladder of its queue and runs the
 * selected leaf.
 */

#pragma once

#include <ncore/core/status.h>
#include <ncore/ops/reduction/punary.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Run the CPU dispatch of a sum.
 *
 * @details
 * Evaluates the CPU ladder (backend availability, supported kind,
 * and per-rung dtype capability) and runs the selected rung,
 * descending on not-implemented.
 *
 * @param[in] params  Traversal sum parameters.
 *
 * @return The selected rung's status; a rung that reports
 *         not-implemented descends, so the last rung's status is
 *         reported when none serves.
 */
novaStatus_t sum_cpu_dispatch(const TraversalSumOpParams *params);

/**
 * @brief Run the GPU dispatch of a sum.
 *
 * @details
 * Evaluates the GPU ladder and launches the selected kernel. Only the
 * kernel launch receives the resolved backend tag.
 *
 * @param[in] params  Traversal sum parameters.
 *
 * @return The launched rung's status; not-implemented rungs descend
 *         likewise.
 */
novaStatus_t sum_gpu_dispatch(const TraversalSumOpParams *params);

#ifdef __cplusplus
}
#endif

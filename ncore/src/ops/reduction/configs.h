/**
 * @file configs.h
 * @brief Traversal configs of the unary reduction operations.
 *
 * One config builder per operation, built on the shared reduction
 * helper from common.h.
 */

#pragma once

#include <ncore/core/status.h>
#include <ncore/core/traversal.h>
#include <ncore/headeronly/ops/reduction/common.h>
#include <ncore/ops/ops.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Build the traversal config of a sum.
 *
 * @details
 * Sum reuses the shared reduction builder; a requested compute dtype
 * travels as cast-to-outputs so the same-dtype check does not reject
 * the cast the caller asked for.
 *
 * @param[in]  params  Traversal sum parameters.
 * @param[out] cfg     Config to build.
 *
 * @return @ref novaSuccess when built; otherwise the
 *         traversal_build() failure.
 */
static inline novaStatus_t make_sum_config(const TraversalSumOpParams *params,
                                           TensorTraversalConfig *cfg) {
  return make_reduction_config(params, params->input, params->output,
                               params->has_dtype, cfg);
}

#ifdef __cplusplus
}
#endif

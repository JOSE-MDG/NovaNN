/**
 * @file common.h
 * @brief Shared traversal config construction for reductions.
 *
 * Helpers shared by every reduction config of this kind.
 */

#pragma once

#include <ncore/core/status.h>
#include <ncore/core/traversal.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Build the traversal config of a reduction operation.
 *
 * @details
 * The config points back at the caller's traversal params and is
 * fully built on return, so a returned config is valid by
 * construction.
 *
 * @param[in]  params         Operation parameters carried through
 *                            dispatch.
 * @param[in]  input          Input operand.
 * @param[in]  output         Output operand.
 * @param[in]  cast_to_outputs  Compute outputs in the common dtype.
 * @param[out] cfg            Config to build.
 *
 * @return @ref novaSuccess when built; otherwise the
 *         traversal_build() failure.
 */
static inline novaStatus_t make_reduction_config(const void *params,
                                                 const TensorTraversal *input,
                                                 TensorTraversal *output,
                                                 bool cast_to_outputs,
                                                 TensorTraversalConfig *cfg) {
  traversal_config_init(cfg);
  traversal_set_is_reduction(cfg, true);
  traversal_set_cast_common_dtype_to_outputs(cfg, cast_to_outputs);
  novaStatus_t status = traversal_add_output(cfg, output);
  if (status.err != novaSuccess) {
    return status;
  }
  status = traversal_add_input(cfg, input);
  if (status.err != novaSuccess) {
    return status;
  }
  cfg->params = params;
  return traversal_build(cfg);
}

#ifdef __cplusplus
}
#endif

/**
 * @file unary.c
 * @brief Entry points of the unary reduction operations.
 *
 * @details
 * Each operation builds its traversal config, hands it to with_op(),
 * and lets the impl run the dispatch.
 *
 * @see unary.h    Public entry points.
 * @see configs.h  Traversal config construction.
 * @see backend.h  Dispatch and rung selection.
 */

#include <ncore/core/backend.h>
#include <ncore/core/status.h>
#include <ncore/headeronly/macros.h>
#include <ncore/headeronly/ops/utils.h>
#include <ncore/ops/ops.h>

#include "configs.h"

/**
 * @brief Dispatch a sum call by operand placement.
 *
 * @param[in] params  Traversal sum parameters.
 *
 * @return The routed rung's status, or @ref novaInvalidDevice when
 *         the source operand is resident nowhere.
 */
static novaStatus_t sum_op_impl(const void *params) {
  return run(kSumOp, params);
}

/**
 * @brief Sum @p params->input over its axes into @p params->output.
 *
 * @details
 * Dispatches by operand placement: meta tensors confirm the call
 * without touching storage, host tensors run a CPU rung, device
 * tensors a GPU rung.
 * The built config validates the operands here; leaves receive only
 * the traversal params and rebuild their layouts from it.
 *
 * @param[in] params  Sum parameters.
 *
 * @return @ref novaStatus_t describing the outcome. Entry-point
 *         failures report @ref novaInvalidPointer,
 *         @ref novaInvalidValue, @ref novaInvalidShape, or
 *         @ref novaInvalidDtype; routed failures propagate as-is.
 */
novaStatus_t sum_op(const SumOpParams *params) {
  const novaStatus_t valid = sum_validate_params(params);
  if (valid.err != novaSuccess) {
    return valid;
  }
  TensorTraversalConfig cfg;
  const novaStatus_t status = make_sum_config(params, &cfg);
  if (status.err != novaSuccess) {
    return status;
  }
  return with_op(&cfg, sum_op_impl);
}

INITIALIZE(register_unary_reduction_ops) {
  dispatch_register_variant(kSumOp,
                            &(DispatchVariant){
                                .key_for = sum_key_for,
                                .input_of = sum_input_of,
                                .meta_impl = (OpImpl)sum_meta_impl,
                                .cpu_dispatch = (OpImpl)sum_cpu_dispatch,
                                .gpu_dispatch = (OpImpl)sum_gpu_dispatch,
                            });
}

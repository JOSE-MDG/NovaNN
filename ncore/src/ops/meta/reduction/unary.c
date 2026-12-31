/**
 * @file unary.c
 * @brief Meta implementations of the unary reduction operations.
 *
 * @details
 * Meta impls never execute data movement; a meta operand carries no
 * storage, and the output metadata is already enforced by validation,
 * so they only confirm the call is consistent.
 *
 * @see unary.h  Meta declarations.
 */

#include <ncore/core/status.h>
#include <ncore/ops/ops.h>

/**
 * @brief Accept a meta sum; nothing executes.
 *
 * @details
 * A meta operand carries no storage, so there is nothing to compute.
 * The output shape and compute dtype are already enforced by parameter
 * validation before dispatch, and traversal normalization keeps a
 * reduction output's own metadata, so the output is already consistent
 * and this entry point only confirms it.
 *
 * @param[in] params  Traversal sum parameters.
 *
 * @return @ref novaSuccess.
 */
novaStatus_t sum_meta_impl(const TraversalSumOpParams *params) {
  (void)params;
  return (novaStatus_t){
      .err = novaSuccess,
      .message = nova_get_error_msg(novaSuccess, nullptr),
  };
}

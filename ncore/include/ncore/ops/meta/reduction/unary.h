/**
 * @file unary.h
 * @brief Meta implementations of the unary reduction operations.
 *
 * Meta impls never execute data movement; a meta operand carries no
 * storage and the output metadata is already enforced by validation,
 * so they only confirm the call is consistent.
 */

#pragma once

#include <ncore/core/status.h>
#include <ncore/ops/reduction/punary.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Accept a meta sum; nothing executes.
 *
 * @details
 * A meta operand carries no storage. The output shape and compute dtype
 * are already enforced by parameter validation, so this entry point only
 * confirms the call is consistent and reports success.
 *
 * @param[in] params  Traversal sum parameters.
 *
 * @return @ref novaSuccess
 */
novaStatus_t sum_meta_impl(const TraversalSumOpParams *params);

#ifdef __cplusplus
}
#endif

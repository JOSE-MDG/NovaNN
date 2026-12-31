/**
 * @file punary.h
 * @brief Parameters of the unary reduction operations.
 *
 * @details
 * Owns the parameter struct of every unary reduction. The traversal
 * form is an alias of the public form, since a reduction operand is
 * already a @ref TensorTraversal and no separate conversion exists.
 */

#pragma once

#include <stddef.h>

#include <ncore/core/dtype.h>
#include <ncore/tensor.h>

/**
 * @struct SumOpParams
 * @brief Parameters of the sum reduction.
 *
 * @details
 * @c axes holds normalized non-negative dimensions; @c naxes == 0
 * reduces every dimension. When @c has_dtype is set, the input is
 * cast to @c dtype before the operation and @c output holds that
 * dtype; otherwise the input dtype is the compute dtype.
 */
typedef struct {
  const Tensor *input;        ///< Input tensor, read-only.
  Tensor *output;             ///< Caller-supplied output tensor.
  size_t axes[NOVA_MAX_DIMS]; ///< Dimensions to reduce.
  size_t naxes;               ///< Axis count; 0 reduces every dimension.
  bool keepdim;               ///< Keep reduced dimensions as size 1.
  DType_ dtype;               ///< Compute dtype when @c has_dtype.
  bool has_dtype;             ///< Cast the input to @c dtype first.
} SumOpParams;

/**
 * @typedef TraversalSumOpParams
 * @brief Sum parameters in traversal operand form.
 *
 * @details
 * A reduction operand is already a @ref TensorTraversal, so the
 * traversal form carries the same fields as @ref SumOpParams and needs
 * no conversion. The alias keeps the traversal naming at dispatch and
 * leaf boundaries.
 */
typedef SumOpParams TraversalSumOpParams;

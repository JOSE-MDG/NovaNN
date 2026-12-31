/**
 * @file validations.h
 * @brief Public parameter validation for reductions.
 *
 * @details
 * Boundary checks for caller-supplied parameters: null operands,
 * axis bounds and duplicates, and the required output shape and
 * dtype.
 */

#pragma once

#include <stddef.h>

#include <ncore/core/dtype.h>
#include <ncore/core/status.h>
#include <ncore/headeronly/macros.h>
#include <ncore/ops/ops.h>
#include <ncore/tensor.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Validate the public sum parameters before dispatch.
 *
 * @details
 * Null operands, axis bounds and duplicates, and the required output
 * shape and dtype are checked here, at the public boundary, before
 * any array is read by its declared count.
 *
 * @param[in] params  Public sum parameters.
 *
 * @return @ref novaInvalidPointer for null operands,
 *         @ref novaInvalidNdims when the input rank exceeds the
 *         dimension capacity, @ref novaInvalidValue for bad axes,
 *         @ref novaInvalidShape for a mismatched output, or
 *         @ref novaInvalidDtype for a mismatched dtype.
 */
static inline novaStatus_t sum_validate_params(const SumOpParams *params) {
  if (params == nullptr || params->input == nullptr ||
      params->output == nullptr) {
    return (novaStatus_t){
        .err = novaInvalidPointer,
        .message = "Summing needs parameters with an input and an "
                   "output. Got null.\n",
    };
  }
  const Tensor *input = params->input;
  if (input->ndims > NOVA_MAX_DIMS) {
    return (novaStatus_t){
        .err = novaInvalidNdims,
        .message = "The input of a sum exceeds the dimension capacity.\n",
    };
  }
  if (params->naxes > input->ndims) {
    return (novaStatus_t){
        .err = novaInvalidValue,
        .message = "A sum lists more axes than the input has dimensions.\n",
    };
  }

  bool reduced[NOVA_MAX_DIMS] = {};
  if (params->naxes == 0) {
    for (size_t dim = 0; dim < input->ndims; ++dim) {
      reduced[dim] = true;
    }
  } else {
    for (size_t i = 0; i < params->naxes; ++i) {
      const size_t axis = params->axes[i];
      if (axis >= input->ndims) {
        return (novaStatus_t){
            .err = novaInvalidValue,
            .message = "A sum axis is out of range for the input.\n",
        };
      }
      if (reduced[axis]) {
        return (novaStatus_t){
            .err = novaInvalidValue,
            .message = "A sum axis appears more than once.\n",
        };
      }
      reduced[axis] = true;
    }
  }

  size_t expected_ndims = 0;
  shape_t expected_shape = {};
  for (size_t dim = 0; dim < input->ndims; ++dim) {
    if (reduced[dim]) {
      if (params->keepdim) {
        expected_shape[expected_ndims++] = 1;
      }
    } else {
      expected_shape[expected_ndims++] = input->shape[dim];
    }
  }
  Tensor *output = params->output;
  if (output->ndims != expected_ndims) {
    return (novaStatus_t){
        .err = novaInvalidShape,
        .message = "The output of a sum does not match the reduced "
                   "shape.\n",
    };
  }
  for (size_t dim = 0; dim < expected_ndims; ++dim) {
    if (output->shape[dim] != expected_shape[dim]) {
      return (novaStatus_t){
          .err = novaInvalidShape,
          .message = "The output of a sum does not match the reduced "
                     "shape.\n",
      };
    }
  }
  const DType_ compute = params->has_dtype ? params->dtype : input->dtype;
  if (!dtype_equal(output->dtype, compute)) {
    return (novaStatus_t){
        .err = novaInvalidDtype,
        .message = "The output of a sum does not carry the compute "
                   "dtype.\n",
    };
  }
  return (novaStatus_t){
      .err = novaSuccess,
      .message = nova_get_error_msg(novaSuccess, nullptr),
  };
}

#ifdef __cplusplus
}
#endif

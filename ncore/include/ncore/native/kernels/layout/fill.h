/**
 * @file fill.h
 * @brief Device-agnostic entry point for fill kernels.
 *
 * @details
 * Declares @ref launchFillKernel(), which resolves the active GPU
 * backend at run time and forwards to @ref launchCudaFillKernel() or
 * @ref launchHipFillKernel(). Implemented in @c FillDispatchImpl.cpp
 * through @ref ncore::dispatch::launch().
 *
 * @see FillDispatchImpl.cpp  Dispatcher implementation.
 * @see FillKernel.cu         CUDA kernel implementation.
 * @see FillKernel.hip        HIP kernel implementation.
 */

#pragma once

#include <ncore/core/status.h>
#include <ncore/headeronly/macros.h>
#include <ncore/tensor.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Reject strided layouts whose positive strides overlap elements.
 *
 * @details
 * Strides of size one or zero do not contribute new addresses and are
 * ignored. The remaining dimensions are sorted by ascending stride and
 * checked against the byte span covered by the dimensions below them,
 * so both sub-element strides and overlapping rows are refused before
 * any backend writes.
 *
 * @param[in] ten  Tensor layout to validate.
 *
 * @return @ref novaSuccess when no positive strides overlap, or
 *         @ref novaInvalidMemoryLayout with a message describing the
 *         overlap.
 */
static inline novaStatus_t fill_check_layout(const Tensor *ten) {
  strides_t strides = {};
  shape_t shape = {};
  size_t count = 0;
  for (size_t dim = 0; dim < ten->ndims; ++dim) {
    if (ten->shape[dim] <= 1 || ten->strides[dim] == 0) {
      continue;
    }
    size_t pos = count;
    while (pos > 0 && strides[pos - 1] > ten->strides[dim]) {
      strides[pos] = strides[pos - 1];
      shape[pos] = shape[pos - 1];
      --pos;
    }
    strides[pos] = ten->strides[dim];
    shape[pos] = ten->shape[dim];
    ++count;
  }
  size_t span = ten->item_size;
  for (size_t i = 0; i < count; ++i) {
    if (strides[i] < span) {
#ifdef __cplusplus
      return {
#else
      return (novaStatus_t){
#endif
        .err = novaInvalidMemoryLayout,
        .message = "Fill cannot write a strided tensor with overlapping "
                   "strides.\n",
      };
    }
    span += (shape[i] - 1) * strides[i];
  }
#ifdef __cplusplus
  return {
#else
  return (novaStatus_t){
#endif
    .err = novaSuccess, .message = nova_get_error_msg(novaSuccess, nullptr),
  };
}

/**
 * @brief Fill a device tensor with one storage-unit value.
 *
 * @details
 * Writes the @c item_size-byte value pointed to by @p value into every
 * storage unit of @p ten, respecting arbitrary byte strides and the
 * tensor offset. Dense layouts use @c cudaMemsetAsync or @c hipMemsetAsync
 * for uniform patterns and a vectorized contiguous kernel otherwise;
 * strided layouts collapse dimensions and fill through backend-specific
 * paths sized for the detected device.
 *
 * @param[in,out] ten    Device tensor to fill in place.
 * @param[in]     value  Host value to write, read as @c ten->item_size
 *                       bytes.
 *
 * @return @ref novaStatus_t with the launch outcome, or an error
 *         status when no backend can run.
 *
 * @pre @p ten must be a valid allocated GPU tensor.
 * @pre @p value must reference at least @p ten->item_size readable
 *      host bytes.
 * @post On success, every element of @p ten holds the value and
 *       @c ten->version_ has advanced once.
 */
novaStatus_t launchFillKernel(Tensor *ten, data_ptr value);

#ifdef __cplusplus
}
#endif

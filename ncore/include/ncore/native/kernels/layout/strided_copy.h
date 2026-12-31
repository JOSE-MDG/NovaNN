/**
 * @file strided_copy.h
 * @brief Device-agnostic entry point for strided-copy kernels.
 *
 * @details
 * Declares @ref launchStridedCopyKernel(), which resolves the
 * active GPU backend at run time and forwards to
 * @ref launchCudaStridedCopyKernel() or
 * @ref launchHipStridedCopyKernel(). Implemented in
 * @c StridedCopyDispatchImpl.cpp through
 * @ref ncore::dispatch::launch().
 *
 * @see StridedCopyDispatchImpl.cpp  Dispatcher implementation.
 * @see StridedCopyKernel.cu         CUDA kernel implementation.
 * @see StridedCopyKernel.hip        HIP kernel implementation.
 */

#pragma once

#include <stddef.h>

#include <ncore/core/status.h>
#include <ncore/headeronly/macros.h>
#include <ncore/tensor.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Copy elements between two strided layouts on the detected device.
 *
 * @details
 * Both tensors share @p shape and the item size; the strides are
 * byte strides of the layouts being copied, not necessarily the
 * tensors own. Fully dense layouts move through the
 * device-to-device fast path; column-contiguous 2-D sources take
 * a shared-memory tile; anything else is gathered by group or
 * fallback kernels sized for the detected backend. A zero
 * dimension copies nothing.
 *
 * The backend kernel and any device transfer are submitted to
 * the device engine stream without synchronizing it. The caller
 * orders allocation and later use of @p dst on the same device,
 * or establishes explicit event dependencies for cross-stream
 * consumption.
 *
 * @param[in]     src          Source tensor in device memory.
 * @param[in,out] dst          Destination tensor in device memory.
 * @param[in]     shape        Element count per dimension.
 * @param[in]     src_strides  Source byte stride per dimension.
 * @param[in]     dst_strides  Destination byte stride per dimension.
 * @param[in]     ndims        Dimension count.
 *
 * @return @ref novaStatus_t with the launch outcome, or an error
 *         status when no backend can run.
 */
novaStatus_t launchStridedCopyKernel(const Tensor *src, Tensor *dst,
                                     const shape_t shape,
                                     const strides_t src_strides,
                                     const strides_t dst_strides, size_t ndims);

#ifdef __cplusplus
}
#endif

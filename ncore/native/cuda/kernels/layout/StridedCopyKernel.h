/**
 * @file StridedCopyKernel.h
 * @brief Declarations for the strided-copy CUDA kernels.
 *
 * @details
 * Declares @ref launchCudaStridedCopyKernel(), the CUDA entry
 * point for copying between two strided layouts of one shape.
 * The device-agnostic dispatcher in @c StridedCopyDispatchImpl.cpp
 * calls it after resolving the active backend and the device
 * engine stream.
 *
 * @see StridedCopyKernel.cu  Kernel implementation.
 */

#pragma once

#include <ncore/core/status.h>
#include <ncore/tensor.h>

#include <ncore/headeronly/stream_types.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Copy elements between two strided layouts on CUDA.
 *
 * @details
 * Both tensors share @p shape and the item size; the strides are
 * byte strides of the layouts being copied, not necessarily the
 * tensors own. Fully dense layouts move through the
 * device-to-device fast path; column-contiguous 2-D sources take
 * the shared-tile kernel; anything else is gathered by group or
 * fallback kernels whose geometry comes from
 * @ref ncore::heuristics::kernels::resolveLaunchConfig().
 *
 * @param[in]  src          Source tensor in CUDA device memory.
 * @param[out] dst          Destination tensor in CUDA device memory.
 * @param[in]  shape        Element count per dimension.
 * @param[in]  src_strides  Source byte stride per dimension.
 * @param[in]  dst_strides  Destination byte stride per dimension.
 * @param[in]  ndims        Dimension count.
 * @param[in]  stream       CUDA stream that receives the device copy
 *                          and the kernel launch, normally the device
 *                          engine stream. Never synchronized or
 *                          destroyed here.
 *
 * @return @ref novaStatus_t with the launch outcome
 *         (@ref novaKernelLaunchError on launch failure), or the
 *         property query error when the device caps cannot be read.
 */
novaStatus_t launchCudaStridedCopyKernel(const Tensor *restrict src,
                                         Tensor *restrict dst,
                                         const shape_t shape,
                                         const strides_t src_strides,
                                         const strides_t dst_strides,
                                         size_t ndims, cudaStream_t stream);

#ifdef __cplusplus
}
#endif

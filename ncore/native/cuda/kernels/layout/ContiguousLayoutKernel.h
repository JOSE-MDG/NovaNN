/**
 * @file ContiguousLayoutKernel.h
 * @brief Declarations for the contiguous-layout CUDA kernels.
 *
 * @details
 * Declares @ref launchCudaContiguousKernel(), the CUDA entry point
 * for materializing contiguous tensor layouts. The device-agnostic
 * dispatcher in @c ContiguousDispatchImpl.cpp calls it after
 * resolving the active backend. The launcher collapses the source
 * and forwards to the generalized strided copy.
 *
 * @see ContiguousLayoutKernel.cu  Kernel implementation.
 */

#pragma once

#include <ncore/core/status.h>
#include <ncore/tensor.h>

#include <ncore/headeronly/stream_types.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Materialize a contiguous copy of @p src into @p dst on CUDA.
 *
 * @details
 * Already-contiguous inputs are handled by the caller before dispatch
 * (see @c tensor.c ); this launcher assumes a non-contiguous source
 * and always materializes a copy. It collapses the source view,
 * computes the dense destination strides of the collapsed shape,
 * and forwards to @ref launchCudaStridedCopyKernel().
 *
 * @param[in]  src  Source tensor in CUDA device memory.
 * @param[out] dst  Destination tensor in CUDA device memory.
 * @param[in]  stream CUDA stream that receives the device copy and the
 *                    kernel launch, normally the device engine stream.
 *                    Never synchronized or destroyed here.
 *
 * @return @ref novaStatus_t with the launch outcome
 *         (@ref novaKernelLaunchError on launch failure), or the property
 *         query error when the device caps cannot be read.
 */
novaStatus_t launchCudaContiguousKernel(const Tensor *src, Tensor *dst,
                                        cudaStream_t stream);

#ifdef __cplusplus
}
#endif

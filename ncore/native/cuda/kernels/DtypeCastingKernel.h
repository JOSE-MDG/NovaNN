/**
 * @file DtypeCastingKernel.h
 * @brief CUDA backend entry point for dtype casting dispatch.
 *
 * @details
 * Declares the C-linkage function that the device-agnostic dispatch
 * layer (@ref CastingDispatchImpl.cpp) calls to perform dtype casting
 * on CUDA devices.
 *
 * @see DtypeCastingKernel.cu
 * @see launchDtypeCastingKernel()
 * @see CastingDispatchImpl.cpp
 */

#pragma once

#include <ncore/core/status.h>
#include <ncore/headeronly/stream_types.h>
#include <ncore/tensor.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Launch a dtype casting kernel on the CUDA device.
 *
 * @details
 * Backend-specific entry point called by @ref launchDtypeCastingKernel
 * after the dispatch layer has resolved the active device to CUDA.
 *
 * @param[in]  src  Source tensor.  Must reside in CUDA device memory
 *                  and have a supported source dtype.
 * @param[in,out] dst  Destination tensor.  Must reside in CUDA device
 *                     memory, have the target dtype, and match
 *                     @p src in shape.
 * @param[in]     stream  CUDA stream that receives the launch, normally
 *                        the device engine stream.
 *
 * @return @ref novaSuccess on success, or an error status describing
 *         the failure.
 *
 * @pre  Both @p src and @p dst must be allocated on the CUDA device.
 * @pre  The source and destination dtype pair must be supported.
 * @pre  @p src and @p dst must have identical shapes.
 * @pre  @p dst must be dense, contiguous, and have no byte offset.
 * @post On success, @p dst contains the casted elements.
 *
 * @see launchDtypeCastingKernel()  Device-agnostic dispatch entry point.
 */
novaStatus_t launchCudaDtypeCastingKernel(const Tensor *src, Tensor *dst,
                                          cudaStream_t stream);

#ifdef __cplusplus
}
#endif

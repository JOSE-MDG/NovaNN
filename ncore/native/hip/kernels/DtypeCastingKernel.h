/**
 * @file DtypeCastingKernel.h
 * @brief HIP backend entry point for dtype casting dispatch.
 *
 * @details
 * Declares the C-linkage function that the device-agnostic dispatch
 * layer (@ref CastingDispatchImpl.cpp) calls to perform dtype casting
 * on HIP devices.
 *
 * @see DtypeCastingKernel.cu  CUDA source translated to HIP at build time.
 * @see launchDtypeCastingKernel()
 * @see CastingDispatchImpl.cpp
 */

#pragma once

#include <ncore/core/status.h>
#include <ncore/headeronly/macros.h>
#include <ncore/headeronly/stream_types.h>
#include <ncore/tensor.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Launch a dtype casting kernel on the HIP device.
 *
 * @details
 * Backend-specific entry point called by @ref launchDtypeCastingKernel
 * after the dispatch layer has resolved the active device to HIP.
 *
 * @param[in]  src  Source tensor.  Must reside in HIP device memory
 *                  and have a supported source dtype.
 * @param[in,out] dst  Destination tensor.  Must reside in HIP device
 *                     memory, have the target dtype, and match
 *                     @p src in shape.
 * @param[in]     stream  HIP stream that receives the launch, normally
 *                        the device engine stream.
 *
 * @return @ref novaSuccess on success, or an error status describing
 *         the failure.
 *
 * @pre  Both @p src and @p dst must be allocated on the HIP device.
 * @pre  The source and destination dtype pair must be supported.
 * @pre  @p src and @p dst must have identical shapes.
 * @pre  @p dst must be dense, contiguous, and have no byte offset.
 * @post On success, @p dst contains the casted elements.
 *
 * @see launchDtypeCastingKernel()  Device-agnostic dispatch entry point.
 */
novaStatus_t launchHipDtypeCastingKernel(const Tensor *src, Tensor *dst,
                                         hipStream_t stream);

#ifdef __cplusplus
}
#endif

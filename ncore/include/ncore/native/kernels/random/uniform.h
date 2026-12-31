/**
 * @file uniform.h
 * @brief Device-agnostic entry point for uniform fill kernels.
 *
 * @details
 * Declares @ref launchUniformKernel(), which resolves the active GPU
 * backend at run time and forwards to @ref launchCudaUniformKernel() or
 * @ref launchHipUniformKernel(). The dispatcher lives in
 * @c UniformDispatchImpl.cpp and follows the shared
 * @ref ncore::dispatch::launch() flow.
 */

#pragma once

#include <stddef.h>
#include <stdint.h>

#include <ncore/core/dtype.h>
#include <ncore/core/status.h>
#include <ncore/headeronly/macros.h>
#include <ncore/headeronly/rand/uniform_math.h>
#include <ncore/headeronly/tensor_utils.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @struct UniformKernelArgs
 * @brief Launch description for one uniform fill on device memory.
 *
 * @details
 * The host path already resolved the sampling range, planned the
 * generator stream and validated the layout. @c dst points to logical
 * element zero of the destination storage (including the tensor offset).
 * Parked values occupy logical indices [0, parked_count) and fresh
 * generation starts immediately after at index @c parked_count. When
 * @c strided is true, @c layout decodes each logical index to a byte
 * offset from @c dst.
 */
typedef struct {
  uint32_t key[2];         ///< Philox stream key.
  uint32_t base_ctr[4];    ///< Philox counter at the first fresh block.
  void *dst;               ///< Device pointer to logical element zero.
  size_t n;                ///< Fresh elements to emit.
  DTypeTag dtype;          ///< Destination dtype.
  UniformRangeU32 range32; ///< Range for 32-bit-sourced dtypes.
  double base64;           ///< Lower end for Float64.
  double span64;           ///< Width for Float64.
  bool strided;            ///< Use @c layout instead of contiguous indexing.
  CollapsedView layout;    ///< Collapsed row-major layout for strided fills.
  uint32_t parked[3];      ///< Parked raw lanes mapped in the kernel.
  uint32_t parked_count;   ///< Parked output units written before fresh draws.
} UniformKernelArgs;

/**
 * @brief Launch a uniform fill on the detected compute device.
 *
 * @param[in] args      Launch description. Must not be @c nullptr.
 * @param[in] device_id Concrete GPU ordinal, or a negative value to use
 *                      the calling thread's current device.
 *
 * @return @ref novaSuccess on success, or the backend status.
 *
 * @pre @p args must describe a validated destination dtype and layout,
 *      with @c parked_count within the dtype lane capacity (three u32
 *      lanes or one u64 pair).
 * @post On success, parked and fresh values are written on the device
 *       engine stream without synchronizing it.
 */
novaStatus_t launchUniformKernel(const UniformKernelArgs *args,
                                 int32_t device_id);

#ifdef __cplusplus
}
#endif

/**
 * @file StridedCopyDispatchImpl.cpp
 * @brief Runtime dispatch layer for strided-copy kernels.
 *
 * @details
 * Implements the public @ref launchStridedCopyKernel entry point
 * declared in @ref strided_copy.h. It resolves the active compute
 * device at run time and forwards the request to the CUDA kernel
 * (@ref launchCudaStridedCopyKernel from @c StridedCopyKernel.cu)
 * or the HIP kernel (@ref launchHipStridedCopyKernel from
 * @c StridedCopyKernel.hip). The dispatch uses a static
 * @c std::unordered_map<DeviceKind, kernel_t> lookup table populated
 * at compile time based on which backends are enabled
 * (@c NOVA_HAS_CUDA, @c NOVA_HAS_HIP). The detection flow itself
 * lives in @ref ncore::dispatch::launch(), shared with every
 * launcher.
 *
 * The backend kernel runs on the device engine stream, resolved
 * inside the selected table entry before dispatch; the opaque
 * stream no longer crosses the public API.
 *
 * @see strided_copy.h          Public interface for this module.
 * @see KernelDispatcher.hpp    Shared backend-resolution flow.
 * @see StridedCopyKernel.cu    CUDA kernel implementation.
 * @see StridedCopyKernel.hip   HIP kernel implementation.
 */

#include <unordered_map>

#include <ncore/core/status.h>
#include <ncore/headeronly/macros.h>
#include <ncore/memory/ffi.hpp>
#include <ncore/native/kernels/layout/strided_copy.h>
#include <ncore/tensor.h>

#ifdef NOVA_HAS_CUDA
#include "cuda/kernels/layout/StridedCopyKernel.h"
#endif
#ifdef NOVA_HAS_HIP
#include "hip/kernels/layout/StridedCopyKernel.h"
#endif

#include "utils/KernelDispatcher.hpp"

namespace {

/// @brief Function pointer type for backend-specific strided-copy kernels.
using kernel_t = novaStatus_t (*)(const Tensor *, Tensor *, const shape_t,
                                  const strides_t, const strides_t, size_t);

/**
 * @brief Static dispatch table mapping device kinds to strided-copy kernels.
 *
 * @details
 * Populated at compile time. Entries for unavailable backends are
 * set to @c nullptr. Consumed by @ref ncore::dispatch::launch().
 * Each entry resolves the device engine stream and forwards it to
 * its backend launcher, which never synchronizes it.
 */
const std::unordered_map<DeviceKind, kernel_t> KERNEL_DISPATCHER = {
#if defined(NOVA_HAS_CUDA) && !defined(NOVA_HAS_HIP)
    {
        CUDA_DEVICE,
        [](const Tensor *src, Tensor *dst, const shape_t shape,
           const strides_t src_strides, const strides_t dst_strides,
           size_t ndims) {
          void *streamRaw = nullptr;
          const novaStatus_t status = deviceEngineStream(-1, &streamRaw);
          if (status.err != novaSuccess) {
            return status;
          }
          return launchCudaStridedCopyKernel(
              src, dst, shape, src_strides, dst_strides, ndims,
              static_cast<cudaStream_t>(streamRaw));
        },
    },
    {HIP_DEVICE, nullptr},
    {NULL_DEVICE, nullptr}
#elif defined(NOVA_HAS_HIP) && !defined(NOVA_HAS_CUDA)
    {CUDA_DEVICE, nullptr},
    {
        HIP_DEVICE,
        [](const Tensor *src, Tensor *dst, const shape_t shape,
           const strides_t src_strides, const strides_t dst_strides,
           size_t ndims) {
          void *streamRaw = nullptr;
          const novaStatus_t status = deviceEngineStream(-1, &streamRaw);
          if (status.err != novaSuccess) {
            return status;
          }
          return launchHipStridedCopyKernel(
              src, dst, shape, src_strides, dst_strides, ndims,
              static_cast<hipStream_t>(streamRaw));
        },
    },
    {NULL_DEVICE, nullptr}
#else
    {CUDA_DEVICE, nullptr}, {HIP_DEVICE, nullptr}, {NULL_DEVICE, nullptr}
#endif
};

} // namespace

/**
 * @brief Backend-dispatching definition of @ref launchStridedCopyKernel().
 *
 * @details
 * Backend resolution and error handling live in
 * @ref ncore::dispatch::launch(); this body only forwards the table
 * and the tensors. The stream is resolved to the device engine
 * stream inside the selected table entry.
 */
extern "C" novaStatus_t launchStridedCopyKernel(const Tensor *src, Tensor *dst,
                                                const shape_t shape,
                                                const strides_t src_strides,
                                                const strides_t dst_strides,
                                                size_t ndims) {
  if (!device_equal(src->device, dst->device)) {
    return {.err = novaInvalidDevice,
            .message = "strided copy source and destination must use the "
                       "same device ordinal\n"};
  }
  return ncore::dispatch::launch(dst->device.id, KERNEL_DISPATCHER, src, dst,
                                 shape, src_strides, dst_strides, ndims);
}

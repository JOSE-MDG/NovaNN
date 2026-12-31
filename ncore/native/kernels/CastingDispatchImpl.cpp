/**
 * @file CastingDispatchImpl.cpp
 * @brief Runtime dispatch layer for dtype casting kernels.
 *
 * @details
 * Implements the public @ref launchDtypeCastingKernel entry point
 * declared in @ref casting.h.  It resolves the active compute device
 * at run time and forwards the request to the CUDA kernel
 * (@ref launchCudaDtypeCastingKernel from @c DtypeCastingKernel.cu)
 * or the HIP kernel (@ref launchHipDtypeCastingKernel from
 * @c DtypeCastingKernel.hip).  The dispatch uses a static
 * @c std::unordered_map<DeviceKind, kernel_t> lookup table populated
 * at compile time based on which backends are enabled
 * (@c NOVA_HAS_CUDA, @c NOVA_HAS_HIP). The detection flow itself
 * (cached kind, probe, exactly-one-backend) lives in
 * @ref ncore::dispatch::launch(), shared with every launcher.
 *
 * Each table entry resolves the device engine stream before calling
 * its backend launcher, which never synchronizes it.
 *
 * @see casting.h               Public interface for this module.
 * @see KernelDispatcher.hpp    Shared backend-resolution flow.
 * @see DtypeCastingKernel.cu   CUDA kernel implementation.
 * @see DtypeCastingKernel.hip  HIP kernel implementation.
 */

#include <unordered_map>

#include <ncore/core/device.h>
#include <ncore/core/status.h>
#include <ncore/headeronly/macros.h>
#include <ncore/memory/ffi.hpp>
#include <ncore/tensor.h>

#ifdef NOVA_HAS_CUDA
#include "cuda/kernels/DtypeCastingKernel.h"
#endif

#ifdef NOVA_HAS_HIP
#include "hip/kernels/DtypeCastingKernel.h"
#endif

#include "utils/KernelDispatcher.hpp"

namespace {

/// @brief Function pointer type for backend-specific casting kernels.
using kernel_t = novaStatus_t (*)(const Tensor *, Tensor *);

/**
 * @brief Static dispatch table mapping device kinds to casting kernels.
 *
 * @details
 * Populated at compile time. Entries for unavailable backends are
 * set to @c nullptr. Each entry resolves the device engine stream and
 * forwards it to its backend launcher, which never synchronizes it.
 */
const std::unordered_map<DeviceKind, kernel_t> KERNEL_DISPATCHER = {
#if defined(NOVA_HAS_CUDA) && !defined(NOVA_HAS_HIP)
    {
        CUDA_DEVICE,
        [](const Tensor *src, Tensor *dst) {
          void *streamRaw = nullptr;
          const novaStatus_t status = deviceEngineStream(-1, &streamRaw);
          if (status.err != novaSuccess) {
            return status;
          }
          return launchCudaDtypeCastingKernel(
              src, dst, static_cast<cudaStream_t>(streamRaw));
        },
    },
    {HIP_DEVICE, nullptr},
    {NULL_DEVICE, nullptr}
#elif defined(NOVA_HAS_HIP) && !defined(NOVA_HAS_CUDA)
    {CUDA_DEVICE, nullptr},
    {
        HIP_DEVICE,
        [](const Tensor *src, Tensor *dst) {
          void *streamRaw = nullptr;
          const novaStatus_t status = deviceEngineStream(-1, &streamRaw);
          if (status.err != novaSuccess) {
            return status;
          }
          return launchHipDtypeCastingKernel(
              src, dst, static_cast<hipStream_t>(streamRaw));
        },
    },
    {NULL_DEVICE, nullptr},
#else
    {CUDA_DEVICE, nullptr}, {HIP_DEVICE, nullptr}, {NULL_DEVICE, nullptr}
#endif
};

} // namespace

/**
 * @brief Launch a dtype casting kernel on the detected compute device.
 *
 * @details
 * Entry point declared in @ref casting.h. Backend resolution and
 * error handling live in @ref ncore::dispatch::launch(); this body
 * only forwards the table and the tensors. The stream is resolved to
 * the device engine stream inside the selected table entry.
 *
 * @param[in]  src  Source tensor to cast from.
 * @param[in,out] dst  Destination tensor to cast into.
 *
 * @return @ref novaSuccess on success, or an error status.
 *
 * @pre  @p src and @p dst must be valid tensors with matching shape.
 * @pre  At least one compute device must be available.
 * @post On success, @p dst contains the casted elements.
 *
 * @warning If no compute device is available, returns
 *          @ref novaDeviceNotAvailable.
 */
extern "C" novaStatus_t launchDtypeCastingKernel(const Tensor *src,
                                                 Tensor *dst) {
  if (!device_equal(src->device, dst->device)) {
    novaStatus_t status;
    status.err = novaInvalidDevice;
    status.message = "casting requires source and destination on the same "
                     "device\n";
    return status;
  }
  return ncore::dispatch::launch(dst->device.id, KERNEL_DISPATCHER, src, dst);
}

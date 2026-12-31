/**
 * @file FillDispatchImpl.cpp
 * @brief Runtime dispatch layer for fill kernels.
 *
 * @details
 * Implements @ref launchFillKernel() from @ref fill.h over
 * @ref ncore::dispatch::launch(). The table maps the detected device
 * kind to the CUDA or HIP launcher and resolves the device engine stream
 * inside the entry before forwarding.
 *
 * @see fill.h                Public interface for this module.
 * @see KernelDispatcher.hpp  Shared backend-resolution flow.
 * @see FillKernel.cu         CUDA kernel implementation.
 * @see FillKernel.hip        HIP kernel implementation.
 */

#include <unordered_map>

#include <ncore/core/status.h>
#include <ncore/headeronly/macros.h>
#include <ncore/memory/ffi.hpp>
#include <ncore/native/kernels/layout/fill.h>
#include <ncore/tensor.h>

#ifdef NOVA_HAS_CUDA
#include "cuda/kernels/layout/FillKernel.h"
#endif
#ifdef NOVA_HAS_HIP
#include "hip/kernels/layout/FillKernel.h"
#endif

#include "utils/KernelDispatcher.hpp"

namespace {

/// @brief Function pointer type for backend-specific fill kernels.
using kernel_t = novaStatus_t (*)(Tensor *, data_ptr);

/**
 * @brief Static dispatch table mapping device kinds to fill kernels.
 *
 * @details
 * Populated at compile time. Entries for unavailable backends are set
 * to @c nullptr. Each entry resolves the device engine stream and
 * forwards it to its backend launcher, which never synchronizes it.
 */
const std::unordered_map<DeviceKind, kernel_t> KERNEL_DISPATCHER = {
#if defined(NOVA_HAS_CUDA) && !defined(NOVA_HAS_HIP)
    {
        CUDA_DEVICE,
        [](Tensor *ten, data_ptr value) {
          void *streamRaw = nullptr;
          const novaStatus_t status = deviceEngineStream(-1, &streamRaw);
          if (status.err != novaSuccess) {
            return status;
          }
          return launchCudaFillKernel(ten, value,
                                      static_cast<cudaStream_t>(streamRaw));
        },
    },
    {HIP_DEVICE, nullptr},
    {NULL_DEVICE, nullptr}
#elif defined(NOVA_HAS_HIP) && !defined(NOVA_HAS_CUDA)
    {CUDA_DEVICE, nullptr},
    {
        HIP_DEVICE,
        [](Tensor *ten, data_ptr value) {
          void *streamRaw = nullptr;
          const novaStatus_t status = deviceEngineStream(-1, &streamRaw);
          if (status.err != novaSuccess) {
            return status;
          }
          return launchHipFillKernel(ten, value,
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
 * @brief Backend-dispatching definition of @ref launchFillKernel().
 *
 * @details
 * Backend resolution and error handling live in
 * @ref ncore::dispatch::launch(); this body only forwards the table
 * and tensor. The stream is resolved to the device engine stream inside
 * the selected table entry.
 */
extern "C" novaStatus_t launchFillKernel(Tensor *ten, data_ptr value) {
  return ncore::dispatch::launch(ten->device.id, KERNEL_DISPATCHER, ten, value);
}

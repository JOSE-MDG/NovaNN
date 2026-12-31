/**
 * @file UniformDispatchImpl.cpp
 * @brief Runtime dispatch for uniform fill kernels.
 *
 * @details
 * Implements @ref launchUniformKernel() from
 * @ref native/kernels/random/uniform.h over
 * @ref ncore::dispatch::launch(). Each table entry resolves the device
 * engine stream and forwards it to the backend launcher, which never
 * synchronizes it.
 */

#include <cstdint>
#include <unordered_map>

#include <ncore/core/status.h>
#include <ncore/headeronly/macros.h>
#include <ncore/memory/ffi.hpp>
#include <ncore/native/kernels/random/uniform.h>

#include "utils/KernelDispatcher.hpp"

#ifdef NOVA_HAS_CUDA
#include "cuda/kernels/random/UniformKernel.h"
#endif
#ifdef NOVA_HAS_HIP
#include "hip/kernels/random/UniformKernel.h"
#endif

namespace {

/// @brief Function pointer type for backend-specific uniform kernels.
using kernel_t = novaStatus_t (*)(const UniformKernelArgs *);

/**
 * @brief Static dispatch table mapping device kinds to uniform kernels.
 *
 * @details
 * Populated at compile time; unavailable backends stay null. Each
 * entry resolves the engine stream before forwarding to its backend.
 */
const std::unordered_map<DeviceKind, kernel_t> KERNEL_DISPATCHER = {
#if defined(NOVA_HAS_CUDA) && !defined(NOVA_HAS_HIP)
    {
        CUDA_DEVICE,
        [](const UniformKernelArgs *args) {
          void *streamRaw = nullptr;
          const novaStatus_t status = deviceEngineStream(-1, &streamRaw);
          if (status.err != novaSuccess) {
            return status;
          }
          return launchCudaUniformKernel(args,
                                         static_cast<cudaStream_t>(streamRaw));
        },
    },
    {HIP_DEVICE, nullptr},
    {NULL_DEVICE, nullptr}
#elif defined(NOVA_HAS_HIP) && !defined(NOVA_HAS_CUDA)
    {CUDA_DEVICE, nullptr},
    {
        HIP_DEVICE,
        [](const UniformKernelArgs *args) {
          void *streamRaw = nullptr;
          const novaStatus_t status = deviceEngineStream(-1, &streamRaw);
          if (status.err != novaSuccess) {
            return status;
          }
          return launchHipUniformKernel(args,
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
 * @brief Launch a uniform fill on a concrete device ordinal.
 *
 * @param[in] args      Launch description.
 * @param[in] device_id GPU ordinal, or negative for the current device.
 *
 * @return Backend launch status.
 */
extern "C" novaStatus_t launchUniformKernel(const UniformKernelArgs *args,
                                            int32_t device_id) {
  return ncore::dispatch::launch(device_id, KERNEL_DISPATCHER, args);
}

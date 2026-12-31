/**
 * @file RngDispatchImpl.cpp
 * @brief Runtime dispatch for RNG fill kernels.
 *
 * @details
 * Implements @ref launchRngFillU64Kernel() and @ref launchRngFillU32Kernel() from
 * @ref rng.h over @ref ncore::dispatch::launch(), with one static
 * table per width. Same shape as @c ContiguousDispatchImpl.cpp.
 *
 * @see rng.h                 Public interface for this module.
 * @see KernelDispatcher.hpp  Shared backend-resolution flow.
 */

#include <cstddef>
#include <cstdint>
#include <unordered_map>

#include <ncore/core/status.h>
#include <ncore/headeronly/macros.h>
#include <ncore/memory/ffi.hpp>
#include <ncore/native/kernels/random/rng.h>

#include "utils/KernelDispatcher.hpp"

#ifdef NOVA_HAS_CUDA
#include "cuda/kernels/random/RngFillKernel.h"
#endif
#ifdef NOVA_HAS_HIP
#include "hip/kernels/random/RngFillKernel.h"
#endif

namespace {

/// @brief Function pointer types for backend-specific RNG fills.
using kernel_u64_t = novaStatus_t (*)(const uint32_t *, const uint32_t *,
                                      uint64_t *, size_t);
using kernel_u32_t = novaStatus_t (*)(const uint32_t *, const uint32_t *,
                                      uint32_t *, size_t);

/**
 * @brief Static dispatch tables mapping device kinds to RNG kernels.
 *
 * @details
 * Populated at compile time. Entries for unavailable backends are
 * set to @c nullptr. Each entry resolves the device engine stream and
 * forwards it to its backend launcher, which never synchronizes it.
 */
const std::unordered_map<DeviceKind, kernel_u64_t> KERNEL_DISPATCHER_U64 = {
#if defined(NOVA_HAS_CUDA) && !defined(NOVA_HAS_HIP)
    {
        CUDA_DEVICE,
        [](const uint32_t *key, const uint32_t *base_ctr, uint64_t *dst,
           size_t n) {
          void *streamRaw = nullptr;
          const novaStatus_t status = deviceEngineStream(-1, &streamRaw);
          if (status.err != novaSuccess) {
            return status;
          }
          return launchCudaRngFillU64Kernel(
              key, base_ctr, dst, n, static_cast<cudaStream_t>(streamRaw));
        },
    },
    {HIP_DEVICE, nullptr},
    {NULL_DEVICE, nullptr}
#elif defined(NOVA_HAS_HIP) && !defined(NOVA_HAS_CUDA)
    {CUDA_DEVICE, nullptr},
    {
        HIP_DEVICE,
        [](const uint32_t *key, const uint32_t *base_ctr, uint64_t *dst,
           size_t n) {
          void *streamRaw = nullptr;
          const novaStatus_t status = deviceEngineStream(-1, &streamRaw);
          if (status.err != novaSuccess) {
            return status;
          }
          return launchHipRngFillU64Kernel(key, base_ctr, dst, n,
                                           static_cast<hipStream_t>(streamRaw));
        },
    },
    {NULL_DEVICE, nullptr},
#else
    {CUDA_DEVICE, nullptr}, {HIP_DEVICE, nullptr}, {NULL_DEVICE, nullptr}
#endif
};

const std::unordered_map<DeviceKind, kernel_u32_t> KERNEL_DISPATCHER_U32 = {
#if defined(NOVA_HAS_CUDA) && !defined(NOVA_HAS_HIP)
    {CUDA_DEVICE,
     [](const uint32_t *key, const uint32_t *base_ctr, uint32_t *dst,
        size_t n) {
       void *streamRaw = nullptr;
       const novaStatus_t status = deviceEngineStream(-1, &streamRaw);
       if (status.err != novaSuccess) {
         return status;
       }
       return launchCudaRngFillU32Kernel(key, base_ctr, dst, n,
                                         static_cast<cudaStream_t>(streamRaw));
     }},
    {HIP_DEVICE, nullptr},
    {NULL_DEVICE, nullptr}
#elif defined(NOVA_HAS_HIP) && !defined(NOVA_HAS_CUDA)
    {CUDA_DEVICE, nullptr},
    {HIP_DEVICE,
     [](const uint32_t *key, const uint32_t *base_ctr, uint32_t *dst,
        size_t n) {
       void *streamRaw = nullptr;
       const novaStatus_t status = deviceEngineStream(-1, &streamRaw);
       if (status.err != novaSuccess) {
         return status;
       }
       return launchHipRngFillU32Kernel(key, base_ctr, dst, n,
                                        static_cast<hipStream_t>(streamRaw));
     }},
    {NULL_DEVICE, nullptr},
#else
    {CUDA_DEVICE, nullptr}, {HIP_DEVICE, nullptr}, {NULL_DEVICE, nullptr}
#endif
};

} // namespace

/// @brief Launch an RNG fill on a concrete device ordinal.
extern "C" novaStatus_t launchRngFillU64Kernel(const uint32_t key[2],
                                               const uint32_t base_ctr[4],
                                               uint64_t *dst, size_t n,
                                               int32_t device_id) {
  return ncore::dispatch::launch(device_id, KERNEL_DISPATCHER_U64, key,
                                 base_ctr, dst, n);
}

/// @brief Launch a 32-bit RNG fill on a concrete device ordinal.
extern "C" novaStatus_t launchRngFillU32Kernel(const uint32_t key[2],
                                               const uint32_t base_ctr[4],
                                               uint32_t *dst, size_t n,
                                               int32_t device_id) {
  return ncore::dispatch::launch(device_id, KERNEL_DISPATCHER_U32, key,
                                 base_ctr, dst, n);
}

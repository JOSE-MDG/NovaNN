/**
 * @file HipIO.cpp
 * @brief HIP data transfer implementation.
 *
 * @details
 * Implements @ref hipTransfer with @c hipMemcpyAsync on the stream that orders
 * the copy. Host-involving copies optionally wait on that stream;
 * device-to-device copies stay enqueued and rely on stream order. A null
 * stream resolves the device engine stream, which is never destroyed here.
 *
 * Compiled only behind @c NOVA_HAS_HIP and
 * @c __has_include(<hip/hip_runtime_api.h>); otherwise a stub reports that the
 * backend is unavailable. HIP errors map through @ref mapError2Status.
 *
 * @see HipIO.hpp  Function declaration.
 * @see common.hh  Shared error mapping.
 */

#include <ncore/core/status.h>

#ifdef NOVA_HAS_HIP
#if __has_include(<hip/hip_runtime_api.h>)
#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIP_PLATFORM_NVIDIA__)
#define __HIP_PLATFORM_AMD__ 1
#endif
#include <hip/hip_runtime_api.h>

#include "HipAllocator.hpp"
#include "HipEngineStream.hpp"
#include "HipIO.hpp"
#include "common.hh"

novaStatus_t hipTransfer(std::size_t bytes, DeviceMemcpyKind kind,
                         const void *src, void *dst, hipStream_t stream,
                         bool non_blocking) {
  hipStream_t work = stream;
  if (work == nullptr) {
    const novaStatus_t engineStatus = HipEngineStream::current(&work);
    if (engineStatus.err != novaSuccess) {
      return engineStatus;
    }
  }

  const hipError_t err =
      hipMemcpyAsync(dst, src, bytes, mapMemcpyKind(kind), work);
  if (err != hipSuccess) {
    return mapError2Status(err);
  }

  const bool involvesHost =
      kind != DeviceMemcpyKind::deviceMemcpyDeviceToDevice;
  if (involvesHost && !non_blocking) {
    const hipError_t syncErr = hipStreamSynchronize(work);
    if (syncErr != hipSuccess) {
      return mapError2Status(syncErr);
    }
  }

  return HIP_OK;
}

#else // !__has_include(<hip/hip_runtime_api.h>)

/** @brief Stub: HIP runtime headers not available. */
novaStatus_t hipTransfer(std::size_t, DeviceMemcpyKind, const void *, void *,
                         hipStream_t, bool) {
  return novaStatus_t{.err = novaBackendNotCompiled,
                      .message =
                          nova_get_error_msg(novaBackendNotCompiled, nullptr)};
}

#endif
#endif /* NOVA_HAS_HIP */

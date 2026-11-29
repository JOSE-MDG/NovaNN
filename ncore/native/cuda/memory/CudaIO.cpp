/**
 * @file CudaIO.cpp
 * @brief CUDA data transfer implementation.
 *
 * @details
 * Implements @ref cudaTransfer with @c cudaMemcpyAsync on the stream that
 * orders the copy. Host-involving copies optionally wait on that stream;
 * device-to-device copies stay enqueued and rely on stream order. A null
 * stream resolves the device engine stream, which is never destroyed here.
 *
 * Compiled only behind @c NOVA_HAS_CUDA and
 * @c __has_include(<cuda_runtime_api.h>); otherwise a stub reports that the
 * backend is unavailable.
 *
 * @see CudaIO.hpp  Function declaration.
 * @see common.hh   Shared error mapping.
 */

#include <ncore/core/status.h>

#ifdef NOVA_HAS_CUDA
#if __has_include(<cuda_runtime_api.h>)
#include <cuda_runtime_api.h>

#include "CudaAllocator.hpp"
#include "CudaEngineStream.hpp"
#include "CudaIO.hpp"
#include "common.hh"

novaStatus_t cudaTransfer(std::size_t bytes, DeviceMemcpyKind kind,
                          const void *src, void *dst, cudaStream_t stream,
                          bool non_blocking) {
  cudaStream_t work = stream;
  if (work == nullptr) {
    const novaStatus_t engineStatus = CudaEngineStream::current(&work);
    if (engineStatus.err != novaSuccess) {
      return engineStatus;
    }
  }

  const cudaError_t err =
      cudaMemcpyAsync(dst, src, bytes, mapMemcpyKind(kind), work);
  if (err != cudaSuccess) {
    return mapError2Status(err);
  }

  const bool involvesHost =
      kind != DeviceMemcpyKind::deviceMemcpyDeviceToDevice;
  if (involvesHost && !non_blocking) {
    const cudaError_t syncErr = cudaStreamSynchronize(work);
    if (syncErr != cudaSuccess) {
      return mapError2Status(syncErr);
    }
  }

  return CUDA_OK;
}

#else // !__has_include(<cuda_runtime_api.h>)

/** @brief Stub: CUDA runtime headers not available. */
novaStatus_t cudaTransfer(std::size_t, DeviceMemcpyKind, const void *, void *,
                          cudaStream_t, bool) {
  return novaStatus_t{.err = novaBackendNotCompiled,
                      .message =
                          nova_get_error_msg(novaBackendNotCompiled, nullptr)};
}

#endif
#endif /* NOVA_HAS_CUDA */

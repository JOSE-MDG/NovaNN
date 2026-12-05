/**
 * @file DetectCudaDevice.cpp
 * @brief CUDA device count probe implementation.
 *
 * @details
 * Implements @ref probeCudaDevice from @ref DetectCudaDevice.hpp. The
 * probe calls @c cudaGetDeviceCount and reports the count; all caching,
 * logging and device selection belong to @ref device.c.
 *
 * Compiled only behind @c NOVA_HAS_CUDA and
 * @c __has_include(<cuda_runtime_api.h>); otherwise a stub reports a
 * zero count with @c novaBackendNotCompiled.
 *
 * @see DetectCudaDevice.hpp  Public function declaration.
 * @see device.c              Core device layer that calls the probe.
 */

#include <cstdint>

#include <ncore/core/status.h>

#ifdef NOVA_HAS_CUDA
#if __has_include(<cuda_runtime_api.h>)
#include <cuda_runtime_api.h>

#include "DetectCudaDevice.hpp"

novaStatus_t probeCudaDevice(int32_t *count) {
  if (count == nullptr) {
    return {.err = novaInvalidPointer,
            .message = "CUDA device probe needs a count output\n"};
  }
  *count = 0;

  int rawCount = 0;
  const cudaError_t err = cudaGetDeviceCount(&rawCount);
  if (err != cudaSuccess) {
    return {.err = novaDeviceNotAvailable, .message = cudaGetErrorString(err)};
  }

  *count = rawCount > 0 ? rawCount : 0;
  return {.err = novaSuccess,
          .message = nova_get_error_msg(novaSuccess, nullptr)};
}

/**
 * @brief Select the current CUDA device for the calling host thread.
 * @param[in] device_id  Runtime ordinal.
 * @return @ref novaSuccess, @ref novaInvalidDeviceId, or
 *         @ref novaBackendNotCompiled.
 */
novaStatus_t getCudaDeviceId(int32_t *device_id) {
  if (device_id == nullptr) {
    return {.err = novaInvalidPointer,
            .message = "CUDA device id output is null\n"};
  }
  int raw = 0;
  const cudaError_t err = cudaGetDevice(&raw);
  if (err != cudaSuccess) {
    *device_id = -1;
    return {.err = novaDeviceNotAvailable, .message = cudaGetErrorString(err)};
  }
  *device_id = raw;
  return {.err = novaSuccess,
          .message = nova_get_error_msg(novaSuccess, nullptr)};
}

novaStatus_t setCudaDeviceId(int32_t device_id) {
  const cudaError_t err = cudaSetDevice(device_id);
  if (err != cudaSuccess) {
    return {.err = novaInvalidDeviceId, .message = cudaGetErrorString(err)};
  }
  return {.err = novaSuccess,
          .message = nova_get_error_msg(novaSuccess, nullptr)};
}

#else // !__has_include(<cuda_runtime_api.h>)

/// @brief Stub: CUDA runtime headers not available.
novaStatus_t getCudaDeviceId(int32_t *device_id) {
  if (device_id != nullptr) {
    *device_id = -1;
  }
  return {.err = novaBackendNotCompiled,
          .message = nova_get_error_msg(novaBackendNotCompiled, nullptr)};
}

/// @brief Stub: CUDA runtime headers not available.
novaStatus_t setCudaDeviceId(int32_t) {
  return {.err = novaBackendNotCompiled,
          .message = nova_get_error_msg(novaBackendNotCompiled, nullptr)};
}

/// @brief Stub: CUDA runtime headers not available.
novaStatus_t probeCudaDevice(int32_t *count) {
  if (count != nullptr) {
    *count = 0;
  }
  return {.err = novaBackendNotCompiled,
          .message = nova_get_error_msg(novaBackendNotCompiled, nullptr)};
}

#endif
#endif /* NOVA_HAS_CUDA */

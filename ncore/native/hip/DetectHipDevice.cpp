/**
 * @file DetectHipDevice.cpp
 * @brief HIP device count probe implementation.
 *
 * @details
 * Implements @ref probeHipDevice from @ref DetectHipDevice.hpp. The
 * probe calls @c hipGetDeviceCount and reports the count; all caching,
 * logging and device selection belong to @ref device.c.
 *
 * A @c __HIP_PLATFORM_AMD__ macro is defined when neither AMD nor
 * NVIDIA platform macros are set, so clangd and clang-tidy can parse
 * the HIP headers correctly.
 *
 * Compiled only behind @c NOVA_HAS_HIP and
 * @c __has_include(<hip/hip_runtime_api.h>); otherwise a stub reports a
 * zero count with @c novaBackendNotCompiled.
 *
 * @see DetectHipDevice.hpp  Public function declaration.
 * @see device.c             Core device layer that calls the probe.
 */

#include <cstdint>

#include <ncore/core/status.h>

#ifdef NOVA_HAS_HIP
#if __has_include(<hip/hip_runtime_api.h>)
#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIP_PLATFORM_NVIDIA__)
#define __HIP_PLATFORM_AMD__ 1
#endif
#include <hip/hip_runtime_api.h>

#include "DetectHipDevice.hpp"

novaStatus_t probeHipDevice(int32_t *count) {
  if (count == nullptr) {
    return {.err = novaInvalidPointer,
            .message = "HIP device probe needs a count output\n"};
  }
  *count = 0;

  int raw_count = 0;
  const hipError_t err = hipGetDeviceCount(&raw_count);
  if (err == hipErrorNoDevice) {
    return {.err = novaSuccess,
            .message = nova_get_error_msg(novaSuccess, nullptr)};
  }
  if (err != hipSuccess) {
    return {.err = novaDeviceNotAvailable, .message = hipGetErrorString(err)};
  }

  *count = raw_count > 0 ? raw_count : 0;
  return {.err = novaSuccess,
          .message = nova_get_error_msg(novaSuccess, nullptr)};
}

/**
 * @brief Select the current HIP device for the calling host thread.
 * @param[in] device_id  Runtime ordinal.
 * @return @ref novaSuccess, @ref novaInvalidDeviceId, or
 *         @ref novaBackendNotCompiled.
 */
novaStatus_t getHipDeviceId(int32_t *device_id) {
  if (device_id == nullptr) {
    return {.err = novaInvalidPointer,
            .message = "HIP device id output is null\n"};
  }
  int raw = 0;
  const hipError_t err = hipGetDevice(&raw);
  if (err != hipSuccess) {
    *device_id = -1;
    return {.err = novaDeviceNotAvailable, .message = hipGetErrorString(err)};
  }
  *device_id = raw;
  return {.err = novaSuccess,
          .message = nova_get_error_msg(novaSuccess, nullptr)};
}

novaStatus_t setHipDeviceId(int32_t device_id) {
  const hipError_t err = hipSetDevice(device_id);
  if (err != hipSuccess) {
    return {.err = novaInvalidDeviceId, .message = hipGetErrorString(err)};
  }
  return {.err = novaSuccess,
          .message = nova_get_error_msg(novaSuccess, nullptr)};
}

#else // !__has_include(<hip/hip_runtime_api.h>)

/// @brief Stub: HIP runtime headers not available.
novaStatus_t getHipDeviceId(int32_t *device_id) {
  if (device_id != nullptr) {
    *device_id = -1;
  }
  return {.err = novaBackendNotCompiled,
          .message = nova_get_error_msg(novaBackendNotCompiled, nullptr)};
}

/// @brief Stub: HIP runtime headers not available.
novaStatus_t setHipDeviceId(int32_t) {
  return {.err = novaBackendNotCompiled,
          .message = nova_get_error_msg(novaBackendNotCompiled, nullptr)};
}

/// @brief Stub: HIP runtime headers not available.
novaStatus_t probeHipDevice(int32_t *count) {
  if (count != nullptr) {
    *count = 0;
  }
  return {.err = novaBackendNotCompiled,
          .message = nova_get_error_msg(novaBackendNotCompiled, nullptr)};
}

#endif
#endif /* NOVA_HAS_HIP */

/**
 * @file DetectCudaDevice.hpp
 * @brief CUDA runtime device count probe.
 *
 * @details
 * Declares the C-linkage probe called from @ref device.c. Detection is
 * centralized in the C core: the backend reports a count and the core
 * decides whether that probe succeeded and when to cache it.
 *
 * @see DetectCudaDevice.cpp  Implementation of the probe.
 * @see device.c              Core device layer that calls it.
 */

#pragma once

#include <stdint.h>

#include <ncore/core/status.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Report the number of CUDA devices.
 *
 * @details
 * Calls @c cudaGetDeviceCount and writes the count even when it is
 * zero. The probe allocates nothing, prints nothing and selects no
 * device. A runtime error leaves @p count at zero.
 *
 * @param[out] count  Receives the device count when the runtime answered.
 * @return @ref novaSuccess when the probe completed, an error status
 *         otherwise.
 */
novaStatus_t probeCudaDevice(int32_t *count);

/**
 * @brief Select the current CUDA device for the calling host thread.
 *
 * @details Delegates to @c cudaSetDevice. Does not synchronize.
 *
 * @param[in] device_id  Runtime ordinal, already validated by the C core.
 * @return @ref novaStatus_t: @ref novaSuccess on success,
 *         @ref novaInvalidDeviceId when the runtime rejects the ordinal,
 *         or @ref novaBackendNotCompiled when CUDA headers are absent.
 */
novaStatus_t setCudaDeviceId(int32_t device_id);

/**
 * @brief Query the calling host thread's current CUDA ordinal.
 * @param[out] device_id Receives the ordinal, or -1 on error.
 * @return novaSuccess, novaInvalidPointer, novaDeviceNotAvailable or
 *         novaBackendNotCompiled.
 */
novaStatus_t getCudaDeviceId(int32_t *device_id);

#ifdef __cplusplus
}
#endif

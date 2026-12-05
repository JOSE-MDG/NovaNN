/**
 * @file DetectHipDevice.hpp
 * @brief HIP runtime device count probe.
 *
 * @details
 * Declares the C-linkage probe called from @ref device.c. Detection is
 * centralized in the C core: the backend reports a count and the core
 * decides whether that probe succeeded and when to cache it.
 *
 * @see DetectHipDevice.cpp  Implementation of the probe.
 * @see device.c             Core device layer that calls it.
 */

#pragma once

#include <stdint.h>

#include <ncore/core/status.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Report the number of HIP devices.
 *
 * @details
 * Calls @c hipGetDeviceCount and writes the count even when it is
 * zero. @c hipErrorNoDevice is a successful answer with a zero count.
 * The probe allocates nothing, prints nothing and selects no device.
 *
 * @param[out] count  Receives the device count when the runtime answered.
 * @return @ref novaSuccess when the probe completed, an error status
 *         otherwise.
 */
novaStatus_t probeHipDevice(int32_t *count);

/**
 * @brief Select the current HIP device for the calling host thread.
 *
 * @details Delegates to @c hipSetDevice. Does not synchronize.
 *
 * @param[in] device_id  Runtime ordinal, already validated by the C core.
 * @return @ref novaStatus_t: @ref novaSuccess on success,
 *         @ref novaInvalidDeviceId when the runtime rejects the ordinal,
 *         or @ref novaBackendNotCompiled when HIP headers are absent.
 */
novaStatus_t setHipDeviceId(int32_t device_id);

/**
 * @brief Query the calling host thread's current HIP ordinal.
 * @param[out] device_id Receives the ordinal, or -1 on error.
 * @return novaSuccess, novaInvalidPointer, novaDeviceNotAvailable or
 *         novaBackendNotCompiled.
 */
novaStatus_t getHipDeviceId(int32_t *device_id);

#ifdef __cplusplus
}
#endif

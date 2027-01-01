/**
 * @file DeviceState.hh
 * @brief Per-device MIOpen handle and engine stream state.
 */

#pragma once

#include <cstddef>
#include <cstdint>

#include <miopen/miopen.h>

#include <ncore/core/status.h>
#include <ncore/memory/ffi.hpp>

#include "Errors.hh"

namespace ncore::miopen {

/**
 * @struct MiopenDeviceState
 * @brief Lazy MIOpen handle bound to one device engine stream.
 */
struct MiopenDeviceState {
  miopenHandle_t handle = nullptr;
  hipStream_t stream = nullptr;
  int32_t deviceId = -1;

  MiopenDeviceState() = default;
  ~MiopenDeviceState() { fini(); }
  MiopenDeviceState(const MiopenDeviceState &) = delete;
  MiopenDeviceState &operator=(const MiopenDeviceState &) = delete;

  /**
   * @brief Create the handle on the device engine stream.
   *
   * @param[in] device  Runtime device ordinal.
   *
   * @return @ref novaSuccess, or a step-down status when MIOpen cannot
   *         initialize on this device; failures are not cached by the caller.
   */
  novaStatus_t init(int32_t device) {
    size_t major = 0U;
    size_t minor = 0U;
    size_t patch = 0U;
    if (miopenGetVersion(&major, &minor, &patch) != miopenStatusSuccess) {
      return error(novaStepDown, nullptr);
    }
    void *streamRaw = nullptr;
    const novaStatus_t streamStatus = deviceEngineStream(device, &streamRaw);
    if (streamStatus.err != novaSuccess) {
      return streamStatus;
    }
    miopenHandle_t created = nullptr;
    if (miopenCreateWithStream(
            &created, static_cast<miopenAcceleratorQueue_t>(streamRaw)) !=
            miopenStatusSuccess ||
        created == nullptr) {
      return error(novaStepDown, nullptr);
    }
    handle = created;
    stream = static_cast<hipStream_t>(streamRaw);
    deviceId = device;
    return ok();
  }

  /// @brief Destroy the handle and clear the device binding.
  void fini() {
    if (handle != nullptr) {
      (void)miopenDestroy(handle);
    }
    handle = nullptr;
    stream = nullptr;
    deviceId = -1;
  }
};

} // namespace ncore::miopen

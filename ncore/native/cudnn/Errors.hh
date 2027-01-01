/**
 * @file Errors.hh
 * @brief Translation of cuDNN statuses into Nova statuses.
 */

#pragma once

#include <cudnn.h>

#include <ncore/core/status.h>

namespace ncore::cudnn {

/// @brief Translate a cuDNN status into a Nova status.
inline novaStatus_t mapStatus(cudnnStatus_t status) noexcept {
  if (status == CUDNN_STATUS_SUCCESS) {
    return ok();
  }
  const int code = static_cast<int>(status);
  novaError_t mapped = novaInternalError;
  if (code >= 2000 && code < 3000) {
    mapped = novaInvalidValue;
  } else if (code >= 3000 && code < 4000) {
    mapped = novaStepDown;
  } else if (code == 1001) {
    mapped = novaDeviceNotInitialized;
  } else if (code == 1002 || code == 1003) {
    mapped = novaDriverVersionMismatch;
  } else if (code == 1004) {
    mapped = novaRuntimeError;
  } else if (code == 1005) {
    mapped = novaPermissionDenied;
  } else if (code == 1006) {
    mapped = novaResourceBusy;
  } else if (code == 1007) {
    mapped = novaRuntimeError;
  } else if (code == 1008) {
    mapped = novaDriverNotAvailable;
  } else if (code == 4003 || code == 4004) {
    mapped = novaOutOfMemory;
  } else if (code >= 4000 && code < 5000) {
    mapped = novaInternalError;
  } else if (code >= 5000 && code < 6000) {
    mapped = novaKernelExecutionError;
  }
  return error(mapped, nullptr);
}

/// @brief Report whether a cuDNN status is a capability limitation.
inline bool capabilityError(cudnnStatus_t status) noexcept {
  const int code = static_cast<int>(status);
  return code >= 2000 && code < 4000;
}

/// @brief Report whether a cuDNN status is the not-supported family.
inline bool unsupported(cudnnStatus_t status) noexcept {
  const int code = static_cast<int>(status);
  return code >= 3000 && code < 4000;
}

} // namespace ncore::cudnn

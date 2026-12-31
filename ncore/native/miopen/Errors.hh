/**
 * @file Errors.hh
 * @brief Translation of MIOpen statuses into Nova statuses.
 */

#pragma once

#include <miopen/miopen.h>

#include <ncore/core/status.h>

namespace ncore::miopen {

/// @brief Build the success status.
inline novaStatus_t okStatus() noexcept {
  return {
      .err = novaSuccess,
      .message = nova_get_error_msg(novaSuccess, nullptr),
  };
}

/// @brief Translate an MIOpen status into a Nova status.
inline novaStatus_t mapStatus(miopenStatus_t status) noexcept {
  novaError_t mapped = novaInternalError;
  switch (status) {
  case miopenStatusSuccess:
  case miopenStatusGpuOperationsSkipped:
    mapped = novaSuccess;
    break;
  case miopenStatusNotInitialized:
    mapped = novaDeviceNotInitialized;
    break;
  case miopenStatusInvalidValue:
  case miopenStatusBadParm:
    mapped = novaInvalidValue;
    break;
  case miopenStatusAllocFailed:
    mapped = novaOutOfMemory;
    break;
  case miopenStatusInternalError:
    mapped = novaInternalError;
    break;
  case miopenStatusNotImplemented:
  case miopenStatusUnsupportedOp:
    mapped = novaStepDown;
    break;
  case miopenStatusUnknownError:
    mapped = novaRuntimeError;
    break;
  case miopenStatusVersionMismatch:
    mapped = novaDriverVersionMismatch;
    break;
  }
  return {
      .err = mapped,
      .message = nova_get_error_msg(mapped, nullptr),
  };
}

/// @brief Build a step-down status for capability refusals.
inline novaStatus_t stepDownStatus() noexcept {
  return {
      .err = novaStepDown,
      .message = nova_get_error_msg(novaStepDown, nullptr),
  };
}

/// @brief Map a MIOpen status from plan execution or creation.
///
/// @details
/// MIOpen reports unsupported layouts, oversized tensors and invalid
/// reduction descriptors as bad-parameter or invalid-value statuses.
/// Those are capability refusals for the rung, so they step down to the
/// next ladder candidate instead of failing the call.
inline novaStatus_t mapCapabilityStatus(miopenStatus_t status) noexcept {
  switch (status) {
  case miopenStatusInvalidValue:
  case miopenStatusBadParm:
  case miopenStatusNotImplemented:
  case miopenStatusUnsupportedOp:
    return stepDownStatus();
  default:
    return mapStatus(status);
  }
}

} // namespace ncore::miopen

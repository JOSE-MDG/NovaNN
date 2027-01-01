/**
 * @file status.h
 * @brief Error codes and status reporting for the NovaNN runtime.
 */

#pragma once

#include <stdint.h>

#include <ncore/headeronly/macros.h>

/**
 * @enum novaError_t
 * @brief Error codes for the whole runtime, grouped by source.
 */
typedef enum novaError_t : uint8_t {
  /* Success */
  novaSuccess,

  /* Invalid parameters */
  novaInvalidValue,
  novaInvalidTensor,
  novaInvalidPointer,
  novaInvalidDtype,
  novaInvalidDevice,
  novaInvalidNdims,
  novaInvalidAlignment,
  novaInvalidMemoryLayout,
  novaInvalidShape,
  novaInvalidIndex,
  novaInvalidNumThreads,
  novaInvalidParallelGroup,
  novaInvalidHandle,

  /* Memory */
  novaBufferOverflow,
  novaOutOfMemory,
  novaReserveError,
  novaReleaseError,
  novaResizeError,

  /* Data transfer */
  novaTransferError,
  novaTransferH2DError,
  novaTransferD2HError,
  novaInvalidTransfDirection,

  /* Device/Backend */
  novaDeviceNotAvailable,
  novaDeviceNotInitialized,
  novaExternalDeviceError,
  novaBackendNotCompiled,
  novaBackendNotSupported,

  /* OS/Platform */
  novaOsPlatformNotSupported,

  /* Dtype/Cast */
  novaDtypeNotSupported,
  novaCastNotSupported,
  novaShapeMismatch,

  /* GPU-specific */
  novaInvalidResourceHandle,
  novaKernelLaunchError,

  /* Internal */
  novaNotImplemented,
  novaInternalError,

  /* General */
  novaRuntimeError,

  /* Threads */
  novaThreadNotInitialized,

  /* Resource state */
  novaInvalidDeviceId,
  novaResourceBusy,

  /* Memory pools */
  novaMemoryPoolsNotNativelySupported,

  /* Backend runtime mapping */
  novaDriverNotAvailable,
  novaDriverVersionMismatch,
  novaOperatingSystemError,
  novaPermissionDenied,
  novaInvalidContext,
  novaKernelExecutionError,
  novaStreamCaptureError,
  novaNotReady,
  novaIllegalState,
  novaNotFound,
  novaTimeout,
  novaStepDown,

} novaError_t;

/**
 * @struct novaStatus_t
 * @brief An error code with an optional message.
 */
typedef struct {
  novaError_t err;     ///< The specific error code.
  const char *message; ///< A detailed, human-readable error message.
} novaStatus_t;

#ifdef __cplusplus
extern "C" {
#endif
/**
 * @brief Message for an error code.
 *
 * @param[in] err The error code to look up.
 * @param[in] fallback Custom message when @p err is out of bounds or the
 *                     table entry is nullptr.  May be nullptr.
 * @return A constant string containing the error message. If the code
 *         is not recognized and @p fallback is non-nullptr, returns
 *         @p fallback.  Otherwise returns Unknown error.
 */
NCORE_HOST_DEVICE const char *nova_get_error_msg(novaError_t err,
                                                 const char *fallback);

/**
 * @brief Build a success status with the shared success message.
 *
 * @return Status with @c err set to @c novaSuccess and the table message
 *         resolved by @ref nova_get_error_msg.
 */
static inline novaStatus_t ok() {
  const novaStatus_t status = {
      .err = novaSuccess,
      .message = nova_get_error_msg(novaSuccess, nullptr),
  };
  return status;
}

/**
 * @brief Build an error status with a custom or table message.
 *
 * @param[in] err  Error code to report.
 * @param[in] msg  Custom message. When nullptr, the message is resolved
 *                 from @p err with no fallback.
 *
 * @return Status with the requested code and resolved message.
 */
static inline novaStatus_t error(novaError_t err, const char *msg) {
  const novaStatus_t status = {
      .err = err,
      .message = msg ? msg : nova_get_error_msg(err, nullptr),
  };
  return status;
}

/**
 * @brief Build an error status with a fallback for unknown codes.
 *
 * @param[in] err      Error code to report.
 * @param[in] msg      Custom message. When nullptr, the message is
 *                     resolved from @p err using @p fallback.
 * @param[in] fallback Message used when @p msg is nullptr and @p err has
 *                     no table entry. May be nullptr.
 *
 * @return Status with the requested code and resolved message.
 */
static inline novaStatus_t errorwf(novaError_t err, const char *msg,
                                   const char *fallback) {
  const novaStatus_t status = {
      .err = err,
      .message = msg ? msg : nova_get_error_msg(err, fallback),
  };
  return status;
}

static_assert(novaStepDown + 1 == NUM_ERRORS,
              "NUM_ERRORS must match the novaError_t enumerator count");

#ifdef __cplusplus
}
#endif

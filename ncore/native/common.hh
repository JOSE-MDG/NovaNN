/**
 * @file common.hh
 * @brief Shared CUDA and HIP runtime helpers for the memory backends.
 *
 * Private to the native backends. The two scopes expose the same
 * error-mapping and device helpers, and exactly one is active per
 * build. Device work never runs on the null stream: rocclr cancels
 * pending null-stream kernels when a stream is created, so every
 * backend operation resolves the device engine stream instead.
 *
 * @see CudaIO.cpp
 * @see CudaAllocator.cpp
 * @see HipIO.cpp
 * @see HipAllocator.cpp
 */

#pragma once

#include <array>
#include <cstdio>

#include <ncore/core/status.h>

/**
 * @brief Compose a status for a failure whose rollback also failed.
 *
 * @details
 * The original error code is the one reported; the message records both
 * failures so a resource leaked by the rollback is not silent. The
 * buffer is thread-local, mirroring @c err_msg_buf in @c tensor.c and
 * @c STATUS_MESSAGE in the Rust layer: valid until the next formatted
 * error on the same thread. @p original.message is expected to be
 * newline-terminated, like every status-table message.
 *
 * @param[in] original       Status of the operation that failed first.
 * @param[in] rollback_error Error category of the failed cleanup attempt.
 * @param[in] resource       Name of the resource the rollback may leak.
 *
 * @return @ref novaStatus_t with @p original's code and a composed message.
 */
static inline novaStatus_t statusWithRollbackFailure(novaStatus_t original,
                                                     novaError_t rollback_error,
                                                     const char *resource) {
  static thread_local std::array<char, 512> buffer;
  std::array<char, 512> prefix;
  snprintf(prefix.data(), sizeof(prefix), "%s",
           original.message != nullptr ? original.message : "");
  snprintf(buffer.data(), sizeof(buffer),
           "%sRollback also failed (%s): %s may leak.\n", prefix.data(),
           nova_get_error_msg(rollback_error, nullptr), resource);
  return {.err = original.err, .message = buffer.data()};
}

/// @brief Preserve an operation error when restoring the runtime device fails.
static inline novaStatus_t
statusWithSecondaryFailure(novaStatus_t original, novaError_t secondary_error,
                           const char *phase) {
  static thread_local std::array<char, 512> buffer;
  std::array<char, 512> prefix;
  snprintf(prefix.data(), sizeof(prefix), "%s",
           original.message != nullptr ? original.message : "");
  snprintf(buffer.data(), sizeof(buffer), "%sSecondary failure during %s: %s\n",
           prefix.data(), phase, nova_get_error_msg(secondary_error, nullptr));
  return {.err = original.err, .message = buffer.data()};
}

#if defined(NOVA_HAS_CUDA) && __has_include(<cuda_runtime_api.h>)

#include <cuda_runtime_api.h>

#include <mutex>

#include <ncore/core/status.h>
#include <ncore/headeronly/macros.h>
#include <ncore/memory/ffi.hpp>

#include "cuda/DetectCudaDevice.hpp"

/**
 * @brief Map a CUDA error code to a @ref novaError_t.
 *
 * @details
 * Maps every @c cudaError_t category a backend call can surface to the Nova
 * category with the same meaning. Codes without a closer Nova match report
 * @ref novaRuntimeError instead of @ref novaNotImplemented: the operation was
 * implemented and the runtime rejected it. The deprecated host and device
 * pointer codes stay mapped because older drivers still emit them.
 *
 * @param[in] err  The CUDA error to map.
 *
 * @return The corresponding Nova error category.
 */
static inline novaError_t mapError(cudaError_t err) {
  switch (err) {
  case cudaSuccess:
    return novaSuccess;

  case cudaErrorInvalidValue:
  case cudaErrorInvalidPitchValue:
  case cudaErrorInvalidSymbol:
  case cudaErrorInvalidTexture:
  case cudaErrorInvalidTextureBinding:
  case cudaErrorInvalidChannelDescriptor:
  case cudaErrorAddressOfConstant:
  case cudaErrorInvalidFilterSetting:
  case cudaErrorInvalidNormSetting:
  case cudaErrorMemoryValueTooLarge:
  case cudaErrorInvalidSurface:
  case cudaErrorDuplicateVariableName:
  case cudaErrorDuplicateTextureName:
  case cudaErrorDuplicateSurfaceName:
  case cudaErrorInvalidSource:
  case cudaErrorInvalidClusterSize:
  case cudaErrorInvalidResourceType:
  case cudaErrorInvalidResourceConfiguration:
    return novaInvalidValue;

  case cudaErrorInvalidHostPointer:
  case cudaErrorInvalidDevicePointer:
    return novaInvalidPointer;

  case cudaErrorInvalidDevice:
    return novaInvalidDeviceId;

  case cudaErrorInvalidResourceHandle:
    return novaInvalidResourceHandle;

#if CUDART_VERSION >= 13010
  case cudaErrorStreamDetached:
    return novaInvalidResourceHandle;
#endif

  case cudaErrorIncompatibleDriverContext:
  case cudaErrorInvalidGraphicsContext:
  case cudaErrorMixedDeviceExecution:
  case cudaErrorContextIsDestroyed:
    return novaInvalidContext;

  case cudaErrorInvalidMemcpyDirection:
    return novaInvalidTransfDirection;

  case cudaErrorMemoryAllocation:
    return novaOutOfMemory;

  case cudaErrorNoDevice:
  case cudaErrorDevicesUnavailable:
  case cudaErrorCudartUnloading:
    return novaDeviceNotAvailable;

  case cudaErrorInitializationError:
  case cudaErrorDeviceUninitialized:
    return novaDeviceNotInitialized;

  case cudaErrorExternalDevice:
    return novaExternalDeviceError;

  case cudaErrorNotSupported:
  case cudaErrorUnsupportedLimit:
  case cudaErrorUnsupportedExecAffinity:
  case cudaErrorUnsupportedDevSideSync:
  case cudaErrorCompatNotSupportedOnDevice:
  case cudaErrorCdpNotSupported:
  case cudaErrorPeerAccessUnsupported:
    return novaBackendNotSupported;

  case cudaErrorNotYetImplemented:
    return novaNotImplemented;

  case cudaErrorInsufficientDriver:
  case cudaErrorStubLibrary:
    return novaDriverNotAvailable;

  case cudaErrorCallRequiresNewerDriver:
  case cudaErrorSystemDriverMismatch:
  case cudaErrorCdpVersionMismatch:
#if CUDART_VERSION >= 13020
  case cudaErrorVersionTranslation:
#endif
    return novaDriverVersionMismatch;

  case cudaErrorOperatingSystem:
  case cudaErrorSystemNotReady:
    return novaOperatingSystemError;

  case cudaErrorNotPermitted:
  case cudaErrorDeviceNotLicensed:
    return novaPermissionDenied;

  case cudaErrorInvalidConfiguration:
  case cudaErrorMissingConfiguration:
  case cudaErrorLaunchMaxDepthExceeded:
  case cudaErrorLaunchFileScopedTex:
  case cudaErrorLaunchFileScopedSurf:
  case cudaErrorInvalidDeviceFunction:
  case cudaErrorInvalidKernelImage:
  case cudaErrorNoKernelImageForDevice:
  case cudaErrorInvalidPtx:
  case cudaErrorUnsupportedPtxVersion:
  case cudaErrorJitCompilerNotFound:
  case cudaErrorJitCompilationDisabled:
  case cudaErrorLaunchOutOfResources:
  case cudaErrorLaunchIncompatibleTexturing:
  case cudaErrorCooperativeLaunchTooLarge:
    return novaKernelLaunchError;

  case cudaErrorLaunchFailure:
  case cudaErrorIllegalAddress:
  case cudaErrorIllegalInstruction:
  case cudaErrorMisalignedAddress:
  case cudaErrorInvalidAddressSpace:
  case cudaErrorInvalidPc:
  case cudaErrorHardwareStackError:
  case cudaErrorAssert:
  case cudaErrorECCUncorrectable:
  case cudaErrorNvlinkUncorrectable:
  case cudaErrorContained:
  case cudaErrorTensorMemoryLeak:
  case cudaErrorPriorLaunchFailure:
    return novaKernelExecutionError;

  case cudaErrorLaunchTimeout:
  case cudaErrorTimeout:
    return novaTimeout;

  case cudaErrorStreamCaptureUnsupported:
  case cudaErrorStreamCaptureInvalidated:
  case cudaErrorStreamCaptureMerge:
  case cudaErrorStreamCaptureUnmatched:
  case cudaErrorStreamCaptureUnjoined:
  case cudaErrorStreamCaptureIsolation:
  case cudaErrorStreamCaptureImplicit:
  case cudaErrorCapturedEvent:
  case cudaErrorStreamCaptureWrongThread:
    return novaStreamCaptureError;

  case cudaErrorNotReady:
    return novaNotReady;

  case cudaErrorIllegalState:
  case cudaErrorArrayIsMapped:
  case cudaErrorAlreadyMapped:
  case cudaErrorAlreadyAcquired:
  case cudaErrorNotMapped:
  case cudaErrorNotMappedAsArray:
  case cudaErrorNotMappedAsPointer:
  case cudaErrorPeerAccessAlreadyEnabled:
  case cudaErrorPeerAccessNotEnabled:
  case cudaErrorHostMemoryAlreadyRegistered:
  case cudaErrorHostMemoryNotRegistered:
  case cudaErrorTextureNotBound:
  case cudaErrorProfilerDisabled:
  case cudaErrorProfilerNotInitialized:
  case cudaErrorProfilerAlreadyStarted:
  case cudaErrorProfilerAlreadyStopped:
    return novaIllegalState;

  case cudaErrorDeviceAlreadyInUse:
  case cudaErrorTooManyPeers:
  case cudaErrorSetOnActiveProcess:
  case cudaErrorSyncDepthExceeded:
  case cudaErrorLaunchPendingCountExceeded:
  case cudaErrorMpsMaxClientsReached:
  case cudaErrorMpsMaxConnectionsReached:
    return novaResourceBusy;

  case cudaErrorFileNotFound:
  case cudaErrorSharedObjectSymbolNotFound:
  case cudaErrorSymbolNotFound:
  case cudaErrorFunctionNotLoaded:
    return novaNotFound;

  case cudaErrorSynchronizationError:
  case cudaErrorTextureFetchFailed:
  case cudaErrorSoftwareValidityNotEstablished:
  case cudaErrorStartupFailure:
  case cudaErrorMapBufferObjectFailed:
  case cudaErrorUnmapBufferObjectFailed:
  case cudaErrorSharedObjectInitFailed:
  case cudaErrorLossyQuery:
  case cudaErrorGraphExecUpdateFailure:
  case cudaErrorMpsConnectionFailed:
  case cudaErrorMpsRpcFailure:
  case cudaErrorMpsServerNotReady:
  case cudaErrorMpsClientTerminated:
  case cudaErrorUnknown:
  case cudaErrorApiFailureBase:
    return novaRuntimeError;

  default:
    return novaRuntimeError;
  }
}

/**
 * @brief Map a CUDA runtime error to a @ref novaStatus_t.
 *
 * @details
 * Wraps @ref mapError with the message selected from the Nova status table,
 * so both entry points share one classification.
 *
 * @param[in] err  The CUDA error to map.
 *
 * @return @ref novaStatus_t with the mapped @ref novaError_t code and
 *         the message string obtained from @ref nova_get_error_msg.
 */
static inline novaStatus_t mapError2Status(cudaError_t err) {
  const novaError_t mapped = mapError(err);
  return {.err = mapped, .message = nova_get_error_msg(mapped, nullptr)};
}

/**
 * @brief Convert @ref DeviceMemcpyKind to @c cudaMemcpyKind.
 *
 * @details
 * Maps the backend-agnostic @ref DeviceMemcpyKind enum to the
 * CUDA-specific @c cudaMemcpyKind enum used by @c cudaMemcpyAsync.
 * The mapping is: @c deviceMemcpyHostToDevice →
 * @c cudaMemcpyHostToDevice, @c deviceMemcpyDeviceToHost →
 * @c cudaMemcpyDeviceToHost, @c deviceMemcpyDeviceToDevice →
 * @c cudaMemcpyDeviceToDevice, default → @c cudaMemcpyDefault.
 *
 * @param[in] kind  The device-agnostic copy direction.
 *
 * @return The corresponding CUDA memcpy kind.
 */
static inline cudaMemcpyKind mapMemcpyKind(DeviceMemcpyKind kind) {
  switch (kind) {
  case DeviceMemcpyKind::deviceMemcpyHostToDevice:
    return cudaMemcpyHostToDevice;
  case DeviceMemcpyKind::deviceMemcpyDeviceToHost:
    return cudaMemcpyDeviceToHost;
  case DeviceMemcpyKind::deviceMemcpyDeviceToDevice:
    return cudaMemcpyDeviceToDevice;
  default:
    return cudaMemcpyDefault;
  }
}

/**
 * @brief Validates a device ordinal against the compiled and runtime limits.
 *
 * @details
 * Rejects ordinals below zero or at or above
 * @ref NCORE_COMPILE_TIME_MAX_GPUS before querying the runtime, then
 * rejects ordinals the runtime does not expose.
 *
 * @param[in] device_id Runtime device ordinal to validate.
 *
 * @return @ref novaStatus_t; @c novaInvalidDeviceId when the ordinal is out
 *         of range, or the mapped runtime error when the probe fails.
 */
static inline novaStatus_t validateDeviceId(std::int32_t device_id) {
  if (device_id < 0 || device_id >= NCORE_COMPILE_TIME_MAX_GPUS) {
    return {.err = novaInvalidDeviceId,
            .message = nova_get_error_msg(novaInvalidDeviceId, nullptr)};
  }
  int deviceCount = 0;
  const cudaError_t err = cudaGetDeviceCount(&deviceCount);
  if (err != cudaSuccess) {
    return mapError2Status(err);
  }
  if (device_id >= deviceCount) {
    return {.err = novaInvalidDeviceId,
            .message = nova_get_error_msg(novaInvalidDeviceId, nullptr)};
  }
  return {.err = novaSuccess,
          .message = nova_get_error_msg(novaSuccess, nullptr)};
}

/**
 * @brief Runs an operation with the backend device set to @p device_id.
 *
 * @details
 * Saves the current device, switches to @p device_id if different,
 * runs @p operation, then restores the previous device.  If the switch
 * back fails and the operation itself succeeded, the restore error is
 * reported instead so transient state loss is not masked.
 *
 * @tparam Operation Callable taking no arguments and returning
 *                   @ref novaStatus_t.
 * @param[in]  device_id Target runtime device ordinal.
 * @param[in]  operation Work to execute on @p device_id.
 *
 * @return Status from @p operation, or the device-switch/restore error.
 */
template <typename Operation>
static inline novaStatus_t withDeviceId(std::int32_t device_id,
                                        Operation &&operation) {
  int previousDevice = -1;
  cudaError_t err = cudaGetDevice(&previousDevice);
  if (err != cudaSuccess) {
    return mapError2Status(err);
  }
  const bool changed = previousDevice != device_id;
  if (changed) {
    err = cudaSetDevice(device_id);
    if (err != cudaSuccess) {
      return mapError2Status(err);
    }
  }

  novaStatus_t status = operation();
  if (changed) {
    const cudaError_t restoreError = cudaSetDevice(previousDevice);
    if (restoreError != cudaSuccess) {
      const novaStatus_t restoreStatus = mapError2Status(restoreError);
      if (status.err != novaSuccess) {
        return statusWithSecondaryFailure(
            status, restoreStatus.err,
            "restoring the calling thread's CUDA device");
      }
      return restoreStatus;
    }
  }
  return status;
}

/**
 * @brief Validates that @p stream belongs to @p device_id.
 *
 * @details
 * A null stream is always accepted (it denotes the device engine
 * stream).  A non-null stream is queried for its device via
 * @c cudaStreamGetDevice and rejected when it does not match.
 *
 * @param[in]  device_id Expected runtime device ordinal.
 * @param[in]  stream    Stream to validate, or null.
 *
 * @return @ref novaStatus_t; @c novaInvalidDeviceId when the stream
 *         belongs to a different device.
 */
static inline novaStatus_t validateStreamDevice(std::int32_t device_id,
                                                cudaStream_t stream) {
  if (stream == nullptr) {
    return {.err = novaSuccess,
            .message = nova_get_error_msg(novaSuccess, nullptr)};
  }
  int streamDevice = -1;
  const cudaError_t err = cudaStreamGetDevice(stream, &streamDevice);
  if (err != cudaSuccess) {
    return mapError2Status(err);
  }
  if (streamDevice != device_id) {
    return {.err = novaInvalidDeviceId,
            .message = nova_get_error_msg(novaInvalidDeviceId, nullptr)};
  }
  return {.err = novaSuccess,
          .message = nova_get_error_msg(novaSuccess, nullptr)};
}

/**
 * @brief Reports whether the backend device supports native memory pools.
 *
 * @details
 * Queries the device attribute for memory-pool support.  When the query
 * fails the error is mapped through @ref mapError2Status and reported;
 * the device is then treated as pool-less by the caller.
 *
 * @param[in]     device_id Runtime device ordinal.
 * @param[in,out] supported Receives @c true when pools are supported.
 *
 * @return @ref novaStatus_t; @c novaInvalidPointer when @p supported is
 *         null.
 */
static inline novaStatus_t supportMemoryPool(std::int32_t device_id,
                                             bool *supported) {
  if (supported == nullptr) {
    return {.err = novaInvalidPointer,
            .message = nova_get_error_msg(novaInvalidPointer, nullptr)};
  }
  int value = 0;
  const cudaError_t err = cudaDeviceGetAttribute(
      &value, cudaDevAttrMemoryPoolsSupported, device_id);
  if (err != cudaSuccess) {
    return mapError2Status(err);
  }
  *supported = value != 0;
  return {.err = novaSuccess,
          .message = nova_get_error_msg(novaSuccess, nullptr)};
}

#elif defined(NOVA_HAS_HIP) && __has_include(<hip/hip_runtime_api.h>)

#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIP_PLATFORM_NVIDIA__)
#define __HIP_PLATFORM_AMD__ 1
#endif
#include <hip/hip_runtime_api.h>

#include <mutex>

#include <ncore/core/status.h>
#include <ncore/memory/ffi.hpp>

#include "hip/DetectHipDevice.hpp"

/**
 * @brief Map a HIP error code to a @ref novaError_t.
 *
 * @details
 * Maps every @c hipError_t category a backend call can surface to the Nova
 * category with the same meaning. Codes without a closer Nova match report
 * @ref novaRuntimeError instead of @ref novaNotImplemented: the operation was
 * implemented and the runtime rejected it. HIP aliases that share a numeric
 * value with another enumerator appear once.
 *
 * @param[in] err  The HIP error to map.
 *
 * @return The corresponding Nova error category.
 */
static inline novaError_t mapError(hipError_t err) {
  switch (err) {
  case hipSuccess:
    return novaSuccess;

  case hipErrorInvalidValue:
  case hipErrorInvalidPitchValue:
  case hipErrorInvalidSymbol:
  case hipErrorInvalidImage:
  case hipErrorInvalidKernelFile:
  case hipErrorInvalidSource:
  case hipErrorInvalidChannelDescriptor:
  case hipErrorInvalidTexture:
    return novaInvalidValue;

  case hipErrorInvalidDevicePointer:
    return novaInvalidPointer;

  case hipErrorInvalidDevice:
    return novaInvalidDeviceId;

  case hipErrorInvalidResourceHandle:
    return novaInvalidResourceHandle;

  case hipErrorInvalidContext:
  case hipErrorContextAlreadyCurrent:
  case hipErrorContextIsDestroyed:
  case hipErrorInvalidGraphicsContext:
    return novaInvalidContext;

  case hipErrorInvalidMemcpyDirection:
    return novaInvalidTransfDirection;

  case hipErrorOutOfMemory:
    return novaOutOfMemory;

  case hipErrorNoDevice:
    return novaDeviceNotAvailable;

  case hipErrorNotInitialized:
  case hipErrorDeinitialized:
    return novaDeviceNotInitialized;

  case hipErrorNotSupported:
  case hipErrorUnsupportedLimit:
  case hipErrorPeerAccessUnsupported:
    return novaBackendNotSupported;

  case hipErrorInsufficientDriver:
    return novaDriverNotAvailable;

  case hipErrorOperatingSystem:
    return novaOperatingSystemError;

  case hipErrorInvalidConfiguration:
  case hipErrorMissingConfiguration:
  case hipErrorInvalidDeviceFunction:
  case hipErrorNoBinaryForGpu:
  case hipErrorLaunchOutOfResources:
  case hipErrorCooperativeLaunchTooLarge:
    return novaKernelLaunchError;

  case hipErrorPriorLaunchFailure:
  case hipErrorLaunchFailure:
  case hipErrorIllegalAddress:
  case hipErrorECCNotCorrectable:
  case hipErrorAssert:
    return novaKernelExecutionError;

  case hipErrorLaunchTimeOut:
    return novaTimeout;

  case hipErrorStreamCaptureUnsupported:
  case hipErrorStreamCaptureInvalidated:
  case hipErrorStreamCaptureMerge:
  case hipErrorStreamCaptureUnmatched:
  case hipErrorStreamCaptureUnjoined:
  case hipErrorStreamCaptureIsolation:
  case hipErrorStreamCaptureImplicit:
  case hipErrorCapturedEvent:
  case hipErrorStreamCaptureWrongThread:
    return novaStreamCaptureError;

  case hipErrorNotReady:
    return novaNotReady;

  case hipErrorIllegalState:
  case hipErrorArrayIsMapped:
  case hipErrorAlreadyMapped:
  case hipErrorAlreadyAcquired:
  case hipErrorNotMapped:
  case hipErrorNotMappedAsArray:
  case hipErrorNotMappedAsPointer:
  case hipErrorPeerAccessAlreadyEnabled:
  case hipErrorPeerAccessNotEnabled:
  case hipErrorHostMemoryAlreadyRegistered:
  case hipErrorHostMemoryNotRegistered:
  case hipErrorProfilerDisabled:
  case hipErrorProfilerNotInitialized:
  case hipErrorProfilerAlreadyStarted:
  case hipErrorProfilerAlreadyStopped:
    return novaIllegalState;

  case hipErrorContextAlreadyInUse:
  case hipErrorSetOnActiveProcess:
    return novaResourceBusy;

  case hipErrorNotFound:
  case hipErrorFileNotFound:
  case hipErrorSharedObjectSymbolNotFound:
    return novaNotFound;

  case hipErrorMapBufferObjectFailed:
  case hipErrorUnmapFailed:
  case hipErrorSharedObjectInitFailed:
  case hipErrorGraphExecUpdateFailure:
  case hipErrorUnknown:
  case hipErrorRuntimeMemory:
  case hipErrorRuntimeOther:
  case hipErrorTbd:
    return novaRuntimeError;

  default:
    return novaRuntimeError;
  }
}

/**
 * @brief Map a HIP runtime error to a @ref novaStatus_t.
 *
 * @details
 * Wraps @ref mapError with the message selected from the Nova status table,
 * so both entry points share one classification.
 *
 * @param[in] err  The HIP error to map.
 *
 * @return @ref novaStatus_t with the mapped @ref novaError_t code and
 *         the message string obtained from @ref nova_get_error_msg.
 */
static inline novaStatus_t mapError2Status(hipError_t err) {
  const novaError_t mapped = mapError(err);
  return {.err = mapped, .message = nova_get_error_msg(mapped, nullptr)};
}

/**
 * @brief Convert @ref DeviceMemcpyKind to @c hipMemcpyKind.
 *
 * @details
 * Maps the backend-agnostic @ref DeviceMemcpyKind enum to the
 * HIP-specific @c hipMemcpyKind enum used by @c hipMemcpyAsync.
 * The mapping is: @c deviceMemcpyHostToDevice →
 * @c hipMemcpyHostToDevice, @c deviceMemcpyDeviceToHost →
 * @c hipMemcpyDeviceToHost, @c deviceMemcpyDeviceToDevice →
 * @c hipMemcpyDeviceToDevice, default → @c hipMemcpyDefault.
 *
 * @param[in] kind  The device-agnostic copy direction.
 *
 * @return The corresponding HIP memcpy kind.
 */
static inline hipMemcpyKind mapMemcpyKind(DeviceMemcpyKind kind) {
  switch (kind) {
  case DeviceMemcpyKind::deviceMemcpyHostToDevice:
    return hipMemcpyHostToDevice;
  case DeviceMemcpyKind::deviceMemcpyDeviceToHost:
    return hipMemcpyDeviceToHost;
  case DeviceMemcpyKind::deviceMemcpyDeviceToDevice:
    return hipMemcpyDeviceToDevice;
  default:
    return hipMemcpyDefault;
  }
}

/**
 * @brief Validates a device ordinal against the compiled and runtime limits.
 *
 * @details
 * Rejects ordinals below zero or at or above
 * @ref NCORE_COMPILE_TIME_MAX_GPUS before querying the runtime, then
 * rejects ordinals the runtime does not expose.
 *
 * @param[in] device_id Runtime device ordinal to validate.
 *
 * @return @ref novaStatus_t; @c novaInvalidDeviceId when the ordinal is out
 *         of range, or the mapped runtime error when the probe fails.
 */
static inline novaStatus_t validateDeviceId(std::int32_t device_id) {
  if (device_id < 0 || device_id >= NCORE_COMPILE_TIME_MAX_GPUS) {
    return {.err = novaInvalidDeviceId,
            .message = nova_get_error_msg(novaInvalidDeviceId, nullptr)};
  }
  int deviceCount = 0;
  const hipError_t err = hipGetDeviceCount(&deviceCount);
  if (err != hipSuccess) {
    return mapError2Status(err);
  }
  if (device_id >= deviceCount) {
    return {.err = novaInvalidDeviceId,
            .message = nova_get_error_msg(novaInvalidDeviceId, nullptr)};
  }
  return {.err = novaSuccess,
          .message = nova_get_error_msg(novaSuccess, nullptr)};
}

/**
 * @brief Runs an operation with the backend device set to @p device_id.
 *
 * @details
 * Saves the current device, switches to @p device_id if different,
 * runs @p operation, then restores the previous device.  If the switch
 * back fails and the operation itself succeeded, the restore error is
 * reported instead so transient state loss is not masked.
 *
 * @tparam Operation Callable taking no arguments and returning
 *                   @ref novaStatus_t.
 * @param[in]  device_id Target runtime device ordinal.
 * @param[in]  operation Work to execute on @p device_id.
 *
 * @return Status from @p operation, or the device-switch/restore error.
 */
template <typename Operation>
static inline novaStatus_t withDeviceId(std::int32_t device_id,
                                        Operation &&operation) {
  int previousDevice = -1;
  hipError_t err = hipGetDevice(&previousDevice);
  if (err != hipSuccess) {
    return mapError2Status(err);
  }
  const bool changed = previousDevice != device_id;
  if (changed) {
    err = hipSetDevice(device_id);
    if (err != hipSuccess) {
      return mapError2Status(err);
    }
  }

  novaStatus_t status = operation();
  if (changed) {
    const hipError_t restoreError = hipSetDevice(previousDevice);
    if (restoreError != hipSuccess) {
      const novaStatus_t restoreStatus = mapError2Status(restoreError);
      if (status.err != novaSuccess) {
        return statusWithSecondaryFailure(
            status, restoreStatus.err,
            "restoring the calling thread's HIP device");
      }
      return restoreStatus;
    }
  }
  return status;
}

/**
 * @brief Validates that @p stream belongs to @p device_id.
 *
 * @details
 * A null stream is always accepted (it denotes the device engine
 * stream).  A non-null stream is queried for its device and
 * rejected when it does not match.
 *
 * @param[in]  device_id Expected runtime device ordinal.
 * @param[in]  stream    Stream to validate, or null.
 *
 * @return @ref novaStatus_t; @c novaInvalidDeviceId when the stream
 *         belongs to a different device.
 */
static inline novaStatus_t validateStreamDevice(std::int32_t device_id,
                                                hipStream_t stream) {
  if (stream == nullptr) {
    return {.err = novaSuccess,
            .message = nova_get_error_msg(novaSuccess, nullptr)};
  }
  hipDevice_t streamDevice{};
  const hipError_t err = hipStreamGetDevice(stream, &streamDevice);
  if (err != hipSuccess) {
    return mapError2Status(err);
  }
  if (streamDevice != device_id) {
    return {.err = novaInvalidDeviceId,
            .message = nova_get_error_msg(novaInvalidDeviceId, nullptr)};
  }
  return {.err = novaSuccess,
          .message = nova_get_error_msg(novaSuccess, nullptr)};
}

/**
 * @brief Reports whether the backend device supports native memory pools.
 *
 * @details
 * Queries the device attribute for memory-pool support.  When the query
 * fails the error is mapped through @ref mapError2Status and reported;
 * the device is then treated as pool-less by the caller.
 *
 * @param[in]     device_id Runtime device ordinal.
 * @param[in,out] supported Receives @c true when pools are supported.
 *
 * @return @ref novaStatus_t; @c novaInvalidPointer when @p supported is
 *         null.
 */
static inline novaStatus_t supportMemoryPool(std::int32_t device_id,
                                             bool *supported) {
  if (supported == nullptr) {
    return {.err = novaInvalidPointer,
            .message = nova_get_error_msg(novaInvalidPointer, nullptr)};
  }
  int value = 0;
  const hipError_t err = hipDeviceGetAttribute(
      &value, hipDeviceAttributeMemoryPoolsSupported, device_id);
  if (err != hipSuccess) {
    return mapError2Status(err);
  }
  *supported = value != 0;
  return {.err = novaSuccess,
          .message = nova_get_error_msg(novaSuccess, nullptr)};
}

#endif

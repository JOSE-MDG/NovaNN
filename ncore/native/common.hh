/**
 * @file common.hh
 * @brief Shared CUDA and HIP runtime helpers for device detection.
 *
 * Private to the native backends. Each scope maps its runtime error
 * codes to the Nova categories and composes failure statuses, and
 * exactly one scope is active per build. The device-memory operations
 * moved to the Rust backend (`ncore/memory/src/backend/`), whose error
 * mappers mirror `mapError` below; keep the two in sync when a runtime
 * code changes meaning.
 *
 * @see cuda/error.rs  CUDA error mapping mirror.
 * @see hip/error.rs   HIP error mapping mirror.
 */

#pragma once

#include <array>
#include <cstdio>

#include <ncore/core/status.h>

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

#endif

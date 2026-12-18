//! CUDA error mapping.
//!
//! Every `cudaError_t` category a backend call can surface maps to the Nova
//! category with the same meaning. Codes without a closer Nova match
//! report `RuntimeError`: the operation was implemented and the runtime
//! rejected it. The deprecated host and device pointer codes stay mapped
//! because older drivers still emit them.
//!
//! The diagnostic mixes the mapped Nova category with the runtime's own
//! error string, so a failure keeps both the stable code and the detail
//! the runtime reported.

use cudarc::runtime::sys;
use std::ffi::CStr;

use crate::backend::error::device_error;
use crate::error::StorageError;
use crate::status::NovaError;

type CudaError = sys::cudaError_t;

/// Maps a CUDA error code to a Nova error category.
pub(super) fn map_error(err: CudaError) -> NovaError {
    use sys::cudaError::*;
    match err {
        cudaSuccess => NovaError::Success,

        cudaErrorInvalidValue
        | cudaErrorInvalidPitchValue
        | cudaErrorInvalidSymbol
        | cudaErrorInvalidTexture
        | cudaErrorInvalidTextureBinding
        | cudaErrorInvalidChannelDescriptor
        | cudaErrorAddressOfConstant
        | cudaErrorInvalidFilterSetting
        | cudaErrorInvalidNormSetting
        | cudaErrorMemoryValueTooLarge
        | cudaErrorInvalidSurface
        | cudaErrorDuplicateVariableName
        | cudaErrorDuplicateTextureName
        | cudaErrorDuplicateSurfaceName
        | cudaErrorInvalidSource
        | cudaErrorInvalidClusterSize
        | cudaErrorInvalidResourceType
        | cudaErrorInvalidResourceConfiguration => NovaError::InvalidValue,

        cudaErrorInvalidHostPointer | cudaErrorInvalidDevicePointer => NovaError::InvalidPointer,

        cudaErrorInvalidDevice => NovaError::InvalidDeviceId,

        cudaErrorInvalidResourceHandle => NovaError::InvalidResourceHandle,

        cudaErrorStreamDetached => NovaError::InvalidResourceHandle,

        cudaErrorIncompatibleDriverContext
        | cudaErrorInvalidGraphicsContext
        | cudaErrorMixedDeviceExecution
        | cudaErrorContextIsDestroyed => NovaError::InvalidContext,

        cudaErrorInvalidMemcpyDirection => NovaError::InvalidTransfDirection,

        cudaErrorMemoryAllocation => NovaError::OutOfMemory,

        cudaErrorNoDevice | cudaErrorDevicesUnavailable | cudaErrorCudartUnloading => {
            NovaError::DeviceNotAvailable
        }

        cudaErrorInitializationError | cudaErrorDeviceUninitialized => {
            NovaError::DeviceNotInitialized
        }

        cudaErrorExternalDevice => NovaError::ExternalDeviceError,

        cudaErrorNotSupported
        | cudaErrorUnsupportedLimit
        | cudaErrorUnsupportedExecAffinity
        | cudaErrorUnsupportedDevSideSync
        | cudaErrorCompatNotSupportedOnDevice
        | cudaErrorCdpNotSupported
        | cudaErrorPeerAccessUnsupported => NovaError::BackendNotSupported,

        cudaErrorNotYetImplemented => NovaError::NotImplemented,

        cudaErrorInsufficientDriver | cudaErrorStubLibrary => NovaError::DriverNotAvailable,

        cudaErrorCallRequiresNewerDriver
        | cudaErrorSystemDriverMismatch
        | cudaErrorCdpVersionMismatch
        | cudaErrorVersionTranslation => NovaError::DriverVersionMismatch,

        cudaErrorOperatingSystem | cudaErrorSystemNotReady => NovaError::OperatingSystemError,

        cudaErrorNotPermitted | cudaErrorDeviceNotLicensed => NovaError::PermissionDenied,

        cudaErrorInvalidConfiguration
        | cudaErrorMissingConfiguration
        | cudaErrorLaunchMaxDepthExceeded
        | cudaErrorLaunchFileScopedTex
        | cudaErrorLaunchFileScopedSurf
        | cudaErrorInvalidDeviceFunction
        | cudaErrorInvalidKernelImage
        | cudaErrorNoKernelImageForDevice
        | cudaErrorInvalidPtx
        | cudaErrorUnsupportedPtxVersion
        | cudaErrorJitCompilerNotFound
        | cudaErrorJitCompilationDisabled
        | cudaErrorLaunchOutOfResources
        | cudaErrorLaunchIncompatibleTexturing
        | cudaErrorCooperativeLaunchTooLarge => NovaError::KernelLaunchError,

        cudaErrorLaunchFailure
        | cudaErrorIllegalAddress
        | cudaErrorIllegalInstruction
        | cudaErrorMisalignedAddress
        | cudaErrorInvalidAddressSpace
        | cudaErrorInvalidPc
        | cudaErrorHardwareStackError
        | cudaErrorAssert
        | cudaErrorECCUncorrectable
        | cudaErrorNvlinkUncorrectable
        | cudaErrorContained
        | cudaErrorTensorMemoryLeak
        | cudaErrorPriorLaunchFailure => NovaError::KernelExecutionError,

        cudaErrorLaunchTimeout | cudaErrorTimeout => NovaError::Timeout,

        cudaErrorStreamCaptureUnsupported
        | cudaErrorStreamCaptureInvalidated
        | cudaErrorStreamCaptureMerge
        | cudaErrorStreamCaptureUnmatched
        | cudaErrorStreamCaptureUnjoined
        | cudaErrorStreamCaptureIsolation
        | cudaErrorStreamCaptureImplicit
        | cudaErrorCapturedEvent
        | cudaErrorStreamCaptureWrongThread => NovaError::StreamCaptureError,

        cudaErrorNotReady => NovaError::NotReady,

        cudaErrorIllegalState
        | cudaErrorArrayIsMapped
        | cudaErrorAlreadyMapped
        | cudaErrorAlreadyAcquired
        | cudaErrorNotMapped
        | cudaErrorNotMappedAsArray
        | cudaErrorNotMappedAsPointer
        | cudaErrorPeerAccessAlreadyEnabled
        | cudaErrorPeerAccessNotEnabled
        | cudaErrorHostMemoryAlreadyRegistered
        | cudaErrorHostMemoryNotRegistered
        | cudaErrorTextureNotBound
        | cudaErrorProfilerDisabled
        | cudaErrorProfilerNotInitialized
        | cudaErrorProfilerAlreadyStarted
        | cudaErrorProfilerAlreadyStopped => NovaError::IllegalState,

        cudaErrorDeviceAlreadyInUse
        | cudaErrorTooManyPeers
        | cudaErrorSetOnActiveProcess
        | cudaErrorSyncDepthExceeded
        | cudaErrorLaunchPendingCountExceeded
        | cudaErrorMpsMaxClientsReached
        | cudaErrorMpsMaxConnectionsReached => NovaError::ResourceBusy,

        cudaErrorFileNotFound
        | cudaErrorSharedObjectSymbolNotFound
        | cudaErrorSymbolNotFound
        | cudaErrorFunctionNotLoaded => NovaError::NotFound,

        _ => NovaError::RuntimeError,
    }
}

/// Converts a failed CUDA call into a [`StorageError`] whose message mixes
/// the mapped Nova category with the runtime error string.
pub(super) fn from_error(err: CudaError) -> StorageError {
    let code = map_error(err);
    // SAFETY: cudaGetErrorString returns a static NUL-terminated string for
    // every error code, including unknown ones.
    let runtime = unsafe { CStr::from_ptr(sys::cudaGetErrorString(err)) }.to_string_lossy();
    device_error(code, format!("{code:?}: {runtime}"))
}

/// Returns `Ok(())` on `cudaSuccess` and the mapped error otherwise.
pub(super) fn check(err: CudaError) -> Result<(), StorageError> {
    if err == sys::cudaError::cudaSuccess {
        Ok(())
    } else {
        Err(from_error(err))
    }
}

//! HIP error mapping.
//!
//! Every `hipError_t` category a backend call can surface maps to the Nova
//! category with the same meaning. Codes without a closer Nova match
//! report `RuntimeError`. HIP aliases that share a numeric value with
//! another enumerator appear once.
//!
//! The diagnostic mixes the mapped Nova category with the runtime's own
//! error string, so a failure keeps both the stable code and the detail
//! the runtime reported.

use rocmrc::hip::sys;
use std::ffi::CStr;

use crate::backend::error::device_error;
use crate::error::StorageError;
use crate::status::NovaError;

type HipError = sys::hipError_t;

/// Maps a HIP error code to a Nova error category.
pub(super) fn map_error(err: HipError) -> NovaError {
    // rocmrc binds hipErrorInvalidResourceHandle as an associated const
    // alias of the hipErrorInvalidHandle variant, so it cannot be a match
    // pattern beside the variants.
    if err == sys::hipError_t::hipErrorInvalidResourceHandle {
        return NovaError::InvalidResourceHandle;
    }
    use sys::hipError_t::*;
    match err {
        hipSuccess => NovaError::Success,

        hipErrorInvalidValue
        | hipErrorInvalidPitchValue
        | hipErrorInvalidSymbol
        | hipErrorInvalidImage
        | hipErrorInvalidKernelFile
        | hipErrorInvalidSource
        | hipErrorInvalidChannelDescriptor
        | hipErrorInvalidTexture => NovaError::InvalidValue,

        hipErrorInvalidDevicePointer => NovaError::InvalidPointer,

        hipErrorInvalidDevice => NovaError::InvalidDeviceId,

        hipErrorInvalidHandle => NovaError::InvalidResourceHandle,

        hipErrorInvalidContext
        | hipErrorContextAlreadyCurrent
        | hipErrorContextIsDestroyed
        | hipErrorInvalidGraphicsContext => NovaError::InvalidContext,

        hipErrorInvalidMemcpyDirection => NovaError::InvalidTransfDirection,

        hipErrorOutOfMemory => NovaError::OutOfMemory,

        hipErrorNoDevice => NovaError::DeviceNotAvailable,

        hipErrorNotInitialized | hipErrorDeinitialized => NovaError::DeviceNotInitialized,

        hipErrorNotSupported | hipErrorUnsupportedLimit | hipErrorPeerAccessUnsupported => {
            NovaError::BackendNotSupported
        }

        hipErrorInsufficientDriver => NovaError::DriverNotAvailable,

        hipErrorOperatingSystem => NovaError::OperatingSystemError,

        hipErrorInvalidConfiguration
        | hipErrorMissingConfiguration
        | hipErrorInvalidDeviceFunction
        | hipErrorNoBinaryForGpu
        | hipErrorLaunchOutOfResources
        | hipErrorCooperativeLaunchTooLarge => NovaError::KernelLaunchError,

        hipErrorPriorLaunchFailure
        | hipErrorLaunchFailure
        | hipErrorIllegalAddress
        | hipErrorECCNotCorrectable
        | hipErrorAssert => NovaError::KernelExecutionError,

        hipErrorLaunchTimeOut => NovaError::Timeout,

        hipErrorStreamCaptureUnsupported
        | hipErrorStreamCaptureInvalidated
        | hipErrorStreamCaptureMerge
        | hipErrorStreamCaptureUnmatched
        | hipErrorStreamCaptureUnjoined
        | hipErrorStreamCaptureIsolation
        | hipErrorStreamCaptureImplicit
        | hipErrorCapturedEvent
        | hipErrorStreamCaptureWrongThread => NovaError::StreamCaptureError,

        hipErrorNotReady => NovaError::NotReady,

        hipErrorIllegalState
        | hipErrorArrayIsMapped
        | hipErrorAlreadyMapped
        | hipErrorAlreadyAcquired
        | hipErrorNotMapped
        | hipErrorNotMappedAsArray
        | hipErrorNotMappedAsPointer
        | hipErrorPeerAccessAlreadyEnabled
        | hipErrorPeerAccessNotEnabled
        | hipErrorHostMemoryAlreadyRegistered
        | hipErrorHostMemoryNotRegistered
        | hipErrorProfilerDisabled
        | hipErrorProfilerNotInitialized
        | hipErrorProfilerAlreadyStarted
        | hipErrorProfilerAlreadyStopped => NovaError::IllegalState,

        hipErrorContextAlreadyInUse | hipErrorSetOnActiveProcess => NovaError::ResourceBusy,

        hipErrorNotFound | hipErrorFileNotFound | hipErrorSharedObjectSymbolNotFound => {
            NovaError::NotFound
        }

        _ => NovaError::RuntimeError,
    }
}

/// Converts a failed HIP call into a [`StorageError`] whose message mixes
/// the mapped Nova category with the runtime error string.
pub(super) fn from_error(err: HipError) -> StorageError {
    let code = map_error(err);
    // SAFETY: hipGetErrorString returns a static NUL-terminated string for
    // every error code, including unknown ones.
    let runtime = unsafe { CStr::from_ptr(sys::hipGetErrorString(err)) }.to_string_lossy();
    device_error(code, format!("{code:?}: {runtime}"))
}

/// Returns `Ok(())` on `hipSuccess` and the mapped error otherwise.
pub(super) fn check(err: HipError) -> Result<(), StorageError> {
    if err == sys::hipError_t::hipSuccess {
        Ok(())
    } else {
        Err(from_error(err))
    }
}

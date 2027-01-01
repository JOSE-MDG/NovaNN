//! Status values shared by the Rust storage layer and its C/C++ ABI.
//!
//! [`NovaStatus`] is the sole error-reporting object used by the exported
//! storage operations. Its layout and enum discriminants mirror the C types
//! declared in `ncore/core/status.h`; changes to either side must therefore
//! be made together.

use crate::error::StorageError;
use std::cell::RefCell;
use std::ffi::{CString, c_char};

/// NovaNN error codes returned across the C ABI.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NovaError {
    /// The operation completed successfully.
    Success,
    /// An argument has an invalid value.
    InvalidValue,
    /// A tensor argument is invalid.
    InvalidTensor,
    /// A pointer argument is null or invalid.
    InvalidPointer,
    /// A data type argument is invalid.
    InvalidDtype,
    /// A device argument is invalid.
    InvalidDevice,
    /// A tensor dimension count is invalid.
    InvalidNdims,
    /// A requested memory alignment is invalid.
    InvalidAlignment,
    /// A requested memory layout is invalid.
    InvalidMemoryLayout,
    /// A tensor shape is invalid.
    InvalidShape,
    /// A tensor index is invalid.
    InvalidIndex,
    /// A requested thread count is invalid.
    InvalidNumThreads,
    /// A requested thread group is invalid.
    InvalidParallelGroup,
    /// The handle used is invalid or has expired.
    InvalidHandle,
    /// An operation would exceed a buffer boundary.
    BufferOverflow,
    /// The requested allocation could not be completed.
    OutOfMemory,
    /// A storage reservation failed.
    ReserveError,
    /// A storage release failed.
    ReleaseError,
    /// A storage resize failed.
    ResizeError,
    /// A device transfer failed.
    TransferError,
    /// A host-to-device transfer failed.
    TransferH2DError,
    /// A device-to-host transfer failed.
    TransferD2HError,
    /// A transfer direction is invalid.
    InvalidTransfDirection,
    /// No suitable device is available.
    DeviceNotAvailable,
    /// The requested device has not been initialized.
    DeviceNotInitialized,
    /// An external device API reported a failure.
    ExternalDeviceError,
    /// The requested backend was not compiled into the library.
    BackendNotCompiled,
    /// The requested backend does not support the operation.
    BackendNotSupported,
    /// The current operating system cannot support the operation.
    OsPlatformNotSupported,
    /// A data type is not supported by the selected backend.
    DtypeNotSupported,
    /// A type-casting operation is not supported.
    CastNotSupported,
    /// Tensor shapes are incompatible for the requested operation.
    ShapeMismatch,
    /// A device or storage resource handle is invalid.
    InvalidResourceHandle,
    /// A device kernel failed to launch.
    KernelLaunchError,
    /// The requested operation has not been implemented.
    NotImplemented,
    /// An internal invariant or subsystem failed.
    InternalError,
    /// An unspecified runtime failure occurred.
    RuntimeError,
    /// The thread configuration has not been initialized.
    ThreadNotInitialized,
    /// The GPU device ID is outside the runtime or configured slot range.
    InvalidDeviceId,
    /// A resource is busy or unavailable for the requested operation.
    ResourceBusy,
    /// The device does not natively support memory pools.
    MemoryPoolsNotNativelySupported,
    /// The backend driver is missing, too old, or installed as a stub.
    DriverNotAvailable,
    /// The installed driver cannot satisfy the requested runtime version.
    DriverVersionMismatch,
    /// The operating system reported a failure.
    OperatingSystemError,
    /// The operation is not permitted by process or device policy.
    PermissionDenied,
    /// The runtime context is invalid, destroyed, or incompatible.
    InvalidContext,
    /// A kernel failed after it was launched.
    KernelExecutionError,
    /// A stream-capture constraint was violated.
    StreamCaptureError,
    /// An asynchronous operation has not completed yet.
    NotReady,
    /// A resource is not in a valid state for the requested operation.
    IllegalState,
    /// A requested symbol, file, or object was not found.
    NotFound,
    /// An operation exceeded its allowed time.
    Timeout,
    /// A dispatch rung declines this problem and the dispatch steps down.
    StepDown,
}

/// C-compatible status containing an error code and diagnostic message.
///
/// A successful operation sets [`err`](Self::err) to [`NovaError::Success`].
/// On failure, [`message`](Self::message) points to a human-readable,
/// NUL-terminated diagnostic string. The message remains valid until the
/// thread exits.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct NovaStatus {
    /// Operation result code. This field has the same discriminant values as
    /// the C `novaError_t` enumeration.
    pub err: NovaError,
    /// Pointer to a NUL-terminated diagnostic message, or a success message
    /// when [`err`](Self::err) is [`NovaError::Success`].
    pub message: *const c_char,
}

static SUCCESS_MESSAGE: &[u8] = b"Success\n\0";
static FALLBACK_MESSAGE: &[u8] = b"Unable to construct a storage error message\0";

// Every formatted error is retained until thread exit so previously
// returned status pointers stay valid. The arena grows by one allocation
// per recoverable error on the thread.
thread_local! {
    static STATUS_MESSAGES: RefCell<Vec<CString>> = const { RefCell::new(Vec::new()) };
}

impl NovaStatus {
    /// Creates a success status using the static success message.
    pub(crate) const fn success() -> Self {
        Self {
            err: NovaError::Success,
            message: SUCCESS_MESSAGE.as_ptr().cast(),
        }
    }

    /// Converts a storage operation result to its C ABI status.
    pub(crate) fn from_result(result: Result<(), StorageError>) -> Self {
        match result {
            Ok(()) => Self::success(),
            Err(error) => Self::from_error(&error),
        }
    }

    /// Converts a Rust storage error to its stable C ABI representation.
    ///
    /// The formatted message is retained in thread-local storage so every
    /// returned [`NovaStatus`] keeps a valid message for the life of the
    /// thread. The arena grows by one allocation per error on the thread.
    /// Any NUL byte in an error message is escaped before constructing the
    /// C string.
    pub(crate) fn from_error(error: &StorageError) -> Self {
        let message = error.to_string().replace('\0', "\\0");
        let code = error.code();
        let cmessage = CString::new(message).unwrap_or_default();

        let message_ptr = STATUS_MESSAGES.with(|slot| match slot.try_borrow_mut() {
            Ok(mut messages) => {
                messages.push(cmessage);
                messages
                    .last()
                    .map_or(FALLBACK_MESSAGE.as_ptr().cast(), |value| value.as_ptr())
                    .cast()
            }
            Err(_) => FALLBACK_MESSAGE.as_ptr().cast(),
        });

        Self {
            err: code,
            message: message_ptr,
        }
    }
}

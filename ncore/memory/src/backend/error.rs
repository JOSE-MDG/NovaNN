//! Error composition helpers shared by the device backends.
//!
//! When a cleanup or a
//! device restore also fails, the original error code wins and the message
//! records both failures so the caller can see what may have leaked.

use crate::error::StorageError;
use crate::status::NovaError;

/// Builds a [`StorageError::DeviceError`] from a Nova error code.
pub(crate) fn device_error(code: NovaError, message: impl Into<String>) -> StorageError {
    StorageError::DeviceError {
        code,
        message: message.into(),
    }
}

/// Preserves `original` when a rollback cleanup also fails.
///
/// The returned error keeps the original code; the message appends the
/// rollback failure and names the resource that may leak.
#[allow(dead_code)]
pub(crate) fn rollback_failure(
    original: StorageError,
    secondary: NovaError,
    resource: &str,
) -> StorageError {
    let code = original.code();
    let message = original.to_string();
    device_error(
        code,
        format!(
            "{} Rollback also failed ({secondary:?}): {resource} may leak.",
            message.trim_end()
        ),
    )
}

/// Preserves `original` when a secondary step (such as restoring the calling
/// thread's device) also fails.
///
/// The returned error keeps the original code; the message records the
/// phase during which the secondary failure happened.
#[allow(dead_code)]
pub(crate) fn secondary_failure(
    original: StorageError,
    secondary: NovaError,
    phase: &str,
) -> StorageError {
    let code = original.code();
    let message = original.to_string();
    device_error(
        code,
        format!(
            "{} Secondary failure during {phase}: {secondary:?}.",
            message.trim_end()
        ),
    )
}

/// Combines two step results for peer-transfer cleanup: a success defers
/// to the other step, and two failures
/// keep the first error with the second recorded in the message.
#[allow(dead_code)]
pub(crate) fn combine_secondary(
    first: Result<(), StorageError>,
    second: Result<(), StorageError>,
    phase: &str,
) -> Result<(), StorageError> {
    match (first, second) {
        (Err(original), Err(secondary)) => {
            Err(secondary_failure(original, secondary.code(), phase))
        }
        (Err(original), Ok(())) => Err(original),
        (Ok(()), second) => second,
    }
}

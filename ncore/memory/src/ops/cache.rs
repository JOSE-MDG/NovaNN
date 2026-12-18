//! Device memory-cache operations.
//!
//! Provides [`empty_cache_op`], which asks the active GPU backend to
//! return the reclaimable backing of its memory pool. The memory that
//! live allocations hold stays reserved, so the operation never
//! invalidates a buffer.

use crate::backend;
use crate::error::StorageError;

/// Releases the reclaimable backing of the device memory pool.
///
/// The pool keeps at least `min_bytes_to_keep` resident bytes and
/// returns the rest to the runtime.
///
/// # Errors
///
/// Returns [`StorageError::DeviceError`] when the backend rejects the
/// trim.
pub fn empty_cache_op(device_id: i32, min_bytes_to_keep: usize) -> Result<(), StorageError> {
    let kind = backend::get_device_backend();
    backend::empty_cache_op(kind, device_id, min_bytes_to_keep).map_err(|error| match error {
        StorageError::DeviceError { code, message } => StorageError::DeviceError {
            code,
            message: format!("Device cache trim failed: {message}"),
        },
        other => other,
    })
}

//! CUDA device-memory backend.
//!
//! Allocator, pool, IO and engine-stream operations for CUDA. Semantics:
//! a lazily created per-device pool with the maximum release threshold,
//! pinned allocations outside the pool, stream-ordered frees that reject
//! cross-stream use, and an explicit engine-stream drain before a pool is
//! trimmed or destroyed.

pub mod error;
pub mod io;
pub mod pool;
pub mod stream;

use cudarc::runtime::sys;
use std::ffi::c_void;

use crate::backend::MAX_GPUS;
use crate::backend::error::{device_error, secondary_failure};
use crate::error::StorageError;
use crate::status::NovaError;

/// Descriptor for a CUDA-allocated memory region.
///
/// Owned by the
/// backend through the `device_buf_ptr` slot of the ABI descriptor; the
/// release operation reconstructs and drops it exactly once.
pub struct CudaBuffer {
    /// Device or pinned-host pointer.
    pub ptr: *mut c_void,
    /// Usable size in bytes.
    pub bytes: usize,
    /// Page-locked host memory flag.
    pub is_pinned: bool,
    /// Stream handle (as `usize`) the allocation ran on.
    pub stream_origin: usize,
}

impl CudaBuffer {
    /// The empty descriptor.
    pub(crate) fn zeroed() -> Self {
        Self {
            ptr: std::ptr::null_mut(),
            bytes: 0,
            is_pinned: false,
            stream_origin: 0,
        }
    }

    /// Whether `stream` may operate on this buffer. Pinned host memory is
    /// stream-agnostic; device memory is bound to its origin stream.
    pub(crate) fn accepts_stream(&self, stream: usize) -> bool {
        self.is_pinned || self.stream_origin == stream
    }
}

/// Error reported when a device buffer is used from a stream other than
/// the one that allocated it.
pub(super) fn cross_stream_error() -> StorageError {
    device_error(
        NovaError::InvalidValue,
        "The buffer was allocated on another stream; cross-stream use \
         requires an explicit event dependency.",
    )
}

/// Runs `op` with the calling thread's CUDA device set to `device_id`.
///
/// Saves the current device, switches when different, restores
/// afterwards. When the
/// restore fails and the operation succeeded, the restore error is
/// reported; when both fail, the operation error wins with the restore
/// failure recorded in its message.
///
/// # Errors
///
/// Returns the mapped backend error from the device query, the switch, the
/// operation, or the restore step.
pub(super) fn with_device<R>(
    device_id: i32,
    op: impl FnOnce() -> Result<R, StorageError>,
) -> Result<R, StorageError> {
    let mut previous: std::ffi::c_int = -1;
    error::check(unsafe { sys::cudaGetDevice(&mut previous) })?;
    let changed = previous != device_id;
    if changed {
        error::check(unsafe { sys::cudaSetDevice(device_id) })?;
    }

    let result = op();
    if !changed {
        return result;
    }
    match error::check(unsafe { sys::cudaSetDevice(previous) }) {
        Ok(()) => result,
        Err(restore) => match result {
            Ok(_) => Err(restore),
            Err(original) => Err(secondary_failure(
                original,
                restore.code(),
                "restoring the calling thread's CUDA device",
            )),
        },
    }
}

/// Validates a device ordinal against the compiled and runtime limits.
///
/// Rejects ordinals outside the slot range or the runtime device count.
pub(super) fn validate_device_id(device_id: i32) -> Result<(), StorageError> {
    if device_id < 0 || device_id >= MAX_GPUS as i32 {
        return Err(device_error(
            NovaError::InvalidDeviceId,
            "Device ordinal is outside the configured slot range",
        ));
    }
    let mut count: std::ffi::c_int = 0;
    error::check(unsafe { sys::cudaGetDeviceCount(&mut count) })?;
    if device_id >= count {
        return Err(device_error(
            NovaError::InvalidDeviceId,
            "Device ordinal exceeds the runtime device count",
        ));
    }
    Ok(())
}

/// Validates that a caller stream belongs to `device_id`.
///
/// A
/// null stream (here `None`) is the device engine stream and always
/// accepted.
pub(super) fn validate_stream_device(
    device_id: i32,
    stream: Option<usize>,
) -> Result<(), StorageError> {
    let Some(stream) = stream else {
        return Ok(());
    };
    let mut stream_device: std::ffi::c_int = -1;
    error::check(unsafe {
        sys::cudaStreamGetDevice(stream as sys::cudaStream_t, &mut stream_device)
    })?;
    if stream_device != device_id {
        return Err(device_error(
            NovaError::InvalidDeviceId,
            "Stream belongs to a different device",
        ));
    }
    Ok(())
}

/// Reports whether `device_id` supports native memory pools.
///
/// Queries the memory-pool device attribute.
pub(super) fn support_memory_pool(device_id: i32) -> Result<bool, StorageError> {
    let mut value: std::ffi::c_int = 0;
    error::check(unsafe {
        sys::cudaDeviceGetAttribute(
            &mut value,
            sys::cudaDeviceAttr::cudaDevAttrMemoryPoolsSupported,
            device_id,
        )
    })?;
    Ok(value != 0)
}

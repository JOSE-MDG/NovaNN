//! CUDA engine-stream primitives.
//!
//! The small runtime calls behind [`crate::backend::engine::EngineStreams`]:
//! device-scoped stream creation runs under the target device selected
//! with `cudaSetDevice`.

use cudarc::runtime::sys;
use std::ffi::c_int;

use crate::backend::cuda::error::check;
use crate::error::StorageError;

/// Creates the non-blocking engine stream of `device_id`.
pub(crate) fn create(device_id: i32) -> Result<usize, StorageError> {
    super::with_device(device_id, || {
        let mut stream: sys::cudaStream_t = std::ptr::null_mut();
        check(unsafe { sys::cudaStreamCreateWithFlags(&mut stream, sys::cudaStreamNonBlocking) })?;
        Ok(stream as usize)
    })
}

/// Waits for `stream` to drain.
pub(crate) fn drain(stream: usize) -> Result<(), StorageError> {
    check(unsafe { sys::cudaStreamSynchronize(stream as sys::cudaStream_t) })
}

/// Reads the calling thread's active CUDA device.
pub(crate) fn current_device() -> Result<i32, StorageError> {
    let mut device: c_int = -1;
    check(unsafe { sys::cudaGetDevice(&mut device) })?;
    Ok(device)
}

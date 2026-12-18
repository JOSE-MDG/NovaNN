//! HIP engine-stream primitives.
//!
//! The small runtime calls behind [`crate::backend::engine::EngineStreams`]:
//! device-scoped stream creation runs under the target device selected
//! with `hipSetDevice`.

use rocmrc::hip::sys;
use std::ffi::c_int;

use crate::backend::hip::error::check;
use crate::error::StorageError;

/// `hipStreamNonBlocking` flag value. rocmrc does not bind the
/// `hipStream*` flag macros (bindgen drops them); `0x01` is the value in
/// the installed ROCm headers (`hip/hip_runtime_api.h`) and in rocmrc's
/// own `StreamKind::NonBlocking` mapping.
const HIP_STREAM_NON_BLOCKING: u32 = 0x01;

/// Creates the non-blocking engine stream of `device_id`.
pub(crate) fn create(device_id: i32) -> Result<usize, StorageError> {
    super::with_device(device_id, || {
        let mut stream: sys::hipStream_t = std::ptr::null_mut();
        check(unsafe { sys::hipStreamCreateWithFlags(&mut stream, HIP_STREAM_NON_BLOCKING) })?;
        Ok(stream as usize)
    })
}

/// Waits for `stream` to drain.
pub(crate) fn drain(stream: usize) -> Result<(), StorageError> {
    check(unsafe { sys::hipStreamSynchronize(stream as sys::hipStream_t) })
}

/// Reads the calling thread's active HIP device.
pub(crate) fn current_device() -> Result<i32, StorageError> {
    let mut device: c_int = -1;
    check(unsafe { sys::hipGetDevice(&mut device) })?;
    Ok(device)
}

//! Device-memory backend dispatch and the C ABI it exports.
//!
//! The exported functions keep the exact names and signatures declared in
//! `ncore/include/ncore/memory/ffi.hpp` and `admin.hpp`, so the C core and
//! the test suites link unchanged. Each operation resolves its backend
//! from the caller's device kind (allocation, cache and pool queries) or
//! from the descriptor recorded at reservation time (release, resize), or
//! from runtime detection (transfers, peer copies, events).
//!
//! Internal callers use the `*_op` functions, which return
//! [`Result`] with a [`StorageError`]; the `extern "C"` exports convert
//! those into [`NovaStatus`] values at the boundary, like the rest of the
//! crate's FFI layer.

pub mod engine;
pub mod error;
pub mod types;

#[cfg(feature = "cuda")]
pub mod cuda;
#[cfg(feature = "hip")]
pub mod hip;

use std::ffi::c_void;

use crate::error::StorageError;
use crate::status::{NovaError, NovaStatus};
use types::{DeviceBuffer, DeviceKind, DeviceMemoryPoolStats, TransferKind};

include!(concat!(env!("OUT_DIR"), "/max_gpus.rs"));

#[cfg(all(feature = "cuda", feature = "hip"))]
compile_error!("The cuda and hip features are mutually exclusive, like USE_CUDA and USE_HIP.");

unsafe extern "C" {
    /// Mirrors `is_cuda_available()` from `ncore/src/core/device.c`.
    fn is_cuda_available() -> bool;
    /// Mirrors `is_hip_available()` from `ncore/src/core/device.c`.
    fn is_hip_available() -> bool;
}

/// Probes CUDA and HIP runtime availability in priority order.
///
/// CUDA wins when both runtimes answer, then HIP, then no backend.
///
/// Probe-first invariant: the kind-supplied exports
/// (`deviceReserve`, `deviceEmptyCache`, the pool queries) confirm
/// through [`ensure_detected_backend`] that the detected backend matches
/// the caller's kind before touching runtime symbols. The dependency
/// loaders abort the process when their runtime library cannot be
/// loaded, and the C core caches the probe, so this guard is a cheap
/// atomic read after the first call.
pub fn get_device_backend() -> DeviceKind {
    // SAFETY: both probes take no arguments and return a plain bool.
    if unsafe { is_cuda_available() } {
        return DeviceKind::CUDA;
    }
    if unsafe { is_hip_available() } {
        return DeviceKind::HIP;
    }
    DeviceKind::Null
}

/// Confirms the detected backend matches a caller-supplied kind.
///
/// Returns [`NovaError::DeviceNotAvailable`] when the probe resolved a
/// different backend (including no GPU at all). Builds without a GPU
/// feature skip the check: their dispatch match reports
/// `BackendNotCompiled` as before.
#[allow(unused_variables)]
fn ensure_detected_backend(kind: DeviceKind) -> Result<(), StorageError> {
    #[cfg(any(feature = "cuda", feature = "hip"))]
    if get_device_backend() != kind {
        return Err(error::device_error(
            NovaError::DeviceNotAvailable,
            "The requested GPU backend is not available on this system.",
        ));
    }
    Ok(())
}

/// Converts a raw ABI device kind, reporting `InvalidValue` for values
/// the C ABI does not define.
fn device_kind_from_raw(value: i8) -> Result<DeviceKind, StorageError> {
    DeviceKind::from_raw(value)
        .ok_or_else(|| error::device_error(NovaError::InvalidValue, "Unknown device kind."))
}

/// Reports why `kind` cannot serve an operation.
///
/// Mirrors `backendUnavailable` of the old dispatch: a backend this build
/// does not compile reports `BackendNotCompiled`, no detected GPU reports
/// `DeviceNotAvailable`.
pub(crate) fn backend_unavailable(kind: DeviceKind) -> StorageError {
    let (code, message) = match kind {
        DeviceKind::CUDA => (
            NovaError::BackendNotCompiled,
            "CUDA support is not available in this build.",
        ),
        DeviceKind::HIP => (
            NovaError::BackendNotCompiled,
            "HIP support is not available in this build.",
        ),
        DeviceKind::Null => (
            NovaError::DeviceNotAvailable,
            "No GPU backend was detected on this system.",
        ),
    };
    error::device_error(code, message)
}

fn stream_arg(stream: *mut c_void) -> Option<usize> {
    if stream.is_null() {
        None
    } else {
        Some(stream as usize)
    }
}

/// Allocates a device or pinned-host buffer on the backend behind `kind`.
///
/// Returns the selected device ordinal. On failure the output descriptor
/// is reset, mirroring the old dispatch contract.
#[allow(unused_variables)]
pub(crate) fn reserve_op(
    bytes: usize,
    out_buf: &mut DeviceBuffer,
    pinned: bool,
    kind: DeviceKind,
    requested_device_id: i32,
    stream: Option<usize>,
) -> Result<i32, StorageError> {
    let result = match kind {
        #[cfg(feature = "cuda")]
        DeviceKind::CUDA => crate::backend::cuda::pool::DevicePool::reserve(
            bytes,
            pinned,
            out_buf,
            requested_device_id,
            stream,
        ),
        #[cfg(feature = "hip")]
        DeviceKind::HIP => crate::backend::hip::pool::DevicePool::reserve(
            bytes,
            pinned,
            out_buf,
            requested_device_id,
            stream,
        ),
        other => Err(backend_unavailable(other)),
    };
    if result.is_err() {
        *out_buf = DeviceBuffer::zeroed();
    }
    result
}

/// Frees a buffer on the backend recorded in its descriptor.
#[allow(unused_variables)]
pub(crate) fn release_op(
    buf: &mut DeviceBuffer,
    device_id: i32,
    stream: Option<usize>,
) -> Result<(), StorageError> {
    match buf.device_kind {
        #[cfg(feature = "cuda")]
        DeviceKind::CUDA => crate::backend::cuda::pool::DevicePool::release(buf, device_id, stream),
        #[cfg(feature = "hip")]
        DeviceKind::HIP => crate::backend::hip::pool::DevicePool::release(buf, device_id, stream),
        other => Err(backend_unavailable(other)),
    }
}

/// Resizes a buffer on the backend recorded in its descriptor.
#[allow(unused_variables)]
pub(crate) fn resize_op(
    buf: &mut DeviceBuffer,
    new_bytes: usize,
    device_id: i32,
    stream: Option<usize>,
) -> Result<(), StorageError> {
    match buf.device_kind {
        #[cfg(feature = "cuda")]
        DeviceKind::CUDA => {
            crate::backend::cuda::pool::DevicePool::resize(buf, new_bytes, device_id, stream)
        }
        #[cfg(feature = "hip")]
        DeviceKind::HIP => {
            crate::backend::hip::pool::DevicePool::resize(buf, new_bytes, device_id, stream)
        }
        other => Err(backend_unavailable(other)),
    }
}

/// Copies memory between host and device on the detected backend.
#[allow(unused_variables)]
pub(crate) fn transfer_op(
    src: *const c_void,
    dst: *mut c_void,
    kind: TransferKind,
    bytes: usize,
    stream: Option<usize>,
    non_blocking: bool,
    device_id: i32,
) -> Result<(), StorageError> {
    let memcpy_kind = kind.to_memcpy_kind().ok_or_else(|| {
        error::device_error(
            NovaError::InvalidTransfDirection,
            "Not a transfer direction.",
        )
    })?;
    let backend = get_device_backend();
    match backend {
        #[cfg(feature = "cuda")]
        DeviceKind::CUDA => crate::backend::cuda::io::Io::transfer_with_device(
            bytes,
            memcpy_kind,
            src,
            dst,
            stream,
            non_blocking,
            device_id,
        ),
        #[cfg(feature = "hip")]
        DeviceKind::HIP => crate::backend::hip::io::Io::transfer_with_device(
            bytes,
            memcpy_kind,
            src,
            dst,
            stream,
            non_blocking,
            device_id,
        ),
        other => Err(backend_unavailable(other)),
    }
}

/// Copies between GPU ordinals after peer setup on the detected backend.
#[allow(unused_variables)]
pub(crate) fn peer_transfer_op(
    src: *const c_void,
    dst: *mut c_void,
    bytes: usize,
    src_id: i32,
    dst_id: i32,
) -> Result<(), StorageError> {
    if bytes == 0 {
        return Ok(());
    }
    if src.is_null() || dst.is_null() {
        return Err(StorageError::NullPointer);
    }
    if src_id < 0 || dst_id < 0 || src_id == dst_id {
        return Err(error::device_error(
            NovaError::InvalidDeviceId,
            "A peer transfer needs two distinct GPU ordinals.",
        ));
    }
    match get_device_backend() {
        #[cfg(feature = "cuda")]
        DeviceKind::CUDA => {
            crate::backend::cuda::io::Io::peer_transfer(bytes, src, dst, src_id, dst_id)
        }
        #[cfg(feature = "hip")]
        DeviceKind::HIP => {
            crate::backend::hip::io::Io::peer_transfer(bytes, src, dst, src_id, dst_id)
        }
        other => Err(backend_unavailable(other)),
    }
}

/// Trims reclaimable backing from one backend device pool.
#[allow(unused_variables)]
pub(crate) fn empty_cache_op(
    kind: DeviceKind,
    device_id: i32,
    min_bytes_to_keep: usize,
) -> Result<(), StorageError> {
    match kind {
        #[cfg(feature = "cuda")]
        DeviceKind::CUDA => {
            crate::backend::cuda::pool::DevicePool::empty_cache(device_id, min_bytes_to_keep)
        }
        #[cfg(feature = "hip")]
        DeviceKind::HIP => {
            crate::backend::hip::pool::DevicePool::empty_cache(device_id, min_bytes_to_keep)
        }
        other => Err(backend_unavailable(other)),
    }
}

/// Reads runtime statistics for one backend device pool.
#[allow(unused_variables)]
pub(crate) fn pool_stats_op(
    kind: DeviceKind,
    device_id: i32,
    out: &mut DeviceMemoryPoolStats,
) -> Result<(), StorageError> {
    match kind {
        #[cfg(feature = "cuda")]
        DeviceKind::CUDA => crate::backend::cuda::pool::DevicePool::stats(device_id, out),
        #[cfg(feature = "hip")]
        DeviceKind::HIP => crate::backend::hip::pool::DevicePool::stats(device_id, out),
        other => Err(backend_unavailable(other)),
    }
}

/// Sets the release threshold of one backend device pool.
#[allow(unused_variables)]
pub(crate) fn pool_set_release_threshold_op(
    kind: DeviceKind,
    device_id: i32,
    bytes: u64,
) -> Result<(), StorageError> {
    match kind {
        #[cfg(feature = "cuda")]
        DeviceKind::CUDA => {
            crate::backend::cuda::pool::DevicePool::set_release_threshold(device_id, bytes)
        }
        #[cfg(feature = "hip")]
        DeviceKind::HIP => {
            crate::backend::hip::pool::DevicePool::set_release_threshold(device_id, bytes)
        }
        other => Err(backend_unavailable(other)),
    }
}

/// Destroys one idle backend device pool.
#[allow(unused_variables)]
pub(crate) fn pool_destroy_op(kind: DeviceKind, device_id: i32) -> Result<(), StorageError> {
    match kind {
        #[cfg(feature = "cuda")]
        DeviceKind::CUDA => crate::backend::cuda::pool::DevicePool::destroy(device_id),
        #[cfg(feature = "hip")]
        DeviceKind::HIP => crate::backend::hip::pool::DevicePool::destroy(device_id),
        other => Err(backend_unavailable(other)),
    }
}

/// Records completion of one GPU's engine stream on the detected backend.
///
/// The output slot must be empty, mirroring the old dispatch contract.
#[allow(unused_variables)]
pub(crate) fn event_record_op(device_id: i32, event: &mut *mut c_void) -> Result<(), StorageError> {
    if !event.is_null() {
        return Err(error::device_error(
            NovaError::InvalidValue,
            "The device event output slot must be empty.",
        ));
    }
    match get_device_backend() {
        #[cfg(feature = "cuda")]
        DeviceKind::CUDA => crate::backend::cuda::io::Io::record_event(device_id, event),
        #[cfg(feature = "hip")]
        DeviceKind::HIP => crate::backend::hip::io::Io::record_event(device_id, event),
        other => Err(backend_unavailable(other)),
    }
}

/// Makes one GPU's engine stream wait for an event on the detected backend.
#[allow(unused_variables)]
pub(crate) fn event_wait_op(device_id: i32, event: *mut c_void) -> Result<(), StorageError> {
    if event.is_null() {
        return Err(StorageError::NullPointer);
    }
    match get_device_backend() {
        #[cfg(feature = "cuda")]
        DeviceKind::CUDA => crate::backend::cuda::io::Io::wait_event(device_id, event),
        #[cfg(feature = "hip")]
        DeviceKind::HIP => crate::backend::hip::io::Io::wait_event(device_id, event),
        other => Err(backend_unavailable(other)),
    }
}

/// Destroys one event on the detected backend, clearing its slot on
/// success. An already-empty slot is a no-op success.
#[allow(unused_variables)]
pub(crate) fn event_destroy_op(
    owner_device_id: i32,
    event: &mut *mut c_void,
) -> Result<(), StorageError> {
    if event.is_null() {
        return Err(StorageError::NullPointer);
    }
    if (*event).is_null() {
        return Ok(());
    }
    match get_device_backend() {
        #[cfg(feature = "cuda")]
        DeviceKind::CUDA => crate::backend::cuda::io::Io::destroy_event(owner_device_id, event),
        #[cfg(feature = "hip")]
        DeviceKind::HIP => crate::backend::hip::io::Io::destroy_event(owner_device_id, event),
        other => Err(backend_unavailable(other)),
    }
}

/// Allocates a GPU or pinned-host memory buffer. See `ffi.hpp`.
///
/// `kind` arrives as the raw ABI value and is validated before dispatch;
/// an unknown value reports `InvalidValue` without touching the runtime.
#[unsafe(no_mangle)]
pub extern "C" fn deviceReserve(
    bytes: usize,
    out_buf: *mut DeviceBuffer,
    pinned: bool,
    kind: i8,
    requested_device_id: i32,
    device_id: *mut i32,
    stream: *mut c_void,
) -> NovaStatus {
    let result = (|| -> Result<(), StorageError> {
        if out_buf.is_null() {
            return Err(StorageError::NullPointer);
        }
        if device_id.is_null() {
            // SAFETY: out_buf was just validated non-null.
            unsafe { *out_buf = DeviceBuffer::zeroed() };
            return Err(StorageError::NullPointer);
        }
        let kind = device_kind_from_raw(kind)?;
        ensure_detected_backend(kind)?;
        // SAFETY: out_buf and device_id were validated non-null above.
        let out = unsafe { &mut *out_buf };
        let selected = reserve_op(
            bytes,
            out,
            pinned,
            kind,
            requested_device_id,
            stream_arg(stream),
        )?;
        unsafe { *device_id = selected };
        Ok(())
    })();
    NovaStatus::from_result(result)
}

/// Frees a GPU or pinned-host memory buffer. See `ffi.hpp`.
#[unsafe(no_mangle)]
pub extern "C" fn deviceRelease(
    buf: *mut DeviceBuffer,
    device_id: i32,
    stream: *mut c_void,
) -> NovaStatus {
    let result = (|| -> Result<(), StorageError> {
        if buf.is_null() {
            return Err(StorageError::NullPointer);
        }
        // SAFETY: buf was just validated non-null.
        let buf = unsafe { &mut *buf };
        release_op(buf, device_id, stream_arg(stream))
    })();
    NovaStatus::from_result(result)
}

/// Resizes a GPU or pinned-host memory buffer. See `ffi.hpp`.
#[unsafe(no_mangle)]
pub extern "C" fn deviceResize(
    buf: *mut DeviceBuffer,
    new_bytes: usize,
    device_id: i32,
    stream: *mut c_void,
) -> NovaStatus {
    let result = (|| -> Result<(), StorageError> {
        if buf.is_null() {
            return Err(StorageError::NullPointer);
        }
        // SAFETY: buf was just validated non-null.
        let buf = unsafe { &mut *buf };
        resize_op(buf, new_bytes, device_id, stream_arg(stream))
    })();
    NovaStatus::from_result(result)
}

/// Copies memory between host and device (or device to device). See `ffi.hpp`.
#[unsafe(no_mangle)]
pub extern "C" fn deviceTransfer(
    src: *const c_void,
    dst: *mut c_void,
    kind: u8,
    bytes: usize,
    stream: *mut c_void,
    non_blocking: bool,
    device_id: i32,
) -> NovaStatus {
    let result = (|| -> Result<(), StorageError> {
        let kind = TransferKind::from_raw(kind).ok_or_else(|| {
            error::device_error(
                NovaError::InvalidTransfDirection,
                "Unknown transfer direction.",
            )
        })?;
        transfer_op(
            src,
            dst,
            kind,
            bytes,
            stream_arg(stream),
            non_blocking,
            device_id,
        )
    })();
    NovaStatus::from_result(result)
}

/// Copies between GPU ordinals after peer setup. See `ffi.hpp`.
#[unsafe(no_mangle)]
pub extern "C" fn devicePeerTransfer(
    src: *const c_void,
    dst: *mut c_void,
    bytes: usize,
    src_id: i32,
    dst_id: i32,
) -> NovaStatus {
    NovaStatus::from_result(peer_transfer_op(src, dst, bytes, src_id, dst_id))
}

/// Records completion of one GPU's engine stream. See `device.h`.
#[unsafe(no_mangle)]
pub extern "C" fn device_event_record(device_id: i32, event: *mut *mut c_void) -> NovaStatus {
    let result = (|| -> Result<(), StorageError> {
        if event.is_null() {
            return Err(StorageError::NullPointer);
        }
        // SAFETY: event was just validated non-null.
        event_record_op(device_id, unsafe { &mut *event })
    })();
    NovaStatus::from_result(result)
}

/// Makes one GPU's engine stream wait for an event. See `device.h`.
#[unsafe(no_mangle)]
pub extern "C" fn device_event_wait(device_id: i32, event: *mut c_void) -> NovaStatus {
    NovaStatus::from_result(event_wait_op(device_id, event))
}

/// Destroys one event and clears its owning slot on success. See `device.h`.
#[unsafe(no_mangle)]
pub extern "C" fn device_event_destroy(
    owner_device_id: i32,
    event: *mut *mut c_void,
) -> NovaStatus {
    let result = (|| -> Result<(), StorageError> {
        if event.is_null() {
            return Err(StorageError::NullPointer);
        }
        // SAFETY: event was just validated non-null.
        event_destroy_op(owner_device_id, unsafe { &mut *event })
    })();
    NovaStatus::from_result(result)
}

/// Trims reclaimable backing from one backend device pool. See `ffi.hpp`.
#[unsafe(no_mangle)]
pub extern "C" fn deviceEmptyCache(
    kind: i8,
    device_id: i32,
    min_bytes_to_keep: usize,
) -> NovaStatus {
    NovaStatus::from_result((|| -> Result<(), StorageError> {
        let kind = device_kind_from_raw(kind)?;
        ensure_detected_backend(kind)?;
        empty_cache_op(kind, device_id, min_bytes_to_keep)
    })())
}

/// Reads runtime statistics for one backend device pool. See `ffi.hpp`.
#[unsafe(no_mangle)]
pub extern "C" fn devicePoolStats(
    kind: i8,
    device_id: i32,
    out: *mut DeviceMemoryPoolStats,
) -> NovaStatus {
    let result = (|| -> Result<(), StorageError> {
        if out.is_null() {
            return Err(StorageError::NullPointer);
        }
        let kind = device_kind_from_raw(kind)?;
        ensure_detected_backend(kind)?;
        // SAFETY: out was just validated non-null.
        pool_stats_op(kind, device_id, unsafe { &mut *out })
    })();
    NovaStatus::from_result(result)
}

/// Sets the release threshold of one backend device pool. See `ffi.hpp`.
#[unsafe(no_mangle)]
pub extern "C" fn devicePoolSetReleaseThreshold(
    kind: i8,
    device_id: i32,
    bytes: u64,
) -> NovaStatus {
    NovaStatus::from_result((|| -> Result<(), StorageError> {
        let kind = device_kind_from_raw(kind)?;
        ensure_detected_backend(kind)?;
        pool_set_release_threshold_op(kind, device_id, bytes)
    })())
}

/// Destroys one idle backend device pool. See `ffi.hpp`.
#[unsafe(no_mangle)]
pub extern "C" fn devicePoolDestroy(kind: i8, device_id: i32) -> NovaStatus {
    NovaStatus::from_result((|| -> Result<(), StorageError> {
        let kind = device_kind_from_raw(kind)?;
        ensure_detected_backend(kind)?;
        pool_destroy_op(kind, device_id)
    })())
}

/// Resolves the engine stream of a device for kernel launchers.
///
/// A negative `device_id` resolves the engine stream of the calling
/// thread's active device. The handle is written as an opaque pointer;
/// the backend owns the stream and never destroys it. See `ffi.hpp`.
#[unsafe(no_mangle)]
pub extern "C" fn deviceEngineStream(device_id: i32, out: *mut *mut c_void) -> NovaStatus {
    let result = (|| -> Result<(), StorageError> {
        if out.is_null() {
            return Err(StorageError::NullPointer);
        }
        let kind = get_device_backend();
        let stream = if device_id < 0 {
            engine::EngineStreams::current(kind)?
        } else {
            engine::EngineStreams::get(kind, device_id)?
        };
        // SAFETY: out was just validated non-null.
        unsafe { *out = stream as *mut c_void };
        Ok(())
    })();
    NovaStatus::from_result(result)
}

/// Drains the engine stream of `device_id` on the detected backend.
///
/// For callers that need the explicit wait the pool operations perform
/// internally. See `ffi.hpp`.
#[unsafe(no_mangle)]
pub extern "C" fn deviceEngineStreamDrain(device_id: i32) -> NovaStatus {
    let result = (|| -> Result<(), StorageError> {
        engine::EngineStreams::drain(get_device_backend(), device_id)
    })();
    NovaStatus::from_result(result)
}

/// Queries the active GPU compute backend. See `admin.hpp`.
#[unsafe(no_mangle)]
pub extern "C" fn getDeviceBackend() -> DeviceKind {
    get_device_backend()
}

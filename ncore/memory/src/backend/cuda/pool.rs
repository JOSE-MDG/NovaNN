//! Per-device CUDA memory pools.
//!
//! A process-wide slot
//! registry following the pattern in [`crate::manager`]. Each slot lazily
//! creates its own pool with the maximum release threshold so memory stays
//! resident until explicitly released; devices without pool support fall
//! back to synchronous allocation with no caching. A destroyed slot
//! rejects later operations.

use cudarc::runtime::sys;
use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};

use crate::backend::MAX_GPUS;
use crate::backend::cuda::error::check;
use crate::backend::cuda::{CudaBuffer, cross_stream_error};
use crate::backend::engine::EngineStreams;
use crate::backend::error::{device_error, rollback_failure};
use crate::backend::types::{DeviceBuffer, DeviceKind, DeviceMemoryPoolStats};
use crate::error::StorageError;
use crate::status::NovaError;

/// Lifecycle of one device pool slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PoolState {
    Uninitialized,
    Ready,
    Destroyed,
}

/// Owns the lazy CUDA memory pool for one runtime device.
pub struct DevicePool {
    state: PoolState,
    native_supported: bool,
    native: usize,
}

static POOLS: OnceLock<Mutex<Vec<DevicePool>>> = OnceLock::new();

fn pools() -> &'static Mutex<Vec<DevicePool>> {
    POOLS.get_or_init(|| Mutex::new((0..MAX_GPUS).map(|_| DevicePool::new()).collect()))
}

impl DevicePool {
    fn new() -> Self {
        Self {
            state: PoolState::Uninitialized,
            native_supported: false,
            native: 0,
        }
    }

    /// Runs `op` on the slot of `device_id` under the registry lock.
    ///
    /// Validates the device
    /// and the stream, switches the calling thread to `device_id`, rejects
    /// destroyed slots, and lazily initializes the pool first when
    /// `initialize_pool` is set and the slot is uninitialized.
    fn with_pool<R>(
        device_id: i32,
        stream: Option<usize>,
        initialize_pool: bool,
        op: impl FnOnce(&mut DevicePool) -> Result<R, StorageError>,
    ) -> Result<R, StorageError> {
        super::validate_device_id(device_id)?;
        super::validate_stream_device(device_id, stream)?;
        super::with_device(device_id, || {
            let mut guard = pools().lock().map_err(|_| StorageError::ManagerPoisoned)?;
            let pool = &mut guard[device_id as usize];
            if pool.state == PoolState::Destroyed {
                return Err(device_error(
                    NovaError::InvalidResourceHandle,
                    "Device memory pool was destroyed",
                ));
            }
            if initialize_pool && pool.state == PoolState::Uninitialized {
                pool.initialize(device_id)?;
            }
            op(pool)
        })
    }

    /// Probes pool support and creates the native pool when supported.
    ///
    /// Pinned allocation
    /// type, no shareable handles, device location, and the maximum
    /// release threshold.
    fn initialize(&mut self, device_id: i32) -> Result<(), StorageError> {
        if !super::support_memory_pool(device_id)? {
            self.native_supported = false;
            self.state = PoolState::Ready;
            return Ok(());
        }

        #[allow(invalid_value)]
        let mut props: sys::cudaMemPoolProps = unsafe { std::mem::zeroed() };
        props.allocType = sys::cudaMemAllocationType::cudaMemAllocationTypePinned;
        props.handleTypes = sys::cudaMemAllocationHandleType::cudaMemHandleTypeNone;
        props.location.type_ = sys::cudaMemLocationType::cudaMemLocationTypeDevice;
        props.location.__bindgen_anon_1.id = device_id;
        let mut native: sys::cudaMemPool_t = std::ptr::null_mut();
        check(unsafe { sys::cudaMemPoolCreate(&mut native, &props) })?;

        let threshold = u64::MAX;
        let created = check(unsafe {
            sys::cudaMemPoolSetAttribute(
                native,
                sys::cudaMemPoolAttr::cudaMemPoolAttrReleaseThreshold,
                (&threshold as *const u64).cast_mut().cast::<c_void>(),
            )
        });
        if let Err(error) = created {
            // SAFETY: native is a live pool handle returned above.
            unsafe { sys::cudaMemPoolDestroy(native) };
            return Err(error);
        }

        self.native = native as usize;
        self.native_supported = true;
        self.state = PoolState::Ready;
        Ok(())
    }

    /// Allocates one buffer from this pool (or directly).
    ///
    /// Pinned
    /// allocations use `cudaMallocHost`; pool allocations use
    /// `cudaMallocFromPoolAsync` on the work stream.
    fn reserve_buffer(
        &self,
        bytes: usize,
        pinned: bool,
        out: &mut CudaBuffer,
        stream: Option<usize>,
    ) -> Result<(), StorageError> {
        let work = EngineStreams::work_stream_current(DeviceKind::CUDA, stream)?;
        let mut ptr: *mut c_void = std::ptr::null_mut();
        if pinned {
            check(unsafe { sys::cudaMallocHost(&mut ptr, bytes) })?;
        } else if self.native_supported {
            check(unsafe {
                sys::cudaMallocFromPoolAsync(
                    &mut ptr,
                    bytes,
                    self.native as sys::cudaMemPool_t,
                    work as sys::cudaStream_t,
                )
            })?;
        } else {
            check(unsafe { sys::cudaMalloc(&mut ptr, bytes) })?;
        }
        out.ptr = ptr;
        out.bytes = bytes;
        out.is_pinned = pinned;
        out.stream_origin = work;
        Ok(())
    }

    /// Frees one buffer through this pool.
    ///
    /// Pinned memory
    /// uses `cudaFreeHost`, pool memory uses `cudaFreeAsync` on the work
    /// stream, and cross-stream frees are rejected. The descriptor is
    /// zeroed only when the backend accepts the free.
    fn release_buffer(
        &self,
        buf: &mut CudaBuffer,
        stream: Option<usize>,
    ) -> Result<(), StorageError> {
        let work = EngineStreams::work_stream_current(DeviceKind::CUDA, stream)?;
        if !buf.accepts_stream(work) {
            return Err(cross_stream_error());
        }
        if buf.is_pinned {
            check(unsafe { sys::cudaFreeHost(buf.ptr) })?;
        } else if self.native_supported {
            check(unsafe { sys::cudaFreeAsync(buf.ptr, work as sys::cudaStream_t) })?;
        } else {
            check(unsafe { sys::cudaFree(buf.ptr) })?;
        }
        *buf = CudaBuffer::zeroed();
        Ok(())
    }

    /// Resizes one buffer preserving its contents.
    ///
    /// Allocates the
    /// replacement, copies the preserved prefix, frees the old buffer, and
    /// frees the replacement again as rollback when a later step fails.
    fn resize_buffer(
        &self,
        buf: &mut CudaBuffer,
        new_bytes: usize,
        stream: Option<usize>,
    ) -> Result<(), StorageError> {
        let work = EngineStreams::work_stream_current(DeviceKind::CUDA, stream)?;
        if !buf.accepts_stream(work) {
            return Err(cross_stream_error());
        }
        let copy_bytes = buf.bytes.min(new_bytes);
        let mut new_ptr: *mut c_void = std::ptr::null_mut();

        let step = (|| -> Result<(), StorageError> {
            if buf.is_pinned {
                check(unsafe { sys::cudaMallocHost(&mut new_ptr, new_bytes) })?;
                // SAFETY: both regions are valid for copy_bytes; the new
                // allocation has new_bytes and the old has buf.bytes, and
                // copy_bytes is their minimum.
                unsafe { std::ptr::copy_nonoverlapping(buf.ptr, new_ptr, copy_bytes) };
                check(unsafe { sys::cudaFreeHost(buf.ptr) })?;
            } else if self.native_supported {
                check(unsafe {
                    sys::cudaMallocFromPoolAsync(
                        &mut new_ptr,
                        new_bytes,
                        self.native as sys::cudaMemPool_t,
                        work as sys::cudaStream_t,
                    )
                })?;
                check(unsafe {
                    sys::cudaMemcpyAsync(
                        new_ptr,
                        buf.ptr,
                        copy_bytes,
                        sys::cudaMemcpyKind::cudaMemcpyDeviceToDevice,
                        work as sys::cudaStream_t,
                    )
                })?;
                check(unsafe { sys::cudaFreeAsync(buf.ptr, work as sys::cudaStream_t) })?;
            } else {
                check(unsafe { sys::cudaMalloc(&mut new_ptr, new_bytes) })?;
                check(unsafe {
                    sys::cudaMemcpy(
                        new_ptr,
                        buf.ptr,
                        copy_bytes,
                        sys::cudaMemcpyKind::cudaMemcpyDeviceToDevice,
                    )
                })?;
                check(unsafe { sys::cudaFree(buf.ptr) })?;
            }
            Ok(())
        })();

        match step {
            Ok(()) => {
                buf.ptr = new_ptr;
                buf.bytes = new_bytes;
                buf.stream_origin = work;
                Ok(())
            }
            Err(original) => {
                if new_ptr.is_null() {
                    return Err(original);
                }
                let rollback = if buf.is_pinned {
                    check(unsafe { sys::cudaFreeHost(new_ptr) })
                } else if self.native_supported {
                    check(unsafe { sys::cudaFreeAsync(new_ptr, work as sys::cudaStream_t) })
                } else {
                    check(unsafe { sys::cudaFree(new_ptr) })
                };
                match rollback {
                    Ok(()) => Err(original),
                    Err(secondary) => Err(rollback_failure(
                        original,
                        secondary.code(),
                        "the replacement buffer",
                    )),
                }
            }
        }
    }

    /// Reads one pool attribute.
    fn pool_attribute(&self, kind: sys::cudaMemPoolAttr) -> Result<u64, StorageError> {
        let mut value: u64 = 0;
        check(unsafe {
            sys::cudaMemPoolGetAttribute(
                self.native as sys::cudaMemPool_t,
                kind,
                (&mut value as *mut u64).cast::<c_void>(),
            )
        })?;
        Ok(value)
    }

    /// Reads the runtime ordinal of the currently selected CUDA device.
    ///
    /// Validates the result against the slot range and device count.
    pub fn current_device_id() -> Result<i32, StorageError> {
        let current = super::stream::current_device()?;
        super::validate_device_id(current)?;
        Ok(current)
    }

    /// Allocates a device or pinned-host buffer.
    ///
    /// A negative
    /// `requested_device_id` resolves the active device. On return the
    /// selected device ordinal is reported to the caller.
    pub fn reserve(
        bytes: usize,
        pinned: bool,
        out: &mut DeviceBuffer,
        requested_device_id: i32,
        stream: Option<usize>,
    ) -> Result<i32, StorageError> {
        if bytes == 0 {
            return Err(StorageError::InvalidSize);
        }
        let device_id = if requested_device_id >= 0 {
            requested_device_id
        } else {
            Self::current_device_id()?
        };
        let mut backend_buf = CudaBuffer::zeroed();
        Self::with_pool(device_id, stream, !pinned, |pool| {
            pool.reserve_buffer(bytes, pinned, &mut backend_buf, stream)
        })?;

        out.ptr = backend_buf.ptr;
        out.bytes = backend_buf.bytes;
        out.is_pinned = backend_buf.is_pinned;
        out.device_kind = DeviceKind::CUDA;
        // SAFETY: ownership of the boxed descriptor moves to out_buf; the
        // release operation reconstructs and drops it exactly once.
        out.device_buf_ptr = Box::into_raw(Box::new(backend_buf)).cast::<c_void>();
        Ok(device_id)
    }

    /// Frees a buffer previously returned by [`Self::reserve`].
    ///
    /// The descriptor is zeroed once the backend accepts the free.
    pub fn release(
        buf: &mut DeviceBuffer,
        device_id: i32,
        stream: Option<usize>,
    ) -> Result<(), StorageError> {
        if buf.ptr.is_null() || buf.device_buf_ptr.is_null() {
            return Err(StorageError::NullPointer);
        }
        // SAFETY: device_buf_ptr owns a Box<CudaBuffer> created by reserve.
        let backend_buf = unsafe { &mut *buf.device_buf_ptr.cast::<CudaBuffer>() };
        let pinned = backend_buf.is_pinned;
        Self::with_pool(device_id, stream, !pinned, |pool| {
            pool.release_buffer(backend_buf, stream)
        })?;

        // SAFETY: the backend accepted the free; reconstruct the box once.
        let _ = unsafe { Box::from_raw(buf.device_buf_ptr.cast::<CudaBuffer>()) };
        *buf = DeviceBuffer::zeroed();
        Ok(())
    }

    /// Resizes a buffer previously returned by [`Self::reserve`].
    ///
    /// Content is preserved up to the smaller size.
    pub fn resize(
        buf: &mut DeviceBuffer,
        new_bytes: usize,
        device_id: i32,
        stream: Option<usize>,
    ) -> Result<(), StorageError> {
        if buf.ptr.is_null() || buf.device_buf_ptr.is_null() {
            return Err(StorageError::NullPointer);
        }
        if new_bytes == 0 {
            return Err(StorageError::InvalidSize);
        }
        // SAFETY: device_buf_ptr owns a Box<CudaBuffer> created by reserve.
        let backend_buf = unsafe { &mut *buf.device_buf_ptr.cast::<CudaBuffer>() };
        let pinned = backend_buf.is_pinned;
        Self::with_pool(device_id, stream, !pinned, |pool| {
            pool.resize_buffer(backend_buf, new_bytes, stream)
        })?;

        buf.ptr = backend_buf.ptr;
        buf.bytes = backend_buf.bytes;
        Ok(())
    }

    /// Trims reclaimable backing from one device pool.
    ///
    /// No-op without a
    /// native pool; otherwise the engine stream drains first because a
    /// free still queued there keeps its block counted as used.
    pub fn empty_cache(device_id: i32, min_bytes_to_keep: usize) -> Result<(), StorageError> {
        Self::with_pool(device_id, None, true, |pool| {
            if !pool.native_supported {
                return Ok(());
            }
            EngineStreams::drain(DeviceKind::CUDA, device_id)?;
            check(unsafe {
                sys::cudaMemPoolTrimTo(pool.native as sys::cudaMemPool_t, min_bytes_to_keep)
            })
        })
    }

    /// Reads runtime statistics for one device pool.
    ///
    /// The output is zeroed
    /// first, and an unsupported device reports the counters with
    /// `MemoryPoolsNotNativelySupported`.
    pub fn stats(device_id: i32, out: &mut DeviceMemoryPoolStats) -> Result<(), StorageError> {
        *out = DeviceMemoryPoolStats::zeroed();
        Self::with_pool(device_id, None, true, |pool| {
            out.device_id = device_id;
            out.native_pool_supported = pool.native_supported;
            if !pool.native_supported {
                return Err(device_error(
                    NovaError::MemoryPoolsNotNativelySupported,
                    "Device does not expose a native memory pool",
                ));
            }
            out.reserved_current =
                pool.pool_attribute(sys::cudaMemPoolAttr::cudaMemPoolAttrReservedMemCurrent)?;
            out.reserved_high =
                pool.pool_attribute(sys::cudaMemPoolAttr::cudaMemPoolAttrReservedMemHigh)?;
            out.used_current =
                pool.pool_attribute(sys::cudaMemPoolAttr::cudaMemPoolAttrUsedMemCurrent)?;
            out.used_high =
                pool.pool_attribute(sys::cudaMemPoolAttr::cudaMemPoolAttrUsedMemHigh)?;
            out.release_threshold =
                pool.pool_attribute(sys::cudaMemPoolAttr::cudaMemPoolAttrReleaseThreshold)?;
            Ok(())
        })
    }

    /// Sets the release threshold of one device pool.
    ///
    /// Unsupported devices report `MemoryPoolsNotNativelySupported`.
    pub fn set_release_threshold(device_id: i32, bytes: u64) -> Result<(), StorageError> {
        Self::with_pool(device_id, None, true, |pool| {
            if !pool.native_supported {
                return Err(device_error(
                    NovaError::MemoryPoolsNotNativelySupported,
                    "Device does not expose a native memory pool",
                ));
            }
            check(unsafe {
                sys::cudaMemPoolSetAttribute(
                    pool.native as sys::cudaMemPool_t,
                    sys::cudaMemPoolAttr::cudaMemPoolAttrReleaseThreshold,
                    (&bytes as *const u64).cast_mut().cast::<c_void>(),
                )
            })
        })
    }

    /// Destroys one idle device pool.
    ///
    /// Drains the engine
    /// stream first, rejects a busy pool, and marks the slot destroyed so
    /// later operations fail. An unsupported device is a no-op success.
    pub fn destroy(device_id: i32) -> Result<(), StorageError> {
        Self::with_pool(device_id, None, true, |pool: &mut DevicePool| {
            if !pool.native_supported {
                return Ok(());
            }
            EngineStreams::drain(DeviceKind::CUDA, device_id)?;
            let used = pool.pool_attribute(sys::cudaMemPoolAttr::cudaMemPoolAttrUsedMemCurrent)?;
            if used != 0 {
                return Err(device_error(
                    NovaError::ResourceBusy,
                    "Device memory pool still holds memory",
                ));
            }
            check(unsafe { sys::cudaMemPoolDestroy(pool.native as sys::cudaMemPool_t) })?;
            pool.native = 0;
            pool.state = PoolState::Destroyed;
            Ok(())
        })
    }
}

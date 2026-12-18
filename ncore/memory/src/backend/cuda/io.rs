//! CUDA host/device transfers, peer copies and engine events.
//!
//! Every copy is enqueued with `cudaMemcpyAsync` on
//! the ordering stream; host-involving copies optionally wait on that
//! stream while device-to-device copies never wait. Peer copies record
//! readiness on the source engine stream, make the destination engine
//! stream wait, run the copy there, and order the source lifetime behind
//! the destination completion before returning.

use cudarc::runtime::sys;
use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};

use crate::backend::MAX_GPUS;
use crate::backend::cuda::error::{check, from_error};
use crate::backend::engine::EngineStreams;
use crate::backend::error::{combine_secondary, device_error, rollback_failure};
use crate::backend::types::DeviceKind;
use crate::error::StorageError;
use crate::status::NovaError;

/// CUDA transfer and event operations.
///
/// Namespace type in the style of [`crate::manager::StorageManager`].
pub struct Io;

type PeerMatrix = Vec<Vec<bool>>;

static PEER_ACCESS: OnceLock<Mutex<PeerMatrix>> = OnceLock::new();

fn peer_matrix() -> &'static Mutex<PeerMatrix> {
    PEER_ACCESS.get_or_init(|| {
        Mutex::new(
            (0..MAX_GPUS)
                .map(|_| vec![false; MAX_GPUS])
                .collect::<Vec<_>>(),
        )
    })
}

impl Io {
    /// Maps a core copy direction to the CUDA copy kind.
    ///
    /// Every direction maps to its runtime copy kind.
    fn map_kind(kind: crate::backend::types::DeviceMemcpyKind) -> sys::cudaMemcpyKind {
        use crate::backend::types::DeviceMemcpyKind;
        match kind {
            DeviceMemcpyKind::HostToDevice => sys::cudaMemcpyKind::cudaMemcpyHostToDevice,
            DeviceMemcpyKind::DeviceToHost => sys::cudaMemcpyKind::cudaMemcpyDeviceToHost,
            DeviceMemcpyKind::DeviceToDevice => sys::cudaMemcpyKind::cudaMemcpyDeviceToDevice,
        }
    }

    /// Enqueues one copy on the ordering stream.
    ///
    /// A null stream resolves
    /// the active device's engine stream.
    pub fn transfer(
        bytes: usize,
        kind: crate::backend::types::DeviceMemcpyKind,
        src: *const c_void,
        dst: *mut c_void,
        stream: Option<usize>,
        non_blocking: bool,
    ) -> Result<(), StorageError> {
        let work = EngineStreams::work_stream_current(DeviceKind::CUDA, stream)?;
        check(unsafe {
            sys::cudaMemcpyAsync(
                dst,
                src,
                bytes,
                Self::map_kind(kind),
                work as sys::cudaStream_t,
            )
        })?;

        let involves_host = kind != crate::backend::types::DeviceMemcpyKind::DeviceToDevice;
        if involves_host && !non_blocking {
            check(unsafe { sys::cudaStreamSynchronize(work as sys::cudaStream_t) })?;
        }
        Ok(())
    }

    /// Runs one copy with the calling thread's device temporarily set to
    /// `device_id` when it is non-negative.
    ///
    /// The previous device is restored afterwards, and a failed restore
    /// keeps the copy result with the restore failure recorded.
    pub fn transfer_with_device(
        bytes: usize,
        kind: crate::backend::types::DeviceMemcpyKind,
        src: *const c_void,
        dst: *mut c_void,
        stream: Option<usize>,
        non_blocking: bool,
        device_id: i32,
    ) -> Result<(), StorageError> {
        if device_id < 0 {
            return Self::transfer(bytes, kind, src, dst, stream, non_blocking);
        }
        let previous = super::stream::current_device()?;
        if previous < 0 {
            return Err(device_error(
                NovaError::DeviceNotAvailable,
                "The active GPU device could not be resolved",
            ));
        }
        super::with_device(device_id, || {
            Self::transfer(bytes, kind, src, dst, stream, non_blocking)
        })
    }

    fn peer_enable_error(err: sys::cudaError_t) -> StorageError {
        if err == sys::cudaError::cudaErrorPeerAccessUnsupported {
            device_error(
                NovaError::BackendNotSupported,
                "CUDA does not support peer access for this device pair.",
            )
        } else {
            from_error(err)
        }
    }

    /// Enables peer access from `device_id` to `peer_id`; an
    /// already-enabled direction is success.
    fn enable_peer_direction(device_id: i32, peer_id: i32) -> Result<(), StorageError> {
        super::with_device(device_id, || {
            let err = unsafe { sys::cudaDeviceEnablePeerAccess(peer_id, 0) };
            if err == sys::cudaError::cudaErrorPeerAccessAlreadyEnabled {
                // SAFETY: clears the pending per-thread error slot.
                unsafe { sys::cudaGetLastError() };
                return Ok(());
            }
            if err == sys::cudaError::cudaSuccess {
                Ok(())
            } else {
                Err(Self::peer_enable_error(err))
            }
        })
    }

    /// Queries both peer directions and enables access both ways once.
    ///
    /// Enables each direction at most once per ordinal pair.
    fn enable_peer_pair(src_id: i32, dst_id: i32) -> Result<(), StorageError> {
        let mut src_can_access_dst: std::ffi::c_int = 0;
        check(unsafe { sys::cudaDeviceCanAccessPeer(&mut src_can_access_dst, src_id, dst_id) })?;
        let mut dst_can_access_src: std::ffi::c_int = 0;
        check(unsafe { sys::cudaDeviceCanAccessPeer(&mut dst_can_access_src, dst_id, src_id) })?;
        if src_can_access_dst == 0 || dst_can_access_src == 0 {
            return Err(device_error(
                NovaError::BackendNotSupported,
                "CUDA peer access is unavailable in one or both directions.",
            ));
        }

        let mut matrix = peer_matrix()
            .lock()
            .map_err(|_| StorageError::ManagerPoisoned)?;
        if !matrix[src_id as usize][dst_id as usize] {
            Self::enable_peer_direction(src_id, dst_id)?;
            matrix[src_id as usize][dst_id as usize] = true;
        }
        if !matrix[dst_id as usize][src_id as usize] {
            Self::enable_peer_direction(dst_id, src_id)?;
            matrix[dst_id as usize][src_id as usize] = true;
        }
        Ok(())
    }

    /// Copies between CUDA ordinals with peer access and stream ordering.
    ///
    /// The source buffer stays ordered behind the peer read.
    pub fn peer_transfer(
        bytes: usize,
        src: *const c_void,
        dst: *mut c_void,
        src_id: i32,
        dst_id: i32,
    ) -> Result<(), StorageError> {
        if bytes == 0 {
            return Ok(());
        }
        if src.is_null() || dst.is_null() {
            return Err(StorageError::NullPointer);
        }
        super::validate_device_id(src_id)?;
        super::validate_device_id(dst_id)?;
        Self::enable_peer_pair(src_id, dst_id)?;

        let dst_stream = EngineStreams::get(DeviceKind::CUDA, dst_id)?;

        let mut ready: *mut c_void = std::ptr::null_mut();
        let mut complete: *mut c_void = std::ptr::null_mut();

        let mut status = Self::record_event(src_id, &mut ready);
        if status.is_ok() {
            status = Self::wait_event(dst_id, ready);
        }

        let mut copy_attempted = false;
        if status.is_ok() {
            status = super::with_device(dst_id, || {
                copy_attempted = true;
                check(unsafe {
                    sys::cudaMemcpyPeerAsync(
                        dst,
                        dst_id,
                        src,
                        src_id,
                        bytes,
                        dst_stream as sys::cudaStream_t,
                    )
                })
            });
        }

        if copy_attempted {
            let mut dependency = Self::record_event(dst_id, &mut complete);
            let mut source_ordered = false;
            if dependency.is_ok() && !complete.is_null() {
                dependency = Self::wait_event(src_id, complete);
                source_ordered = dependency.is_ok();
            } else if dependency.is_ok() {
                dependency = Err(device_error(
                    NovaError::InvalidResourceHandle,
                    "The peer-copy completion event was not created.",
                ));
            }

            if !source_ordered {
                let drained = super::with_device(dst_id, || {
                    check(unsafe { sys::cudaStreamSynchronize(dst_stream as sys::cudaStream_t) })
                });
                if drained.is_ok() {
                    source_ordered = true;
                } else {
                    dependency = combine_secondary(
                        dependency,
                        drained,
                        "draining the destination stream after peer-copy ordering failed",
                    );
                }
            }

            status = combine_secondary(
                status,
                dependency,
                "establishing the peer-copy source lifetime dependency",
            );
            if !source_ordered {
                status = combine_secondary(
                    status,
                    Err(device_error(
                        NovaError::ExternalDeviceError,
                        "The source buffer may still be read by the peer copy.",
                    )),
                    "securing source memory before returning from peer transfer",
                );
            }
        }

        // Cleanup: a failed destroy keeps the
        // slot non-null, so a primary failure gains a rollback record and a
        // primary success surfaces the cleanup error.
        if !complete.is_null() {
            if let Err(cleanup) = Self::destroy_event(dst_id, &mut complete) {
                status = match status {
                    Ok(()) => Err(cleanup),
                    Err(original) => Err(rollback_failure(
                        original,
                        cleanup.code(),
                        "the CUDA completion event",
                    )),
                };
            }
        }
        if !ready.is_null() {
            if let Err(cleanup) = Self::destroy_event(src_id, &mut ready) {
                status = match status {
                    Ok(()) => Err(cleanup),
                    Err(original) => Err(rollback_failure(
                        original,
                        cleanup.code(),
                        "the CUDA readiness event",
                    )),
                };
            }
        }
        status
    }

    /// Destroys a partially created event during cleanup, returning the
    /// destroy error so the caller can combine it with the primary one.
    fn destroy_created(device_id: i32, event: sys::cudaEvent_t) -> Result<(), StorageError> {
        super::with_device(device_id, || check(unsafe { sys::cudaEventDestroy(event) }))
    }

    /// Creates an event on `device_id` and records it on that device's
    /// engine stream.
    ///
    /// The output
    /// slot must be empty; on success it receives the event handle.
    pub fn record_event(device_id: i32, event: &mut *mut c_void) -> Result<(), StorageError> {
        if !event.is_null() {
            return Err(device_error(
                NovaError::InvalidValue,
                "The CUDA event output slot must be empty.",
            ));
        }
        super::validate_device_id(device_id)?;
        let stream = EngineStreams::get(DeviceKind::CUDA, device_id)?;

        let mut native: sys::cudaEvent_t = std::ptr::null_mut();
        let created = super::with_device(device_id, || {
            check(unsafe {
                sys::cudaEventCreateWithFlags(&mut native, sys::cudaEventDisableTiming)
            })
        });
        if let Err(original) = created {
            if !native.is_null() {
                match Self::destroy_created(device_id, native) {
                    Ok(()) => {}
                    Err(cleanup) => {
                        return Err(rollback_failure(original, cleanup.code(), "the CUDA event"));
                    }
                }
            }
            return Err(original);
        }

        let recorded = super::with_device(device_id, || {
            check(unsafe { sys::cudaEventRecord(native, stream as sys::cudaStream_t) })
        });
        if let Err(original) = recorded {
            match Self::destroy_created(device_id, native) {
                Ok(()) => {}
                Err(cleanup) => {
                    return Err(rollback_failure(original, cleanup.code(), "the CUDA event"));
                }
            }
            return Err(original);
        }

        *event = native.cast::<c_void>();
        Ok(())
    }

    /// Makes the engine stream of `device_id` wait for `event`.
    ///
    /// The wait is enqueued without synchronizing the host.
    pub fn wait_event(device_id: i32, event: *mut c_void) -> Result<(), StorageError> {
        if event.is_null() {
            return Err(StorageError::NullPointer);
        }
        super::validate_device_id(device_id)?;
        let stream = EngineStreams::get(DeviceKind::CUDA, device_id)?;
        super::with_device(device_id, || {
            check(unsafe {
                sys::cudaStreamWaitEvent(
                    stream as sys::cudaStream_t,
                    event.cast::<std::ffi::c_void>() as sys::cudaEvent_t,
                    sys::cudaEventWaitDefault,
                )
            })
        })
    }

    /// Destroys `*event` on its owner device and clears the slot on
    /// success.
    ///
    /// A failed destroy leaves the slot untouched for a retry.
    pub fn destroy_event(
        owner_device_id: i32,
        event: &mut *mut c_void,
    ) -> Result<(), StorageError> {
        if event.is_null() {
            return Err(StorageError::NullPointer);
        }
        super::validate_device_id(owner_device_id)?;
        let native = *event as sys::cudaEvent_t;
        super::with_device(owner_device_id, || {
            check(unsafe { sys::cudaEventDestroy(native) })
        })?;
        *event = std::ptr::null_mut();
        Ok(())
    }
}

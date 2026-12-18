//! Per-device engine stream registry.
//!
//! One registry of per-device slots, following the
//! process-wide lazy registry pattern in [`crate::manager`]. Each slot
//! creates its non-blocking stream lazily on first use, on the device the
//! slot belongs to. A slot whose creation failed rejects later lookups
//! instead of retrying on a broken device. Streams are never destroyed;
//! the runtime reclaims them at process exit.
//!
//! Handles cross the backend boundary as `usize` so the registry stays
//! backend-agnostic; each backend casts back to its native handle type at
//! the call site.

use crate::backend::MAX_GPUS;
use crate::backend::error::device_error;
use crate::backend::types::DeviceKind;
use crate::error::StorageError;
use crate::status::NovaError;
use std::sync::{Mutex, OnceLock};

/// Lifecycle of one engine-stream slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SlotState {
    Uninitialized,
    Ready,
    Failed,
}

/// One device's engine stream slot.
struct EngineSlot {
    state: SlotState,
    stream: usize,
}

impl EngineSlot {
    fn new() -> Self {
        Self {
            state: SlotState::Uninitialized,
            stream: 0,
        }
    }
}

static ENGINE_STREAMS: OnceLock<Mutex<Vec<EngineSlot>>> = OnceLock::new();

fn registry() -> &'static Mutex<Vec<EngineSlot>> {
    ENGINE_STREAMS.get_or_init(|| Mutex::new((0..MAX_GPUS).map(|_| EngineSlot::new()).collect()))
}

/// Manages the process-wide per-device engine streams.
///
/// This is a namespace type like [`crate::manager::StorageManager`]; it has
/// no instance state. Null caller streams resolve through here, so device
/// work never runs on the runtime null stream.
pub struct EngineStreams;

impl EngineStreams {
    /// Returns the engine stream of `device_id`, creating it on demand.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError::DeviceError`] with
    /// [`NovaError::InvalidDeviceId`] when the ordinal is out of range,
    /// [`NovaError::ResourceBusy`] when an earlier creation attempt
    /// failed, or the backend error when creation itself fails.
    pub fn get(kind: DeviceKind, device_id: i32) -> Result<usize, StorageError> {
        if device_id < 0 || device_id >= MAX_GPUS as i32 {
            return Err(device_error(
                NovaError::InvalidDeviceId,
                "Device ordinal is outside the configured slot range",
            ));
        }
        let mut slots = registry()
            .lock()
            .map_err(|_| StorageError::ManagerPoisoned)?;
        let slot = &mut slots[device_id as usize];
        match slot.state {
            SlotState::Failed => Err(device_error(
                NovaError::ResourceBusy,
                "Engine stream creation previously failed for this device",
            )),
            SlotState::Ready => Ok(slot.stream),
            SlotState::Uninitialized => match create_stream(kind, device_id) {
                Ok(stream) => {
                    slot.state = SlotState::Ready;
                    slot.stream = stream;
                    Ok(stream)
                }
                Err(error) => {
                    slot.state = SlotState::Failed;
                    Err(error)
                }
            },
        }
    }

    /// Returns the engine stream of the currently active device.
    ///
    /// # Errors
    ///
    /// Returns the backend error when the active device cannot be read or
    /// its slot cannot be created.
    pub fn current(kind: DeviceKind) -> Result<usize, StorageError> {
        let device_id = current_device(kind)?;
        Self::get(kind, device_id)
    }

    /// Resolves the stream that orders one operation: the caller's stream
    /// when given, otherwise the engine stream of `device_id`.
    pub fn work_stream(
        kind: DeviceKind,
        stream: Option<usize>,
        device_id: i32,
    ) -> Result<usize, StorageError> {
        match stream {
            Some(stream) => Ok(stream),
            None => Self::get(kind, device_id),
        }
    }

    /// Resolves the stream that orders one operation: the caller's stream
    /// when given, otherwise the engine stream of the active device.
    pub fn work_stream_current(
        kind: DeviceKind,
        stream: Option<usize>,
    ) -> Result<usize, StorageError> {
        match stream {
            Some(stream) => Ok(stream),
            None => Self::current(kind),
        }
    }

    /// Waits for the engine stream of `device_id` to drain.
    ///
    /// A slot that was never created drains trivially. Pool destruction
    /// drains before destroying because a free still queued on the engine
    /// stream keeps the pool alive after the used counter drops.
    pub fn drain(kind: DeviceKind, device_id: i32) -> Result<(), StorageError> {
        if device_id < 0 || device_id >= MAX_GPUS as i32 {
            return Err(device_error(
                NovaError::InvalidDeviceId,
                "Device ordinal is outside the configured slot range",
            ));
        }
        let stream = {
            let slots = registry()
                .lock()
                .map_err(|_| StorageError::ManagerPoisoned)?;
            let slot = &slots[device_id as usize];
            if slot.state != SlotState::Ready || slot.stream == 0 {
                return Ok(());
            }
            slot.stream
        };
        drain_stream(kind, stream)
    }
}

#[allow(unused_variables)]
fn create_stream(kind: DeviceKind, device_id: i32) -> Result<usize, StorageError> {
    match kind {
        #[cfg(feature = "cuda")]
        DeviceKind::CUDA => crate::backend::cuda::stream::create(device_id),
        #[cfg(feature = "hip")]
        DeviceKind::HIP => crate::backend::hip::stream::create(device_id),
        #[cfg(not(any(feature = "cuda", feature = "hip")))]
        _ => Err(crate::backend::backend_unavailable(kind)),
        #[cfg(any(feature = "cuda", feature = "hip"))]
        other => Err(crate::backend::backend_unavailable(other)),
    }
}

#[allow(unused_variables)]
fn drain_stream(kind: DeviceKind, stream: usize) -> Result<(), StorageError> {
    match kind {
        #[cfg(feature = "cuda")]
        DeviceKind::CUDA => crate::backend::cuda::stream::drain(stream),
        #[cfg(feature = "hip")]
        DeviceKind::HIP => crate::backend::hip::stream::drain(stream),
        #[cfg(not(any(feature = "cuda", feature = "hip")))]
        _ => Err(crate::backend::backend_unavailable(kind)),
        #[cfg(any(feature = "cuda", feature = "hip"))]
        other => Err(crate::backend::backend_unavailable(other)),
    }
}

fn current_device(kind: DeviceKind) -> Result<i32, StorageError> {
    match kind {
        #[cfg(feature = "cuda")]
        DeviceKind::CUDA => crate::backend::cuda::stream::current_device(),
        #[cfg(feature = "hip")]
        DeviceKind::HIP => crate::backend::hip::stream::current_device(),
        #[cfg(not(any(feature = "cuda", feature = "hip")))]
        _ => Err(crate::backend::backend_unavailable(kind)),
        #[cfg(any(feature = "cuda", feature = "hip"))]
        other => Err(crate::backend::backend_unavailable(other)),
    }
}

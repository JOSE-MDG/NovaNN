//! C-compatible type mirrors for the device-memory ABI.
//!
//! These types mirror the declarations in `ncore/include/ncore/memory/ffi.hpp`
//! and `ncore/include/ncore/memory/admin.hpp` so the Rust backend can export
//! the same `extern "C"` surface the headers declare. Layout pins
//! at the bottom of this module fail compilation if a mirror drifts from the
//! C layout instead of corrupting the ABI at runtime.

use std::ffi::c_void;

/// GPU compute backend identifier.
///
/// Values match `deviceKind_t` in `ncore/include/ncore/memory/admin.hpp`.
#[repr(i8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceKind {
    /// NVIDIA CUDA backend.
    CUDA = 0,
    /// AMD ROCm HIP backend.
    HIP = 1,
    /// No supported GPU backend is available.
    Null = 2,
}

impl DeviceKind {
    /// Converts a raw ABI value, returning `None` for values the C ABI
    /// does not define. Keeps an out-of-range `int8_t` from C from
    /// becoming an invalid enum discriminant.
    pub(crate) fn from_raw(value: i8) -> Option<Self> {
        match value {
            0 => Some(Self::CUDA),
            1 => Some(Self::HIP),
            2 => Some(Self::Null),
            _ => None,
        }
    }
}

/// Device-agnostic memory copy direction.
///
/// Values match `DeviceMemcpyKind` in `ncore/include/ncore/memory/ffi.hpp`.
#[repr(i8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceMemcpyKind {
    /// Copy from host memory to device memory.
    HostToDevice = 1,
    /// Copy from device memory to host memory.
    DeviceToHost = 2,
    /// Copy between device allocations.
    DeviceToDevice = 3,
}

/// Memory transfer direction on the C side of the ABI.
///
/// Values match `TransferKind` in `ncore/include/ncore/core/device.h`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransferKind {
    /// No transfer.
    None = 0,
    /// Copy from host memory into device memory.
    HostToDevice = 1,
    /// Copy from device memory into host memory.
    DeviceToHost = 2,
    /// Copy between two device-memory buffers.
    DeviceToDevice = 3,
}

const _: () = assert!(DeviceMemcpyKind::HostToDevice as i8 == 1);
const _: () = assert!(DeviceMemcpyKind::DeviceToHost as i8 == 2);
const _: () = assert!(DeviceMemcpyKind::DeviceToDevice as i8 == 3);
const _: () = assert!(TransferKind::None as u8 == 0);
const _: () = assert!(TransferKind::HostToDevice as u8 == 1);
const _: () = assert!(TransferKind::DeviceToHost as u8 == 2);
const _: () = assert!(TransferKind::DeviceToDevice as u8 == 3);

impl TransferKind {
    /// Converts a raw C value, returning `None` for values the C ABI does
    /// not define.
    pub(crate) fn from_raw(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::None),
            1 => Some(Self::HostToDevice),
            2 => Some(Self::DeviceToHost),
            3 => Some(Self::DeviceToDevice),
            _ => None,
        }
    }

    /// Maps this direction onto the backend-agnostic copy kind, or
    /// `None` when the direction carries no copy.
    pub(crate) fn to_memcpy_kind(self) -> Option<DeviceMemcpyKind> {
        match self {
            Self::HostToDevice => Some(DeviceMemcpyKind::HostToDevice),
            Self::DeviceToHost => Some(DeviceMemcpyKind::DeviceToHost),
            Self::DeviceToDevice => Some(DeviceMemcpyKind::DeviceToDevice),
            Self::None => None,
        }
    }
}

/// Backend-specific allocated buffer descriptor.
///
/// Layout matches `deviceBuffer_t` in `ncore/include/ncore/memory/ffi.hpp`.
/// The `device_buf_ptr` member owns a boxed backend descriptor created by
/// the reserve operation and consumed by the release operation; callers
/// outside the backend must treat it as opaque. The descriptor must not be
/// copied: ownership of the boxed backend state moves with the struct, and
/// releasing two copies would double-free it.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DeviceBuffer {
    /// Data pointer returned by the active backend.
    pub ptr: *mut c_void,
    /// Usable allocation size in bytes.
    pub bytes: usize,
    /// Whether the allocation is page-locked host memory.
    pub is_pinned: bool,
    /// Backend responsible for the allocation.
    pub device_kind: DeviceKind,
    /// Opaque backend descriptor owned by the Rust backend.
    pub device_buf_ptr: *mut c_void,
}

impl DeviceBuffer {
    /// The empty descriptor: no pointer, no backend, no ownership.
    pub(crate) const fn zeroed() -> Self {
        Self {
            ptr: std::ptr::null_mut(),
            bytes: 0,
            is_pinned: false,
            device_kind: DeviceKind::Null,
            device_buf_ptr: std::ptr::null_mut(),
        }
    }
}

/// Per-device runtime memory-pool counters.
///
/// Layout matches `DeviceMemoryPoolStats` in
/// `ncore/include/ncore/memory/ffi.hpp`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DeviceMemoryPoolStats {
    /// Runtime device ordinal.
    pub device_id: i32,
    /// True when the device exposes a native memory pool.
    pub native_pool_supported: bool,
    /// Bytes currently reserved by the pool.
    pub reserved_current: u64,
    /// High-water reserved bytes.
    pub reserved_high: u64,
    /// Bytes currently in use.
    pub used_current: u64,
    /// High-water used bytes.
    pub used_high: u64,
    /// Configured release threshold.
    pub release_threshold: u64,
}

impl DeviceMemoryPoolStats {
    /// The all-zero snapshot.
    #[allow(dead_code)]
    pub(crate) const fn zeroed() -> Self {
        Self {
            device_id: 0,
            native_pool_supported: false,
            reserved_current: 0,
            reserved_high: 0,
            used_current: 0,
            used_high: 0,
            release_threshold: 0,
        }
    }
}

// Layout pins mirrored from ffi.hpp: a changed layout fails the build
// instead of corrupting the ABI.
const _: () = assert!(std::mem::size_of::<DeviceBuffer>() == 32);
const _: () = assert!(std::mem::offset_of!(DeviceBuffer, ptr) == 0);
const _: () = assert!(std::mem::offset_of!(DeviceBuffer, bytes) == 8);
const _: () = assert!(std::mem::offset_of!(DeviceBuffer, is_pinned) == 16);
const _: () = assert!(std::mem::offset_of!(DeviceBuffer, device_kind) == 17);
const _: () = assert!(std::mem::offset_of!(DeviceBuffer, device_buf_ptr) == 24);
const _: () = assert!(std::mem::size_of::<DeviceMemoryPoolStats>() == 48);
const _: () = assert!(std::mem::offset_of!(DeviceMemoryPoolStats, device_id) == 0);
const _: () = assert!(std::mem::offset_of!(DeviceMemoryPoolStats, native_pool_supported) == 4);
const _: () = assert!(std::mem::offset_of!(DeviceMemoryPoolStats, reserved_current) == 8);
const _: () = assert!(std::mem::offset_of!(DeviceMemoryPoolStats, reserved_high) == 16);
const _: () = assert!(std::mem::offset_of!(DeviceMemoryPoolStats, used_current) == 24);
const _: () = assert!(std::mem::offset_of!(DeviceMemoryPoolStats, used_high) == 32);
const _: () = assert!(std::mem::offset_of!(DeviceMemoryPoolStats, release_threshold) == 40);

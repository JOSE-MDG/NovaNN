/**
 * @file HipIO.hpp
 * @brief HIP host/device memcpy entry point.
 *
 * @details
 * Every copy is enqueued with @c hipMemcpyAsync. Host-involving copies can
 * additionally wait on the stream that ordered the transfer; device-to-device
 * copies never wait because the copy stays ordered in the stream, and a later
 * host-facing copy observes it. A null stream selects the device engine
 * stream, which the backend owns and never destroys.
 *
 * No private stream is created per transfer: rocclr drops a pending
 * null-stream kernel when a stream is created, so every operation this backend
 * enqueues goes through the engine stream or a caller stream.
 *
 * @see HipIO.cpp  Implementation.
 * @see ffi.hpp    Device-agnostic wrapper.
 */

#pragma once

#include <cstddef>

#include <ncore/core/status.h>

#include <ncore/headeronly/stream_types.h>
#include <ncore/memory/ffi.hpp>

/**
 * @brief Copy bytes between host and device memory on HIP.
 *
 * @details
 * Enqueues a @c hipMemcpyAsync on @p stream, or on the device engine stream
 * when @p stream is null. Host-to-device and device-to-host copies wait on
 * that stream before returning unless @p non_blocking is true. Device-to-device
 * copies ignore @p non_blocking and never wait: the stream supplies ordering,
 * and a later device-to-host copy on the same stream observes them.
 *
 * With pageable host memory HIP performs the copy synchronously even with
 * @p non_blocking true. A pinned source that is mutated after enqueue can
 * change what the device receives.
 *
 * @param[in]  bytes         Number of bytes to copy.
 * @param[in]  kind          Copy direction.
 * @param[in]  src           Source pointer.
 * @param[out] dst           Destination pointer.
 * @param[in]  stream        Caller stream, or null for the device engine stream.
 * @param[in]  non_blocking  Skip the host wait on host-involving copies.
 *
 * @return Status from the enqueue or from the wait.
 */
novaStatus_t hipTransfer(std::size_t bytes, DeviceMemcpyKind kind,
                         const void *src, void *dst,
                         hipStream_t stream = nullptr,
                         bool non_blocking = false);

/// @brief Copies between HIP ordinals after event and peer setup.
novaStatus_t hipPeerTransfer(std::size_t bytes, const void *src, void *dst,
                             std::int32_t src_id, std::int32_t dst_id);

/// @brief Records, waits on, or destroys a per-device engine event.
novaStatus_t hipRecordEngineEvent(std::int32_t device_id, void **event);
novaStatus_t hipWaitEngineEvent(std::int32_t device_id, void *event);
novaStatus_t hipDestroyEngineEvent(std::int32_t owner_device_id, void **event);

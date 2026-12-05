/**
 * @file CudaIO.hpp
 * @brief CUDA host/device memcpy entry point.
 *
 * @details
 * Every copy is enqueued with @c cudaMemcpyAsync. Host-involving copies can
 * additionally wait on the stream that ordered the transfer; device-to-device
 * copies never wait because the runtime performs no host-side synchronization
 * for that direction, and stream order is enough. A null stream selects the
 * device engine stream, which the backend owns and never destroys.
 *
 * @see CudaIO.cpp           Implementation.
 * @see ffi.hpp              Device-agnostic wrapper.
 */

#pragma once

#include <cstddef>

#include <ncore/core/status.h>

#include <ncore/headeronly/stream_types.h>
#include <ncore/memory/ffi.hpp>

/**
 * @brief Copy bytes between host and device memory on CUDA.
 *
 * @details
 * Enqueues a @c cudaMemcpyAsync on @p stream, or on the device engine stream
 * when @p stream is null. Host-to-device and device-to-host copies wait on
 * that stream before returning unless @p non_blocking is true. Device-to-device
 * copies ignore @p non_blocking and never wait: the runtime performs no
 * host-side synchronization for them, and the stream supplies ordering.
 *
 * With pageable host memory the runtime stages through a pinned buffer, so
 * even @p non_blocking true may wait on the host. A pinned source that is
 * mutated after enqueue can change what the device receives.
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
novaStatus_t cudaTransfer(std::size_t bytes, DeviceMemcpyKind kind,
                          const void *src, void *dst,
                          cudaStream_t stream = nullptr,
                          bool non_blocking = false);

/// @brief Copies between CUDA ordinals after event and peer setup.
novaStatus_t cudaPeerTransfer(std::size_t bytes, const void *src, void *dst,
                              std::int32_t src_id, std::int32_t dst_id);

/// @brief Records, waits on, or destroys a per-device engine event.
novaStatus_t cudaRecordEngineEvent(std::int32_t device_id, void **event);
novaStatus_t cudaWaitEngineEvent(std::int32_t device_id, void *event);
novaStatus_t cudaDestroyEngineEvent(std::int32_t owner_device_id, void **event);

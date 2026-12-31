/**
 * @file DeviceWorkspace.hh
 * @brief RAII owner of one device workspace buffer from the Rust pool.
 *
 * @details
 * The cached plan owns its workspace through this wrapper, so eviction and
 * drain release the buffer on the stream it was reserved from. Zero-byte
 * workspaces keep no reservation.
 */

#pragma once

#include <cstddef>
#include <cstdint>

#include <ncore/core/status.h>
#include <ncore/memory/ffi.hpp>

namespace ncore::device {

/**
 * @class DeviceWorkspace
 * @brief Owns one device buffer reserved through the memory FFI.
 */
class DeviceWorkspace {
public:
  DeviceWorkspace() = default;
  ~DeviceWorkspace() { (void)release(); }

  DeviceWorkspace(const DeviceWorkspace &) = delete;
  DeviceWorkspace &operator=(const DeviceWorkspace &) = delete;

  /**
   * @brief Reserve @p bytes on @p stream for @p deviceId.
   *
   * @param[in] bytes     Requested size; zero leaves the wrapper empty.
   * @param[in] kind      Device backend kind.
   * @param[in] deviceId  Runtime device ordinal.
   * @param[in] stream    Device engine stream owning the allocation.
   *
   * @return The reservation status.
   */
  novaStatus_t reserve(size_t bytes, deviceKind_t kind, int32_t deviceId,
                       void *stream) {
    if (owns_) {
      const novaStatus_t released = release();
      if (released.err != novaSuccess) {
        return released;
      }
    }
    if (bytes == 0U) {
      return {
          .err = novaSuccess,
          .message = nova_get_error_msg(novaSuccess, nullptr),
      };
    }
    deviceBuffer_t buffer{};
    int32_t actualId = -1;
    const novaStatus_t status =
        deviceReserve(bytes, &buffer, false, kind, deviceId, &actualId, stream);
    if (status.err != novaSuccess) {
      return status;
    }
    buffer_ = buffer;
    deviceId_ = actualId;
    stream_ = stream;
    owns_ = true;
    return {
        .err = novaSuccess,
        .message = nova_get_error_msg(novaSuccess, nullptr),
    };
  }

  /**
   * @brief Release the buffer on its origin stream.
   *
   * @return The release status; on failure the descriptor stays owned.
   */
  novaStatus_t release() {
    if (!owns_) {
      return {
          .err = novaSuccess,
          .message = nova_get_error_msg(novaSuccess, nullptr),
      };
    }
    const novaStatus_t status = deviceRelease(&buffer_, deviceId_, stream_);
    if (status.err != novaSuccess) {
      return status;
    }
    buffer_ = {};
    deviceId_ = -1;
    stream_ = nullptr;
    owns_ = false;
    return {
        .err = novaSuccess,
        .message = nova_get_error_msg(novaSuccess, nullptr),
    };
  }

  /// @brief Device pointer of the workspace, or @c nullptr when empty.
  void *data() const { return buffer_.ptr; }

  /// @brief Reserved byte count, zero when empty.
  size_t bytes() const { return buffer_.bytes; }

private:
  deviceBuffer_t buffer_{};
  int32_t deviceId_ = -1;
  void *stream_ = nullptr;
  bool owns_ = false;
};

} // namespace ncore::device

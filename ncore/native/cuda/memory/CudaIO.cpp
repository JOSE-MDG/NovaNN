/**
 * @file CudaIO.cpp
 * @brief CUDA data transfer implementation.
 *
 * @details
 * Implements @ref cudaTransfer with @c cudaMemcpyAsync on the stream that
 * orders the copy. Host-involving copies optionally wait on that stream;
 * device-to-device copies stay enqueued and rely on stream order. A null
 * stream resolves the device engine stream, which is never destroyed here.
 *
 * Compiled only behind @c NOVA_HAS_CUDA and
 * @c __has_include(<cuda_runtime_api.h>); otherwise a stub reports that the
 * backend is unavailable.
 *
 * @see CudaIO.hpp  Function declaration.
 * @see common.hh   Shared error mapping.
 */

#include <ncore/core/status.h>

#ifdef NOVA_HAS_CUDA
#if __has_include(<cuda_runtime_api.h>)
#include <cuda_runtime_api.h>

#include "CudaAllocator.hpp"
#include "CudaEngineStream.hpp"
#include "CudaIO.hpp"
#include "common.hh"

namespace {

std::mutex peer_access_mutex;
std::array<std::array<bool, NCORE_COMPILE_TIME_MAX_GPUS>,
           NCORE_COMPILE_TIME_MAX_GPUS>
    peer_access_enabled{};

novaStatus_t peerAccessError(cudaError_t err) {
  if (err == cudaErrorPeerAccessUnsupported || err == cudaErrorTooManyPeers) {
    return {.err = novaBackendNotSupported,
            .message = "CUDA does not support peer access for this device "
                       "pair.\n"};
  }
  return mapError2Status(err);
}

novaStatus_t enablePeerDirection(std::int32_t device_id, std::int32_t peer_id) {
  return withDeviceId(device_id, [peer_id]() -> novaStatus_t {
    const cudaError_t err = cudaDeviceEnablePeerAccess(peer_id, 0U);
    if (err == cudaErrorPeerAccessAlreadyEnabled) {
      (void)cudaGetLastError();
      return {.err = novaSuccess,
              .message = nova_get_error_msg(novaSuccess, nullptr)};
    }
    if (err != cudaSuccess) {
      return peerAccessError(err);
    }
    return {.err = novaSuccess,
            .message = nova_get_error_msg(novaSuccess, nullptr)};
  });
}

novaStatus_t enablePeerPair(std::int32_t src_id, std::int32_t dst_id) {
  int src_can_access_dst = 0;
  cudaError_t err =
      cudaDeviceCanAccessPeer(&src_can_access_dst, src_id, dst_id);
  if (err != cudaSuccess) {
    return peerAccessError(err);
  }
  int dst_can_access_src = 0;
  err = cudaDeviceCanAccessPeer(&dst_can_access_src, dst_id, src_id);
  if (err != cudaSuccess) {
    return peerAccessError(err);
  }
  if (src_can_access_dst == 0 || dst_can_access_src == 0) {
    return {.err = novaBackendNotSupported,
            .message = "CUDA peer access is unavailable in one or both "
                       "directions.\n"};
  }

  const std::scoped_lock lock(peer_access_mutex);
  if (!peer_access_enabled[static_cast<std::size_t>(src_id)]
                          [static_cast<std::size_t>(dst_id)]) {
    const novaStatus_t status = enablePeerDirection(src_id, dst_id);
    if (status.err != novaSuccess) {
      return status;
    }
    peer_access_enabled[static_cast<std::size_t>(src_id)]
                       [static_cast<std::size_t>(dst_id)] = true;
  }
  if (!peer_access_enabled[static_cast<std::size_t>(dst_id)]
                          [static_cast<std::size_t>(src_id)]) {
    const novaStatus_t status = enablePeerDirection(dst_id, src_id);
    if (status.err != novaSuccess) {
      return status;
    }
    peer_access_enabled[static_cast<std::size_t>(dst_id)]
                       [static_cast<std::size_t>(src_id)] = true;
  }
  return {.err = novaSuccess,
          .message = nova_get_error_msg(novaSuccess, nullptr)};
}

} // namespace

novaStatus_t cudaTransfer(std::size_t bytes, DeviceMemcpyKind kind,
                          const void *src, void *dst, cudaStream_t stream,
                          bool non_blocking) {
  cudaStream_t work = stream;
  if (work == nullptr) {
    const novaStatus_t engineStatus = CudaEngineStream::current(&work);
    if (engineStatus.err != novaSuccess) {
      return engineStatus;
    }
  }

  const cudaError_t err =
      cudaMemcpyAsync(dst, src, bytes, mapMemcpyKind(kind), work);
  if (err != cudaSuccess) {
    return mapError2Status(err);
  }

  const bool involvesHost =
      kind != DeviceMemcpyKind::deviceMemcpyDeviceToDevice;
  if (involvesHost && !non_blocking) {
    const cudaError_t syncErr = cudaStreamSynchronize(work);
    if (syncErr != cudaSuccess) {
      return mapError2Status(syncErr);
    }
  }

  return CUDA_OK;
}

novaStatus_t cudaPeerTransfer(std::size_t bytes, const void *src, void *dst,
                              std::int32_t src_id, std::int32_t dst_id) {
  if (bytes == 0U) {
    return CUDA_OK;
  }
  if (src == nullptr || dst == nullptr) {
    return {.err = novaInvalidPointer,
            .message = nova_get_error_msg(novaInvalidPointer, nullptr)};
  }
  novaStatus_t status = validateDeviceId(src_id);
  if (status.err != novaSuccess) {
    return status;
  }
  status = validateDeviceId(dst_id);
  if (status.err != novaSuccess) {
    return status;
  }
  status = enablePeerPair(src_id, dst_id);
  if (status.err != novaSuccess) {
    return status;
  }

  cudaStream_t dst_stream = nullptr;
  status = CudaEngineStream::get(dst_id, &dst_stream);
  if (status.err != novaSuccess) {
    return status;
  }

  const auto combine_status = [](novaStatus_t first, novaStatus_t second,
                                 const char *phase) {
    if (second.err == novaSuccess) {
      return first;
    }
    if (first.err == novaSuccess) {
      return second;
    }
    return statusWithSecondaryFailure(first, second.err, phase);
  };

  void *ready = nullptr;
  void *complete = nullptr;
  status = cudaRecordEngineEvent(src_id, &ready);
  if (status.err == novaSuccess) {
    status = cudaWaitEngineEvent(dst_id, ready);
  }
  bool copy_attempted = false;
  if (status.err == novaSuccess) {
    status = withDeviceId(dst_id, [&]() -> novaStatus_t {
      copy_attempted = true;
      return mapError2Status(
          cudaMemcpyPeerAsync(dst, dst_id, src, src_id, bytes, dst_stream));
    });
  }

  if (copy_attempted) {
    bool source_ordered = false;
    novaStatus_t dependency_status = cudaRecordEngineEvent(dst_id, &complete);
    if (dependency_status.err == novaSuccess && complete != nullptr) {
      dependency_status = cudaWaitEngineEvent(src_id, complete);
      source_ordered = dependency_status.err == novaSuccess;
    } else if (dependency_status.err == novaSuccess) {
      dependency_status = {
          .err = novaInvalidResourceHandle,
          .message = "The peer-copy completion event was not created.\n",
      };
    }

    if (!source_ordered) {
      const novaStatus_t drained = withDeviceId(dst_id, [dst_stream]() {
        return mapError2Status(cudaStreamSynchronize(dst_stream));
      });
      if (drained.err == novaSuccess) {
        source_ordered = true;
      } else {
        dependency_status = combine_status(
            dependency_status, drained,
            "draining the destination stream after peer-copy ordering failed");
      }
    }
    status =
        combine_status(status, dependency_status,
                       "establishing the peer-copy source lifetime dependency");
    if (!source_ordered) {
      status = combine_status(
          status,
          {.err = novaExternalDeviceError,
           .message =
               "The source buffer may still be read by the peer copy.\n"},
          "securing source memory before returning from peer transfer");
    }
  }

  if (complete != nullptr) {
    const novaStatus_t cleanup = cudaDestroyEngineEvent(dst_id, &complete);
    if (cleanup.err != novaSuccess) {
      if (complete != nullptr && status.err != novaSuccess) {
        status = statusWithRollbackFailure(status, cleanup.err,
                                           "the CUDA completion event");
      } else {
        status = combine_status(
            status, cleanup,
            "restoring the calling thread's CUDA device after event cleanup");
      }
    }
  }
  if (ready != nullptr) {
    const novaStatus_t cleanup = cudaDestroyEngineEvent(src_id, &ready);
    if (cleanup.err != novaSuccess) {
      if (ready != nullptr && status.err != novaSuccess) {
        status = statusWithRollbackFailure(status, cleanup.err,
                                           "the CUDA readiness event");
      } else {
        status = combine_status(
            status, cleanup,
            "restoring the calling thread's CUDA device after event cleanup");
      }
    }
  }
  return status;
}

novaStatus_t cudaRecordEngineEvent(std::int32_t device_id, void **event) {
  if (event == nullptr) {
    return {.err = novaInvalidPointer,
            .message = nova_get_error_msg(novaInvalidPointer, nullptr)};
  }
  if (*event != nullptr) {
    return {.err = novaInvalidValue,
            .message = "The CUDA event output slot must be empty.\n"};
  }
  novaStatus_t status = validateDeviceId(device_id);
  if (status.err != novaSuccess) {
    return status;
  }
  cudaStream_t stream = nullptr;
  status = CudaEngineStream::get(device_id, &stream);
  if (status.err != novaSuccess) {
    return status;
  }
  cudaEvent_t native_event = nullptr;
  status = withDeviceId(device_id, [&native_event]() -> novaStatus_t {
    return mapError2Status(
        cudaEventCreateWithFlags(&native_event, cudaEventDisableTiming));
  });
  if (status.err != novaSuccess) {
    if (native_event != nullptr) {
      bool event_destroyed = false;
      const novaStatus_t cleanup =
          withDeviceId(device_id, [native_event, &event_destroyed]() {
            const novaStatus_t destroy_status =
                mapError2Status(cudaEventDestroy(native_event));
            event_destroyed = destroy_status.err == novaSuccess;
            return destroy_status;
          });
      if (!event_destroyed) {
        return statusWithRollbackFailure(status, cleanup.err, "the CUDA event");
      }
      if (cleanup.err != novaSuccess) {
        return statusWithSecondaryFailure(
            status, cleanup.err, "restoring the calling thread's CUDA device");
      }
    }
    return status;
  }
  status = withDeviceId(device_id, [native_event, stream]() -> novaStatus_t {
    return mapError2Status(cudaEventRecord(native_event, stream));
  });
  if (status.err != novaSuccess) {
    bool event_destroyed = false;
    const novaStatus_t cleanup =
        withDeviceId(device_id, [native_event, &event_destroyed]() {
          const novaStatus_t destroy_status =
              mapError2Status(cudaEventDestroy(native_event));
          event_destroyed = destroy_status.err == novaSuccess;
          return destroy_status;
        });
    if (!event_destroyed) {
      return statusWithRollbackFailure(status, cleanup.err, "the CUDA event");
    }
    if (cleanup.err != novaSuccess) {
      return statusWithSecondaryFailure(
          status, cleanup.err, "restoring the calling thread's CUDA device");
    }
    return status;
  }
  *event = static_cast<void *>(native_event);
  return status;
}

novaStatus_t cudaWaitEngineEvent(std::int32_t device_id, void *event) {
  if (event == nullptr) {
    return {.err = novaInvalidPointer,
            .message = nova_get_error_msg(novaInvalidPointer, nullptr)};
  }
  novaStatus_t status = validateDeviceId(device_id);
  if (status.err != novaSuccess) {
    return status;
  }
  cudaStream_t stream = nullptr;
  status = CudaEngineStream::get(device_id, &stream);
  if (status.err != novaSuccess) {
    return status;
  }
  const auto native_event = static_cast<cudaEvent_t>(event);
  return withDeviceId(device_id, [native_event, stream]() -> novaStatus_t {
    return mapError2Status(cudaStreamWaitEvent(stream, native_event, 0U));
  });
}

novaStatus_t cudaDestroyEngineEvent(std::int32_t owner_device_id,
                                    void **event) {
  if (event == nullptr || *event == nullptr) {
    return {.err = novaInvalidPointer,
            .message = nova_get_error_msg(novaInvalidPointer, nullptr)};
  }
  novaStatus_t status = validateDeviceId(owner_device_id);
  if (status.err != novaSuccess) {
    return status;
  }
  const auto native_event = static_cast<cudaEvent_t>(*event);
  bool event_destroyed = false;
  status = withDeviceId(owner_device_id, [native_event, &event_destroyed]() {
    const novaStatus_t destroy_status =
        mapError2Status(cudaEventDestroy(native_event));
    event_destroyed = destroy_status.err == novaSuccess;
    return destroy_status;
  });
  if (event_destroyed) {
    *event = nullptr;
  }
  return status;
}

#else // !__has_include(<cuda_runtime_api.h>)

/// @brief Stub: CUDA runtime headers not available.
novaStatus_t cudaTransfer(std::size_t, DeviceMemcpyKind, const void *, void *,
                          cudaStream_t, bool) {
  return novaStatus_t{.err = novaBackendNotCompiled,
                      .message =
                          nova_get_error_msg(novaBackendNotCompiled, nullptr)};
}

/// @brief Stub: CUDA runtime headers not available.
novaStatus_t cudaPeerTransfer(std::size_t, const void *, const void *,
                              std::int32_t, std::int32_t) {
  return novaStatus_t{.err = novaBackendNotCompiled,
                      .message =
                          nova_get_error_msg(novaBackendNotCompiled, nullptr)};
}

/// @brief Stub: CUDA runtime headers not available.
novaStatus_t cudaRecordEngineEvent(std::int32_t, void **) {
  return novaStatus_t{.err = novaBackendNotCompiled,
                      .message =
                          nova_get_error_msg(novaBackendNotCompiled, nullptr)};
}

/// @brief Stub: CUDA runtime headers not available.
novaStatus_t cudaWaitEngineEvent(std::int32_t, void *) {
  return novaStatus_t{.err = novaBackendNotCompiled,
                      .message =
                          nova_get_error_msg(novaBackendNotCompiled, nullptr)};
}

/// @brief Stub: CUDA runtime headers not available.
novaStatus_t cudaDestroyEngineEvent(std::int32_t, void **) {
  return novaStatus_t{.err = novaBackendNotCompiled,
                      .message =
                          nova_get_error_msg(novaBackendNotCompiled, nullptr)};
}

#endif
#endif /* NOVA_HAS_CUDA */

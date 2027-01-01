/**
 * @file DeviceState.hh
 * @brief Per-device cuDNN handle and engine stream state.
 */

#pragma once

#include <cstdint>

#include <cuda_runtime_api.h>
#include <cudnn.h>

#include <ncore/core/status.h>
#include <ncore/memory/ffi.hpp>

#include "Errors.hh"

namespace ncore::cudnn {

/**
 * @struct CudnnDeviceState
 * @brief Lazy cuDNN handle bound to one device engine stream.
 */
struct CudnnDeviceState {
  cudnnHandle_t handle = nullptr;
  cudaStream_t stream = nullptr;
  int32_t deviceId = -1;

  CudnnDeviceState() = default;
  ~CudnnDeviceState() { fini(); }
  CudnnDeviceState(const CudnnDeviceState &) = delete;
  CudnnDeviceState &operator=(const CudnnDeviceState &) = delete;

  /**
   * @brief Create the handle on the device engine stream.
   *
   * @param[in] device  Runtime device ordinal.
   *
   * @return @ref novaSuccess, or a step-down status when cuDNN cannot
   *         initialize on this device; failures are not cached by the caller.
   */
  novaStatus_t init(int32_t device) {
    if (cudnnGetVersion() < 9000U) {
      return error(novaStepDown, nullptr);
    }
    int runtimeVersion = 0;
    if (cudaRuntimeGetVersion(&runtimeVersion) != cudaSuccess ||
        cudnnGetCudartVersion() != static_cast<size_t>(runtimeVersion)) {
      return error(novaStepDown, nullptr);
    }
    void *streamRaw = nullptr;
    const novaStatus_t streamStatus = deviceEngineStream(device, &streamRaw);
    if (streamStatus.err != novaSuccess) {
      return streamStatus;
    }
    cudnnHandle_t created = nullptr;
    if (cudnnCreate(&created) != CUDNN_STATUS_SUCCESS) {
      return error(novaStepDown, nullptr);
    }
    if (cudnnSetStream(created, static_cast<cudaStream_t>(streamRaw)) !=
        CUDNN_STATUS_SUCCESS) {
      (void)cudnnDestroy(created);
      return error(novaStepDown, nullptr);
    }
    handle = created;
    stream = static_cast<cudaStream_t>(streamRaw);
    deviceId = device;
    return ok();
  }

  /// @brief Destroy the handle and clear the device binding.
  void fini() {
    if (handle != nullptr) {
      (void)cudnnDestroy(handle);
    }
    handle = nullptr;
    stream = nullptr;
    deviceId = -1;
  }
};

} // namespace ncore::cudnn

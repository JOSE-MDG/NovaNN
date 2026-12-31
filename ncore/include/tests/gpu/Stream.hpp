/**
 * @file Stream.hpp
 * @brief Runtime stream and transfer wrappers for the GPU test suites.
 */

#pragma once

#include <cstddef>

#include <ncore/headeronly/stream_types.h>

#if defined(NOVA_HAS_CUDA) || defined(NOVA_HAS_HIP)

#ifdef NOVA_HAS_CUDA
#include <cuda_runtime_api.h>
#else
#include <hip/hip_runtime_api.h>
#endif

namespace tests::gpu {

/// @brief Copy direction understood by @ref runtimeMemcpy.
enum class RuntimeMemcpyKind { HostToDevice, DeviceToHost, DeviceToDevice };

#ifdef NOVA_HAS_CUDA
using RuntimeStream = cudaStream_t;
using RuntimeError = cudaError_t;
constexpr RuntimeError kRuntimeSuccess = cudaSuccess;
constexpr RuntimeError kRuntimeErrorNotReady = cudaErrorNotReady;
constexpr unsigned int kRuntimeStreamNonBlocking = cudaStreamNonBlocking;

/// @brief Runtime device of the engine, bypassing the NovaNN device layer.
inline RuntimeError runtimeGetDevice(int *device_id) {
  return cudaGetDevice(device_id);
}

/// @brief Runtime device synchronization used to drain test work.
inline RuntimeError runtimeDeviceSynchronize() {
  return cudaDeviceSynchronize();
}

/// @brief Creates a blocking stream the test fully controls.
inline RuntimeError runtimeStreamCreate(RuntimeStream *stream) {
  return cudaStreamCreate(stream);
}

/// @brief Creates a stream with the runtime flags in @p flags.
inline RuntimeError runtimeStreamCreateWithFlags(RuntimeStream *stream,
                                                 unsigned int flags) {
  return cudaStreamCreateWithFlags(stream, flags);
}

inline RuntimeError runtimeStreamSynchronize(RuntimeStream stream) {
  return cudaStreamSynchronize(stream);
}

inline RuntimeError runtimeStreamQuery(RuntimeStream stream) {
  return cudaStreamQuery(stream);
}

inline RuntimeError runtimeStreamDestroy(RuntimeStream stream) {
  return cudaStreamDestroy(stream);
}

inline RuntimeError runtimeMalloc(void **ptr, size_t bytes) {
  return cudaMalloc(ptr, bytes);
}

inline RuntimeError runtimeFree(void *ptr) { return cudaFree(ptr); }

inline RuntimeError runtimeMemcpy(void *dst, const void *src, size_t bytes,
                                  RuntimeMemcpyKind kind) {
  const cudaMemcpyKind cudaKind =
      kind == RuntimeMemcpyKind::HostToDevice   ? cudaMemcpyHostToDevice
      : kind == RuntimeMemcpyKind::DeviceToHost ? cudaMemcpyDeviceToHost
                                                : cudaMemcpyDeviceToDevice;
  return cudaMemcpy(dst, src, bytes, cudaKind);
}
#else
using RuntimeStream = hipStream_t;
using RuntimeError = hipError_t;
constexpr RuntimeError kRuntimeSuccess = hipSuccess;
constexpr RuntimeError kRuntimeErrorNotReady = hipErrorNotReady;
constexpr unsigned int kRuntimeStreamNonBlocking = hipStreamNonBlocking;

/// @brief Runtime device of the engine, bypassing the NovaNN device layer.
inline RuntimeError runtimeGetDevice(int *device_id) {
  return hipGetDevice(device_id);
}

/// @brief Runtime device synchronization used to drain test work.
inline RuntimeError runtimeDeviceSynchronize() {
  return hipDeviceSynchronize();
}

/// @brief Creates a blocking stream the test fully controls.
inline RuntimeError runtimeStreamCreate(RuntimeStream *stream) {
  return hipStreamCreate(stream);
}

/// @brief Creates a stream with the runtime flags in @p flags.
inline RuntimeError runtimeStreamCreateWithFlags(RuntimeStream *stream,
                                                 unsigned int flags) {
  return hipStreamCreateWithFlags(stream, flags);
}

inline RuntimeError runtimeStreamSynchronize(RuntimeStream stream) {
  return hipStreamSynchronize(stream);
}

inline RuntimeError runtimeStreamQuery(RuntimeStream stream) {
  return hipStreamQuery(stream);
}

inline RuntimeError runtimeStreamDestroy(RuntimeStream stream) {
  return hipStreamDestroy(stream);
}

inline RuntimeError runtimeMalloc(void **ptr, size_t bytes) {
  return hipMalloc(ptr, bytes);
}

inline RuntimeError runtimeFree(void *ptr) { return hipFree(ptr); }

inline RuntimeError runtimeMemcpy(void *dst, const void *src, size_t bytes,
                                  RuntimeMemcpyKind kind) {
  const hipMemcpyKind hipKind =
      kind == RuntimeMemcpyKind::HostToDevice   ? hipMemcpyHostToDevice
      : kind == RuntimeMemcpyKind::DeviceToHost ? hipMemcpyDeviceToHost
                                                : hipMemcpyDeviceToDevice;
  return hipMemcpy(dst, src, bytes, hipKind);
}
#endif

/// @brief Runtime stream destroyed and synchronized on scope exit.
class ScopedStream final {
public:
  ScopedStream() = default;
  ScopedStream(const ScopedStream &) = delete;
  ScopedStream &operator=(const ScopedStream &) = delete;

  ~ScopedStream() {
    if (stream_ != nullptr) {
      (void)runtimeStreamSynchronize(stream_);
      (void)runtimeStreamDestroy(stream_);
    }
  }

  RuntimeError create() { return runtimeStreamCreate(&stream_); }
  [[nodiscard]] RuntimeStream get() const { return stream_; }
  [[nodiscard]] void *opaque() const { return static_cast<void *>(stream_); }

private:
  RuntimeStream stream_{};
};

} // namespace tests::gpu

#endif // NOVA_HAS_CUDA || NOVA_HAS_HIP

/**
 * @file DetectCudaDeviceInfo.cpp
 * @brief CUDA device property query and formatted output implementation.
 *
 * @details
 * Implements the property retrieval and printing API declared in
 * @ref DetectCudaDeviceInfo.hpp. Queries name, compute capability,
 * memory, SMs, warp size, thread limits and driver/runtime versions for
 * the requested ordinal. Results are cached per ordinal by
 * @ref DeviceInfoCache, so inspecting device 1 never reuses device 0's
 * values.
 *
 * Compiled only behind @c NOVA_HAS_CUDA and
 * @c __has_include(<cuda_runtime_api.h>). When CUDA headers are
 * unavailable, stub functions returning error statuses are provided.
 *
 * @see DetectCudaDeviceInfo.hpp  Type and function declarations.
 * @see DetectCudaDevice.cpp      Device availability detection.
 * @see device.c                  Core device layer that calls these.
 */

#include <cstdint>
#include <iostream>
#include <sstream>
#include <string>

#include <ncore/core/device.h>
#include <ncore/core/status.h>
#include <ncore/headeronly/heuristics/kernels/patterns/common.hh>
#include <ncore/headeronly/macros.h>

#include "device/DeviceInfoCache.hh"

#ifdef NOVA_HAS_CUDA
#if __has_include(<cuda_runtime_api.h>)
#include <cuda_runtime_api.h>

#include "DetectCudaDeviceInfo.hpp"

namespace {

/**
 * @brief Format a byte count as a human-readable memory string.
 *
 * @param[in] bytes  The byte count to format.
 * @return A formatted string with one decimal place for GiB/MiB.
 */
std::string formatMemory(size_t bytes) {
  std::ostringstream out;
  out.setf(std::ios::fixed);
  out.precision(1);

  if (bytes >= static_cast<size_t>(8) * 1024 * 1024 * 1024) {
    out << static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0) << " GiB";
    return out.str();
  }
  if (bytes >= static_cast<size_t>(1024) * 1024) {
    out << static_cast<double>(bytes) / (1024.0 * 1024.0) << " MiB";
    return out.str();
  }
  return std::to_string(bytes) + " bytes";
}

/**
 * @brief Format a bandwidth figure as a human-readable string.
 *
 * @details
 * Converts @p bytesPerSec to gigabytes per second with one decimal
 * place (decimal giga, the industry unit for DRAM bandwidth).
 *
 * @param[in] bytesPerSec  Theoretical bandwidth in bytes per second.
 * @return A formatted string (e.g., "672.0 GB/s").
 */
std::string formatBandwidth(uint64_t bytesPerSec) {
  std::ostringstream out;
  out.setf(std::ios::fixed);
  out.precision(1);
  out << static_cast<double>(bytesPerSec) / 1e9 << " GB/s";
  return out.str();
}

/**
 * @brief Convert a CUDA integer version to a "major.minor" string.
 *
 * @details
 * CUDA encodes versions as @c major * 1000 + minor * 10.
 *
 * @param[in] version  The CUDA integer version encoding.
 * @return A string in the format "major.minor".
 */
std::string formatCudaVersion(int version) {
  const int major = version / 1000;
  const int minor = (version % 1000) / 10;
  return std::to_string(major) + "." + std::to_string(minor);
}

/**
 * @brief Return the default ordinal for the convenience overloads.
 *
 * @return The detected default id, or zero when detection has not run.
 */
int32_t activeCudaDeviceId() {
  const int32_t id = get_device_id();
  return id >= 0 ? id : 0;
}

/**
 * @brief Query the runtime for auxiliary attributes of one ordinal.
 *
 * @details
 * Failed queries degrade their field to 0 without failing. The result
 * is not cached here; the public accessor owns the cache.
 *
 * @param[in]  device_id  Ordinal to query.
 * @param[out] status     Receives @c novaSuccess.
 * @return Attributes with zeros where unknown.
 */
cudaDetectedDeviceAttrs_t queryCudaDeviceAttributes(int32_t device_id,
                                                    novaStatus_t *status) {
  int clockKHz = 0;
  int memClockKHz = 0;
  if (cudaDeviceGetAttribute(&clockKHz, cudaDevAttrClockRate, device_id) !=
      cudaSuccess) {
    clockKHz = 0;
  }
  if (cudaDeviceGetAttribute(&memClockKHz, cudaDevAttrMemoryClockRate,
                             device_id) != cudaSuccess) {
    memClockKHz = 0;
  }
  *status = {
      .err = novaSuccess,
      .message = nova_get_error_msg(novaSuccess, nullptr),
  };
  return {
      .clockRate = clockKHz,
      .memoryClockRate = memClockKHz,
  };
}

/**
 * @brief Query the runtime for properties of one ordinal.
 *
 * @details
 * Calls @c cudaGetDeviceProperties, @c cudaDriverGetVersion and
 * @c cudaRuntimeGetVersion for @p device_id. No caching happens here;
 * the public accessor owns the per-ordinal cache.
 *
 * @param[in]  device_id  Ordinal to query.
 * @param[out] status     Receives @c novaSuccess on success.
 * @return Device properties; check @c isAvailable before using them.
 */
cudaDetectedDeviceProps_t queryCudaDeviceProperties(int32_t device_id,
                                                    novaStatus_t *status) {
  cudaDeviceProp prop{};
  const cudaError_t err = cudaGetDeviceProperties(&prop, device_id);
  if (err != cudaSuccess) {
    *status = {
        .err = (err == cudaErrorInvalidValue) ? novaInvalidValue
                                              : novaDeviceNotAvailable,
        .message = cudaGetErrorString(err),
    };
    return {.isAvailable = false};
  }

  int driverVer = 0;
  int runtimeVer = 0;
  const cudaError_t driverErr = cudaDriverGetVersion(&driverVer);
  if (driverErr != cudaSuccess) {
    *status = {
        .err = (driverErr == cudaErrorInvalidValue) ? novaInvalidValue
                                                    : novaDeviceNotAvailable,
        .message = cudaGetErrorString(driverErr),
    };
    return {.isAvailable = false};
  }
  const cudaError_t runtimeErr = cudaRuntimeGetVersion(&runtimeVer);
  if (runtimeErr != cudaSuccess) {
    *status = {
        .err = (runtimeErr == cudaErrorInvalidValue) ? novaInvalidValue
                                                     : novaDeviceNotAvailable,
        .message = cudaGetErrorString(runtimeErr),
    };
    return {.isAvailable = false};
  }

  novaStatus_t attrStatus{};
  const cudaDetectedDeviceAttrs_t attrs =
      getCudaDeviceAttributes(device_id, &attrStatus);
  namespace hk = ncore::heuristics::kernels;
  const uint32_t arch = static_cast<uint32_t>((prop.major * 100) + prop.minor);
  const uint64_t peak = hk::detail::cudaPeakFp32Flops(
      arch, static_cast<uint32_t>(prop.multiProcessorCount),
      static_cast<uint32_t>(attrs.clockRate));
  const uint64_t bandwidth = hk::detail::theoreticalBandwidth(
      static_cast<uint32_t>(attrs.memoryClockRate),
      static_cast<uint32_t>(prop.memoryBusWidth));

  *status = {
      .err = novaSuccess,
      .message = nova_get_error_msg(novaSuccess, nullptr),
  };
  return {
      .isAvailable = true,
      .name = prop.name,
      .runtimeVersion = formatCudaVersion(runtimeVer),
      .driverVersion = formatCudaVersion(driverVer),
      .totalGlobalMem = formatMemory(prop.totalGlobalMem),
      .comCapability =
          std::to_string(prop.major) + "." + std::to_string(prop.minor),
      .multiProcessorCount = prop.multiProcessorCount,
      .warpSize = prop.warpSize,
      .maxThreadsPerBlock = prop.maxThreadsPerBlock,
      .maxThreadsPerMultiProcessor = prop.maxThreadsPerMultiProcessor,
      .maxBlocksPerMultiProcessor = prop.maxBlocksPerMultiProcessor,
      .major = prop.major,
      .minor = prop.minor,
      .clockRate = attrs.clockRate,
      .memoryClockRate = attrs.memoryClockRate,
      .memoryBusWidth = prop.memoryBusWidth,
      .sharedMemPerBlock = prop.sharedMemPerBlock,
      .sharedMemPerMultiprocessor = prop.sharedMemPerMultiprocessor,
      .sharedMemPerBlockOptin = prop.sharedMemPerBlockOptin,
      .reservedSharedMemPerBlock = prop.reservedSharedMemPerBlock,
      .regsPerMultiprocessor = prop.regsPerMultiprocessor,
      .maxGridSize = {prop.maxGridSize[0], prop.maxGridSize[1],
                      prop.maxGridSize[2]},
      .l2CacheSize = prop.l2CacheSize,
      .persistingL2CacheMaxSize = prop.persistingL2CacheMaxSize,
      .peakFp32Flops = peak,
      .memBandwidth = formatBandwidth(bandwidth),
  };
}

/// @brief Cached auxiliary attributes, indexed by ordinal.
DeviceInfoCache<cudaDetectedDeviceAttrs_t> attrsCache;

/// @brief Cached device properties, indexed by ordinal.
DeviceInfoCache<cudaDetectedDeviceProps_t> propsCache;

} // namespace

cudaDetectedDeviceAttrs_t
getCudaDeviceAttributes(int32_t device_id, novaStatus_t *status) noexcept {
  const auto cached = attrsCache.get(device_id);
  if (cached.has_value()) {
    *status = {
        .err = novaSuccess,
        .message = nova_get_error_msg(novaSuccess, nullptr),
    };
    return *cached;
  }
  novaStatus_t queryStatus{};
  const cudaDetectedDeviceAttrs_t attrs =
      queryCudaDeviceAttributes(device_id, &queryStatus);
  if (queryStatus.err == novaSuccess) {
    attrsCache.store(device_id, attrs);
  }
  *status = queryStatus;
  return attrs;
}

cudaDetectedDeviceAttrs_t
getCudaDeviceAttributes(novaStatus_t *status) noexcept {
  return getCudaDeviceAttributes(activeCudaDeviceId(), status);
}

cudaDetectedDeviceProps_t
getCudaDeviceProperties(int32_t device_id, novaStatus_t *status) noexcept {
  const auto cached = propsCache.get(device_id);
  if (cached.has_value()) {
    *status = {
        .err = novaSuccess,
        .message = nova_get_error_msg(novaSuccess, nullptr),
    };
    return *cached;
  }
  novaStatus_t queryStatus{};
  const cudaDetectedDeviceProps_t props =
      queryCudaDeviceProperties(device_id, &queryStatus);
  if (queryStatus.err == novaSuccess) {
    propsCache.store(device_id, props);
  }
  *status = queryStatus;
  return props;
}

cudaDetectedDeviceProps_t
getCudaDeviceProperties(novaStatus_t *status) noexcept {
  return getCudaDeviceProperties(activeCudaDeviceId(), status);
}

novaStatus_t printCudaDeviceInfo(int32_t device_id, bool verbose) {
  novaStatus_t status{};
  const cudaDetectedDeviceProps_t result =
      getCudaDeviceProperties(device_id, &status);
  if (status.err != novaSuccess) {
    return status;
  }

  if (verbose) {
    std::cout << NCORE_LOG_PREFIX NCORE_LOG_BOLD << " === CUDA Device "
              << device_id << " ===\n"
              << NCORE_LOG_RESET << NCORE_LOG_PREFIX
              << "   Name:                  " << NCORE_LOG_VALUE << result.name
              << "\n"
              << NCORE_LOG_RESET << NCORE_LOG_PREFIX
              << "   Compute Capability:    " << NCORE_LOG_VALUE
              << result.comCapability << "\n"
              << NCORE_LOG_RESET << NCORE_LOG_PREFIX
              << "   Total Global Memory:   " << NCORE_LOG_VALUE
              << result.totalGlobalMem << "\n"
              << NCORE_LOG_RESET << NCORE_LOG_PREFIX
              << "   Memory Bandwidth:      " << NCORE_LOG_VALUE
              << result.memBandwidth << "\n"
              << NCORE_LOG_RESET << NCORE_LOG_PREFIX
              << "   SMs:                   " << NCORE_LOG_VALUE
              << result.multiProcessorCount << "\n"
              << NCORE_LOG_RESET << NCORE_LOG_PREFIX
              << "   Warp Size:             " << NCORE_LOG_VALUE
              << result.warpSize << "\n"
              << NCORE_LOG_RESET << NCORE_LOG_PREFIX
              << "   Max Threads/Block:     " << NCORE_LOG_VALUE
              << result.maxThreadsPerBlock << "\n"
              << NCORE_LOG_RESET << NCORE_LOG_PREFIX
              << "   Max Threads/SM:        " << NCORE_LOG_VALUE
              << result.maxThreadsPerMultiProcessor << "\n"
              << NCORE_LOG_RESET << NCORE_LOG_PREFIX
              << "   Driver Version:        " << NCORE_LOG_VALUE
              << result.driverVersion << "\n"
              << NCORE_LOG_RESET << NCORE_LOG_PREFIX
              << "   Runtime Version:       " << NCORE_LOG_VALUE
              << result.runtimeVersion << "\n"
              << NCORE_LOG_RESET;
    return {
        .err = novaSuccess,
        .message = nova_get_error_msg(novaSuccess, nullptr),
    };
  }

  std::cout << NCORE_LOG_PREFIX << " [CUDA] Device " << device_id << " "
            << NCORE_LOG_VALUE NCORE_LOG_BOLD << result.name << NCORE_LOG_RESET
            << " | Compute " << NCORE_LOG_VALUE << result.comCapability
            << NCORE_LOG_RESET << " | " << NCORE_LOG_VALUE
            << result.totalGlobalMem << NCORE_LOG_RESET << " | "
            << NCORE_LOG_VALUE << result.multiProcessorCount << " SMs\n"
            << NCORE_LOG_RESET << NCORE_LOG_PREFIX << " [CUDA] Driver "
            << NCORE_LOG_VALUE << "v" << result.driverVersion << NCORE_LOG_RESET
            << " | Runtime " << NCORE_LOG_VALUE << "v" << result.runtimeVersion
            << "\n"
            << NCORE_LOG_RESET;
  return {
      .err = novaSuccess,
      .message = nova_get_error_msg(novaSuccess, nullptr),
  };
}

#else // !__has_include(<cuda_runtime_api.h>)

/// @brief Stub: CUDA runtime headers not available.
novaStatus_t printCudaDeviceInfo(int32_t, bool) {
  return {.err = novaBackendNotCompiled,
          .message = nova_get_error_msg(novaBackendNotCompiled, nullptr)};
}

/// @brief Stub: CUDA runtime headers not available.
cudaDetectedDeviceProps_t getCudaDeviceProperties(int32_t,
                                                  novaStatus_t *status) {
  status->err = novaBackendNotCompiled;
  status->message = nova_get_error_msg(novaBackendNotCompiled, nullptr);
  return {.isAvailable = false};
}

/// @brief Stub: CUDA runtime headers not available.
cudaDetectedDeviceProps_t getCudaDeviceProperties(novaStatus_t *status) {
  return getCudaDeviceProperties(0, status);
}

/// @brief Stub: CUDA runtime headers not available.
cudaDetectedDeviceAttrs_t getCudaDeviceAttributes(int32_t,
                                                  novaStatus_t *status) {
  status->err = novaBackendNotCompiled;
  status->message = nova_get_error_msg(novaBackendNotCompiled, nullptr);
  return {.clockRate = 0, .memoryClockRate = 0};
}

/// @brief Stub: CUDA runtime headers not available.
cudaDetectedDeviceAttrs_t getCudaDeviceAttributes(novaStatus_t *status) {
  return getCudaDeviceAttributes(0, status);
}

#endif
#endif /* NOVA_HAS_CUDA */

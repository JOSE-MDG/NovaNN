/**
 * @file DetectHipDeviceInfo.cpp
 * @brief HIP device property query and formatted output implementation.
 *
 * @details
 * Implements the property retrieval and printing API declared in
 * @ref DetectHipDeviceInfo.hpp. Queries name, GCN architecture, memory,
 * CUs, wavefront size, thread limits and driver/runtime versions for
 * the requested ordinal. Results are cached per ordinal by
 * @ref DeviceInfoCache, so inspecting device 1 never reuses device 0's
 * values.
 *
 * Compiled only behind @c NOVA_HAS_HIP and
 * @c __has_include(<hip/hip_runtime_api.h>). When HIP headers are
 * unavailable, stub functions returning error statuses are provided.
 *
 * A @c __HIP_PLATFORM_AMD__ macro is defined when neither AMD nor
 * NVIDIA platform macros are set, so clangd and clang-tidy can parse
 * the HIP headers correctly.
 *
 * @see DetectHipDeviceInfo.hpp  Type and function declarations.
 * @see DetectHipDevice.cpp      Device availability detection.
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

#ifdef NOVA_HAS_HIP
#if __has_include(<hip/hip_runtime_api.h>)
#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIP_PLATFORM_NVIDIA__)
#define __HIP_PLATFORM_AMD__ 1
#endif
#include <hip/hip_runtime_api.h>

#include "DetectHipDeviceInfo.hpp"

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
 * @brief Convert a HIP integer version to a "major.minor.patch" string.
 *
 * @details
 * HIP encodes versions as @c major * 10000000 + minor * 100000 +
 * patch.
 *
 * @param[in] version  The HIP integer version encoding.
 * @return A string in the format "major.minor.patch".
 */
std::string formatHipVersion(int version) {
  const int major = version / 10000000;
  const int minor = (version % 10000000) / 100000;
  const int patch = (version % 100000);
  return std::to_string(major) + "." + std::to_string(minor) + "." +
         std::to_string(patch);
}

/**
 * @brief Return the default ordinal for the convenience overloads.
 *
 * @return The detected default id, or zero when detection has not run.
 */
int32_t activeHipDeviceId() {
  const int32_t id = get_device_id();
  return id >= 0 ? id : 0;
}

/**
 * @brief Query the runtime for auxiliary attributes of one ordinal.
 *
 * @details
 * The resident-threads-per-CU field is documented as zero-returning by
 * @c hipGetDeviceProperties, so it is read through
 * @c hipDeviceGetAttribute. A failed query degrades the field to 0.
 *
 * @param[in]  device_id  Ordinal to query.
 * @param[out] status     Receives @c novaSuccess.
 * @return Attributes with zeros where unknown.
 */
hipDetectedDeviceAttrs_t queryHipDeviceAttributes(int32_t device_id,
                                                  novaStatus_t *status) {
  int maxThreadsPerMP = 0;
  if (hipDeviceGetAttribute(&maxThreadsPerMP,
                            hipDeviceAttributeMaxThreadsPerMultiProcessor,
                            device_id) != hipSuccess) {
    maxThreadsPerMP = 0;
  }
  *status = {
      .err = novaSuccess,
      .message = nova_get_error_msg(novaSuccess, nullptr),
  };
  return {.maxThreadsPerMultiProcessor = maxThreadsPerMP};
}

/**
 * @brief Query the runtime for properties of one ordinal.
 *
 * @details
 * Calls @c hipGetDeviceProperties, @c hipDriverGetVersion and
 * @c hipRuntimeGetVersion for @p device_id. No caching happens here;
 * the public accessor owns the per-ordinal cache.
 *
 * @param[in]  device_id  Ordinal to query.
 * @param[out] status     Receives @c novaSuccess on success.
 * @return Device properties; check @c isAvailable before using them.
 */
hipDetectedDeviceProps_t queryHipDeviceProperties(int32_t device_id,
                                                  novaStatus_t *status) {
  hipDeviceProp_t prop{};
  const hipError_t err = hipGetDeviceProperties(&prop, device_id);
  if (err != hipSuccess) {
    *status = {
        .err = (err == hipErrorInvalidValue) ? novaInvalidValue
                                             : novaDeviceNotAvailable,
        .message = hipGetErrorString(err),
    };
    return {.isAvailable = false};
  }

  int driverVer = 0;
  int runtimeVer = 0;
  const hipError_t driverErr = hipDriverGetVersion(&driverVer);
  if (driverErr != hipSuccess) {
    *status = {
        .err = (driverErr == hipErrorInvalidValue) ? novaInvalidValue
                                                   : novaDeviceNotAvailable,
        .message = hipGetErrorString(driverErr),
    };
    return {.isAvailable = false};
  }
  const hipError_t runtimeErr = hipRuntimeGetVersion(&runtimeVer);
  if (runtimeErr != hipSuccess) {
    *status = {
        .err = (runtimeErr == hipErrorInvalidValue) ? novaInvalidValue
                                                    : novaDeviceNotAvailable,
        .message = hipGetErrorString(runtimeErr),
    };
    return {.isAvailable = false};
  }

  novaStatus_t attrStatus{};
  const hipDetectedDeviceAttrs_t attrs =
      getHipDeviceAttributes(device_id, &attrStatus);
  // Prefer the property query; fall back to attributes where the runtime
  // documents zero returns.
  const int maxThreadsPerMP = (prop.maxThreadsPerMultiProcessor != 0)
                                  ? prop.maxThreadsPerMultiProcessor
                                  : attrs.maxThreadsPerMultiProcessor;

  namespace hk = ncore::heuristics::kernels;
  const uint64_t bandwidth = hk::detail::theoreticalBandwidth(
      static_cast<uint32_t>(prop.memoryClockRate),
      static_cast<uint32_t>(prop.memoryBusWidth));
  const uint64_t peak = hk::detail::hipPeakFp32Flops(
      prop.gcnArchName, static_cast<uint32_t>(prop.multiProcessorCount),
      static_cast<uint32_t>(prop.clockRate));

  *status = {
      .err = novaSuccess,
      .message = nova_get_error_msg(novaSuccess, nullptr),
  };
  return {
      .isAvailable = true,
      .name = prop.name,
      .runtimeVersion = formatHipVersion(runtimeVer),
      .driverVersion = formatHipVersion(driverVer),
      .totalGlobalMem = formatMemory(prop.totalGlobalMem),
      .gcnArchName = prop.gcnArchName,
      .multiProcessorCount = prop.multiProcessorCount,
      .warpSize = prop.warpSize,
      .maxThreadsPerBlock = prop.maxThreadsPerBlock,
      .maxThreadsPerMultiProcessor = maxThreadsPerMP,
      .maxBlocksPerMultiProcessor = prop.maxBlocksPerMultiProcessor,
      .major = prop.major,
      .minor = prop.minor,
      .clockRate = prop.clockRate,
      .memoryClockRate = prop.memoryClockRate,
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
DeviceInfoCache<hipDetectedDeviceAttrs_t> attrsCache;

/// @brief Cached device properties, indexed by ordinal.
DeviceInfoCache<hipDetectedDeviceProps_t> propsCache;

} // namespace

hipDetectedDeviceAttrs_t getHipDeviceAttributes(int32_t device_id,
                                                novaStatus_t *status) noexcept {
  const auto cached = attrsCache.get(device_id);
  if (cached.has_value()) {
    *status = {
        .err = novaSuccess,
        .message = nova_get_error_msg(novaSuccess, nullptr),
    };
    return *cached;
  }
  novaStatus_t queryStatus{};
  const hipDetectedDeviceAttrs_t attrs =
      queryHipDeviceAttributes(device_id, &queryStatus);
  if (queryStatus.err == novaSuccess) {
    attrsCache.store(device_id, attrs);
  }
  *status = queryStatus;
  return attrs;
}

hipDetectedDeviceAttrs_t getHipDeviceAttributes(novaStatus_t *status) noexcept {
  return getHipDeviceAttributes(activeHipDeviceId(), status);
}

hipDetectedDeviceProps_t getHipDeviceProperties(int32_t device_id,
                                                novaStatus_t *status) noexcept {
  const auto cached = propsCache.get(device_id);
  if (cached.has_value()) {
    *status = {
        .err = novaSuccess,
        .message = nova_get_error_msg(novaSuccess, nullptr),
    };
    return *cached;
  }
  novaStatus_t queryStatus{};
  const hipDetectedDeviceProps_t props =
      queryHipDeviceProperties(device_id, &queryStatus);
  if (queryStatus.err == novaSuccess) {
    propsCache.store(device_id, props);
  }
  *status = queryStatus;
  return props;
}

hipDetectedDeviceProps_t getHipDeviceProperties(novaStatus_t *status) noexcept {
  return getHipDeviceProperties(activeHipDeviceId(), status);
}

novaStatus_t printHipDeviceInfo(int32_t device_id, bool verbose) {
  novaStatus_t status{};
  const hipDetectedDeviceProps_t result =
      getHipDeviceProperties(device_id, &status);
  if (status.err != novaSuccess) {
    return status;
  }

  if (verbose) {
    std::cout << NCORE_LOG_PREFIX NCORE_LOG_BOLD << " === HIP Device "
              << device_id << " ===\n"
              << NCORE_LOG_RESET << NCORE_LOG_PREFIX
              << "   Name:                  " << NCORE_LOG_VALUE << result.name
              << "\n"
              << NCORE_LOG_RESET << NCORE_LOG_PREFIX
              << "   GCN Architecture:      " << NCORE_LOG_VALUE
              << result.gcnArchName << "\n"
              << NCORE_LOG_RESET << NCORE_LOG_PREFIX
              << "   Total Global Memory:   " << NCORE_LOG_VALUE
              << result.totalGlobalMem << "\n"
              << NCORE_LOG_RESET << NCORE_LOG_PREFIX
              << "   Memory Bandwidth:      " << NCORE_LOG_VALUE
              << result.memBandwidth << "\n"
              << NCORE_LOG_RESET << NCORE_LOG_PREFIX
              << "   CUs:                   " << NCORE_LOG_VALUE
              << result.multiProcessorCount << "\n"
              << NCORE_LOG_RESET << NCORE_LOG_PREFIX
              << "   Warp Size:             " << NCORE_LOG_VALUE
              << result.warpSize << "\n"
              << NCORE_LOG_RESET << NCORE_LOG_PREFIX
              << "   Max Threads/Block:     " << NCORE_LOG_VALUE
              << result.maxThreadsPerBlock << "\n"
              << NCORE_LOG_RESET << NCORE_LOG_PREFIX
              << "   Max Threads/CU:        " << NCORE_LOG_VALUE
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

  std::cout << NCORE_LOG_PREFIX << " [HIP] Device " << device_id << " "
            << NCORE_LOG_VALUE NCORE_LOG_BOLD << result.name << NCORE_LOG_RESET
            << " | Arch " << NCORE_LOG_VALUE << result.gcnArchName
            << NCORE_LOG_RESET << " | " << NCORE_LOG_VALUE
            << result.totalGlobalMem << NCORE_LOG_RESET << " | "
            << NCORE_LOG_VALUE << result.multiProcessorCount << " CUs\n"
            << NCORE_LOG_RESET << NCORE_LOG_PREFIX << " [HIP] Driver "
            << NCORE_LOG_VALUE << "v" << result.driverVersion << NCORE_LOG_RESET
            << " | Runtime " << NCORE_LOG_VALUE << "v" << result.runtimeVersion
            << "\n"
            << NCORE_LOG_RESET;
  return {
      .err = novaSuccess,
      .message = nova_get_error_msg(novaSuccess, nullptr),
  };
}

#else // !__has_include(<hip/hip_runtime_api.h>)

/// @brief Stub: HIP runtime headers not available.
novaStatus_t printHipDeviceInfo(int32_t, bool) {
  return {.err = novaBackendNotCompiled,
          .message = nova_get_error_msg(novaBackendNotCompiled, nullptr)};
}

/// @brief Stub: HIP runtime headers not available.
hipDetectedDeviceProps_t getHipDeviceProperties(int32_t, novaStatus_t *status) {
  status->err = novaBackendNotCompiled;
  status->message = nova_get_error_msg(novaBackendNotCompiled, nullptr);
  return {.isAvailable = false};
}

/// @brief Stub: HIP runtime headers not available.
hipDetectedDeviceProps_t getHipDeviceProperties(novaStatus_t *status) {
  return getHipDeviceProperties(0, status);
}

/// @brief Stub: HIP runtime headers not available.
hipDetectedDeviceAttrs_t getHipDeviceAttributes(int32_t, novaStatus_t *status) {
  status->err = novaBackendNotCompiled;
  status->message = nova_get_error_msg(novaBackendNotCompiled, nullptr);
  return {.maxThreadsPerMultiProcessor = 0};
}

/// @brief Stub: HIP runtime headers not available.
hipDetectedDeviceAttrs_t getHipDeviceAttributes(novaStatus_t *status) {
  return getHipDeviceAttributes(0, status);
}

#endif
#endif /* NOVA_HAS_HIP */

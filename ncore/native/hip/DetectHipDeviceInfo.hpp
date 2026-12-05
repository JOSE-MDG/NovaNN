/**
 * @file DetectHipDeviceInfo.hpp
 * @brief HIP device property queries and formatted output.
 *
 * @details
 * Declares the @ref hipDetectedDeviceProps_t struct that carries the
 * properties of one HIP device, plus the queries that resolve a
 * property by ordinal. An overload without an ordinal uses the process
 * default device. Results are cached per ordinal, so inspecting a
 * second device returns its own values.
 *
 * @see DetectHipDeviceInfo.cpp  Implementation of property queries.
 * @see DetectHipDevice.hpp      Device availability detection.
 * @see device.c                  Core device layer that calls these.
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <ncore/core/status.h>
#include <string>

/**
 * @struct hipDetectedDeviceProps_t
 * @brief Properties of one HIP device.
 *
 * @details
 * Populated by @ref getHipDeviceProperties and cached per ordinal. The
 * @ref isAvailable member indicates whether the struct contains valid
 * data; all other fields are undefined when @ref isAvailable is @c false.
 *
 * Provides an @c explicit operator bool() for convenient
 * availability checking:
 *
 * @code{.cpp}
 * hipDetectedDeviceProps_t props = getHipDeviceProperties(0, &status);
 * if (props) {
 *     std::cout << props.name << "\n";
 * }
 * @endcode
 */
struct hipDetectedDeviceProps_t {
  bool isAvailable;           ///< @c true if the device was detected.
  std::string name;           ///< Device name (e.g., "AMD Radeon RX 7900 XTX").
  std::string runtimeVersion; ///< HIP runtime version (e.g., "6.4.54321").
  std::string driverVersion;  ///< HIP driver version (e.g., "6.4.54321").
  std::string
      totalGlobalMem; ///< Total device memory (formatted, e.g., "24.0 GiB").
  std::string gcnArchName;         ///< GCN architecture name (e.g., "gfx1100").
  int multiProcessorCount;         ///< Number of compute units (CUs).
  int warpSize;                    ///< Wavefront size in threads.
  int maxThreadsPerBlock;          ///< Maximum threads per block.
  int maxThreadsPerMultiProcessor; ///< Maximum threads per CU.
  int maxBlocksPerMultiProcessor;  ///< Maximum resident blocks per CU.
  int major;                       ///< Reported major version.
  int minor;                       ///< Reported minor version.
  int clockRate;                   ///< CU clock in kHz.
  int memoryClockRate;             ///< DRAM clock in kHz.
  int memoryBusWidth;              ///< DRAM bus width in bits.
  size_t sharedMemPerBlock;        ///< Shared memory per block, bytes.
  size_t sharedMemPerMultiprocessor; ///< Shared memory per CU, bytes.
  size_t sharedMemPerBlockOptin;     ///< Opt-in dynamic shared memory, bytes.
  size_t reservedSharedMemPerBlock;  ///< Driver-reserved shared memory, bytes.
  int regsPerMultiprocessor;         ///< 32-bit registers per CU.
  std::array<int, 3> maxGridSize;    ///< Max grid extent per axis.
  int l2CacheSize;                   ///< L2 capacity, bytes.
  int persistingL2CacheMaxSize;      ///< Max L2 persisting lines, bytes.
  uint64_t peakFp32Flops;            ///< FP32 peak, flop/s (0 when unknown).
  std::string memBandwidth;          ///< Theoretical bandwidth, formatted.
  explicit operator bool() const noexcept { return isAvailable; }
};

/**
 * @struct hipDetectedDeviceAttrs_t
 * @brief Auxiliary device attributes working around @c hipGetDeviceProperties gaps.
 *
 * @details
 * Carries fields the property query documents as zero-returning, queried
 * via @c hipDeviceGetAttribute instead. Cached per ordinal. Each field
 * degrades to 0 (unknown) on query failure without failing detection.
 * Clock figures are absent here: @c hipDeviceProp_t still reports them.
 */
struct hipDetectedDeviceAttrs_t {
  int maxThreadsPerMultiProcessor; ///< Resident threads per CU (0 when unknown).
};

/**
 * @brief Retrieve auxiliary device attributes for one ordinal.
 *
 * @details
 * Failed queries degrade the field to 0, so the status is always
 * success. Results are cached per ordinal.
 *
 * @param[in]  device_id  Ordinal to query.
 * @param[out] status     Receives @c novaSuccess.
 * @return Cached attributes (zeros where unknown).
 */
hipDetectedDeviceAttrs_t getHipDeviceAttributes(int32_t device_id,
                                                novaStatus_t *status) noexcept;

/**
 * @brief Retrieve auxiliary attributes for the default device.
 *
 * @param[out] status  Receives @c novaSuccess.
 * @return Cached attributes for the default detected ordinal.
 */
hipDetectedDeviceAttrs_t getHipDeviceAttributes(novaStatus_t *status) noexcept;

/**
 * @brief Retrieve the properties of one HIP device.
 *
 * @details
 * Results are cached per ordinal. A failed query leaves
 * @ref hipDetectedDeviceProps_t::isAvailable unset and reports the
 * error through @p status.
 *
 * @param[in]  device_id  Ordinal to query.
 * @param[out] status     Receives @c novaSuccess on success.
 * @return Cached device properties. Check @c isAvailable for validity.
 *
 * @see printHipDeviceInfo()  Prints the properties to stdout.
 */
hipDetectedDeviceProps_t getHipDeviceProperties(int32_t device_id,
                                                novaStatus_t *status) noexcept;

/**
 * @brief Retrieve the properties of the default HIP device.
 *
 * @param[out] status  Receives @c novaSuccess on success.
 * @return Cached device properties for the default detected ordinal.
 */
hipDetectedDeviceProps_t getHipDeviceProperties(novaStatus_t *status) noexcept;

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Print HIP properties for one ordinal to stdout.
 *
 * @details
 * With @p verbose @c false a concise summary is printed. With @p verbose
 * @c true the full property block is printed. The title carries the
 * requested ordinal so inspecting device 1 is unambiguous.
 *
 * @param[in] device_id  Ordinal to inspect.
 * @param[in] verbose    If @c true, print the full property block.
 * @return @ref novaStatus_t with the result of the query.
 *
 * @see getHipDeviceProperties()  Returns the raw property struct.
 * @see print_device_info()  Core device layer wrapper.
 */
novaStatus_t printHipDeviceInfo(int32_t device_id, bool verbose);

#ifdef __cplusplus
}
#endif

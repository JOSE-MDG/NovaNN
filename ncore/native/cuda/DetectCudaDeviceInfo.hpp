/**
 * @file DetectCudaDeviceInfo.hpp
 * @brief CUDA device property queries and formatted output.
 *
 * @details
 * Declares the @ref cudaDetectedDeviceProps_t struct that carries the
 * properties of one CUDA device, plus the queries that resolve a
 * property by ordinal. An overload without an ordinal uses the process
 * default device. Results are cached per ordinal, so inspecting a
 * second device returns its own values.
 *
 * @see DetectCudaDeviceInfo.cpp  Implementation of property queries.
 * @see DetectCudaDevice.hpp      Device availability detection.
 * @see device.c                  Core device layer that calls these.
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <ncore/core/status.h>
#include <string>

/**
 * @struct cudaDetectedDeviceProps_t
 * @brief Properties of one CUDA device.
 *
 * @details
 * Populated by @ref getCudaDeviceProperties and cached per ordinal. The
 * @ref isAvailable member indicates whether the struct contains valid
 * data; all other fields are undefined when @ref isAvailable is @c false.
 *
 * Provides an @c explicit operator bool() for convenient
 * availability checking:
 *
 * @code{.cpp}
 * cudaDetectedDeviceProps_t props = getCudaDeviceProperties(0, &status);
 * if (props) {
 *     std::cout << props.name << "\n";
 * }
 * @endcode
 */
struct cudaDetectedDeviceProps_t {
  bool isAvailable; ///< @c true if the device was detected.
  std::string name; ///< Device name (e.g., "NVIDIA GeForce RTX 5070").
  std::string runtimeVersion; ///< CUDA runtime version (e.g., "12.8").
  std::string driverVersion;  ///< CUDA driver version (e.g., "12.8").
  std::string
      totalGlobalMem; ///< Total device memory (formatted, e.g., "12.0 GiB").
  std::string comCapability; ///< Compute capability (e.g., "12.0").
  int multiProcessorCount;   ///< Number of streaming multiprocessors (SMs).
  int warpSize;              ///< Warp size in threads.
  int maxThreadsPerBlock;    ///< Maximum threads per block.
  int maxThreadsPerMultiProcessor;   ///< Maximum threads per SM.
  int maxBlocksPerMultiProcessor;    ///< Maximum resident blocks per SM.
  int major;                         ///< Compute capability major.
  int minor;                         ///< Compute capability minor.
  int clockRate;                     ///< SM clock in kHz.
  int memoryClockRate;               ///< DRAM clock in kHz.
  int memoryBusWidth;                ///< DRAM bus width in bits.
  size_t sharedMemPerBlock;          ///< Shared memory per block, bytes.
  size_t sharedMemPerMultiprocessor; ///< Shared memory per SM, bytes.
  size_t sharedMemPerBlockOptin;     ///< Opt-in dynamic shared memory, bytes.
  size_t reservedSharedMemPerBlock;  ///< Driver-reserved shared memory, bytes.
  int regsPerMultiprocessor;         ///< 32-bit registers per SM.
  std::array<int, 3> maxGridSize;    ///< Max grid extent per axis.
  int l2CacheSize;                   ///< L2 capacity, bytes.
  int persistingL2CacheMaxSize;      ///< Max L2 persisting lines, bytes.
  uint64_t peakFp32Flops;   ///< FP32 FMA peak, flop/s (0 when unknown).
  std::string memBandwidth; ///< Theoretical bandwidth, formatted.
  explicit operator bool() const noexcept { return isAvailable; }
};

/**
 * @struct cudaDetectedDeviceAttrs_t
 * @brief Auxiliary device attributes absent from @c cudaDeviceProp.
 *
 * @details
 * Carries the clock figures that current toolkits no longer report
 * through @c cudaGetDeviceProperties, queried via
 * @c cudaDeviceGetAttribute instead. Cached per ordinal. Each field
 * degrades to 0 (unknown) on query failure without failing detection:
 * attributes are auxiliary by contract.
 */
struct cudaDetectedDeviceAttrs_t {
  int clockRate;       ///< SM peak clock in kHz (0 when unknown).
  int memoryClockRate; ///< DRAM peak clock in kHz (0 when unknown).
};

/**
 * @brief Retrieve auxiliary device attributes for one ordinal.
 *
 * @details
 * Failed queries degrade individual fields to 0, so the status is
 * always success. Results are cached per ordinal; a device switch does
 * not make a later call return another device's attributes.
 *
 * @param[in]  device_id  Ordinal to query.
 * @param[out] status     Receives @c novaSuccess.
 * @return Cached attributes (zeros where unknown).
 */
cudaDetectedDeviceAttrs_t
getCudaDeviceAttributes(int32_t device_id, novaStatus_t *status) noexcept;

/**
 * @brief Retrieve auxiliary attributes for the default device.
 *
 * @param[out] status  Receives @c novaSuccess.
 * @return Cached attributes for the default detected ordinal.
 */
cudaDetectedDeviceAttrs_t
getCudaDeviceAttributes(novaStatus_t *status) noexcept;

/**
 * @brief Retrieve the properties of one CUDA device.
 *
 * @details
 * Results are cached per ordinal. A failed query leaves
 * @ref cudaDetectedDeviceProps_t::isAvailable unset and reports the
 * error through @p status.
 *
 * @param[in]  device_id  Ordinal to query.
 * @param[out] status     Receives @c novaSuccess on success.
 * @return Cached device properties. Check @c isAvailable for validity.
 *
 * @see printCudaDeviceInfo()  Prints the properties to stdout.
 */
cudaDetectedDeviceProps_t
getCudaDeviceProperties(int32_t device_id, novaStatus_t *status) noexcept;

/**
 * @brief Retrieve the properties of the default CUDA device.
 *
 * @param[out] status  Receives @c novaSuccess on success.
 * @return Cached device properties for the default detected ordinal.
 */
cudaDetectedDeviceProps_t
getCudaDeviceProperties(novaStatus_t *status) noexcept;

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Print CUDA properties for one ordinal to stdout.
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
 * @see getCudaDeviceProperties()  Returns the raw property struct.
 * @see print_device_info()  Core device layer wrapper.
 */
novaStatus_t printCudaDeviceInfo(int32_t device_id, bool verbose);

#ifdef __cplusplus
}
#endif

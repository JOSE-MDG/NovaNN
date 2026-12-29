/**
 * @file Caps.hpp
 * @brief Stub device caps and kernel attrs for the launch-heuristics suites.
 */

#pragma once

#include <cstdint>

#include <ncore/headeronly/heuristics/kernels/launch_config.hh>

namespace hk = ncore::heuristics::kernels;

namespace tests::heuristics {

/// @brief Caps fixture mirroring a small 8-SM device.
inline hk::DeviceCaps testCaps() {
  return hk::DeviceCaps{
      .warpSize = 32U,
      .maxThreadsPerBlockDevice = 1024U,
      .maxThreadsPerSM = 2048U,
      .maxBlocksPerSM = 32U,
      .smCount = 8U,
      .smemPerBlock = 49152U,
      .smemPerSM = 166912U,
      .regsPerSM = 65536U,
      .regsAllocGranularity = 8U,
      .maxGridX = 2147483647U,
      .maxGridY = 65535U,
      .maxGridZ = 65535U,
      .archVersion = 90U,
      .memBandwidthBytesPerSec = 900000000000ULL,
      .peakFlops = 100000000000000ULL,
  };
}

/// @brief Kernel attrs fixture. @p regs sets the per-thread register use.
inline hk::KernelAttrs testKernel(uint32_t regs = 16U) {
  return hk::KernelAttrs{
      .regsPerThread = regs,
      .maxThreadsPerBlockKernel = 1024U,
  };
}

/// @brief Builds one fp32 GEMM tuning row for the stub architecture.
inline hk::GemmTuningEntry
makeFp32TuningEntry(uint64_t mBucket, uint64_t nBucket, uint64_t kBucket,
                    uint32_t tileM, uint32_t tileN, uint32_t tileK,
                    uint8_t stages, uint32_t numSplits) {
  return hk::GemmTuningEntry{
      .mBucket = mBucket,
      .nBucket = nBucket,
      .kBucket = kBucket,
      .dtypeTag =
          hk::detail::foldDtypeTag(static_cast<uint64_t>(DTypeTag::Float32),
                                   static_cast<uint64_t>(DTypeTag::Float32)),
      .archTag = 90U,
      .tileM = tileM,
      .tileN = tileN,
      .tileK = tileK,
      .stages = stages,
      .numSplits = numSplits,
  };
}

} // namespace tests::heuristics

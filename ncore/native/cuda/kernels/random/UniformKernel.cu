/**
 * @file UniformKernel.cu
 * @brief CUDA kernels filling device memory with uniform Philox samples.
 *
 * @details
 * The kernels draw Philox4x32-10 blocks from the stream key and counter
 * owned by the caller and map them directly to the destination dtype in
 * one pass. Contiguous destinations use vector stores when the start of
 * each full block is aligned; strided destinations decode collapsed
 * row-major logical indices into byte offsets.
 */

#include <array>
#include <cstddef>
#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <ncore/core/device.h>
#include <ncore/core/dtype.h>
#include <ncore/core/status.h>
#include <ncore/headeronly/dtypes/bfloat16.hh>
#include <ncore/headeronly/dtypes/fp8_e4m3fn.hh>
#include <ncore/headeronly/dtypes/fp8_e5m2.hh>
#include <ncore/headeronly/dtypes/half.hh>
#include <ncore/headeronly/heuristics/kernels/launch_config.hh>
#include <ncore/headeronly/macros.h>
#include <ncore/headeronly/rand/uniform_math.h>
#include <ncore/native/kernels/random/uniform.h>
#include <ncore/rand/philox.h>

#include "DetectCudaDeviceInfo.hpp"
#include "UniformKernel.h"

namespace hk = ncore::heuristics::kernels;
namespace dd = ncore::dtypes::detail;

namespace {

constexpr size_t kU32PerBlock = 4U;
constexpr size_t kU64PerBlock = 2U;

/// @brief Query and cache compiled attributes of one concrete kernel.
inline hk::KernelAttrs queryKernelAttrs(const void *func) {
  hk::KernelAttrs attrs{};
  cudaFuncAttributes query{};
  if (cudaFuncGetAttributes(&query, func) == cudaSuccess) {
    attrs.regsPerThread = static_cast<uint32_t>(query.numRegs);
    attrs.staticSmemBytes = query.sharedSizeBytes;
    attrs.maxThreadsPerBlockKernel =
        static_cast<uint32_t>(query.maxThreadsPerBlock);
  }
  return attrs;
}

/// @brief Per-device attributes keyed by concrete function pointer.
template <typename Kernel> hk::KernelAttrs kernelAttrs(Kernel *func) {
  constexpr int kCachedDevices = 8;
  const void *fn = reinterpret_cast<const void *>(func);
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0) {
    device = 0;
  }
  if (device >= kCachedDevices) {
    return queryKernelAttrs(fn);
  }
  struct Entry {
    const void *func = nullptr;
    hk::KernelAttrs attrs{};
  };
  struct DeviceCache {
    std::array<Entry, 64> entries{};
    size_t count = 0U;
  };
  thread_local std::array<DeviceCache, kCachedDevices> caches{};
  DeviceCache &cache = caches[static_cast<size_t>(device)];
  for (size_t i = 0U; i < cache.count; ++i) {
    if (cache.entries[i].func == fn) {
      return cache.entries[i].attrs;
    }
  }
  const hk::KernelAttrs attrs = queryKernelAttrs(fn);
  if (cache.count < cache.entries.size()) {
    cache.entries[cache.count] = Entry{.func = fn, .attrs = attrs};
    cache.count += 1U;
  }
  return attrs;
}

/// @brief Map the pending launch error into status and reset it.
inline novaStatus_t checkLaunch() {
  if (cudaGetLastError() != cudaSuccess) {
    return {
        .err = novaKernelLaunchError,
        .message = nova_get_error_msg(novaKernelLaunchError, nullptr),
    };
  }
  return novaStatus_t{
      .err = novaSuccess,
      .message = nova_get_error_msg(novaSuccess, nullptr),
  };
}

/// @brief Resolve launch geometry for a uniform fill of @p blocks.
novaStatus_t uniformGeometry(uint64_t blocks, uint32_t blockBytes,
                             uint32_t outAlignBytes, bool strided,
                             hk::KernelAttrs attrs, dim3 *threads, dim3 *grid) {
  novaStatus_t st{};
  auto props = getCudaDeviceProperties(&st);
  if (st.err != novaSuccess) {
    return st;
  }
  hk::ElementWiseParams hp{};
  hp.device = hk::capsFromDetected(props);
  hp.numElements = blocks;
  hp.inputItemSize = 0U;
  hp.outputItemSize = blockBytes;
  hp.inputAlignBytes = 0U;
  hp.outputAlignBytes = outAlignBytes;
  hp.packedElemsPerUnit = 1U;
  hp.inputContiguous = false;
  hp.outputContiguous = !strided;
  hp.numInputs = 0U;
  hp.arithmeticIntensity = 0.0F;
  hp.reuseAfter = false;
  hp.kernel = attrs;
  thread_local hk::FullConfigCache cache;
  const hk::LaunchConfig cfg = hk::resolveLaunchConfig(hp, &cache);
  threads->x = cfg.threads.x;
  threads->y = cfg.threads.y;
  threads->z = cfg.threads.z;
  grid->x = cfg.blocks.x;
  grid->y = cfg.blocks.y;
  grid->z = cfg.blocks.z;
  return st;
}

/// @brief Store one byte string from a bit pattern.
__device__ __forceinline__ void storeBits(unsigned char *dst, uint64_t bits,
                                          size_t bytes) {
#pragma unroll
  for (size_t i = 0; i < 8U; ++i) {
    if (i < bytes) {
      dst[i] = static_cast<unsigned char>(bits >> (8U * i));
    }
  }
}

/// @brief Float32 uniform mapping.
struct UniformF32Op {
  static constexpr size_t kItemBytes = 4U;
  static constexpr uint32_t kPerBlock = 4U;

  __device__ __forceinline__ static uint32_t
  mapBits(uint32_t raw, const UniformRangeU32 &range) {
    const float value = fmaf(uniform_unit_f32(raw), range.span, range.base);
    return dd::fp32_to_bits(value);
  }

  __device__ __forceinline__ static void
  storeScalar(unsigned char *dst, uint32_t raw, const UniformRangeU32 &range) {
    storeBits(dst, static_cast<uint64_t>(mapBits(raw, range)), kItemBytes);
  }

#ifdef _GNUC_CLANG_
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wcast-align"
#endif
  __device__ __forceinline__ static void
  storeFull(unsigned char *dst, const uint32_t lanes[4],
            const UniformRangeU32 &range) {
    const uint4 packed =
        make_uint4(mapBits(lanes[0], range), mapBits(lanes[1], range),
                   mapBits(lanes[2], range), mapBits(lanes[3], range));
    *reinterpret_cast<uint4 *>(dst) = packed;
  }

  __device__ __forceinline__ static void
  storeBlock(unsigned char *dst, const uint32_t lanes[4],
             const UniformRangeU32 &range, uint32_t count) {
    if (count == 4U && (reinterpret_cast<uintptr_t>(dst) % 16U) == 0U) {
      storeFull(dst, lanes, range);
      return;
    }
    for (uint32_t lane = 0; lane < count; ++lane) {
      storeScalar(dst + (static_cast<size_t>(lane) * kItemBytes), lanes[lane],
                  range);
    }
  }
#ifdef _GNUC_CLANG_
#pragma GCC diagnostic pop
#endif
};

/// @brief Clamped reduced-precision sample shared by the GPU ops.
__device__ __forceinline__ float
uniformClampedSample(uint32_t raw, const UniformRangeU32 &range) {
  return uniform_clamped_sample_f32(raw, &range);
}

/// @brief Float16 uniform mapping.
struct UniformF16Op {
  static constexpr size_t kItemBytes = 2U;
  static constexpr uint32_t kPerBlock = 4U;

  __device__ __forceinline__ static uint32_t
  mapBits(uint32_t raw, const UniformRangeU32 &range) {
    const float value = uniformClampedSample(raw, range);
    return static_cast<uint32_t>(__half_as_ushort(__float2half_rn(value)));
  }

  __device__ __forceinline__ static void
  storeScalar(unsigned char *dst, uint32_t raw, const UniformRangeU32 &range) {
    storeBits(dst, static_cast<uint64_t>(mapBits(raw, range)), kItemBytes);
  }

#ifdef _GNUC_CLANG_
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wcast-align"
#endif
  __device__ __forceinline__ static void
  storeFull(unsigned char *dst, const uint32_t lanes[4],
            const UniformRangeU32 &range) {
    const uint32_t lo =
        mapBits(lanes[0], range) | (mapBits(lanes[1], range) << 16U);
    const uint32_t hi =
        mapBits(lanes[2], range) | (mapBits(lanes[3], range) << 16U);
    const uint2 packed = make_uint2(lo, hi);
    *reinterpret_cast<uint2 *>(dst) = packed;
  }

  __device__ __forceinline__ static void
  storeBlock(unsigned char *dst, const uint32_t lanes[4],
             const UniformRangeU32 &range, uint32_t count) {
    if (count == 4U && (reinterpret_cast<uintptr_t>(dst) % 8U) == 0U) {
      storeFull(dst, lanes, range);
      return;
    }
    for (uint32_t lane = 0; lane < count; ++lane) {
      storeScalar(dst + (static_cast<size_t>(lane) * kItemBytes), lanes[lane],
                  range);
    }
  }
#ifdef _GNUC_CLANG_
#pragma GCC diagnostic pop
#endif
};

/// @brief BFloat16 uniform mapping.
struct UniformBF16Op {
  static constexpr size_t kItemBytes = 2U;
  static constexpr uint32_t kPerBlock = 4U;

  __device__ __forceinline__ static uint32_t
  mapBits(uint32_t raw, const UniformRangeU32 &range) {
    const float value = uniformClampedSample(raw, range);
    return static_cast<uint32_t>(dd::round_to_nearest_even(value));
  }

  __device__ __forceinline__ static void
  storeScalar(unsigned char *dst, uint32_t raw, const UniformRangeU32 &range) {
    storeBits(dst, static_cast<uint64_t>(mapBits(raw, range)), kItemBytes);
  }

#ifdef _GNUC_CLANG_
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wcast-align"
#endif
  __device__ __forceinline__ static void
  storeFull(unsigned char *dst, const uint32_t lanes[4],
            const UniformRangeU32 &range) {
    const uint32_t lo =
        mapBits(lanes[0], range) | (mapBits(lanes[1], range) << 16U);
    const uint32_t hi =
        mapBits(lanes[2], range) | (mapBits(lanes[3], range) << 16U);
    const uint2 packed = make_uint2(lo, hi);
    *reinterpret_cast<uint2 *>(dst) = packed;
  }

  __device__ __forceinline__ static void
  storeBlock(unsigned char *dst, const uint32_t lanes[4],
             const UniformRangeU32 &range, uint32_t count) {
    if (count == 4U && (reinterpret_cast<uintptr_t>(dst) % 8U) == 0U) {
      storeFull(dst, lanes, range);
      return;
    }
    for (uint32_t lane = 0; lane < count; ++lane) {
      storeScalar(dst + (static_cast<size_t>(lane) * kItemBytes), lanes[lane],
                  range);
    }
  }
#ifdef _GNUC_CLANG_
#pragma GCC diagnostic pop
#endif
};

/// @brief Pack two floats as FP8 E4M3FN with native PTX when available.
__device__ __forceinline__ uint16_t uniformCvtE4M3x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  uint16_t packed = 0U;
  asm("{cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;}\n"
      : "=h"(packed)
      : "f"(lo), "f"(hi));
  return packed;
#else
  return static_cast<uint16_t>(
      static_cast<uint16_t>(dd::fp8e4m3fn_from_fp32_value(lo)) |
      static_cast<uint16_t>(
          static_cast<uint16_t>(dd::fp8e4m3fn_from_fp32_value(hi)) << 8U));
#endif
}

/// @brief Pack two floats as FP8 E5M2 with native PTX when available.
__device__ __forceinline__ uint16_t uniformCvtE5M2x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  uint16_t packed = 0U;
  asm("{cvt.rn.satfinite.e5m2x2.f32 %0, %2, %1;}\n"
      : "=h"(packed)
      : "f"(lo), "f"(hi));
  return packed;
#else
  return static_cast<uint16_t>(
      static_cast<uint16_t>(dd::fp8e5m2_from_fp32_value(lo)) |
      static_cast<uint16_t>(
          static_cast<uint16_t>(dd::fp8e5m2_from_fp32_value(hi)) << 8U));
#endif
}

/// @brief Float8 E4M3FN uniform mapping.
template <bool kHardware> struct UniformFP8E4M3Op {
  static constexpr size_t kItemBytes = 1U;
  static constexpr uint32_t kPerBlock = 4U;

  __device__ __forceinline__ static uint32_t
  mapBits(uint32_t raw, const UniformRangeU32 &range) {
    return static_cast<uint32_t>(
        dd::fp8e4m3fn_from_fp32_value(uniformClampedSample(raw, range)));
  }

  __device__ __forceinline__ static void
  storeScalar(unsigned char *dst, uint32_t raw, const UniformRangeU32 &range) {
    storeBits(dst, static_cast<uint64_t>(mapBits(raw, range)), kItemBytes);
  }

  __device__ __forceinline__ static uint32_t
  packFour(const uint32_t lanes[4], const UniformRangeU32 &range) {
    if constexpr (kHardware) {
      const uint16_t lo =
          uniformCvtE4M3x2(uniformClampedSample(lanes[0], range),
                           uniformClampedSample(lanes[1], range));
      const uint16_t hi =
          uniformCvtE4M3x2(uniformClampedSample(lanes[2], range),
                           uniformClampedSample(lanes[3], range));
      return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16U);
    }
    return mapBits(lanes[0], range) | (mapBits(lanes[1], range) << 8U) |
           (mapBits(lanes[2], range) << 16U) |
           (mapBits(lanes[3], range) << 24U);
  }

#ifdef _GNUC_CLANG_
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wcast-align"
#endif
  __device__ __forceinline__ static void
  storeFull(unsigned char *dst, const uint32_t lanes[4],
            const UniformRangeU32 &range) {
    *reinterpret_cast<uint32_t *>(dst) = packFour(lanes, range);
  }

  __device__ __forceinline__ static void
  storeBlock(unsigned char *dst, const uint32_t lanes[4],
             const UniformRangeU32 &range, uint32_t count) {
    if (count == 4U && (reinterpret_cast<uintptr_t>(dst) % 4U) == 0U) {
      storeFull(dst, lanes, range);
      return;
    }
    for (uint32_t lane = 0; lane < count; ++lane) {
      storeScalar(dst + (static_cast<size_t>(lane) * kItemBytes), lanes[lane],
                  range);
    }
  }
#ifdef _GNUC_CLANG_
#pragma GCC diagnostic pop
#endif
};

/// @brief Float8 E5M2 uniform mapping.
template <bool kHardware> struct UniformFP8E5M2Op {
  static constexpr size_t kItemBytes = 1U;
  static constexpr uint32_t kPerBlock = 4U;

  __device__ __forceinline__ static uint32_t
  mapBits(uint32_t raw, const UniformRangeU32 &range) {
    return static_cast<uint32_t>(
        dd::fp8e5m2_from_fp32_value(uniformClampedSample(raw, range)));
  }

  __device__ __forceinline__ static void
  storeScalar(unsigned char *dst, uint32_t raw, const UniformRangeU32 &range) {
    storeBits(dst, static_cast<uint64_t>(mapBits(raw, range)), kItemBytes);
  }

  __device__ __forceinline__ static uint32_t
  packFour(const uint32_t lanes[4], const UniformRangeU32 &range) {
    if constexpr (kHardware) {
      const uint16_t lo =
          uniformCvtE5M2x2(uniformClampedSample(lanes[0], range),
                           uniformClampedSample(lanes[1], range));
      const uint16_t hi =
          uniformCvtE5M2x2(uniformClampedSample(lanes[2], range),
                           uniformClampedSample(lanes[3], range));
      return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16U);
    }
    return mapBits(lanes[0], range) | (mapBits(lanes[1], range) << 8U) |
           (mapBits(lanes[2], range) << 16U) |
           (mapBits(lanes[3], range) << 24U);
  }

#ifdef _GNUC_CLANG_
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wcast-align"
#endif
  __device__ __forceinline__ static void
  storeFull(unsigned char *dst, const uint32_t lanes[4],
            const UniformRangeU32 &range) {
    *reinterpret_cast<uint32_t *>(dst) = packFour(lanes, range);
  }

  __device__ __forceinline__ static void
  storeBlock(unsigned char *dst, const uint32_t lanes[4],
             const UniformRangeU32 &range, uint32_t count) {
    if (count == 4U && (reinterpret_cast<uintptr_t>(dst) % 4U) == 0U) {
      storeFull(dst, lanes, range);
      return;
    }
    for (uint32_t lane = 0; lane < count; ++lane) {
      storeScalar(dst + (static_cast<size_t>(lane) * kItemBytes), lanes[lane],
                  range);
    }
  }
#ifdef _GNUC_CLANG_
#pragma GCC diagnostic pop
#endif
};

/// @brief Float64 uniform mapping from packed Philox lanes.
struct UniformF64Op {
  static constexpr size_t kItemBytes = 8U;

  __device__ __forceinline__ static uint64_t mapBits(uint64_t raw, double base,
                                                     double span) {
    const double value = fma(uniform_unit_f64(raw), span, base);
    return static_cast<uint64_t>(__double_as_longlong(value));
  }

  __device__ __forceinline__ static uint64_t packRaw(const uint32_t lanes[4],
                                                     uint32_t index) {
    const uint32_t offset = index * 2U;
    return static_cast<uint64_t>(lanes[offset]) |
           (static_cast<uint64_t>(lanes[offset + 1U]) << 32U);
  }

  __device__ __forceinline__ static void
  storeScalar(unsigned char *dst, uint64_t raw, double base, double span) {
    storeBits(dst, mapBits(raw, base, span), kItemBytes);
  }

#ifdef _GNUC_CLANG_
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wcast-align"
#endif
  __device__ __forceinline__ static void storeBlock(unsigned char *dst,
                                                    const uint32_t lanes[4],
                                                    double base, double span,
                                                    uint32_t count) {
    if (count == 2U && (reinterpret_cast<uintptr_t>(dst) % 16U) == 0U) {
      const ulonglong2 packed =
          make_ulonglong2(mapBits(packRaw(lanes, 0U), base, span),
                          mapBits(packRaw(lanes, 1U), base, span));
      *reinterpret_cast<ulonglong2 *>(dst) = packed;
      return;
    }
    for (uint32_t lane = 0; lane < count; ++lane) {
      storeScalar(dst + (static_cast<size_t>(lane) * kItemBytes),
                  packRaw(lanes, lane), base, span);
    }
  }
#ifdef _GNUC_CLANG_
#pragma GCC diagnostic pop
#endif
};

/// @brief Contiguous 32-bit-sourced uniform kernel.
template <typename Op>
__global__ void uniformFillU32ContigKernel(
    uint32_t key0, uint32_t key1, uint32_t c0, uint32_t c1, uint32_t c2,
    uint32_t c3, uint32_t p0, uint32_t p1, uint32_t p2, uint32_t parked_count,
    unsigned char *base, size_t n, UniformRangeU32 range) {
  const size_t start = static_cast<size_t>(parked_count);
  const uint32_t key[2] = {key0, key1};
  const uint32_t base_ctr[4] = {c0, c1, c2, c3};
  const uint32_t parked[3] = {p0, p1, p2};
  const uint64_t blocks =
      (static_cast<uint64_t>(n) + kU32PerBlock - 1U) / kU32PerBlock;
  const size_t idx =
      static_cast<size_t>(threadIdx.x) +
      (static_cast<size_t>(blockDim.x) * static_cast<size_t>(blockIdx.x));
  const size_t step =
      static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
  if (idx < static_cast<size_t>(parked_count)) {
    Op::storeScalar(base + (idx * Op::kItemBytes), parked[idx], range);
  }
  for (uint64_t b = idx; b < blocks; b += step) {
    uint32_t ctr[4] = {};
    philox_ctr_add(base_ctr, b, ctr);
    uint32_t lanes[4] = {};
    philox4x32_10(ctr, key, lanes);
    const size_t local = static_cast<size_t>(b) * kU32PerBlock;
    const size_t remain = n - local;
    const uint32_t count =
        static_cast<uint32_t>(remain < kU32PerBlock ? remain : kU32PerBlock);
    const size_t logical = start + local;
    Op::storeBlock(base + (logical * Op::kItemBytes), lanes, range, count);
  }
}

/// @brief Strided 32-bit-sourced uniform kernel.
template <typename Op>
__global__ void
uniformFillU32StridedKernel(uint32_t key0, uint32_t key1, uint32_t c0,
                            uint32_t c1, uint32_t c2, uint32_t c3, uint32_t p0,
                            uint32_t p1, uint32_t p2, uint32_t parked_count,
                            unsigned char *base, size_t n,
                            UniformRangeU32 range, CollapsedView layout) {
  const size_t start = static_cast<size_t>(parked_count);
  const uint32_t key[2] = {key0, key1};
  const uint32_t base_ctr[4] = {c0, c1, c2, c3};
  const uint32_t parked[3] = {p0, p1, p2};
  const uint64_t blocks =
      (static_cast<uint64_t>(n) + kU32PerBlock - 1U) / kU32PerBlock;
  const size_t idx =
      static_cast<size_t>(threadIdx.x) +
      (static_cast<size_t>(blockDim.x) * static_cast<size_t>(blockIdx.x));
  const size_t step =
      static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
  if (idx < static_cast<size_t>(parked_count)) {
    const size_t offset = uniform_layout_offset(&layout, idx);
    Op::storeScalar(base + offset, parked[idx], range);
  }
  for (uint64_t b = idx; b < blocks; b += step) {
    uint32_t ctr[4] = {};
    philox_ctr_add(base_ctr, b, ctr);
    uint32_t lanes[4] = {};
    philox4x32_10(ctr, key, lanes);
    const size_t local = static_cast<size_t>(b) * kU32PerBlock;
    const size_t remain = n - local;
    const uint32_t count =
        static_cast<uint32_t>(remain < kU32PerBlock ? remain : kU32PerBlock);
    for (uint32_t lane = 0; lane < count; ++lane) {
      const size_t logical = start + local + lane;
      const size_t offset = uniform_layout_offset(&layout, logical);
      Op::storeScalar(base + offset, lanes[lane], range);
    }
  }
}

/// @brief Contiguous 64-bit-sourced uniform kernel.
__global__ void uniformFillU64ContigKernel(
    uint32_t key0, uint32_t key1, uint32_t c0, uint32_t c1, uint32_t c2,
    uint32_t c3, uint32_t p0, uint32_t p1, uint32_t parked_count,
    unsigned char *base, size_t n, double base64, double span64) {
  const size_t start = static_cast<size_t>(parked_count);
  const uint32_t key[2] = {key0, key1};
  const uint32_t base_ctr[4] = {c0, c1, c2, c3};
  const uint64_t blocks =
      (static_cast<uint64_t>(n) + kU64PerBlock - 1U) / kU64PerBlock;
  const size_t idx =
      static_cast<size_t>(threadIdx.x) +
      (static_cast<size_t>(blockDim.x) * static_cast<size_t>(blockIdx.x));
  const size_t step =
      static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
  if (idx == 0U && parked_count > 0U) {
    const uint64_t raw =
        static_cast<uint64_t>(p0) | (static_cast<uint64_t>(p1) << 32U);
    UniformF64Op::storeScalar(base, raw, base64, span64);
  }
  for (uint64_t b = idx; b < blocks; b += step) {
    uint32_t ctr[4] = {};
    philox_ctr_add(base_ctr, b, ctr);
    uint32_t lanes[4] = {};
    philox4x32_10(ctr, key, lanes);
    const size_t local = static_cast<size_t>(b) * kU64PerBlock;
    const size_t remain = n - local;
    const uint32_t count =
        static_cast<uint32_t>(remain < kU64PerBlock ? remain : kU64PerBlock);
    const size_t logical = start + local;
    UniformF64Op::storeBlock(base + (logical * UniformF64Op::kItemBytes), lanes,
                             base64, span64, count);
  }
}

/// @brief Strided 64-bit-sourced uniform kernel.
__global__ void
uniformFillU64StridedKernel(uint32_t key0, uint32_t key1, uint32_t c0,
                            uint32_t c1, uint32_t c2, uint32_t c3, uint32_t p0,
                            uint32_t p1, uint32_t parked_count,
                            unsigned char *base, size_t n, double base64,
                            double span64, CollapsedView layout) {
  const size_t start = static_cast<size_t>(parked_count);
  const uint32_t key[2] = {key0, key1};
  const uint32_t base_ctr[4] = {c0, c1, c2, c3};
  const uint64_t blocks =
      (static_cast<uint64_t>(n) + kU64PerBlock - 1U) / kU64PerBlock;
  const size_t idx =
      static_cast<size_t>(threadIdx.x) +
      (static_cast<size_t>(blockDim.x) * static_cast<size_t>(blockIdx.x));
  const size_t step =
      static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
  if (idx == 0U && parked_count > 0U) {
    const uint64_t raw =
        static_cast<uint64_t>(p0) | (static_cast<uint64_t>(p1) << 32U);
    const size_t offset = uniform_layout_offset(&layout, 0U);
    UniformF64Op::storeScalar(base + offset, raw, base64, span64);
  }
  for (uint64_t b = idx; b < blocks; b += step) {
    uint32_t ctr[4] = {};
    philox_ctr_add(base_ctr, b, ctr);
    uint32_t lanes[4] = {};
    philox4x32_10(ctr, key, lanes);
    const size_t local = static_cast<size_t>(b) * kU64PerBlock;
    const size_t remain = n - local;
    const uint32_t count =
        static_cast<uint32_t>(remain < kU64PerBlock ? remain : kU64PerBlock);
    for (uint32_t lane = 0; lane < count; ++lane) {
      const size_t logical = start + local + lane;
      const size_t offset = uniform_layout_offset(&layout, logical);
      UniformF64Op::storeScalar(
          base + offset, UniformF64Op::packRaw(lanes, lane), base64, span64);
    }
  }
}

/// @brief Launch one 32-bit-sourced op on either kernel shape.
template <typename Op>
novaStatus_t launchU32Op(const UniformKernelArgs *args, bool strided,
                         cudaStream_t stream) {
  const uint64_t blocks =
      (static_cast<uint64_t>(args->n) + Op::kPerBlock - 1U) / Op::kPerBlock;
  const uint64_t work = blocks == 0U ? 1U : blocks;
  unsigned char *base = static_cast<unsigned char *>(args->dst);
  const uint32_t align = hk::pointerAlign(
      base + (static_cast<size_t>(args->parked_count) * Op::kItemBytes));
  const hk::KernelAttrs attrs =
      strided ? kernelAttrs(&uniformFillU32StridedKernel<Op>)
              : kernelAttrs(&uniformFillU32ContigKernel<Op>);
  dim3 threads{};
  dim3 grid{};
  const uint32_t blockBytes =
      static_cast<uint32_t>(Op::kPerBlock * Op::kItemBytes);
  novaStatus_t st =
      uniformGeometry(work, blockBytes, align, strided, attrs, &threads, &grid);
  if (st.err != novaSuccess) {
    return st;
  }
  if (strided) {
    uniformFillU32StridedKernel<Op><<<grid, threads, 0U, stream>>>(
        args->key[0], args->key[1], args->base_ctr[0], args->base_ctr[1],
        args->base_ctr[2], args->base_ctr[3], args->parked[0], args->parked[1],
        args->parked[2], args->parked_count, base, args->n, args->range32,
        args->layout);
  } else {
    uniformFillU32ContigKernel<Op><<<grid, threads, 0U, stream>>>(
        args->key[0], args->key[1], args->base_ctr[0], args->base_ctr[1],
        args->base_ctr[2], args->base_ctr[3], args->parked[0], args->parked[1],
        args->parked[2], args->parked_count, base, args->n, args->range32);
  }
  return checkLaunch();
}

/// @brief Launch the 64-bit-sourced op on either kernel shape.
novaStatus_t launchU64Op(const UniformKernelArgs *args, bool strided,
                         cudaStream_t stream) {
  const uint64_t blocks =
      (static_cast<uint64_t>(args->n) + kU64PerBlock - 1U) / kU64PerBlock;
  const uint64_t work = blocks == 0U ? 1U : blocks;
  unsigned char *base = static_cast<unsigned char *>(args->dst);
  const uint32_t align =
      hk::pointerAlign(base + (static_cast<size_t>(args->parked_count) *
                               UniformF64Op::kItemBytes));
  const hk::KernelAttrs attrs = strided
                                    ? kernelAttrs(&uniformFillU64StridedKernel)
                                    : kernelAttrs(&uniformFillU64ContigKernel);
  dim3 threads{};
  dim3 grid{};
  const uint32_t blockBytes =
      static_cast<uint32_t>(kU64PerBlock * UniformF64Op::kItemBytes);
  novaStatus_t st =
      uniformGeometry(work, blockBytes, align, strided, attrs, &threads, &grid);
  if (st.err != novaSuccess) {
    return st;
  }
  if (strided) {
    uniformFillU64StridedKernel<<<grid, threads, 0U, stream>>>(
        args->key[0], args->key[1], args->base_ctr[0], args->base_ctr[1],
        args->base_ctr[2], args->base_ctr[3], args->parked[0], args->parked[1],
        args->parked_count, base, args->n, args->base64, args->span64,
        args->layout);
  } else {
    uniformFillU64ContigKernel<<<grid, threads, 0U, stream>>>(
        args->key[0], args->key[1], args->base_ctr[0], args->base_ctr[1],
        args->base_ctr[2], args->base_ctr[3], args->parked[0], args->parked[1],
        args->parked_count, base, args->n, args->base64, args->span64);
  }
  return checkLaunch();
}

} // namespace

/**
 * @brief Launch a uniform fill on CUDA device memory.
 *
 * @param[in] args   Launch description with generator, range and layout.
 * @param[in] stream Engine stream receiving the launch.
 *
 * @return @ref novaSuccess on success, or the backend status.
 */
novaStatus_t launchCudaUniformKernel(const UniformKernelArgs *args,
                                     cudaStream_t stream) {
  if (args->n == 0U && args->parked_count == 0U) {
    return {
        .err = novaSuccess,
        .message = nova_get_error_msg(novaSuccess, nullptr),
    };
  }
  if (args->parked_count > 3U ||
      (args->dtype == Float64 && args->parked_count > 1U)) {
    return {
        .err = novaInvalidValue,
        .message = "Uniform launcher received too many parked lanes.\n",
    };
  }
  novaStatus_t props_status{};
  const auto props = getCudaDeviceProperties(&props_status);
  if (props_status.err != novaSuccess) {
    return props_status;
  }
  const bool fp8_hardware =
      props.major > 8 || (props.major == 8 && props.minor >= 9);
  switch (args->dtype) {
  case Float32:
    return launchU32Op<UniformF32Op>(args, args->strided, stream);
  case Float16:
    return launchU32Op<UniformF16Op>(args, args->strided, stream);
  case BFloat16:
    return launchU32Op<UniformBF16Op>(args, args->strided, stream);
  case Float8E4M3fn:
    if (fp8_hardware) {
      return launchU32Op<UniformFP8E4M3Op<true>>(args, args->strided, stream);
    }
    return launchU32Op<UniformFP8E4M3Op<false>>(args, args->strided, stream);
  case Float8E5M2:
    if (fp8_hardware) {
      return launchU32Op<UniformFP8E5M2Op<true>>(args, args->strided, stream);
    }
    return launchU32Op<UniformFP8E5M2Op<false>>(args, args->strided, stream);
  case Float64:
    return launchU64Op(args, args->strided, stream);
  default:
    return {
        .err = novaDtypeNotSupported,
        .message = "No uniform operation for this data type.\n",
    };
  }
}

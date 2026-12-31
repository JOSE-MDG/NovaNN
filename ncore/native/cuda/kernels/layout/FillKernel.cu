/**
 * @file FillKernel.cu
 * @brief CUDA kernels writing one value into every tensor element.
 *
 * @details
 * Fill is a pure-write streaming operation. Dense layouts with a uniform
 * byte pattern go straight to @c cudaMemsetAsync; mixed patterns use a
 * grid-stride loop with four 16-byte stores in flight per thread, with
 * aligned unit peeling at the head and a scalar tail. The launcher
 * collapses the layout, drops dimensions that do not contribute
 * addresses (size one or zero stride), and detects dense memory order
 * even when tensor dimensions are permuted. Non-dense layouts route to
 * direct 1-D, row-vectorized dense-inner, multiply-shift N-D, or generic
 * fallback kernels; each uses @ref resolveLaunchConfig() for geometry.
 *
 * @see FillKernel.h  Launcher declaration.
 */

#include <array>
#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include <ncore/core/device.h>
#include <ncore/core/dtype.h>
#include <ncore/core/status.h>
#include <ncore/headeronly/heuristics/kernels/launch_config.hh>
#include <ncore/headeronly/macros.h>
#include <ncore/headeronly/magic_division.hh>
#include <ncore/headeronly/stream_types.h>
#include <ncore/headeronly/tensor_utils.h>
#include <ncore/native/kernels/layout/fill.h>
#include <ncore/tensor.h>

#include "DetectCudaDeviceInfo.hpp"
#include "FillKernel.h"
#include "common.hh"

namespace hk = ncore::heuristics::kernels;
namespace nm = ncore::magic;

namespace {

constexpr size_t kVecBytes = 16U;
constexpr uint32_t kVecIlp = 4U;
constexpr uint32_t kMagicMaxRank = 4U;

/**
 * @brief Build the 8-byte repeated value pattern used by kernels.
 *
 * @details
 * The pattern repeats every @p itemSize bytes across all eight bytes,
 * so a pair of 64-bit copies forms the 16-byte store payload for every
 * storage width that divides 16.
 */
uint64_t makePattern64(const unsigned char *value, size_t itemSize) {
  uint64_t pattern = 0U;
  for (size_t i = 0U; i < 8U; ++i) {
    const uint64_t byte = value[i % itemSize];
    pattern |= byte << (8U * i);
  }
  return pattern;
}

/// @brief Report whether every byte of the value is the same.
bool isUniformPattern(const unsigned char *value, size_t itemSize) {
  const unsigned char byte = value[0];
  for (size_t i = 1U; i < itemSize; ++i) {
    if (value[i] != byte) {
      return false;
    }
  }
  return true;
}

/// @brief Store the 16-byte repeated pattern with one vector transaction.
#ifdef _GNUC_CLANG_
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wcast-align"
#endif
__device__ __forceinline__ void storePattern16(unsigned char *dst,
                                               uint64_t pattern) {
  const uint32_t lo = static_cast<uint32_t>(pattern);
  const uint32_t hi = static_cast<uint32_t>(pattern >> 32U);
  *reinterpret_cast<uint4 *>(dst) = make_uint4(lo, hi, lo, hi);
}
#ifdef _GNUC_CLANG_
#pragma GCC diagnostic pop
#endif

/// @brief Store one aligned storage unit of the repeated pattern.
#ifdef _GNUC_CLANG_
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wcast-align"
#endif
template <typename Unit>
__device__ __forceinline__ void storeTypedUnit(unsigned char *dst,
                                               uint64_t pattern) {
  *reinterpret_cast<Unit *>(dst) = static_cast<Unit>(pattern);
}
#ifdef _GNUC_CLANG_
#pragma GCC diagnostic pop
#endif

/// @brief Store one unaligned storage unit byte by byte.
template <typename Unit>
__device__ __forceinline__ void storePatternUnit(unsigned char *dst,
                                                 uint64_t pattern) {
  constexpr size_t kBytes = sizeof(Unit);
#pragma unroll
  for (size_t i = 0U; i < kBytes; ++i) {
    dst[i] = static_cast<unsigned char>(pattern >> (8U * i));
  }
}

/// Sorted active layout used by the host launcher.
struct FillLayout {
  size_t ndims = 0U;      ///< Retained dimensions.
  shape_t shape = {};     ///< Retained extents, descending strides.
  strides_t strides = {}; ///< Retained byte strides.
  size_t units = 1U;      ///< Unique storage units to write.
};

/// Parameters of the multiply-shift N-D fill kernel.
struct FillStrided32Params {
  uint32_t shape[kMagicMaxRank] = {}; ///< Extents, descending strides.
  size_t stride[kMagicMaxRank] = {};  ///< Byte strides.
  uint32_t count = 0U;                ///< Unique storage unit count.
};

/// Parameters of the vectorized dense-inner row kernel.
struct FillRowsParams {
  uint32_t outerShape[kMagicMaxRank] = {}; ///< Outer extents.
  size_t outerStride[kMagicMaxRank] = {};  ///< Outer byte strides.
  uint32_t innerVecs = 0U;                 ///< 16-byte vectors per row.
  uint32_t tailUnits = 0U;                 ///< Scalar units past vectors.
  uint32_t totalVecs = 0U;                 ///< Vectors across all rows.
};

/// @brief Dense memory kernel with aligned vector body and scalar edges.
template <typename Unit>
__global__ void fillContiguousKernel(unsigned char *base, size_t headUnits,
                                     size_t vecCount, size_t tailUnits,
                                     uint64_t pattern) {
  constexpr size_t kUnitsPerVec = kVecBytes / sizeof(Unit);
  const size_t tid =
      (static_cast<size_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  const size_t step = static_cast<size_t>(blockDim.x) * gridDim.x;

  if (blockIdx.x == 0U) {
    for (size_t h = threadIdx.x; h < headUnits; h += blockDim.x) {
      storeTypedUnit<Unit>(base + (h * sizeof(Unit)), pattern);
    }
    const size_t tailBase =
        (headUnits + (vecCount * kUnitsPerVec)) * sizeof(Unit);
    for (size_t t = threadIdx.x; t < tailUnits; t += blockDim.x) {
      storeTypedUnit<Unit>(base + tailBase + (t * sizeof(Unit)), pattern);
    }
  }

  unsigned char *body = base + (headUnits * sizeof(Unit));
  for (size_t i = tid; i < vecCount; i += kVecIlp * step) {
    storePattern16(body + (i * kVecBytes), pattern);
    if (i + step < vecCount) {
      storePattern16(body + ((i + step) * kVecBytes), pattern);
    }
    if (i + (2U * step) < vecCount) {
      storePattern16(body + ((i + (2U * step)) * kVecBytes), pattern);
    }
    if (i + (3U * step) < vecCount) {
      storePattern16(body + ((i + (3U * step)) * kVecBytes), pattern);
    }
  }
}

/// @brief Dense byte kernel for bases not aligned to the unit width.
__global__ void fillContiguousBytesKernel(unsigned char *base, size_t bytes,
                                          uint32_t itemSize, uint64_t pattern) {
  const size_t tid =
      (static_cast<size_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  const size_t step = static_cast<size_t>(blockDim.x) * gridDim.x;
  const uint32_t mask = itemSize - 1U;
  for (size_t i = tid; i < bytes; i += step) {
    const uint32_t shift = static_cast<uint32_t>(i & mask) * 8U;
    base[i] = static_cast<unsigned char>(pattern >> shift);
  }
}

/// @brief 1-D strided fill with one unit per grid-stride step.
template <typename Unit, bool Typed>
__global__ void fillStrided1DKernel(unsigned char *base, size_t count,
                                    size_t stride, uint64_t pattern) {
  const size_t tid =
      (static_cast<size_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  const size_t step = static_cast<size_t>(blockDim.x) * gridDim.x;
  for (size_t i = tid; i < count; i += step) {
    unsigned char *dst = base + (i * stride);
    if constexpr (Typed) {
      storeTypedUnit<Unit>(dst, pattern);
    } else {
      storePatternUnit<Unit>(dst, pattern);
    }
  }
}

/// @brief N-D strided fill with multiply-shift coordinate decode.
template <typename Unit, bool Typed, uint32_t Rank>
__global__ void fillStrided32Kernel(unsigned char *base,
                                    FillStrided32Params params,
                                    nm::DivMagicSet magic, uint64_t pattern) {
  const size_t tid =
      (static_cast<size_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  const size_t step = static_cast<size_t>(blockDim.x) * gridDim.x;
  for (size_t idx = tid; idx < static_cast<size_t>(params.count); idx += step) {
    size_t offset = 0U;
    uint32_t x = static_cast<uint32_t>(idx);
#pragma unroll
    for (uint32_t d = Rank; d-- > 0U;) {
      const uint32_t extent = params.shape[d];
      const uint32_t q =
          nm::packed_div32(magic.mul[d], magic.shift[d], magic.wide[d], x);
      const uint32_t coord = x - (q * extent);
      x = q;
      offset += static_cast<size_t>(coord) * params.stride[d];
    }
    unsigned char *dst = base + offset;
    if constexpr (Typed) {
      storeTypedUnit<Unit>(dst, pattern);
    } else {
      storePatternUnit<Unit>(dst, pattern);
    }
  }
}

/// @brief Generic size_t N-D strided fallback for deep or huge views.
template <typename Unit, bool Typed>
__global__ void fillStridedGenericKernel(unsigned char *base,
                                         CollapsedView view, size_t count,
                                         uint64_t pattern) {
  const size_t tid =
      (static_cast<size_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  const size_t step = static_cast<size_t>(blockDim.x) * gridDim.x;
  for (size_t idx = tid; idx < count; idx += step) {
    size_t rem = idx;
    size_t offset = 0U;
    for (size_t d = view.ndims; d-- > 0U;) {
      const size_t extent = view.shape[d];
      const size_t coord = rem % extent;
      rem /= extent;
      offset += coord * view.strides[d];
    }
    unsigned char *dst = base + offset;
    if constexpr (Typed) {
      storeTypedUnit<Unit>(dst, pattern);
    } else {
      storePatternUnit<Unit>(dst, pattern);
    }
  }
}

/// @brief Dense-inner row fill with 16-byte vectors.
template <typename Unit, uint32_t OuterRank>
__global__ void fillRowsVecKernel(unsigned char *base, FillRowsParams params,
                                  nm::DivMagic rowMagic,
                                  nm::DivMagicSet outerMagic,
                                  uint64_t pattern) {
  const size_t tid =
      (static_cast<size_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  const size_t step = static_cast<size_t>(blockDim.x) * gridDim.x;
  for (size_t idx = tid; idx < static_cast<size_t>(params.totalVecs);
       idx += step) {
    const uint32_t linear = static_cast<uint32_t>(idx);
    const uint32_t row = nm::magic_div32_bit(rowMagic, linear);
    const uint32_t vec = linear - (row * params.innerVecs);
    size_t offset = 0U;
    uint32_t x = row;
#pragma unroll
    for (uint32_t d = OuterRank; d-- > 0U;) {
      const uint32_t extent = params.outerShape[d];
      const uint32_t q = nm::packed_div32(
          outerMagic.mul[d], outerMagic.shift[d], outerMagic.wide[d], x);
      const uint32_t coord = x - (q * extent);
      x = q;
      offset += static_cast<size_t>(coord) * params.outerStride[d];
    }
    unsigned char *rowBase = base + offset;
    storePattern16(rowBase + (static_cast<size_t>(vec) * kVecBytes), pattern);
    if (vec == 0U && params.tailUnits != 0U) {
      unsigned char *tail =
          rowBase + (static_cast<size_t>(params.innerVecs) * kVecBytes);
      for (size_t t = 0U; t < params.tailUnits; ++t) {
        storeTypedUnit<Unit>(tail + (t * sizeof(Unit)), pattern);
      }
    }
  }
}

/// Cached attributes of one concrete kernel function pointer.
struct KernelAttrEntry {
  const void *func = nullptr; ///< Queried function address.
  hk::KernelAttrs attrs{};    ///< Compiled facts of that function.
};

/// Per-device attributes cached by concrete function pointer.
struct DeviceKernelAttrs {
  std::array<KernelAttrEntry, 64> entries{}; ///< Distinct kernels queried.
  size_t count = 0U;                         ///< Filled entries.
};

/// @brief Query kernel attributes from the runtime.
hk::KernelAttrs queryKernelAttrs(const void *func) {
  hk::KernelAttrs a{};
  cudaFuncAttributes q{};
  if (cudaFuncGetAttributes(&q, func) == cudaSuccess) {
    a.regsPerThread = static_cast<uint32_t>(q.numRegs);
    a.staticSmemBytes = q.sharedSizeBytes;
    a.maxThreadsPerBlockKernel = static_cast<uint32_t>(q.maxThreadsPerBlock);
  }
  return a;
}

/**
 * @brief Query kernel attributes cached per device and function pointer.
 *
 * @details
 * The cache is keyed by the concrete kernel address, not by the function
 * pointer type, so template instantiations sharing one signature never
 * reuse each other's register or block-limit facts.
 */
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
  thread_local std::array<DeviceKernelAttrs, kCachedDevices> caches{};
  DeviceKernelAttrs &cache = caches[static_cast<size_t>(device)];
  for (size_t i = 0U; i < cache.count; ++i) {
    if (cache.entries[i].func == fn) {
      return cache.entries[i].attrs;
    }
  }
  const hk::KernelAttrs attrs = queryKernelAttrs(fn);
  if (cache.count < cache.entries.size()) {
    cache.entries[cache.count] = KernelAttrEntry{.func = fn, .attrs = attrs};
    cache.count += 1U;
  }
  return attrs;
}

/// @brief Resolve a streaming launch geometry for one fill kernel.
hk::LaunchConfig resolveFillLaunch(uint64_t elements, uint32_t itemBytes,
                                   hk::KernelAttrs attrs,
                                   const hk::DeviceCaps &device,
                                   hk::FullConfigCache *cache) noexcept {
  hk::LayoutTransformParams p{};
  p.device = device;
  p.kernel = attrs;
  p.layout.ndim = 1U;
  p.layout.shape[0] = static_cast<int64_t>(elements == 0U ? 1U : elements);
  p.layout.inStrides[0] = 1;
  p.layout.outStrides[0] = 1;
  p.perm[0] = 0U;
  p.itemSize = itemBytes;
  p.bankStrategy = hk::BankStrategy::Auto;
  return hk::resolveLaunchConfig(p, cache);
}

/// @brief Map a CUDA runtime status into a Nova status.
inline novaStatus_t checkRuntime(cudaError_t err) {
  if (err == cudaSuccess) {
    return {
        .err = novaSuccess,
        .message = nova_get_error_msg(novaSuccess, nullptr),
    };
  }
  return mapError2Status(err);
}

/// @brief Map the pending launch error into a status and reset it.
inline novaStatus_t checkLaunch() {
  if (cudaGetLastError() != cudaSuccess) {
    return {
        .err = novaKernelLaunchError,
        .message = nova_get_error_msg(novaKernelLaunchError, nullptr),
    };
  }
  return {
      .err = novaSuccess,
      .message = nova_get_error_msg(novaSuccess, nullptr),
  };
}

/// @brief Reject the dtypes fill does not support.
novaStatus_t validateFillDtype(DTypeTag tag) {
  switch (tag) {
  case Float32:
  case Float64:
  case Float16:
  case BFloat16:
  case Float8E4M3fn:
  case Float8E5M2:
  case Float8E8M0fnu:
  case Float4E2M1fn:
  case Signed8:
  case UnSigned8:
  case Signed16:
  case UnSigned16:
  case Signed32:
  case UnSigned32:
  case Signed64:
  case UnSigned64:
    return {
        .err = novaSuccess,
        .message = nova_get_error_msg(novaSuccess, nullptr),
    };
  default:
    return {
        .err = novaDtypeNotSupported,
        .message = "No fill operation for this data type.\n",
    };
  }
}

/// @brief Collapse, drop non-addressing dimensions, and sort by stride.
FillLayout buildLayout(const Tensor *ten) {
  FillLayout layout{};
  const CollapsedView cv = collapse(ten);
  for (size_t i = 0U; i < cv.ndims; ++i) {
    if (cv.shape[i] <= 1U || cv.strides[i] == 0U) {
      continue;
    }
    size_t pos = layout.ndims;
    while (pos > 0U && layout.strides[pos - 1U] < cv.strides[i]) {
      layout.shape[pos] = layout.shape[pos - 1U];
      layout.strides[pos] = layout.strides[pos - 1U];
      --pos;
    }
    layout.shape[pos] = cv.shape[i];
    layout.strides[pos] = cv.strides[i];
    layout.ndims += 1U;
    layout.units *= cv.shape[i];
  }
  return layout;
}

/// @brief Report whether sorted strides cover one dense byte range.
bool isDenseLayout(const FillLayout &layout, size_t itemSize) {
  size_t expected = itemSize;
  for (size_t i = layout.ndims; i-- > 0U;) {
    if (layout.strides[i] != expected) {
      return false;
    }
    if (layout.shape[i] > (SIZE_MAX / expected)) {
      return false;
    }
    expected *= layout.shape[i];
  }
  return true;
}

/// Dense vector launcher specialized on one storage unit width.
template <typename Unit>
novaStatus_t launchDenseFill(unsigned char *base, size_t units,
                             uint64_t pattern, const hk::DeviceCaps &caps,
                             cudaStream_t stream) {
  const size_t itemSize = sizeof(Unit);
  const uintptr_t addr = reinterpret_cast<uintptr_t>(base);
  if (addr % itemSize != 0U) {
    const size_t bytes = units * itemSize;
    thread_local hk::FullConfigCache cache;
    const hk::LaunchConfig cfg = resolveFillLaunch(
        bytes, 1U, kernelAttrs(&fillContiguousBytesKernel), caps, &cache);
    fillContiguousBytesKernel<<<dim3(cfg.blocks.x, 1U, 1U),
                                dim3(cfg.threads.x, 1U, 1U), 0U, stream>>>(
        base, bytes, static_cast<uint32_t>(itemSize), pattern);
    return checkLaunch();
  }

  constexpr size_t kUnitsPerVec = kVecBytes / sizeof(Unit);
  size_t headUnits = 0U;
  uintptr_t alignedAddr = addr;
  while ((alignedAddr % kVecBytes) != 0U && headUnits < units) {
    alignedAddr += itemSize;
    ++headUnits;
  }
  const size_t remaining = units - headUnits;
  const size_t vecCount = remaining / kUnitsPerVec;
  const size_t tailUnits = remaining % kUnitsPerVec;

  thread_local hk::FullConfigCache cache;
  const uint64_t work = vecCount != 0U ? vecCount : 1U;
  const hk::LaunchConfig cfg = resolveFillLaunch(
      work, 16U, kernelAttrs(&fillContiguousKernel<Unit>), caps, &cache);
  fillContiguousKernel<Unit>
      <<<dim3(cfg.blocks.x, 1U, 1U), dim3(cfg.threads.x, 1U, 1U), 0U, stream>>>(
          base, headUnits, vecCount, tailUnits, pattern);
  return checkLaunch();
}

/// @brief Launch the non-dense 1-D strided path.
template <typename Unit>
novaStatus_t launchStrided1D(unsigned char *base, size_t count, size_t stride,
                             uint64_t pattern, const hk::DeviceCaps &caps,
                             cudaStream_t stream) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(base);
  const bool typed =
      (addr % sizeof(Unit) == 0U) && (stride % sizeof(Unit) == 0U);
  thread_local hk::FullConfigCache cache;
  if (typed) {
    const hk::LaunchConfig cfg = resolveFillLaunch(
        count, static_cast<uint32_t>(sizeof(Unit)),
        kernelAttrs(&fillStrided1DKernel<Unit, true>), caps, &cache);
    fillStrided1DKernel<Unit, true>
        <<<dim3(cfg.blocks.x, 1U, 1U), dim3(cfg.threads.x, 1U, 1U), 0U,
           stream>>>(base, count, stride, pattern);
  } else {
    const hk::LaunchConfig cfg = resolveFillLaunch(
        count, static_cast<uint32_t>(sizeof(Unit)),
        kernelAttrs(&fillStrided1DKernel<Unit, false>), caps, &cache);
    fillStrided1DKernel<Unit, false>
        <<<dim3(cfg.blocks.x, 1U, 1U), dim3(cfg.threads.x, 1U, 1U), 0U,
           stream>>>(base, count, stride, pattern);
  }
  return checkLaunch();
}

/// @brief Launch one multiply-shift N-D specialization.
template <typename Unit, bool Typed, uint32_t Rank>
void launchStrided32Rank(unsigned char *base, const FillStrided32Params &params,
                         const nm::DivMagicSet &magic, uint64_t pattern,
                         const hk::DeviceCaps &caps, cudaStream_t stream) {
  thread_local hk::FullConfigCache cache;
  const hk::LaunchConfig cfg = resolveFillLaunch(
      params.count, static_cast<uint32_t>(sizeof(Unit)),
      kernelAttrs(&fillStrided32Kernel<Unit, Typed, Rank>), caps, &cache);
  fillStrided32Kernel<Unit, Typed, Rank>
      <<<dim3(cfg.blocks.x, 1U, 1U), dim3(cfg.threads.x, 1U, 1U), 0U, stream>>>(
          base, params, magic, pattern);
}

template <typename Unit, bool Typed>
novaStatus_t
launchStrided32(unsigned char *base, const FillStrided32Params &params,
                const nm::DivMagicSet &magic, uint32_t rank, uint64_t pattern,
                const hk::DeviceCaps &caps, cudaStream_t stream) {
  switch (rank) {
  case 2U:
    launchStrided32Rank<Unit, Typed, 2U>(base, params, magic, pattern, caps,
                                         stream);
    break;
  case 3U:
    launchStrided32Rank<Unit, Typed, 3U>(base, params, magic, pattern, caps,
                                         stream);
    break;
  default:
    launchStrided32Rank<Unit, Typed, 4U>(base, params, magic, pattern, caps,
                                         stream);
    break;
  }
  return checkLaunch();
}

/// @brief Launch the generic size_t N-D strided fallback.
template <typename Unit, bool Typed>
novaStatus_t launchStridedGeneric(unsigned char *base, const FillLayout &layout,
                                  uint64_t pattern, const hk::DeviceCaps &caps,
                                  cudaStream_t stream) {
  CollapsedView view{};
  view.ndims = layout.ndims;
  for (size_t i = 0U; i < layout.ndims; ++i) {
    view.shape[i] = layout.shape[i];
    view.strides[i] = layout.strides[i];
  }
  thread_local hk::FullConfigCache cache;
  const hk::LaunchConfig cfg = resolveFillLaunch(
      layout.units, static_cast<uint32_t>(sizeof(Unit)),
      kernelAttrs(&fillStridedGenericKernel<Unit, Typed>), caps, &cache);
  fillStridedGenericKernel<Unit, Typed>
      <<<dim3(cfg.blocks.x, 1U, 1U), dim3(cfg.threads.x, 1U, 1U), 0U, stream>>>(
          base, view, layout.units, pattern);
  return checkLaunch();
}

/// @brief Dispatch the non-dense layout by rank and alignment.
template <typename Unit>
novaStatus_t launchStridedFill(unsigned char *base, const FillLayout &layout,
                               uint64_t pattern, const hk::DeviceCaps &caps,
                               cudaStream_t stream) {
  if (layout.ndims == 1U) {
    return launchStrided1D<Unit>(base, layout.shape[0], layout.strides[0],
                                 pattern, caps, stream);
  }
  const uintptr_t addr = reinterpret_cast<uintptr_t>(base);
  bool typed = addr % sizeof(Unit) == 0U;
  if (typed) {
    for (size_t i = 0U; i < layout.ndims; ++i) {
      typed = typed && (layout.strides[i] % sizeof(Unit) == 0U);
    }
  }

  bool magicOk = layout.units < (1ULL << 32U) && layout.ndims >= 2U &&
                 layout.ndims <= kMagicMaxRank;
  FillStrided32Params params{};
  nm::DivMagicSet magic{};
  if (magicOk) {
    nm::DivMagic table[nm::MAGIC_MAX_NDIMS] = {};
    for (size_t i = 0U; i < layout.ndims; ++i) {
      if (layout.shape[i] >= (1ULL << 32U)) {
        magicOk = false;
        break;
      }
      table[i] = nm::make_magic_divisor(static_cast<uint32_t>(layout.shape[i]));
      if (table[i].valid == 0U) {
        magicOk = false;
        break;
      }
      params.shape[i] = static_cast<uint32_t>(layout.shape[i]);
      params.stride[i] = layout.strides[i];
    }
    if (magicOk) {
      params.count = static_cast<uint32_t>(layout.units);
      magicOk = nm::pack_magic_set(&magic, table,
                                   static_cast<uint32_t>(layout.ndims));
    }
  }
  if (magicOk) {
    if (typed) {
      return launchStrided32<Unit, true>(base, params, magic,
                                         static_cast<uint32_t>(layout.ndims),
                                         pattern, caps, stream);
    }
    return launchStrided32<Unit, false>(base, params, magic,
                                        static_cast<uint32_t>(layout.ndims),
                                        pattern, caps, stream);
  }
  if (typed) {
    return launchStridedGeneric<Unit, true>(base, layout, pattern, caps,
                                            stream);
  }
  return launchStridedGeneric<Unit, false>(base, layout, pattern, caps, stream);
}

/// @brief Launch one dense-inner row kernel specialization.
template <typename Unit, uint32_t OuterRank>
void launchRowsVecRank(unsigned char *base, const FillRowsParams &params,
                       const nm::DivMagic &rowMagic,
                       const nm::DivMagicSet &outerMagic, uint64_t pattern,
                       const hk::DeviceCaps &caps, cudaStream_t stream) {
  thread_local hk::FullConfigCache cache;
  const hk::LaunchConfig cfg = resolveFillLaunch(
      params.totalVecs, 16U, kernelAttrs(&fillRowsVecKernel<Unit, OuterRank>),
      caps, &cache);
  fillRowsVecKernel<Unit, OuterRank>
      <<<dim3(cfg.blocks.x, 1U, 1U), dim3(cfg.threads.x, 1U, 1U), 0U, stream>>>(
          base, params, rowMagic, outerMagic, pattern);
}

/**
 * @brief Launch the vectorized dense-inner row path when applicable.
 *
 * @return @c true when the row kernel handled the layout.
 */
template <typename Unit>
bool tryLaunchRows(unsigned char *base, const FillLayout &layout,
                   uint64_t pattern, const hk::DeviceCaps &caps,
                   cudaStream_t stream, novaStatus_t *status) {
  if (layout.ndims < 2U || layout.strides[layout.ndims - 1U] != sizeof(Unit)) {
    return false;
  }
  const size_t outerRank = layout.ndims - 1U;
  if (outerRank > kMagicMaxRank) {
    return false;
  }
  const uintptr_t addr = reinterpret_cast<uintptr_t>(base);
  if (addr % kVecBytes != 0U) {
    return false;
  }
  for (size_t i = 0U; i < outerRank; ++i) {
    if (layout.strides[i] % kVecBytes != 0U) {
      return false;
    }
  }
  constexpr size_t kUnitsPerVec = kVecBytes / sizeof(Unit);
  const size_t innerLen = layout.shape[layout.ndims - 1U];
  const size_t innerVecs = innerLen / kUnitsPerVec;
  const size_t tailUnits = innerLen % kUnitsPerVec;
  if (innerVecs == 0U || innerVecs >= (1ULL << 32U)) {
    return false;
  }
  const size_t rows = layout.units / innerLen;
  if (rows == 0U || rows >= (1ULL << 32U)) {
    return false;
  }
  const size_t totalVecs = rows * innerVecs;
  if (totalVecs == 0U || totalVecs >= (1ULL << 32U)) {
    return false;
  }

  FillRowsParams params{};
  params.innerVecs = static_cast<uint32_t>(innerVecs);
  params.tailUnits = static_cast<uint32_t>(tailUnits);
  params.totalVecs = static_cast<uint32_t>(totalVecs);
  std::array<nm::DivMagic, nm::MAGIC_MAX_NDIMS> table = {};
  for (size_t i = 0U; i < outerRank; ++i) {
    if (layout.shape[i] >= (1ULL << 32U)) {
      return false;
    }
    table[i] = nm::make_magic_divisor(static_cast<uint32_t>(layout.shape[i]));
    if (table[i].valid == 0U) {
      return false;
    }
    params.outerShape[i] = static_cast<uint32_t>(layout.shape[i]);
    params.outerStride[i] = layout.strides[i];
  }
  nm::DivMagicSet outerMagic{};
  if (!nm::pack_magic_set(&outerMagic, table.data(),
                          static_cast<uint32_t>(outerRank))) {
    return false;
  }
  nm::DivMagic rowMagic =
      nm::make_magic_divisor(static_cast<uint32_t>(innerVecs));
  if (rowMagic.valid == 0U) {
    return false;
  }

  switch (outerRank) {
  case 1U:
    launchRowsVecRank<Unit, 1U>(base, params, rowMagic, outerMagic, pattern,
                                caps, stream);
    break;
  case 2U:
    launchRowsVecRank<Unit, 2U>(base, params, rowMagic, outerMagic, pattern,
                                caps, stream);
    break;
  case 3U:
    launchRowsVecRank<Unit, 3U>(base, params, rowMagic, outerMagic, pattern,
                                caps, stream);
    break;
  default:
    launchRowsVecRank<Unit, 4U>(base, params, rowMagic, outerMagic, pattern,
                                caps, stream);
    break;
  }
  *status = checkLaunch();
  return true;
}

/// @brief Dispatch a validated fill for one storage width.
template <typename Unit>
novaStatus_t launchFillForUnit(unsigned char *base, const FillLayout &layout,
                               uint64_t pattern, bool uniform,
                               const hk::DeviceCaps &caps,
                               cudaStream_t stream) {
  if (isDenseLayout(layout, sizeof(Unit))) {
    if (uniform) {
      return checkRuntime(cudaMemsetAsync(base,
                                          static_cast<int>(pattern & 0xFFU),
                                          layout.units * sizeof(Unit), stream));
    }
    return launchDenseFill<Unit>(base, layout.units, pattern, caps, stream);
  }
  novaStatus_t status{};
  if (tryLaunchRows<Unit>(base, layout, pattern, caps, stream, &status)) {
    return status;
  }
  return launchStridedFill<Unit>(base, layout, pattern, caps, stream);
}

} // namespace

/**
 * @brief Fill a CUDA tensor with one value.
 *
 * @details
 * Validates the dtype set and layout, reads the host value pattern,
 * builds the collapsed stride-sorted layout, launches the matching
 * operation on @p stream, and advances @c ten->version once when the
 * launch succeeds. Launch geometry is selected through
 * @ref resolveLaunchConfig().
 *
 * @param[in,out] ten    Tensor in CUDA device memory to fill in place.
 * @param[in]     value  Host value, read as @c ten->item_size bytes.
 * @param[in]     stream CUDA stream that receives the operation.
 *
 * @return @ref novaStatus_t describing the outcome.
 */
novaStatus_t launchCudaFillKernel(Tensor *ten, data_ptr value,
                                  cudaStream_t stream) {
  const novaStatus_t dtypeStatus = validateFillDtype(ten->dtype.tag);
  if (dtypeStatus.err != novaSuccess) {
    return dtypeStatus;
  }
  const novaStatus_t layoutStatus = fill_check_layout(ten);
  if (layoutStatus.err != novaSuccess) {
    return layoutStatus;
  }
  auto finish = [ten](novaStatus_t status) {
    if (status.err == novaSuccess) {
      version_handle_bump(&ten->version);
    }
    return status;
  };
  if (ten->size == 0U) {
    return finish({
        .err = novaSuccess,
        .message = nova_get_error_msg(novaSuccess, nullptr),
    });
  }
  const size_t itemSize = ten->item_size;
  if (itemSize != 1U && itemSize != 2U && itemSize != 4U && itemSize != 8U) {
    return {
        .err = novaDtypeNotSupported,
        .message = "No fill operation for this data type.\n",
    };
  }
  unsigned char *base = ten->data.data + ten->offset;
  const FillLayout layout = buildLayout(ten);

  novaStatus_t status{};
  const auto props = getCudaDeviceProperties(&status);
  if (status.err != novaSuccess) {
    return status;
  }
  const hk::DeviceCaps caps = hk::capsFromDetected(props);
  const bool uniform = isUniformPattern(value.data, itemSize);
  const uint64_t pattern = makePattern64(value.data, itemSize);

  switch (itemSize) {
  case 1U:
    return finish(launchFillForUnit<uint8_t>(base, layout, pattern, uniform,
                                             caps, stream));
  case 2U:
    return finish(launchFillForUnit<uint16_t>(base, layout, pattern, uniform,
                                              caps, stream));
  case 4U:
    return finish(launchFillForUnit<uint32_t>(base, layout, pattern, uniform,
                                              caps, stream));
  default:
    return finish(launchFillForUnit<uint64_t>(base, layout, pattern, uniform,
                                              caps, stream));
  }
}

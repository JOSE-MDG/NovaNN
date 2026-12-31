/**
 * @file SumKernel.cu
 * @brief Native CUDA leaf of the sum reduction.
 *
 * @details
 * Reduces the canonical form of the call (see @c canonical.h) on the
 * device engine stream. Dense trailing runs use a warp-per-output kernel
 * for small shapes and a block-per-output kernel with deterministic
 * two-pass split accumulation for large ones; dense idle suffixes keep
 * one thread per output so adjacent threads read adjacent elements; the
 * remaining forms use a block-per-output coordinate decoder. Empty
 * outputs, zero-sized reduced dimensions, and unit reductions settle
 * through the shared helpers before a kernel launches. Launch geometry
 * comes from @ref ncore::heuristics::kernels::resolveLaunchConfig().
 *
 * @see SumKernel.h  Leaf declaration.
 */

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include <ncore/core/device.h>
#include <ncore/core/status.h>
#include <ncore/headeronly/heuristics/kernels/launch_config.hh>
#include <ncore/headeronly/macros.h>
#include <ncore/headeronly/ops/reduction/canonical.h>
#include <ncore/headeronly/ops/reduction/cast.h>
#include <ncore/tensor.h>

#include "DetectCudaDeviceInfo.hpp"
#include "SumKernel.h"
#include "common.hh"
#include "device/DeviceWorkspace.hh"
#include "kernels/utils/SumLayoutUtils.hh"
#include "layout/FillKernel.h"

namespace hk = ncore::heuristics::kernels;
namespace sum = ncore::kernels::utils::sum;

namespace {

/// @brief Report whether the native CUDA sum supports a compute dtype.
bool sumDtypeSupported(DTypeTag tag) noexcept {
  switch (tag) {
  case Float64:
  case Float32:
  case Float16:
  case BFloat16:
  case Float8E4M3fn:
  case Float8E5M2:
  case Signed8:
  case UnSigned8:
  case Signed16:
  case UnSigned16:
  case Signed32:
  case UnSigned32:
  case Signed64:
  case UnSigned64:
    return true;
  default:
    return false;
  }
}

/// @brief Write the additive identity over the whole output tensor.
novaStatus_t fillZero(Tensor *output, cudaStream_t stream) {
  static const std::array<unsigned char, 8> kZero{};
  data_ptr value{};
  value.v = const_cast<unsigned char *>(kZero.data());
  return launchCudaFillKernel(output, value, stream);
}

/// @brief Warp-width broadcast of a 64-bit value from one lane.
__device__ __forceinline__ uint64_t warpBroadcast(uint64_t value, int lane) {
  return __shfl_sync(0xffffffffu, value, lane);
}

/// @brief Warp-width sum reduction of an accumulator.
template <typename Acc>
__device__ __forceinline__ void warpReduceAdd(Acc &value) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(0xffffffffu, value, offset);
  }
}

/// @brief Block-wide sum reduction; only thread zero holds the result.
template <typename Acc>
__device__ __forceinline__ Acc blockReduceAdd(Acc value, Acc *shared,
                                              unsigned tid,
                                              unsigned blockThreads) {
  warpReduceAdd(value);
  const unsigned warp = static_cast<unsigned>(warpSize);
  const unsigned lane = tid % warp;
  const unsigned warpId = tid / warp;
  const unsigned warps = blockThreads / warp;
  if (warps <= 1U) {
    return value;
  }
  if (lane == 0U) {
    shared[warpId] = value;
  }
  __syncthreads();
  Acc total{};
  if (warpId == 0U) {
    total = lane < warps ? shared[lane] : Acc{};
    for (int offset = static_cast<int>(warp / 2U); offset > 0; offset >>= 1) {
      total += __shfl_down_sync(0xffffffffu, total, offset);
    }
  }
  __syncthreads();
  return total;
}

/// @brief Dense trailing run with one warp per output.
template <DTypeTag Tag>
__global__ void
sumSuffixWarpKernel(const unsigned char *src, unsigned char *dst,
                    const sum::SumLayout layout, uint64_t outputs) {
  using Traits = sum::SumTraits<Tag>;
  using Acc = Traits::Acc;
  const unsigned warp = static_cast<unsigned>(warpSize);
  const unsigned lane = threadIdx.x % warp;
  const unsigned warpsPerBlock = blockDim.x / warp;
  const uint64_t globalWarp =
      (static_cast<uint64_t>(blockIdx.x) * warpsPerBlock) +
      (threadIdx.x / warp);
  const uint64_t totalWarps = static_cast<uint64_t>(gridDim.x) * warpsPerBlock;
  for (uint64_t oidx = globalWarp; oidx < outputs; oidx += totalWarps) {
    uint64_t srcBase = 0U;
    uint64_t dstOffset = 0U;
    if (lane == 0U) {
      sum::decodeIdle(layout, oidx, &srcBase, &dstOffset);
    }
    srcBase = warpBroadcast(srcBase, 0);
    dstOffset = warpBroadcast(dstOffset, 0);
    const uint64_t inner = layout.innerLen;
    const uint64_t outerCount = layout.outerRedCount;
    Acc acc{};
    for (uint64_t outer = 0U; outer < outerCount; ++outer) {
      uint64_t redBase = 0U;
      if (outerCount > 1U) {
        if (lane == 0U) {
          redBase = sum::decodeOuterRed(layout, outer);
        }
        redBase = warpBroadcast(redBase, 0);
      }
      const unsigned char *row = src + srcBase + redBase;
      for (uint64_t i = lane; i < inner; i += warp) {
        acc += Traits::load(row + (i * Traits::kItemBytes));
      }
    }
    warpReduceAdd(acc);
    if (lane == 0U) {
      Traits::store(dst + dstOffset, acc);
    }
  }
}

/// @brief Load one 16-byte vector and fold its lanes into four accumulators.
template <DTypeTag Tag>
__device__ __forceinline__ void
accumulateVector(const unsigned char *ptr,
                 typename sum::SumTraits<Tag>::Acc acc[4]) {
  using Traits = sum::SumTraits<Tag>;
  constexpr uint32_t kItem = Traits::kItemBytes;
  constexpr uint32_t kVec = 16U / kItem;
  const uint4 raw = *reinterpret_cast<const uint4 *>(ptr);
  const unsigned char *bytes = reinterpret_cast<const unsigned char *>(&raw);
#pragma unroll
  for (uint32_t lane = 0U; lane < kVec; ++lane) {
    acc[lane & 3U] += Traits::load(bytes + lane * kItem);
  }
}

/// @brief Dense trailing run with one block per output and split partials.
template <DTypeTag Tag>
__global__ void sumSuffixBlockKernel(const unsigned char *src,
                                     unsigned char *dst, void *partials,
                                     const sum::SumLayout layout,
                                     uint64_t outputs, uint32_t splits) {
  using Traits = sum::SumTraits<Tag>;
  using Acc = Traits::Acc;
  __shared__ Acc shared[32];
  const unsigned tid = threadIdx.x;
  const uint64_t inner = layout.innerLen;
  const uint64_t outerCount = layout.outerRedCount;
  uint32_t outerSplits = 1U;
  uint32_t innerSplits = 1U;
  uint32_t usedSplits = 1U;
  sum::splitReductionWork(splits, outerCount, &outerSplits, &innerSplits,
                          &usedSplits);
  const uint32_t by = blockIdx.y;
  const uint32_t outerSlot = by / innerSplits;
  const uint32_t innerSlot = by % innerSplits;
  const uint64_t innerChunk =
      (inner + static_cast<uint64_t>(innerSplits) - 1U) / innerSplits;
  const uint64_t innerBegin = static_cast<uint64_t>(innerSlot) * innerChunk;
  const uint64_t innerEnd =
      innerBegin + innerChunk < inner ? innerBegin + innerChunk : inner;
  Acc *partialOut = static_cast<Acc *>(partials);

  for (uint64_t oidx = blockIdx.x; oidx < outputs; oidx += gridDim.x) {
    uint64_t srcBase = 0U;
    uint64_t dstOffset = 0U;
    sum::decodeIdle(layout, oidx, &srcBase, &dstOffset);
    Acc acc[4] = {};
    auto addRange = [&](const unsigned char *row) {
      constexpr uint32_t kItem = Traits::kItemBytes;
      constexpr uint32_t kVec = 16U / kItem;
      const uintptr_t base = reinterpret_cast<uintptr_t>(row);
      uint64_t aligned = innerBegin;
      while (aligned < innerEnd && ((base + aligned * kItem) & 15u) != 0u) {
        ++aligned;
      }
      for (uint64_t i = innerBegin + tid; i < aligned; i += blockDim.x) {
        acc[0] += Traits::load(row + (i * kItem));
      }
      const uint64_t vecEnd = aligned + ((innerEnd - aligned) / kVec) * kVec;
      for (uint64_t i = aligned + (static_cast<uint64_t>(tid) * kVec);
           i < vecEnd; i += static_cast<uint64_t>(blockDim.x) * kVec) {
        accumulateVector<Tag>(row + (i * kItem), acc);
      }
      for (uint64_t i = vecEnd + tid; i < innerEnd; i += blockDim.x) {
        acc[0] += Traits::load(row + (i * kItem));
      }
    };
    if (outerCount <= 1U) {
      addRange(src + srcBase);
    } else {
      for (uint64_t outer = outerSlot; outer < outerCount;
           outer += outerSplits) {
        addRange(src + srcBase + sum::decodeOuterRed(layout, outer));
      }
    }
    const Acc value = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    const Acc total = blockReduceAdd(value, shared, tid, blockDim.x);
    if (tid == 0U) {
      if (usedSplits == 1U) {
        Traits::store(dst + dstOffset, total);
      } else {
        partialOut[(static_cast<uint64_t>(by) * outputs) + oidx] = total;
      }
    }
  }
}

/// @brief Generic reduced-coordinate block kernel with split partials.
template <DTypeTag Tag>
__global__ void
sumBlockGenericKernel(const unsigned char *src, unsigned char *dst,
                      void *partials, const sum::SumLayout layout,
                      uint64_t outputs, uint64_t reduceTotal, uint32_t splits) {
  using Traits = sum::SumTraits<Tag>;
  using Acc = Traits::Acc;
  __shared__ Acc shared[32];
  const unsigned tid = threadIdx.x;
  const uint32_t by = blockIdx.y;
  const uint64_t chunk =
      (reduceTotal + static_cast<uint64_t>(splits) - 1U) / splits;
  const uint64_t begin = static_cast<uint64_t>(by) * chunk;
  const uint64_t end =
      begin + chunk < reduceTotal ? begin + chunk : reduceTotal;
  Acc *partialOut = static_cast<Acc *>(partials);
  const bool oneReduced = layout.redNdim == 1U;
  const uint64_t singleStride = oneReduced ? layout.redSrcStrides[0] : 0U;

  for (uint64_t oidx = blockIdx.x; oidx < outputs; oidx += gridDim.x) {
    uint64_t srcBase = 0U;
    uint64_t dstOffset = 0U;
    sum::decodeIdle(layout, oidx, &srcBase, &dstOffset);
    Acc acc{};
    for (uint64_t r = begin + tid; r < end; r += blockDim.x) {
      const uint64_t offset =
          oneReduced ? r * singleStride : sum::decodeReduced(layout, r);
      acc += Traits::load(src + srcBase + offset);
    }
    const Acc total = blockReduceAdd(acc, shared, tid, blockDim.x);
    if (tid == 0U) {
      if (splits == 1U) {
        Traits::store(dst + dstOffset, total);
      } else {
        partialOut[(static_cast<uint64_t>(by) * outputs) + oidx] = total;
      }
    }
  }
}

/// @brief One output per thread for coalesced idle-suffix reductions.
template <DTypeTag Tag>
__global__ void sumOutputKernel(const unsigned char *src, unsigned char *dst,
                                const sum::SumLayout layout, uint64_t outputs,
                                uint64_t reduceTotal) {
  using Traits = sum::SumTraits<Tag>;
  using Acc = Traits::Acc;
  const uint64_t strideAll = static_cast<uint64_t>(gridDim.x) * blockDim.x;
  for (uint64_t oidx =
           (static_cast<uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
       oidx < outputs; oidx += strideAll) {
    uint64_t srcBase = 0U;
    uint64_t dstOffset = 0U;
    sum::decodeIdle(layout, oidx, &srcBase, &dstOffset);
    Acc acc{};
    if (layout.redNdim == 1U) {
      const uint64_t stride = layout.redSrcStrides[0];
      const unsigned char *base = src + srcBase;
      for (uint64_t r = 0U; r < reduceTotal; ++r) {
        acc += Traits::load(base + (r * stride));
      }
    } else if (layout.redNdim <= 8U) {
      uint64_t dims[8] = {};
      uint64_t strides[8] = {};
      uint64_t coords[8] = {};
      const uint32_t rank = layout.redNdim;
      for (uint32_t i = 0U; i < rank; ++i) {
        dims[i] = layout.redDims[i];
        strides[i] = layout.redSrcStrides[i];
      }
      uint64_t offset = 0U;
      const unsigned char *base = src + srcBase;
      for (uint64_t r = 0U; r < reduceTotal; ++r) {
        acc += Traits::load(base + offset);
        for (uint32_t i = rank; i-- > 0U;) {
          coords[i] += 1U;
          offset += strides[i];
          if (coords[i] < dims[i]) {
            break;
          }
          offset -= dims[i] * strides[i];
          coords[i] = 0U;
        }
      }
    } else {
      const unsigned char *base = src + srcBase;
      for (uint64_t r = 0U; r < reduceTotal; ++r) {
        acc += Traits::load(base + sum::decodeReduced(layout, r));
      }
    }
    Traits::store(dst + dstOffset, acc);
  }
}

/// @brief Combine fixed-order split partials and write the final output.
template <DTypeTag Tag>
__global__ void sumCombineKernel(const void *partials, unsigned char *dst,
                                 const sum::SumLayout layout, uint64_t outputs,
                                 uint32_t splits) {
  using Traits = sum::SumTraits<Tag>;
  using Acc = Traits::Acc;
  const Acc *const partial = static_cast<const Acc *>(partials);
  const uint64_t strideAll = static_cast<uint64_t>(gridDim.x) * blockDim.x;
  for (uint64_t oidx =
           (static_cast<uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
       oidx < outputs; oidx += strideAll) {
    Acc acc{};
    for (uint32_t split = 0U; split < splits; ++split) {
      acc += partial[(static_cast<uint64_t>(split) * outputs) + oidx];
    }
    Traits::store(dst + sum::decodeDstIdle(layout, oidx), acc);
  }
}

/// @brief Cached attributes of one concrete kernel function pointer.
struct KernelAttrEntry {
  const void *func = nullptr;
  hk::KernelAttrs attrs{};
};

struct DeviceKernelAttrs {
  std::array<KernelAttrEntry, 128> entries{};
  size_t count = 0U;
};

/// @brief Query kernel attributes from the runtime.
hk::KernelAttrs queryKernelAttrs(const void *func) {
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

/// @brief Query kernel attributes cached by concrete function pointer.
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

/// @brief Resolve launch geometry for one reduction kernel.
hk::LaunchConfig resolveSumLaunch(const hk::DeviceCaps &caps,
                                  const hk::KernelAttrs &attrs,
                                  uint64_t reduceExtent, uint64_t numReductions,
                                  bool reduceContiguous, uint32_t inputItemSize,
                                  uint32_t accumItemSize,
                                  hk::FullConfigCache *cache) noexcept {
  hk::ReductionParams params{};
  params.device = caps;
  params.kernel = attrs;
  params.reduceExtent = reduceExtent;
  params.numReductions = numReductions;
  params.reduceContiguous = reduceContiguous;
  params.op = hk::ReductionOp::Add;
  params.inputItemSize = inputItemSize;
  params.accumItemSize = accumItemSize;
  params.deterministic = true;
  params.intraBlock = hk::IntraBlockStrategy::Auto;
  params.crossBlock = hk::CrossBlockStrategy::TwoPass;
  params.blocksPerOutput = 0U;
  return hk::resolveLaunchConfig(params, cache);
}

/// @brief Grid cap based on the resident block budget.
uint32_t gridBlockCap(const hk::DeviceCaps &caps) noexcept {
  if (caps.smCount != 0U) {
    return caps.smCount * hk::FAST_BLOCKS_PER_SM;
  }
  return 1024U;
}

/// @brief Check the pending launch error and map it to a Nova status.
novaStatus_t checkLaunch() {
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    return mapError2Status(err);
  }
  return {
      .err = novaSuccess,
      .message = nova_get_error_msg(novaSuccess, nullptr),
  };
}

/// @brief Launch one typed reduction path with workspace handling.
template <DTypeTag Tag>
novaStatus_t launchTyped(const Tensor *input, const ReduceCanonicalForm &form,
                         const unsigned char *src, unsigned char *dst,
                         cudaStream_t stream) {
  using Traits = sum::SumTraits<Tag>;
  using Acc = Traits::Acc;
  sum::SumLayout layout{};
  sum::buildSumLayout(form, input->item_size, &layout);
  novaStatus_t status{};
  const auto props = getCudaDeviceProperties(&status);
  if (status.err != novaSuccess) {
    return status;
  }
  const hk::DeviceCaps caps = hk::capsFromDetected(props);
  const uint64_t outputs = form.idle_size;
  const uint64_t reduceTotal = form.reduce_size;
  const uint32_t itemBytes = Traits::kItemBytes;
  const uint32_t accBytes = static_cast<uint32_t>(sizeof(Acc));
  const uint32_t blockCap = gridBlockCap(caps);
  thread_local hk::FullConfigCache cache;

  if (layout.hasDenseInner != 0U) {
    if (outputs > 16U && reduceTotal <= 1024U) {
      const hk::KernelAttrs attrs = kernelAttrs(&sumSuffixWarpKernel<Tag>);
      const hk::LaunchConfig cfg = resolveSumLaunch(
          caps, attrs, reduceTotal, outputs, true, itemBytes, accBytes, &cache);
      const unsigned warp = caps.warpSize != 0U ? caps.warpSize : 32U;
      uint32_t threads = cfg.threads.x;
      threads = std::max(threads, warp);
      const uint32_t warpsPerBlock = threads / warp;
      const uint64_t gridNeeded =
          (outputs + static_cast<uint64_t>(warpsPerBlock) - 1U) / warpsPerBlock;
      const uint32_t gridX =
          static_cast<uint32_t>(gridNeeded < blockCap ? gridNeeded : blockCap);
      sumSuffixWarpKernel<Tag>
          <<<dim3(gridX, 1U, 1U), dim3(threads, 1U, 1U), 0U, stream>>>(
              src, dst, layout, outputs);
      return checkLaunch();
    }

    const hk::KernelAttrs attrs = kernelAttrs(&sumSuffixBlockKernel<Tag>);
    const hk::LaunchConfig cfg = resolveSumLaunch(
        caps, attrs, reduceTotal, outputs, true, itemBytes, accBytes, &cache);
    uint32_t outerSplits = 1U;
    uint32_t innerSplits = 1U;
    uint32_t usedSplits = 1U;
    const uint32_t totalSplits = sum::capDenseInnerSplits(
        cfg.blocks.y == 0U ? 1U : cfg.blocks.y, outputs, blockCap);
    sum::splitReductionWork(totalSplits, layout.outerRedCount, &outerSplits,
                            &innerSplits, &usedSplits);
    (void)outerSplits;
    (void)innerSplits;
    ncore::device::DeviceWorkspace workspace{};
    void *partials = nullptr;
    if (usedSplits > 1U) {
      if (outputs > SIZE_MAX / usedSplits ||
          outputs * usedSplits > SIZE_MAX / accBytes) {
        return {
            .err = novaOutOfMemory,
            .message = nova_get_error_msg(novaOutOfMemory, nullptr),
        };
      }
      const size_t bytes = static_cast<size_t>(outputs) * usedSplits * accBytes;
      status = workspace.reserve(bytes, deviceKind_t::DeviceCUDA,
                                 input->device.id, stream);
      if (status.err != novaSuccess) {
        return status;
      }
      partials = workspace.data();
    }
    const uint32_t gridX =
        static_cast<uint32_t>(outputs < blockCap ? outputs : blockCap);
    sumSuffixBlockKernel<Tag>
        <<<dim3(gridX, usedSplits, 1U), dim3(cfg.threads.x, 1U, 1U), 0U,
           stream>>>(src, dst, partials, layout, outputs, usedSplits);
    status = checkLaunch();
    if (status.err != novaSuccess || usedSplits == 1U) {
      return status;
    }
    const hk::KernelAttrs combineAttrs = kernelAttrs(&sumCombineKernel<Tag>);
    const hk::LaunchConfig combineCfg =
        resolveSumLaunch(caps, combineAttrs, usedSplits, outputs, false,
                         accBytes, accBytes, &cache);
    uint32_t combineThreads = combineCfg.threads.x;
    if (combineThreads == 0U) {
      combineThreads = hk::FAST_THREADS;
    }
    const uint64_t combineGridNeeded =
        (outputs + combineThreads - 1U) / combineThreads;
    const uint32_t combineGridX = static_cast<uint32_t>(
        combineGridNeeded < blockCap ? combineGridNeeded : blockCap);
    sumCombineKernel<Tag>
        <<<dim3(combineGridX, 1U, 1U), dim3(combineThreads, 1U, 1U), 0U,
           stream>>>(partials, dst, layout, outputs, usedSplits);
    return checkLaunch();
  }

  if (outputs < 32U) {
    const hk::KernelAttrs attrs = kernelAttrs(&sumBlockGenericKernel<Tag>);
    const hk::LaunchConfig cfg = resolveSumLaunch(
        caps, attrs, reduceTotal, outputs, false, itemBytes, accBytes, &cache);
    const uint32_t splits = cfg.blocks.y == 0U ? 1U : cfg.blocks.y;
    ncore::device::DeviceWorkspace workspace{};
    void *partials = nullptr;
    if (splits > 1U) {
      if (outputs > SIZE_MAX / splits ||
          outputs * splits > SIZE_MAX / accBytes) {
        return {
            .err = novaOutOfMemory,
            .message = nova_get_error_msg(novaOutOfMemory, nullptr),
        };
      }
      const size_t bytes = static_cast<size_t>(outputs) * splits * accBytes;
      status = workspace.reserve(bytes, deviceKind_t::DeviceCUDA,
                                 input->device.id, stream);
      if (status.err != novaSuccess) {
        return status;
      }
      partials = workspace.data();
    }
    const uint32_t gridX =
        static_cast<uint32_t>(outputs < blockCap ? outputs : blockCap);
    sumBlockGenericKernel<Tag>
        <<<dim3(gridX, splits, 1U), dim3(cfg.threads.x, 1U, 1U), 0U, stream>>>(
            src, dst, partials, layout, outputs, reduceTotal, splits);
    status = checkLaunch();
    if (status.err != novaSuccess || splits == 1U) {
      return status;
    }
    const hk::KernelAttrs combineAttrs = kernelAttrs(&sumCombineKernel<Tag>);
    const hk::LaunchConfig combineCfg = resolveSumLaunch(
        caps, combineAttrs, splits, outputs, false, accBytes, accBytes, &cache);
    uint32_t combineThreads = combineCfg.threads.x;
    if (combineThreads == 0U) {
      combineThreads = hk::FAST_THREADS;
    }
    const uint64_t combineGridNeeded =
        (outputs + combineThreads - 1U) / combineThreads;
    const uint32_t combineGridX = static_cast<uint32_t>(
        combineGridNeeded < blockCap ? combineGridNeeded : blockCap);
    sumCombineKernel<Tag>
        <<<dim3(combineGridX, 1U, 1U), dim3(combineThreads, 1U, 1U), 0U,
           stream>>>(partials, dst, layout, outputs, splits);
    return checkLaunch();
  }

  const hk::KernelAttrs attrs = kernelAttrs(&sumOutputKernel<Tag>);
  const hk::LaunchConfig cfg = resolveSumLaunch(
      caps, attrs, reduceTotal, outputs, false, itemBytes, accBytes, &cache);
  const uint32_t threads =
      cfg.threads.x == 0U ? hk::FAST_THREADS : cfg.threads.x;
  const uint64_t gridNeeded = (outputs + threads - 1U) / threads;
  const uint32_t gridX =
      static_cast<uint32_t>(gridNeeded < blockCap ? gridNeeded : blockCap);
  sumOutputKernel<Tag>
      <<<dim3(gridX, 1U, 1U), dim3(threads, 1U, 1U), 0U, stream>>>(
          src, dst, layout, outputs, reduceTotal);
  return checkLaunch();
}

} // namespace

/**
 * @brief Run the native CUDA leaf of a sum.
 *
 * @details
 * Called only after dispatch selected this rung. Empty outputs and
 * zero-sized reduced dimensions settle directly, a unit reduction copies
 * its cast operand respecting strides, and the remaining canonical
 * problems launch the selected device kernel on @p stream.
 *
 * @param[in] params  Traversal sum parameters.
 * @param[in] stream  CUDA stream that receives the launch, normally the
 *                    device engine stream.
 *
 * @return @ref novaDtypeNotSupported for an unsupported compute dtype,
 *         @ref novaInvalidMemoryLayout when the problem cannot be
 *         canonicalized, or the launch/copy status.
 */
novaStatus_t launchCudaSumKernel(const TraversalSumOpParams *params,
                                 cudaStream_t stream) {
  const Tensor *input = params->input;
  Tensor *output = params->output;
  const DType_ compute = params->has_dtype ? params->dtype : input->dtype;
  if (!sumDtypeSupported(compute.tag)) {
    return {
        .err = novaDtypeNotSupported,
        .message = "The CUDA sum does not support this compute dtype.\n",
    };
  }
  if (output->size == 0U) {
    return {
        .err = novaSuccess,
        .message = nova_get_error_msg(novaSuccess, nullptr),
    };
  }
  bool reduced[NOVA_MAX_DIMS] = {};
  reduce_reduced_dims(params->axes, params->naxes, input->ndims, reduced);
  for (size_t dim = 0U; dim < input->ndims; ++dim) {
    if (reduced[dim] && input->shape[dim] == 0U) {
      return fillZero(output, stream);
    }
  }
  ReduceCastView acquired = {.view = {}, .owned = false};
  novaStatus_t status = reduce_cast_acquire(input, compute, &acquired);
  if (status.err != novaSuccess) {
    return status;
  }
  ReduceCanonicalForm form = {};
  if (!reduce_canonical_form(&acquired.view, output, reduced, params->keepdim,
                             &form)) {
    reduce_cast_release(&acquired);
    return {
        .err = novaInvalidMemoryLayout,
        .message = "The CUDA sum cannot canonicalize this problem.\n",
    };
  }
  if (form.reduce_size == 1U) {
    status = reduce_copy_canonical(&acquired.view, output, &form);
    reduce_cast_release(&acquired);
    return status;
  }
  const unsigned char *src = acquired.view.data.data + acquired.view.offset;
  unsigned char *dst = output->data.data + output->offset;
  switch (acquired.view.dtype.tag) {
  case Float64:
    status = launchTyped<Float64>(&acquired.view, form, src, dst, stream);
    break;
  case Float32:
    status = launchTyped<Float32>(&acquired.view, form, src, dst, stream);
    break;
  case Float16:
    status = launchTyped<Float16>(&acquired.view, form, src, dst, stream);
    break;
  case BFloat16:
    status = launchTyped<BFloat16>(&acquired.view, form, src, dst, stream);
    break;
  case Float8E4M3fn:
    status = launchTyped<Float8E4M3fn>(&acquired.view, form, src, dst, stream);
    break;
  case Float8E5M2:
    status = launchTyped<Float8E5M2>(&acquired.view, form, src, dst, stream);
    break;
  case Signed8:
    status = launchTyped<Signed8>(&acquired.view, form, src, dst, stream);
    break;
  case UnSigned8:
    status = launchTyped<UnSigned8>(&acquired.view, form, src, dst, stream);
    break;
  case Signed16:
    status = launchTyped<Signed16>(&acquired.view, form, src, dst, stream);
    break;
  case UnSigned16:
    status = launchTyped<UnSigned16>(&acquired.view, form, src, dst, stream);
    break;
  case Signed32:
    status = launchTyped<Signed32>(&acquired.view, form, src, dst, stream);
    break;
  case UnSigned32:
    status = launchTyped<UnSigned32>(&acquired.view, form, src, dst, stream);
    break;
  case Signed64:
    status = launchTyped<Signed64>(&acquired.view, form, src, dst, stream);
    break;
  case UnSigned64:
    status = launchTyped<UnSigned64>(&acquired.view, form, src, dst, stream);
    break;
  default:
    status = {
        .err = novaDtypeNotSupported,
        .message = "The CUDA sum does not support this compute dtype.\n",
    };
    break;
  }
  reduce_cast_release(&acquired);
  return status;
}

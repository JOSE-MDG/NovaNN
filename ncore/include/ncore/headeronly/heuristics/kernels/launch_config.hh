/**
 * @file launch_config.hh
 * @brief Single entry point for kernel launch heuristics.
 *
 * @details
 * Include this header and call `resolveLaunchConfig` with any pattern
 * parameter struct.
 */

#pragma once

#include <bit>
#include <cmath>

#include "patterns/routing.hh"

namespace ncore::heuristics::kernels {

namespace detail {

inline uint64_t quantizedHint(float v) noexcept {
  if (!std::isfinite(v) || v <= 0.0F) {
    return 0U;
  }
  return static_cast<uint64_t>(v > 1000.0F ? 1000000U : v * 1000.0F);
}

// Per-stage shape/dtype fold; defined after every fullKeyFor overload.
inline uint64_t fusedStageKey(const FusedStage &s, uint32_t arch,
                              uint32_t depth) noexcept;

/// Exact key: every field the Full resolver reads, no shape bucketing.
inline FullCacheKey fullKeyFor(const ElementWiseParams &p,
                               uint32_t arch) noexcept {
  FullCacheKey key{};
  key.pattern = ExecutionPattern::ElementWise;
  uint64_t h = foldU64(0xE1E4, p.numElements);
  h = foldU64(h, p.inputItemSize);
  h = foldU64(h, p.outputItemSize);
  h = foldU64(h, p.inputAlignBytes);
  h = foldU64(h, p.outputAlignBytes);
  h = foldU64(h, p.packedElemsPerUnit);
  h = foldU64(h,
              static_cast<uint64_t>(p.inputContiguous ? 1U : 0U) |
                  (static_cast<uint64_t>(p.outputContiguous ? 1U : 0U) << 1U));
  h = foldU64(h, p.numInputs);
  // The resolver branches on the roofline verdict, not on the float bits.
  h = foldU64(h, static_cast<uint64_t>(elementWiseBandwidthBound(p) ? 1U : 0U));
  h = foldU64(h, static_cast<uint64_t>(p.ilpPreference));
  h = foldU64(h, static_cast<uint64_t>(p.tailStrategy));
  h = foldU64(h, p.reuseAfter ? 1U : 0U);
  key.shapeBucket = h;
  key.dtypeTag = foldDtypeTag(p.inputItemSize, p.outputItemSize);
  key.archTag = arch;
  return key;
}

inline FullCacheKey fullKeyFor(const ReductionParams &p,
                               uint32_t arch) noexcept {
  FullCacheKey key{};
  key.pattern = ExecutionPattern::Reduction;
  uint64_t h = foldU64(0x2ED0, p.reduceExtent);
  h = foldU64(h, p.numReductions);
  h = foldU64(h, static_cast<uint64_t>(p.reduceContiguous ? 1U : 0U));
  h = foldU64(h, static_cast<uint64_t>(p.op));
  h = foldU64(h, p.inputItemSize);
  h = foldU64(h, p.accumItemSize);
  h = foldU64(h, static_cast<uint64_t>(p.intraBlock));
  h = foldU64(h, p.deterministic ? 1U : 0U);
  h = foldU64(h, static_cast<uint64_t>(p.crossBlock));
  h = foldU64(h, p.blocksPerOutput);
  key.shapeBucket = h;
  key.dtypeTag = foldDtypeTag(p.inputItemSize, p.accumItemSize);
  key.archTag = arch;
  return key;
}

inline FullCacheKey fullKeyFor(const LayoutTransformParams &p,
                               uint32_t arch) noexcept {
  FullCacheKey key{};
  key.pattern = ExecutionPattern::LayoutTransformation;
  uint64_t h = foldU64(0x1A90U, p.layout.ndim);
  const uint32_t dims =
      p.layout.ndim < LAYOUT_MAX_RANK ? p.layout.ndim : LAYOUT_MAX_RANK;
  for (uint32_t i = 0; i < dims; ++i) {
    h = foldU64(h, static_cast<uint64_t>(p.layout.shape[i]));
    h = foldU64(h, p.perm[i]);
  }
  // perm decides tiled versus streaming, so a key without it would serve a
  // tile grid to a linear kernel and the reverse.
  h = foldU64(h, static_cast<uint64_t>(p.bankStrategy));
  key.shapeBucket = h;
  key.dtypeTag = p.itemSize;
  key.archTag = arch;
  return key;
}

inline FullCacheKey fullKeyFor(const ParallelScanParams &p,
                               uint32_t arch) noexcept {
  FullCacheKey key{};
  key.pattern = ExecutionPattern::ParallelScan;
  uint64_t h = foldU64(foldU64(0x5CA9U, p.scanExtent), p.numScans);
  h = foldU64(h, p.inclusive ? 1U : 0U);
  h = foldU64(h, static_cast<uint64_t>(p.op));
  h = foldU64(h, p.deterministic ? 1U : 0U);
  h = foldU64(h, static_cast<uint64_t>(p.buffering));
  h = foldU64(h, static_cast<uint64_t>(p.crossBlock));
  key.shapeBucket = h;
  key.dtypeTag = p.itemSize;
  key.archTag = arch;
  return key;
}

inline FullCacheKey fullKeyFor(const SortHistogramParams &p,
                               uint32_t arch) noexcept {
  FullCacheKey key{};
  key.pattern = ExecutionPattern::SortAndHistogram;
  uint64_t h = foldU64(0x50A7U, p.numElements);
  h = foldU64(h, p.numBins);
  h = foldU64(h, static_cast<uint64_t>(p.mode));
  // The resolver narrows the radix width, so the requested width is keyed.
  h = foldU64(h, p.bitsPerPass);
  h = foldU64(h, static_cast<uint64_t>(p.valueMin));
  h = foldU64(h, static_cast<uint64_t>(p.valueMax));
  h = foldU64(h, p.distribution.numDistinct);
  // The resolver branches on the >0.8 concentration verdict (Auto promotes
  // to PerWarp), so the key folds that verdict, not the quantized float:
  // two values on opposite sides of the threshold must not share a key.
  h = foldU64(h, p.distribution.concentration01 > 0.8F ? 1U : 0U);
  h = foldU64(h, static_cast<uint64_t>(p.privatization));
  key.shapeBucket = h;
  key.dtypeTag = foldDtypeTag(p.keyItemSize, p.valueItemSize);
  key.archTag = arch;
  return key;
}

inline FullCacheKey fullKeyFor(const SpatialNeighborhoodParams &p,
                               uint32_t arch) noexcept {
  FullCacheKey key{};
  key.pattern = ExecutionPattern::SpatialNeighborhood;
  uint64_t h = foldU64(0x59A7U, p.filterH);
  h = foldU64(h, p.filterW);
  h = foldU64(h, p.filterD);
  h = foldU64(h, p.dilationH);
  h = foldU64(h, p.dilationW);
  h = foldU64(h, p.dilationD);
  h = foldU64(h, p.strideH);
  h = foldU64(h, p.strideW);
  h = foldU64(h, p.strideD);
  h = foldU64(h, p.inH);
  h = foldU64(h, p.inW);
  h = foldU64(h, p.inD);
  h = foldU64(h, p.outH);
  h = foldU64(h, p.outW);
  h = foldU64(h, p.outD);
  h = foldU64(h, p.inChannels);
  h = foldU64(h, p.outChannels);
  h = foldU64(h, p.itemSize);
  h = foldU64(h, p.channelsPerThread);
  h = foldU64(h, p.filterConstEligible ? 1U : 0U);
  h = foldU64(h, static_cast<uint64_t>(p.border));
  h = foldU64(h, p.allowTensorReformulation ? 1U : 0U);
  key.shapeBucket = h;
  key.dtypeTag = p.itemSize;
  key.archTag = arch;
  return key;
}

inline FullCacheKey fullKeyFor(const GemmParams &p, uint32_t arch) noexcept {
  FullCacheKey key{};
  key.pattern = ExecutionPattern::GEMM;
  uint64_t h = foldU64(0x6E44U, p.M);
  h = foldU64(h, p.N);
  h = foldU64(h, p.K);
  h = foldU64(h, static_cast<uint64_t>(p.splitK));
  h = foldU64(h, static_cast<uint64_t>(p.schedule));
  h = foldU64(h, static_cast<uint64_t>(p.inputDtype.tag));
  h = foldU64(h, static_cast<uint64_t>(p.accumDtype.tag));
  h = foldU64(h, p.aRowMajor ? 1U : 0U);
  h = foldU64(h, p.bRowMajor ? 1U : 0U);
  h = foldU64(h, p.numStages);
  h = foldU64(h, static_cast<uint64_t>(p.traversal));
  h = foldU64(h, static_cast<uint64_t>(p.warpRole));
  // The tuning table is an input of the resolver; fold its identity so a
  // swapped table cannot serve a stale winner.
  h = foldU64(h, reinterpret_cast<uintptr_t>(p.tuningTable));
  if (p.tuningTable != nullptr) {
    h = foldU64(h, reinterpret_cast<uintptr_t>(p.tuningTable->entries));
    h = foldU64(h, p.tuningTable->numEntries);
  }
  key.shapeBucket = h;
  key.dtypeTag = foldDtypeTag(static_cast<uint64_t>(p.inputDtype.tag),
                              static_cast<uint64_t>(p.accumDtype.tag));
  key.archTag = arch;
  return key;
}

inline FullCacheKey fullKeyFor(const GatherScatterParams &p,
                               uint32_t arch) noexcept {
  FullCacheKey key{};
  key.pattern = ExecutionPattern::GatherScatter;
  uint64_t h = foldU64(0x6A75U, p.numIndices);
  h = foldU64(h, p.segmentSize);
  h = foldU64(h, p.indicesUnique ? 1U : 0U);
  h = foldU64(h, static_cast<uint64_t>(p.distribution.spread));
  // The resolver branches on the >0.7 locality verdict (coarser grain), so
  // the key folds that verdict, not the quantized float.
  h = foldU64(h, p.distribution.locality01 > 0.7F ? 1U : 0U);
  h = foldU64(h, p.expectIntraWarpDup ? 1U : 0U);
  h = foldU64(h, quantizedHint(p.readWriteRatio));
  h = foldU64(h, static_cast<uint64_t>(p.dedup));
  h = foldU64(h, static_cast<uint64_t>(p.presort));
  key.shapeBucket = h;
  key.dtypeTag = foldDtypeTag(p.dataItemSize, p.indexItemSize);
  key.archTag = arch;
  return key;
}

inline FullCacheKey fullKeyFor(const FusedOperatorParams &p, uint32_t arch,
                               uint32_t depth = 0) noexcept {
  FullCacheKey key{};
  key.pattern = ExecutionPattern::FusedOperator;
  uint64_t h = p.numStages;
  const uint32_t n =
      p.numStages < FUSED_MAX_STAGES ? p.numStages : FUSED_MAX_STAGES;
  const bool deep = depth >= FUSED_MAX_NESTING;
  for (uint32_t i = 0; i < n; ++i) {
    h = foldU64(h, static_cast<uint64_t>(p.stages[i].pattern));
    const FusedStage &s = p.stages[i];
    if (!deep && s.params != nullptr && s.params->pattern() == s.pattern) {
      h = foldU64(h, fusedStageKey(s, arch, depth));
    }
  }
  h = foldU64(h, static_cast<uint64_t>(p.recompute));
  h = foldU64(h, static_cast<uint64_t>(p.placement));
  h = foldU64(h, static_cast<uint64_t>(p.sync));
  h = foldU64(h, p.smemReusable ? 1U : 0U);
  h = foldU64(h, p.maxLiveValues);
  h = foldU64(h, p.incrementalBlocks ? 1U : 0U);
  key.shapeBucket = h;
  key.archTag = arch;
  return key;
}

/// Per-stage shape/dtype fold backing the fused key.
inline uint64_t fusedStageKey(const FusedStage &s, uint32_t arch,
                              uint32_t depth) noexcept {
  switch (s.pattern) {
  case ExecutionPattern::ElementWise: {
    const FullCacheKey k =
        fullKeyFor(static_cast<const ElementWiseParams &>(*s.params), arch);
    return foldU64(k.shapeBucket, k.dtypeTag);
  }
  case ExecutionPattern::Reduction: {
    const FullCacheKey k =
        fullKeyFor(static_cast<const ReductionParams &>(*s.params), arch);
    return foldU64(k.shapeBucket, k.dtypeTag);
  }
  case ExecutionPattern::LayoutTransformation: {
    const FullCacheKey k =
        fullKeyFor(static_cast<const LayoutTransformParams &>(*s.params), arch);
    return foldU64(k.shapeBucket, k.dtypeTag);
  }
  case ExecutionPattern::ParallelScan: {
    const FullCacheKey k =
        fullKeyFor(static_cast<const ParallelScanParams &>(*s.params), arch);
    return foldU64(k.shapeBucket, k.dtypeTag);
  }
  case ExecutionPattern::SortAndHistogram: {
    const FullCacheKey k =
        fullKeyFor(static_cast<const SortHistogramParams &>(*s.params), arch);
    return foldU64(k.shapeBucket, k.dtypeTag);
  }
  case ExecutionPattern::SpatialNeighborhood: {
    const FullCacheKey k = fullKeyFor(
        static_cast<const SpatialNeighborhoodParams &>(*s.params), arch);
    return foldU64(k.shapeBucket, k.dtypeTag);
  }
  case ExecutionPattern::GEMM: {
    const FullCacheKey k =
        fullKeyFor(static_cast<const GemmParams &>(*s.params), arch);
    return foldU64(k.shapeBucket, k.dtypeTag);
  }
  case ExecutionPattern::GatherScatter: {
    const FullCacheKey k =
        fullKeyFor(static_cast<const GatherScatterParams &>(*s.params), arch);
    return foldU64(k.shapeBucket, k.dtypeTag);
  }
  case ExecutionPattern::FusedOperator: {
    const FullCacheKey k = fullKeyFor(
        static_cast<const FusedOperatorParams &>(*s.params), arch, depth + 1);
    return foldU64(k.shapeBucket, k.dtypeTag);
  }
  }
  return foldU64(0x9E3779B9ULL, static_cast<uint64_t>(s.pattern));
}

/// Fold of the compiled-kernel facts every resolver reads back.
inline uint32_t kernelTagFor(const KernelAttrs &k) noexcept {
  uint64_t h = foldU64(k.regsPerThread, k.maxThreadsPerBlockKernel);
  h = foldU64(h, k.staticSmemBytes);
  h = foldU64(h, k.dynSmemPerBlock);
  h = foldU64(h, k.dynSmemPerThread);
  h = foldU64(h, k.smemOptIn ? 1U : 0U);
  return static_cast<uint32_t>(h ^ (h >> 32U));
}

/// Fold of the device caps that must distinguish cache entries.
inline uint64_t deviceTagFor(const DeviceCaps &d) noexcept {
  uint64_t h = 0xcbf29ce484222325ULL;
  h = detail::foldU64(h, d.smCount);
  h = detail::foldU64(h, d.maxThreadsPerSM);
  h = detail::foldU64(h, d.maxBlocksPerSM);
  h = detail::foldU64(h, d.regsPerSM);
  h = detail::foldU64(h, d.regsAllocGranularity);
  h = detail::foldU64(h, d.smemPerBlock);
  h = detail::foldU64(h, d.smemPerBlockOptin);
  h = detail::foldU64(h, d.smemPerSM);
  h = detail::foldU64(h, d.smemReservedPerBlock);
  h = detail::foldU64(h, d.warpSize);
  h = detail::foldU64(h, d.maxThreadsPerBlockDevice);
  h = detail::foldU64(h, d.maxGridX);
  h = detail::foldU64(h, d.maxGridY);
  h = detail::foldU64(h, d.maxGridZ);
  h = detail::foldU64(h, d.memBandwidthBytesPerSec);
  h = detail::foldU64(h, d.peakFlops);
  h = detail::foldU64(h, d.l2Size);
  h = detail::foldU64(h, d.l2MaxWindow);
  h = detail::foldU64(h, d.asyncCopyEngines ? 1U : 0U);
  return h;
}

/// Hash of a full cache key (single source of truth, spec 2.2).
// hashKey/sameKey live in routing.hh next to FullCacheKey.

/// Lookup-or-compute wrapper shared by every Full branch.
template <typename Params, typename Resolver>
inline LaunchConfig resolveCached(const Params &d, const DeviceCaps &dev,
                                  const KernelAttrs &k, FullConfigCache *cache,
                                  Resolver resolve) noexcept {
  FullCacheKey key = fullKeyFor(d, dev.archVersion);
  key.kernelTag = kernelTagFor(k);
  key.deviceTag = detail::deviceTagFor(dev);
  LaunchConfig cfg{};
  if (cache != nullptr && cache->lookup(key, &cfg)) {
    return clampConfig(cfg, dev, k);
  }
  cfg = resolve(d);
  if (cache != nullptr) {
    cache->store(key, cfg);
  }
  return clampConfig(cfg, dev, k);
}

} // namespace detail

/**
 * @brief Resolve the grid/block pair for one launch.
 *
 * @details
 * Probes the optional config cache when provided and stores misses.
 * Returns the all-ones floor on degenerate input, never an illegal
 * launch.
 *
 * @param[in] params Pattern facts with cached device data.
 * @param[in] cache  Optional config cache, null to skip.
 * @return Grid/block pair for `dim3` construction.
 */
inline LaunchConfig
resolveLaunchConfig(const LaunchParamsBase &params,
                    FullConfigCache *cache = nullptr) noexcept {
  const ExecutionPattern tag = params.pattern();
  LaunchConfig cfg{};
  if (resolveTier(params) == HeuristicTier::Fast) {
    switch (tag) {
    case ExecutionPattern::ElementWise:
      cfg = resolveElementWiseFast(
          static_cast<const ElementWiseParams &>(params));
      break;
    case ExecutionPattern::Reduction:
      cfg = resolveReductionFast(static_cast<const ReductionParams &>(params));
      break;
    case ExecutionPattern::LayoutTransformation:
      cfg = resolveLayoutTransformFast(
          static_cast<const LayoutTransformParams &>(params));
      break;
    case ExecutionPattern::ParallelScan:
      cfg = resolveParallelScanFast(
          static_cast<const ParallelScanParams &>(params));
      break;
    case ExecutionPattern::SortAndHistogram:
      cfg = resolveSortHistogramFast(
          static_cast<const SortHistogramParams &>(params));
      break;
    case ExecutionPattern::SpatialNeighborhood:
      cfg = resolveSpatialNeighborhoodFast(
          static_cast<const SpatialNeighborhoodParams &>(params));
      break;
    case ExecutionPattern::GEMM:
      cfg = resolveGemmFast(static_cast<const GemmParams &>(params));
      break;
    case ExecutionPattern::GatherScatter:
      cfg = resolveGatherScatterFast(
          static_cast<const GatherScatterParams &>(params));
      break;
    case ExecutionPattern::FusedOperator:
      cfg = resolveFusedOperatorFast(
          static_cast<const FusedOperatorParams &>(params));
      break;
    }
    return cfg;
  }
  switch (tag) {
  case ExecutionPattern::ElementWise:
    cfg = detail::resolveCached(static_cast<const ElementWiseParams &>(params),
                                params.device, params.kernel, cache,
                                resolveElementWise);
    break;
  case ExecutionPattern::Reduction:
    cfg = detail::resolveCached(static_cast<const ReductionParams &>(params),
                                params.device, params.kernel, cache,
                                resolveReduction);
    break;
  case ExecutionPattern::LayoutTransformation:
    cfg = detail::resolveCached(
        static_cast<const LayoutTransformParams &>(params), params.device,
        params.kernel, cache, resolveLayoutTransform);
    break;
  case ExecutionPattern::ParallelScan:
    cfg = detail::resolveCached(static_cast<const ParallelScanParams &>(params),
                                params.device, params.kernel, cache,
                                resolveParallelScan);
    break;
  case ExecutionPattern::SortAndHistogram:
    cfg = detail::resolveCached(
        static_cast<const SortHistogramParams &>(params), params.device,
        params.kernel, cache, resolveSortHistogram);
    break;
  case ExecutionPattern::SpatialNeighborhood:
    cfg = detail::resolveCached(
        static_cast<const SpatialNeighborhoodParams &>(params), params.device,
        params.kernel, cache, resolveSpatialNeighborhood);
    break;
  case ExecutionPattern::GEMM:
    cfg =
        detail::resolveCached(static_cast<const GemmParams &>(params),
                              params.device, params.kernel, cache, resolveGemm);
    break;
  case ExecutionPattern::GatherScatter:
    cfg = detail::resolveCached(
        static_cast<const GatherScatterParams &>(params), params.device,
        params.kernel, cache, resolveGatherScatter);
    break;
  case ExecutionPattern::FusedOperator:
    cfg = detail::resolveCached(
        static_cast<const FusedOperatorParams &>(params), params.device,
        params.kernel, cache, resolveFusedOperator);
    break;
  }
  return cfg;
}

} // namespace ncore::heuristics::kernels

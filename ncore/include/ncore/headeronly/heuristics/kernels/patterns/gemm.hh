/**
 * @file gemm.hh
 * @brief Launch heuristic for dense matrix multiplication.
 */

#pragma once

#include <algorithm>

#include <ncore/core/dtype.h>

#include "common.hh"

namespace ncore::heuristics::kernels {

/**
 * @enum ActivationKind
 * @brief Epilogue activation fused after the product.
 */
enum class ActivationKind : uint8_t { None, Relu, Gelu, Silu, Softmax, Custom };

/**
 * @enum SplitK
 * @brief K-splitting policy, Auto decides from wave analysis.
 */
enum class SplitK : uint8_t { Auto, NoSplit, SplitK };

/**
 * @enum CtaSchedule
 * @brief Block-per-tile vs persistent work queue, Auto decides.
 *
 * @details
 * StreamK forces the SM-proportional fixed grid with fractional K
 * assignment done by the kernel; Auto never selects it unasked.
 */
enum class CtaSchedule : uint8_t { Auto, BlockPerTile, Persistent, StreamK };

/**
 * @enum TraversalOrder
 * @brief Output tile walk order for L2 reuse, Auto decides.
 */
enum class TraversalOrder : uint8_t { Auto, RowMajor, Swizzled, Grouped };

/**
 * @enum WarpRole
 * @brief Lockstep vs load/compute warp specialization, Auto decides.
 */
enum class WarpRole : uint8_t {
  Auto,
  Lockstep,
  Specialized,
  Cooperative,
  PingPong
};

/// Fast coverage bound on every dimension.
inline constexpr uint64_t GEMM_FAST_MAX_DIM = 128;
/// Smallest K left to one split, so a split never starves its loop.
inline constexpr uint64_t GEMM_MIN_K_PER_SPLIT = 256;

/**
 * @struct Epilogue
 * @brief Post-GEMM work fused before the global write.
 */
struct Epilogue {
  bool bias = false;                                ///< Add bias vector.
  ActivationKind activation = ActivationKind::None; ///< Activation.
  bool normalize = false;                           ///< Normalization pass.
};

/**
 * @struct GemmTuningEntry
 * @brief One measured configuration (table row format).
 */
struct GemmTuningEntry {
  uint64_t mBucket = 0, nBucket = 0, kBucket = 0; ///< Shape bucket, pow2.
  uint32_t dtypeTag = 0; ///< Input/accum pair tag, foldDtypeTag encoding.
  uint32_t archTag = 0;  ///< Architecture tag, DeviceCaps encoding.
  uint32_t tileM = 0, tileN = 0, tileK = 0; ///< Winning tile.
  uint8_t stages = 0;                       ///< Pipeline stages used.
  uint32_t numSplits = 0;                   ///< K splits used.
};

/**
 * @struct GemmTuningTable
 * @brief Optional empirical table; null runs analytic-only.
 */
struct GemmTuningTable {
  const GemmTuningEntry *entries = nullptr; ///< Rows, ascending bucket order.
  uint32_t numEntries = 0;                  ///< Row count.
};

/**
 * @struct GemmParams
 * @brief Facts for one GEMM launch.
 */
struct GemmParams : LaunchParamsBase {
  uint64_t M = 0, N = 0, K = 0;              ///< Matrix dimensions.
  DType_ inputDtype = kFloat32;              ///< Input element type.
  DType_ accumDtype = kFloat32;              ///< Accumulator type.
  bool aRowMajor = false, bRowMajor = false; ///< Input layouts.
  Epilogue epilogue;                         ///< Fused post work.
  uint8_t numStages = 0;                     ///< Pipeline stages, 0 for Auto.
  SplitK splitK = SplitK::Auto;
  CtaSchedule schedule = CtaSchedule::Auto;
  TraversalOrder traversal = TraversalOrder::Auto;
  WarpRole warpRole = WarpRole::Auto;
  const GemmTuningTable *tuningTable = nullptr;

  [[nodiscard]] ExecutionPattern pattern() const noexcept override {
    return ExecutionPattern::GEMM;
  }
};

/**
 * @struct GemmPlan
 * @brief Geometry and the tiling facts the GEMM kernel must honour.
 */
struct GemmPlan {
  LaunchConfig config; ///< Grid/block pair.
  uint32_t tileM = 0;  ///< Output rows per tile.
  uint32_t tileN = 0;  ///< Output columns per tile.
  uint32_t tileK = 0;  ///< Reduction strip per stage.
  uint32_t stages = 0; ///< Pipeline depth.
  uint32_t splits = 1; ///< K partitions.
  TraversalOrder traversal = TraversalOrder::Auto; ///< Output walk order.
  WarpRole warpRole = WarpRole::Auto;              ///< Warp roles in the tile.
};

namespace detail {

/// Saturating FLOP count 2*M*N*K.
inline uint64_t gemmFlops(const GemmParams &p) noexcept {
  uint64_t mn = satMul(p.M, p.N);
  if (mn == ~0ULL) {
    return ~0ULL;
  }
  uint64_t mnk = satMul(mn, p.K);
  if (mnk > ~0ULL / 2U) {
    return ~0ULL;
  }
  return mnk * 2U;
}

/// Trivial epilogues fuse for free; anything else needs Full. Custom
/// is always non-trivial: unlisted work must never claim the cheap path.
constexpr bool gemmEpilogueTrivial(const Epilogue &e) noexcept {
  return !e.normalize && e.activation != ActivationKind::Softmax &&
         e.activation != ActivationKind::Gelu &&
         e.activation != ActivationKind::Silu &&
         e.activation != ActivationKind::Custom;
}

/// Table lookup by bucket triple plus dtype and arch tags; null when
/// no interpretable hit.
inline const GemmTuningEntry *gemmTableHit(const GemmParams &p) noexcept {
  if (p.tuningTable == nullptr || p.tuningTable->entries == nullptr ||
      p.tuningTable->numEntries == 0) {
    return nullptr;
  }
  const uint64_t mb = nextPow2(p.M);
  const uint64_t nb = nextPow2(p.N);
  const uint64_t kb = nextPow2(p.K);
  const uint32_t wantDtype =
      foldDtypeTag(static_cast<uint64_t>(p.inputDtype.tag),
                   static_cast<uint64_t>(p.accumDtype.tag));
  const uint32_t wantArch = p.device.archVersion;
  for (uint32_t i = 0; i < p.tuningTable->numEntries; ++i) {
    const GemmTuningEntry &e = p.tuningTable->entries[i];
    if (e.mBucket == mb && e.nBucket == nb && e.kBucket == kb &&
        e.dtypeTag == wantDtype && e.archTag == wantArch) {
      return &e;
    }
  }
  return nullptr;
}

} // namespace detail

/// Total output elements.
inline uint64_t fastParallelWork(const GemmParams &p) noexcept {
  return detail::satMul(p.M, p.N);
}

/// 16x16 output tiles.
inline uint64_t fastOutputTiles(const GemmParams &p) noexcept {
  return detail::satMul(detail::ceilDiv(p.M, 16U), detail::ceilDiv(p.N, 16U));
}

/// Fused multiply-adds.
inline uint64_t fastComputeFlops(const GemmParams &p) noexcept {
  return detail::gemmFlops(p);
}

/// Bytes moved for both operands and the output tile.
inline uint64_t fastTrafficBytes(const GemmParams &p) noexcept {
  const uint64_t bytes = p.inputDtype == kFloat64 ||
                                 p.inputDtype == kSigned64 ||
                                 p.inputDtype == kUnSigned64
                             ? 8U
                             : 4U;
  const uint64_t elems = detail::satAdd(
      detail::satAdd(detail::satMul(p.M, p.K), detail::satMul(p.K, p.N)),
      detail::satMul(p.M, p.N));
  return detail::satMul(elems, bytes);
}

/// Proven coalescing follows the row-major contract on both operands.
inline bool fastProvenCoalesced(const GemmParams &p) noexcept {
  return p.aRowMajor && p.bRowMajor;
}

/// @brief True for tiny shapes with a trivial epilogue.
inline bool coversGemmFast(const GemmParams &p) noexcept {
  if (p.M == 0 || p.N == 0 || p.K == 0) {
    return true;
  }
  return p.M <= GEMM_FAST_MAX_DIM && p.N <= GEMM_FAST_MAX_DIM &&
         p.K <= GEMM_FAST_MAX_DIM && detail::gemmEpilogueTrivial(p.epilogue);
}

/// @brief Fixed 16-cubed tile, block per tile.
inline LaunchConfig resolveGemmFast(const GemmParams &p) noexcept {
  if (p.M == 0 || p.N == 0 || p.K == 0) {
    return LaunchConfig{};
  }
  const uint32_t threads = detail::fastThreads(p.device, p.kernel);
  const uint64_t tiles =
      detail::satMul(detail::ceilDiv(p.M, 16U), detail::ceilDiv(p.N, 16U));
  const uint64_t cap = fastGridCap(p.device, p.kernel, threads);
  uint64_t blocks = tiles != 0 ? tiles : 1;
  if (cap != 0 && blocks > cap) {
    blocks = cap;
  }
  LaunchConfig cfg{};
  cfg.threads.x = 16;
  cfg.threads.y = threads >= 16 ? threads / 16 : 1;
  if (cfg.threads.y == 0) {
    cfg.threads.y = 1;
  }
  cfg.blocks.x = static_cast<uint32_t>(blocks > ~0U ? ~0U : blocks);
  if (cfg.blocks.x == 0) {
    cfg.blocks.x = 1;
  }
  return detail::clampConfig(cfg, p.device, p.kernel);
}

namespace detail {

/// Useful fill of the last wave: n / (waves * waveSize), 1.0 at exact fills.
inline double gemmWaveEfficiency(uint64_t n, uint64_t waveSize) noexcept {
  if (waveSize == 0) {
    return 0.0;
  }
  const uint64_t waves = detail::ceilDiv(n, waveSize);
  return static_cast<double>(n) /
         (static_cast<double>(waves) * static_cast<double>(waveSize));
}

} // namespace detail

/**
 * @brief Analytic tiles, split-K by wave efficiency, schedule.
 *
 * @details
 * Fixed 128x128 output tiles with K strips of 32. Split-K only pays
 * when the last wave is underfilled; each candidate split is scored by
 * the resulting wave fill minus a penalty per extra split, and no split
 * may leave less than GEMM_MIN_K_PER_SPLIT of K. Tile counts dwarfing
 * the SMs switch to a persistent work queue sized to one resident wave
 * when occupancy is known. A forced StreamK schedule takes the same
 * fixed grid with fractional K assignment left to the kernel. A
 * tuning-table hit overrides tiles and stages and takes the persistent
 * schedule, but caller requests win: an explicit NoSplit keeps a single K
 * pass and BlockPerTile keeps the block-per-tile grid. Pipeline stages
 * consume shared memory, warp roles cap the
 * thread budget, and the matrix layouts orient the output tile. Traversal
 * and the selected tiles travel with the plan for kernel selection.
 */
inline GemmPlan resolveGemmFullPlan(const GemmParams &p) noexcept {
  GemmPlan plan{};
  if (p.M == 0 || p.N == 0 || p.K == 0) {
    return plan;
  }
  const uint32_t warp = detail::effectiveWarp(p.device);
  uint32_t threads = detail::fastThreads(p.device, p.kernel);
  uint32_t threadCap = 256U;
  if (p.warpRole == WarpRole::Specialized || p.warpRole == WarpRole::PingPong) {
    threadCap = 128U;
  }
  threads = std::min<uint32_t>(threads, threadCap);
  threads = (threads / warp) * warp;
  if (threads == 0) {
    threads = warp;
  }

  const GemmTuningEntry *hit = detail::gemmTableHit(p);
  uint32_t tileM = 128, tileN = 128;
  uint32_t tileK = 32U;
  uint32_t stages = p.numStages;
  uint32_t splits = 1;
  bool persistent = false;
  if (hit != nullptr && hit->tileM != 0 && hit->tileN != 0) {
    tileM = hit->tileM;
    tileN = hit->tileN;
    tileK = hit->tileK != 0 ? hit->tileK : tileK;
    stages = hit->stages != 0 ? hit->stages : stages;
    if (p.splitK != SplitK::NoSplit) {
      splits = hit->numSplits != 0 ? hit->numSplits : splits;
    }
    persistent = p.schedule != CtaSchedule::BlockPerTile;
  }
  if (!p.aRowMajor) {
    std::swap(tileM, tileN);
  }
  const uint64_t tiles =
      detail::satMul(detail::ceilDiv(p.M, tileM), detail::ceilDiv(p.N, tileN));

  KernelAttrs staged = p.kernel;
  // A measured row already carries the footprint that produced it, so only
  // the analytic path needs a pipeline budget added to the kernel facts.
  if (hit == nullptr && stages != 0U) {
    const uint64_t bytes = p.inputDtype == kFloat64 ||
                                   p.inputDtype == kSigned64 ||
                                   p.inputDtype == kUnSigned64
                               ? 8U
                               : 4U;
    staged.dynSmemPerBlock = detail::satAdd(
        staged.dynSmemPerBlock,
        detail::satMul(static_cast<uint64_t>(stages) * tileK * bytes,
                       static_cast<uint64_t>(tileM) + tileN));
  }
  const Occupancy resident = computeOccupancy(p.device, staged, threads);
  const uint64_t sm = p.device.smCount;
  const uint64_t waveSize = resident.known() && sm != 0
                                ? detail::satMul(resident.blocksPerSM, sm)
                                : sm;

  if (hit == nullptr) {
    if (p.splitK != SplitK::NoSplit && waveSize != 0) {
      const double base = detail::gemmWaveEfficiency(tiles, waveSize);
      if (base < 0.75) {
        uint32_t bestS = 1;
        double bestScore = base;
        for (uint32_t s = 2; s <= 8; ++s) {
          if (detail::ceilDiv(p.K, s) < GEMM_MIN_K_PER_SPLIT) {
            break;
          }
          const double score = detail::gemmWaveEfficiency(tiles * s, waveSize) -
                               (0.03 * static_cast<double>(s - 1));
          if (score > bestScore) {
            bestScore = score;
            bestS = s;
          }
        }
        splits = bestS;
      }
    }
    if ((p.schedule == CtaSchedule::Persistent ||
         (p.schedule == CtaSchedule::Auto && sm != 0 && tiles > sm * 8U)) &&
        p.schedule != CtaSchedule::BlockPerTile) {
      persistent = true;
    }
  }
  // An explicit SplitK request wins on every path, table hit included: the
  // force used to live only in the analytic branch, so a tuning-table hit
  // with numSplits = 0 silently ignored it. NoSplit keeps a single pass.
  if (p.splitK == SplitK::SplitK && splits < 2) {
    splits = 2;
  }
  const bool fixedGrid = persistent || p.schedule == CtaSchedule::StreamK;
  const uint64_t fixedBlocks =
      resident.known() && waveSize != 0 ? waveSize : sm;
  uint64_t blocks = fixedGrid ? fixedBlocks : detail::satMul(tiles, splits);
  if (blocks == 0) {
    blocks = 1;
  }
  const uint64_t cap =
      fixedGrid ? 0U : fastGridCap(p.device, p.kernel, threads);
  if (cap != 0 && blocks > cap) {
    blocks = cap;
  }
  plan.config.threads.x = threads;
  plan.config.blocks.x = static_cast<uint32_t>(blocks > ~0U ? ~0U : blocks);
  if (plan.config.blocks.x == 0) {
    plan.config.blocks.x = 1;
  }
  plan.config = detail::clampConfig(plan.config, p.device, p.kernel);
  plan.tileM = tileM;
  plan.tileN = tileN;
  plan.tileK = tileK;
  plan.stages = stages;
  plan.splits = splits;
  plan.traversal = p.traversal;
  plan.warpRole = p.warpRole;
  return plan;
}

/// @brief GEMM geometry reduced to its grid/block pair.
inline LaunchConfig resolveGemm(const GemmParams &p) noexcept {
  return resolveGemmFullPlan(p).config;
}

} // namespace ncore::heuristics::kernels

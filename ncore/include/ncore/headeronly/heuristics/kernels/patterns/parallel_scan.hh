/**
 * @file parallel_scan.hh
 * @brief Launch heuristic for cooperative prefix scans.
 */

#pragma once

#include "common.hh"

namespace ncore::heuristics::kernels {

/**
 * @enum ScanOp
 * @brief Combine operator class by reordering freedom.
 */
enum class ScanOp : uint8_t {
  Add,
  Mul,
  Min,
  Max,
  CustomAssociative,
  CustomRestricted
};

/**
 * @enum BufferStrategy
 * @brief Single vs double shared buffering, Auto decides.
 */
enum class BufferStrategy : uint8_t { Auto, Single, Double };

/**
 * @enum ScanCrossBlock
 * @brief Chained single-pass vs classic multi-pass, Auto decides.
 */
enum class ScanCrossBlock : uint8_t { Auto, ChainedSinglePass, MultiPass };

/// Largest axis one block scans in Fast.
inline constexpr uint64_t SCAN_FAST_MAX_EXTENT = 2048;

/**
 * @struct ScanPlan
 * @brief Geometry plus the scan mode the kernel must implement.
 */
struct ScanPlan {
  LaunchConfig config;         ///< Grid/block pair.
  bool chained = false;        ///< Ordered cross-block atomics are allowed.
  bool exclusive = false;      ///< Exclusive output needs one extra tile slot.
  bool doubleBuffered = false; ///< Two shared tiles are staged.
};

/**
 * @struct ParallelScanParams
 * @brief Facts for one scan launch.
 */
struct ParallelScanParams : LaunchParamsBase {
  uint64_t scanExtent = 0;    ///< Axis length to scan.
  uint64_t numScans = 0;      ///< Independent scans (batch).
  uint32_t itemSize = 0;      ///< Bytes per element.
  bool inclusive = false;     ///< Inclusive vs exclusive output.
  ScanOp op = ScanOp::Add;    ///< Combine operator class.
  bool deterministic = false; ///< Arrival-order combining forbidden.
  BufferStrategy buffering = BufferStrategy::Auto;
  ScanCrossBlock crossBlock = ScanCrossBlock::Auto;

  [[nodiscard]] ExecutionPattern pattern() const noexcept override {
    return ExecutionPattern::ParallelScan;
  }
};

namespace detail {

/// Reorderable simple ops admit every scan optimization.
constexpr bool scanOpSimple(ScanOp op) noexcept {
  return op == ScanOp::Add || op == ScanOp::Mul || op == ScanOp::Min ||
         op == ScanOp::Max;
}

/**
 * @brief Block size and elements per thread that fit the final tile in smem.
 *
 * @details
 * Candidates 7, 5, 3 are coprime with the 32 banks without demanding
 * divisibility. When none fits at @p threads, the block is halved (one
 * warp floor) and the scan repeats; a tile that still cannot stage
 * falls back to one element per thread. Both fields are returned because
 * halving the block is only correct if the launch uses the halved size:
 * returning just @c ept would leave the caller launching @p threads with
 * an element count sized for a smaller block, exceeding the smem budget.
 */
struct ScanSizing {
  uint32_t threads = 0; ///< Block size the @c ept was sized for.
  uint64_t ept = 0;     ///< Elements per thread.
};

inline ScanSizing scanSizing(const ParallelScanParams &p,
                             uint32_t threads) noexcept {
  const uint32_t warp = detail::effectiveWarp(p.device);
  uint32_t t = threads != 0 ? threads : warp;
  const uint64_t fixed =
      detail::satAdd(static_cast<uint64_t>(p.kernel.staticSmemBytes),
                     static_cast<uint64_t>(p.kernel.dynSmemPerBlock));
  const uint64_t buffers = p.buffering == BufferStrategy::Double ? 2U : 1U;
  const uint64_t extra = p.inclusive ? 0U : p.itemSize;
  uint64_t limit = p.device.smemPerBlock;
  if (p.kernel.smemOptIn && p.device.smemPerBlockOptin > limit) {
    limit = p.device.smemPerBlockOptin;
  }
  for (;;) {
    for (uint64_t ept = 7; ept >= 3; ept -= 2) {
      if (limit == 0) {
        return ScanSizing{.threads = t, .ept = ept};
      }
      const uint64_t bytes =
          detail::satAdd(detail::satAdd(detail::satMul(detail::satMul(t, ept),
                                                       p.itemSize * buffers),
                                        fixed),
                         extra);
      if (bytes <= limit) {
        return ScanSizing{.threads = t, .ept = ept};
      }
    }
    if (t <= warp) {
      break;
    }
    t = (t / 2U) < warp ? warp : t / 2U;
  }
  return ScanSizing{.threads = t, .ept = 1U};
}

/// @brief Odd elements per thread that fit the final tile in smem.
inline uint64_t scanElemsPerThread(const ParallelScanParams &p,
                                   uint32_t threads) noexcept {
  return scanSizing(p, threads).ept;
}

} // namespace detail

/// Total scanned elements across the batch.
inline uint64_t fastParallelWork(const ParallelScanParams &p) noexcept {
  return detail::satMul(p.scanExtent, p.numScans);
}

/// Bytes moved counting read, scan, and write-back.
inline uint64_t fastTrafficBytes(const ParallelScanParams &p) noexcept {
  return detail::satMul(detail::satMul(p.scanExtent, p.numScans),
                        detail::satMul(p.itemSize, 2U));
}

/// @brief True for single-block axes with a reorderable op.
inline bool coversParallelScanFast(const ParallelScanParams &p) noexcept {
  if (p.scanExtent == 0 || p.numScans == 0) {
    return true;
  }
  return p.scanExtent <= SCAN_FAST_MAX_EXTENT &&
         (detail::scanOpSimple(p.op) || p.op == ScanOp::CustomAssociative);
}

/// @brief One block per scan, single buffer.
inline LaunchConfig
resolveParallelScanFast(const ParallelScanParams &p) noexcept {
  if (p.scanExtent == 0 || p.numScans == 0) {
    return LaunchConfig{};
  }
  const uint32_t threads = detail::fastThreads(p.device, p.kernel);
  const uint64_t cap = fastGridCap(p.device, p.kernel, threads);
  uint64_t blocks = p.numScans;
  if (cap != 0 && blocks > cap) {
    blocks = cap;
  }
  LaunchConfig cfg{};
  cfg.threads.x = threads;
  cfg.blocks.x = static_cast<uint32_t>(blocks > ~0U ? ~0U : blocks);
  if (cfg.blocks.x == 0) {
    cfg.blocks.x = 1;
  }
  return detail::clampConfig(cfg, p.device, p.kernel);
}

/**
 * @brief Tiling, buffering, cross-block mode.
 *
 * @details
 * Whole axes stay single-block. Longer axes split into pieces; the
 * chained single-pass mode needs ordered cross-block atomics, a
 * reorderable op, and no determinism demand, else classic multi-pass
 * (block sums, scanned, add-back) selected by the caller as follow-up
 * launches.
 */
inline ScanPlan
resolveParallelScanFullPlan(const ParallelScanParams &p) noexcept {
  ScanPlan plan{};
  if (p.scanExtent == 0 || p.numScans == 0 || p.itemSize == 0) {
    return plan;
  }
  const uint32_t warp = detail::effectiveWarp(p.device);
  uint32_t threads = pickBlockThreads(p.device, p.kernel);
  // Size against the block the element count was actually reduced to, so
  // the launch never runs more threads than the smem budget was computed
  // for (returning only ept would exceed it).
  const detail::ScanSizing sizing = detail::scanSizing(p, threads);
  threads = sizing.threads;
  const uint64_t ept = sizing.ept;
  const uint64_t tile = detail::satMul(threads, ept);
  uint64_t pieces = detail::ceilDiv(p.scanExtent, tile);
  if (pieces == 0) {
    pieces = 1;
  }
  if (pieces == 1) {
    const uint64_t needThreads = detail::ceilDiv(p.scanExtent, ept);
    const uint32_t need =
        needThreads > ~0U ? ~0U : static_cast<uint32_t>(needThreads);
    uint32_t t = pickBlockThreads(p.device, p.kernel, need);
    if (p.device.smCount != 0 &&
        p.numScans >= 2ULL * static_cast<uint64_t>(p.device.smCount)) {
      t = std::max(t, std::min(minThreadsForBlockLimit(p.device),
                               pickBlockThreads(p.device, p.kernel)));
    }
    // The occupancy bump must never raise the block above the size the
    // element count was reduced for, or the staged tile would exceed the
    // shared-memory budget the sizing was computed against.
    threads = std::min(t, sizing.threads);
  }
  if (threads == 0) {
    threads = warp;
  }
  plan.config.threads.x = threads;
  plan.config.blocks.x =
      static_cast<uint32_t>(p.numScans > ~0U ? ~0U : p.numScans);
  plan.config.blocks.y = static_cast<uint32_t>(pieces > ~0U ? ~0U : pieces);
  if (plan.config.blocks.x == 0) {
    plan.config.blocks.x = 1;
  }
  if (plan.config.blocks.y == 0) {
    plan.config.blocks.y = 1;
  }
  plan.config = detail::clampConfig(plan.config, p.device, p.kernel);
  plan.chained = !p.deterministic &&
                 p.crossBlock != ScanCrossBlock::MultiPass &&
                 detail::scanOpSimple(p.op);
  plan.exclusive = !p.inclusive;
  plan.doubleBuffered = p.buffering == BufferStrategy::Double;
  return plan;
}

/// @brief Scan geometry reduced to its grid/block pair.
inline LaunchConfig resolveParallelScan(const ParallelScanParams &p) noexcept {
  return resolveParallelScanFullPlan(p).config;
}

} // namespace ncore::heuristics::kernels

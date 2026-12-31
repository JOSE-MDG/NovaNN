/**
 * @file decide.c
 * @brief Per-family CPU parallelization decisions.
 *
 * @details
 * Implements the predicates declared in decide.h. Every rule
 * follows the same floor: thread counts below 2, null work, or
 * failed structural checks refuse with no fork. Past the floor
 * each rule divides once to cap the effective count by useful
 * grains, so decisions cost O(1) with no allocation, no atomics,
 * and no shared state. The effective count never exceeds the
 * available threads.
 */

#include <stddef.h>
#include <stdint.h>

#include <ncore/threading/parallel.h>

/**
 * @brief Cap a grain quotient by the available threads.
 *
 * @details
 * Single quotient plus bound: threads beyond the useful grain
 * count stay idle by construction instead of forking.
 */
static inline ParallelDecision cap_count(size_t quot, uint32 threads) {
  ParallelDecision refusal = {
      .go = false,
      .num_threads = 1,
  };
  size_t eff = quot;
  if (eff > (size_t)threads) {
    eff = (size_t)threads;
  }
  if (eff < 2) {
    return refusal;
  }
  ParallelDecision verdict = {
      .go = true,
      .num_threads = (uint32)eff,
  };
  return verdict;
}

/**
 * @brief Decide a streaming-map region.
 *
 * @details
 * Each thread covers at least one elementwise grain (@ref
 * PARALLEL_GRAIN_ELEMENTWISE or the packed variant when unpacking
 * inflates cost). One-byte elements also need the tiny-byte gate:
 * backing bytes per thread must clear @ref PARALLEL_GRAIN_TINY_BYTES.
 *
 * @param[in] work     Facts for the map. May be @c nullptr.
 * @param[in] threads  Available threads. Values below 2 refuse.
 *
 * @return Verdict with the effective count capped by useful grains.
 */
ParallelDecision decide_elementwise(const ElementwiseWork *work,
                                    uint32 threads) {
  ParallelDecision refusal = {
      .go = false,
      .num_threads = 1,
  };
  if (threads < 2 || work == nullptr || !work->valid) {
    return refusal;
  }
  const size_t grain = (int)work->heavy ? PARALLEL_GRAIN_ELEMENTWISE_PACKED
                                        : PARALLEL_GRAIN_ELEMENTWISE;
  if (work->item_size == 1 &&
      work->total_bytes < (size_t)threads * PARALLEL_GRAIN_TINY_BYTES) {
    return refusal;
  }
  return cap_count(work->logical_size / grain, threads);
}

/**
 * @brief Decide a layout or copy region.
 *
 * @details
 * Each thread covers at least one element grain or one layout-byte
 * grain (@ref PARALLEL_GRAIN_LAYOUT_BYTES), whichever yields fewer
 * threads. One-byte elements also need the tiny-byte gate. Layouts
 * move whole units, so the element count caps the useful thread
 * count before the byte count does.
 *
 * @param[in] work     Facts for the move. May be @c nullptr.
 * @param[in] threads  Available threads. Values below 2 refuse.
 *
 * @return Verdict with the effective count capped by useful grains.
 */
ParallelDecision decide_layout(const LayoutWork *work, uint32 threads) {
  ParallelDecision refusal = {
      .go = false,
      .num_threads = 1,
  };
  if (threads < 2 || work == nullptr || !work->valid) {
    return refusal;
  }
  const size_t elem_grain = (int)work->heavy ? PARALLEL_GRAIN_ELEMENTWISE_PACKED
                                             : PARALLEL_GRAIN_ELEMENTWISE;
  if (work->item_size == 1 &&
      work->total_bytes < (size_t)threads * PARALLEL_GRAIN_TINY_BYTES) {
    return refusal;
  }
  size_t eff = work->num_elements / elem_grain;
  const size_t eff_bytes = work->total_bytes / PARALLEL_GRAIN_LAYOUT_BYTES;
  if (eff_bytes < eff) {
    eff = eff_bytes;
  }
  return cap_count(eff, threads);
}

/**
 * @brief Decide a reduction region.
 *
 * @details
 * A thin extent only pays off over a wide batch; thin and narrow
 * together never amortize the partials plus combine. Parallelism
 * spans the batch (each thread walks whole reductions over the
 * extent), not the extent itself, so the effective count is capped
 * by @p batch as well as by the total work divided by the grain.
 *
 * @param[in] work     Facts for the reduction. May be @c nullptr.
 * @param[in] threads  Available threads. Values below 2 refuse.
 *
 * @return Verdict with the effective count capped by useful grains.
 */
ParallelDecision decide_reduction(const ReductionWork *work, uint32 threads) {
  ParallelDecision refusal = {
      .go = false,
      .num_threads = 1,
  };
  if (threads < 2 || work == nullptr || !work->valid) {
    return refusal;
  }
  if (work->extent < PARALLEL_GRAIN_REDUCTION_EXTENT_FLOOR &&
      work->batch < (size_t)threads * PARALLEL_GRAIN_REDUCTION_BATCH_FACTOR) {
    return refusal;
  }
  const size_t grain = (int)work->heavy ? PARALLEL_GRAIN_ELEMENTWISE_PACKED
                                        : PARALLEL_GRAIN_REDUCTION;
  size_t eff = work->total / grain;
  if (work->batch < eff) {
    eff = work->batch;
  }
  return cap_count(eff, threads);
}

/**
 * @brief Decide a dense-product region.
 *
 * @details
 * Outer counts the parallel tiles as chunked by the caller, so a
 * single tile can never spread regardless of arithmetic volume. The
 * effective count is capped by both the arithmetic grain and the
 * number of outer tiles.
 *
 * @param[in] work     Facts for the product. May be @c nullptr.
 * @param[in] threads  Available threads. Values below 2 refuse.
 *
 * @return Verdict with the effective count capped by useful grains.
 */
ParallelDecision decide_gemm(const GemmWork *work, uint32 threads) {
  ParallelDecision refusal = {
      .go = false,
      .num_threads = 1,
  };
  if (threads < 2 || work == nullptr || !work->valid) {
    return refusal;
  }
  size_t eff = work->arith / PARALLEL_GRAIN_GEMM_OPS;
  if (work->outer < eff) {
    eff = work->outer;
  }
  return cap_count(eff, threads);
}

/**
 * @brief Decide a neighborhood region.
 *
 * @details
 * Each thread covers at least one stencil grain (@ref
 * PARALLEL_GRAIN_STENCIL) of output points.
 *
 * @param[in] work     Facts for the neighborhood. May be @c nullptr.
 * @param[in] threads  Available threads. Values below 2 refuse.
 *
 * @return Verdict with the effective count capped by useful grains.
 */
ParallelDecision decide_stencil(const StencilWork *work, uint32 threads) {
  ParallelDecision refusal = {
      .go = false,
      .num_threads = 1,
  };
  if (threads < 2 || work == nullptr || !work->valid) {
    return refusal;
  }
  return cap_count(work->points / PARALLEL_GRAIN_STENCIL, threads);
}

/**
 * @brief Decide a prefix-scan region (batch span only).
 *
 * @details
 * Axis dependencies confine threads to whole scans, so the batch
 * must have at least two entries. The effective count is capped by
 * the number of whole scans as well as by the total work per grain.
 *
 * @param[in] work     Facts for the scan. May be @c nullptr.
 * @param[in] threads  Available threads. Values below 2 refuse.
 *
 * @return Verdict with the effective count capped by whole scans.
 */
ParallelDecision decide_scan(const ScanWork *work, uint32 threads) {
  ParallelDecision refusal = {
      .go = false,
      .num_threads = 1,
  };
  if (threads < 2 || work == nullptr || !work->valid) {
    return refusal;
  }
  if (work->batch < 2) {
    return refusal;
  }
  size_t eff = work->total / PARALLEL_GRAIN_SCAN;
  if (work->batch < eff) {
    eff = work->batch;
  }
  return cap_count(eff, threads);
}

/**
 * @brief Decide an indirect-access region.
 *
 * @details
 * Short segments pay random access per index with no reuse, so the
 * segment must clear @ref PARALLEL_GRAIN_GATHER_SEGMENT_FLOOR.
 * Each thread covers at least one gather grain (@ref
 * PARALLEL_GRAIN_GATHER) of indices.
 *
 * @param[in] work     Facts for the gather or scatter. May be
 *                     @c nullptr.
 * @param[in] threads  Available threads. Values below 2 refuse.
 *
 * @return Verdict with the effective count capped by useful grains.
 */
ParallelDecision decide_gather(const GatherWork *work, uint32 threads) {
  ParallelDecision refusal = {
      .go = false,
      .num_threads = 1,
  };
  if (threads < 2 || work == nullptr || !work->valid) {
    return refusal;
  }
  if (work->segment < PARALLEL_GRAIN_GATHER_SEGMENT_FLOOR) {
    return refusal;
  }
  return cap_count(work->indices / PARALLEL_GRAIN_GATHER, threads);
}

/**
 * @brief Decide a sort or histogram region.
 *
 * @details
 * Ordering stays serial below the sort floor (@ref
 * PARALLEL_GRAIN_SORT_FLOOR). Each thread covers at least one sort
 * grain (@ref PARALLEL_GRAIN_SORT) of elements.
 *
 * @param[in] work     Facts for the ordering. May be @c nullptr.
 * @param[in] threads  Available threads. Values below 2 refuse.
 *
 * @return Verdict with the effective count capped by useful grains.
 */
ParallelDecision decide_sort(const SortWork *work, uint32 threads) {
  ParallelDecision refusal = {
      .go = false,
      .num_threads = 1,
  };
  if (threads < 2 || work == nullptr || !work->valid) {
    return refusal;
  }
  if (work->total < PARALLEL_GRAIN_SORT_FLOOR) {
    return refusal;
  }
  return cap_count(work->total / PARALLEL_GRAIN_SORT, threads);
}

/**
 * @brief Decide a counter-based random-fill region.
 *
 * @details
 * Lanes are weighed by their draw cost (@p cost_per_elem) before
 * dividing by the RNG grain (@ref PARALLEL_GRAIN_RNG): a 32-bit
 * fill reports cost 2 (one block per four lanes), a 64-bit fill
 * reports cost 4 (the same block doubles the lane payload).
 *
 * @param[in] work     Facts for the fill. May be @c nullptr.
 * @param[in] threads  Available threads. Values below 2 refuse.
 *
 * @return Verdict with the effective count capped by useful grains.
 */
ParallelDecision decide_rng(const RngWork *work, uint32 threads) {
  ParallelDecision refusal = {
      .go = false,
      .num_threads = 1,
  };
  if (threads < 2 || work == nullptr || !work->valid) {
    return refusal;
  }
  return cap_count(work->lanes * work->cost_per_elem / PARALLEL_GRAIN_RNG,
                   threads);
}

/**
 * @brief Refuse unconditionally (serial family).
 *
 * @details
 * The serial family covers work whose threads cannot partition
 * without replicas or communication (stateful generation, FFT
 * internals, direct factorizations). Always refuses regardless of
 * thread count.
 *
 * @param[in] threads  Available threads, ignored.
 *
 * @return Verdict with @c go always false.
 */
ParallelDecision decide_serial(uint32 threads) {
  (void)threads;
  ParallelDecision refusal = {
      .go = false,
      .num_threads = 1,
  };
  return refusal;
}

/**
 * @brief Combine stage verdicts for a fused region (all must clear).
 *
 * @details
 * Clears only when every stage clears, with the smallest stage
 * count as the effective thread count. Any refusing stage vetoes
 * the whole fused region.
 *
 * @param[in] stages  Stage verdicts. May be @c nullptr when empty.
 * @param[in] count   Number of stages.
 *
 * @return Verdict clearing only when every stage clears, with the
 *         smallest stage count.
 */
ParallelDecision decide_fused(const ParallelDecision *stages, size_t count) {
  ParallelDecision refusal = {
      .go = false,
      .num_threads = 1,
  };
  if (stages == nullptr || count == 0) {
    return refusal;
  }
  uint32 eff = UINT32_MAX;
  for (size_t i = 0; i < count; ++i) {
    if (!stages[i].go) {
      return refusal;
    }
    if (stages[i].num_threads < eff) {
      eff = stages[i].num_threads;
    }
  }
  ParallelDecision verdict = {
      .go = true,
      .num_threads = eff,
  };
  return verdict;
}

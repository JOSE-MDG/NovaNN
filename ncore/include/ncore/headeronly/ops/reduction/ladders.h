/**
 * @file ladders.h
 * @brief Queue filtering of rung ladders for reductions.
 *
 * @details
 * The queue partition lives with BackendTag in backend.h; this
 * filter only keeps ladder order while selecting one queue.
 */

#pragma once

#include <stddef.h>

#include <ncore/core/backend.h>
#include <ncore/headeronly/ops/reduction/rungs.h>
#include <ncore/ops/ops.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Keep only the rungs of one queue in a ladder.
 *
 * @param[in]  ladder  Source ladder.
 * @param[in]  count   Source rung count.
 * @param[in]  cpu     @c true for the CPU queue, @c false for GPU.
 * @param[out] out     Receives the filtered ladder.
 *
 * @return Number of rungs written to @p out.
 */
static inline size_t reduction_filter_ladder(const BackendTag ladder[],
                                             size_t count, bool cpu,
                                             BackendTag out[]) {
  size_t kept = 0;
  for (size_t i = 0; i < count; ++i) {
    const bool member =
        cpu ? backend_is_cpu_rung(ladder[i]) : backend_is_gpu_rung(ladder[i]);
    if (member) {
      out[kept++] = ladder[i];
    }
  }
  return kept;
}

/**
 * @brief Build the capability-narrowed ladder of one queue.
 *
 * @param[in]  params  Traversal reduction parameters.
 * @param[in]  cpu     @c true for the CPU queue, @c false for GPU.
 * @param[out] queue   Receives the queue ladder.
 * @param[in]  caps    Per-operation rung capability; its kind selects the
 *                     operation ladder.
 *
 * @return Number of rungs kept, at least one: the native rung of the
 *         queue is always available and accepts every call.
 */
static inline size_t reduce_build_queue(const TraversalSumOpParams *params,
                                        bool cpu, BackendTag queue[],
                                        const ReductionCaps *caps) {
  BackendTag ladder[NUM_BACKENDS];
  const size_t ladder_count =
      backend_ladder_for(caps->kind, ladder, NUM_BACKENDS);
  const size_t filtered =
      reduction_filter_ladder(ladder, ladder_count, cpu, queue);
  return reduce_narrow_queue(params, queue, filtered, caps);
}

/**
 * @brief Find where a selected rung sits in its queue.
 *
 * @param[in] queue  Queue ladder.
 * @param[in] count  Queue rung count.
 * @param[in] first  Selected rung.
 *
 * @return Index of @p first, or 0 when absent.
 */
static inline size_t reduce_queue_start(const BackendTag *queue, size_t count,
                                        BackendTag first) {
  for (size_t i = 0; i < count; ++i) {
    if (queue[i] == first) {
      return i;
    }
  }
  return 0;
}

#ifdef __cplusplus
}
#endif

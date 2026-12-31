/**
 * @file unary.c
 * @brief CPU and GPU dispatch of the unary reduction operations.
 *
 * @details
 * Each dispatch builds the rung ladder of its queue from the backend
 * registry, memoizes the selection in the decision cache, and runs
 * the selected leaf. A leaf that reports @ref novaStepDown
 * leaves the selection to the next candidate; the native rung always
 * closes the ladder.
 *
 * @see unary.h    Dispatch declarations.
 * @see backend.h  Rung registry and selection.
 */

#include <ncore/core/backend.h>
#include <ncore/core/status.h>
#include <ncore/headeronly/macros.h>
#include <ncore/headeronly/ops/reduction/ladders.h>
#include <ncore/native/cpu/reduction/sum.h>
#include <ncore/native/dnnl/reduction/sum.h>
#include <ncore/native/kernels/reduction/sum.h>
#include <ncore/ops/dispatch/reduction/unary.h>

/**
 * @var SUM_CAPS
 * @brief Rung capability of the sum reduction.
 */
static const ReductionCaps kSumCaps = {
    .kind = kSumOp,
    .dnnl_dtype_ok = sum_dnnl_dtype_ok,
    .cudnn_dtype_ok = sum_cudnn_dtype_ok,
    .miopen_dtype_ok = sum_miopen_dtype_ok,
};

/**
 * @brief Run the CPU dispatch of a sum.
 *
 * @details
 * Evaluates the CPU ladder (backend availability, supported kind,
 * and per-rung dtype capability) and runs the selected rung. A rung
 * that reports @ref novaStepDown descends to the next
 * candidate.
 *
 * @param[in] params  Traversal sum parameters.
 *
 * @return The selected rung's status; a rung that reports
 *         @ref novaStepDown descends, so the last rung's status
 *         is reported when none serves.
 */
novaStatus_t sum_cpu_dispatch(const TraversalSumOpParams *params) {
  BackendTag queue[NUM_BACKENDS];
  const size_t queue_count = reduce_build_queue(params, true, queue, &kSumCaps);

  const DispatchKey key = dispatch_key_for(kSumCaps.kind, params);
  const BackendTag first = reduce_select_queue_rung(&key, queue, queue_count);
  const size_t start = reduce_queue_start(queue, queue_count, first);

  novaStatus_t status = {
      .err = novaStepDown,
      .message = "No CPU rung served the call yet.\n",
  };
  for (size_t step = 0; step < queue_count; ++step) {
    const BackendTag tag = queue[(start + step) % queue_count];
    switch (tag) {
    case kDnnl:
#ifdef NOVA_HAS_DNNL
      status = sum_dnnl_impl(params);
#else
      status = (novaStatus_t){
          .err = novaStepDown,
          .message = "The oneDNN sum is not available in this build.\n",
      };
#endif
      break;
    default:
      status = sum_cpu_impl(params);
      break;
    }
    if (status.err == novaSuccess) {
      if (tag != first) {
        dispatch_cache_store(&key, tag);
      }
      return status;
    }
    if (status.err != novaStepDown) {
      return status;
    }
  }
  return status;
}

/**
 * @brief Run the GPU dispatch of a sum.
 *
 * @details
 * Evaluates the GPU ladder and launches the selected kernel. Only
 * the kernel launch receives the resolved backend tag. A launch that
 * reports @ref novaStepDown descends to the next candidate.
 *
 * @param[in] params  Traversal sum parameters.
 *
 * @return The launched rung's status; rungs that report
 *         @ref novaStepDown descend likewise.
 */
novaStatus_t sum_gpu_dispatch(const TraversalSumOpParams *params) {
  BackendTag queue[NUM_BACKENDS];
  const size_t queue_count =
      reduce_build_queue(params, false, queue, &kSumCaps);

  const DispatchKey key = dispatch_key_for(kSumCaps.kind, params);
  const BackendTag first = reduce_select_queue_rung(&key, queue, queue_count);
  const size_t start = reduce_queue_start(queue, queue_count, first);

  novaStatus_t status = {
      .err = novaStepDown,
      .message = "No GPU rung served the call yet.\n",
  };
  for (size_t step = 0; step < queue_count; ++step) {
    const BackendTag tag = queue[(start + step) % queue_count];
    status = launchSumKernel(params, tag);
    if (status.err == novaSuccess) {
      if (tag != first) {
        dispatch_cache_store(&key, tag);
      }
      return status;
    }
    if (status.err != novaStepDown) {
      return status;
    }
  }
  return status;
}

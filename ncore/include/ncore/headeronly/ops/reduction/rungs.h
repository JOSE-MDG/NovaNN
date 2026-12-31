/**
 * @file rungs.h
 * @brief Queue rung selection for reductions.
 */

#pragma once

#include <stddef.h>
#include <stdint.h>

#include <ncore/core/backend.h>
#include <ncore/core/dtype.h>
#include <ncore/headeronly/ops/reduction/canonical.h>
#include <ncore/ops/ops.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Report whether oneDNN reduction supports a dtype.
 *
 * @details
 * The executable set of the CPU reduction implementations: the JIT
 * covers f32, bf16, f16, s32, s8 and u8, and the reference covers the
 * same plus the rest it can load. f64 and s64 have no working
 * implementation (the JIT rejects them and the reference loads
 * through float/int helpers without those cases), so they descend.
 *
 * @param[in] tag  Dtype tag to evaluate.
 *
 * @return @c true when the dtype is supported.
 */
static inline bool sum_dnnl_dtype_ok(DTypeTag tag) {
  return tag == Float32 || tag == BFloat16 || tag == Float16 ||
         tag == Signed32 || tag == Signed8 || tag == UnSigned8;
}

/**
 * @brief Report whether cuDNN reduction supports a dtype.
 *
 * @param[in] tag  Dtype tag to evaluate.
 *
 * @return @c true when the dtype is supported.
 */
static inline bool sum_cudnn_dtype_ok(DTypeTag tag) {
  return tag == Float32 || tag == Float64;
}

/**
 * @brief Report whether MIOpen reduction supports a dtype.
 *
 * @param[in] tag  Dtype tag to evaluate.
 *
 * @return @c true when the dtype is supported.
 */
static inline bool sum_miopen_dtype_ok(DTypeTag tag) {
  return tag == Float32 || tag == Float64 || tag == Float16 || tag == Signed8 ||
         tag == Signed32;
}

/**
 * @struct ReductionCaps
 * @brief Per-operation capability of the reduction rungs.
 *
 * @details
 * The rung ladder, gate, and dispatch key are operation-agnostic; the
 * only per-operation facts they need are the operation kind (which
 * ladder to build) and each vendor rung's supported compute-dtype set.
 * One instance per reduction operation feeds the generic selectors.
 */
typedef struct ReductionCaps {
  OpKind kind;                       ///< Operation identity.
  bool (*dnnl_dtype_ok)(DTypeTag);   ///< oneDNN compute-dtype set.
  bool (*cudnn_dtype_ok)(DTypeTag);  ///< cuDNN dtype set.
  bool (*miopen_dtype_ok)(DTypeTag); ///< MIOpen dtype set.
} ReductionCaps;

/**
 * @brief Report whether a rung can serve a reduction with these dtypes
 *        and rank.
 *
 * @details
 * The native rungs accept every call the traversal accepted. Vendor
 * rungs accept only their supported dtype sets, carried by @p caps; the
 * oneDNN rung also requires the call to canonicalize into the JIT profile
 * (see @c canonical.h), its cast to the compute dtype being materialized
 * by the leaf when the input dtype differs. The GPU vendor rungs
 * cap their operand rank: cuDNN accepts at most 8 dimensions and
 * MIOpen at most 6.
 *
 * @param[in] tag     Rung to evaluate.
 * @param[in] params  Traversal reduction parameters.
 * @param[in] caps    Per-operation rung capability.
 *
 * @return @c true when the rung may serve the call.
 */
static inline bool reduce_rung_accepts(BackendTag tag,
                                       const TraversalSumOpParams *params,
                                       const ReductionCaps *caps) {
  const DType_ compute =
      params->has_dtype ? params->dtype : params->input->dtype;
  switch (tag) {
  case kNatCPU:
  case kNatGPU:
    return true;
  case kDnnl: {
    bool reduced[NOVA_MAX_DIMS] = {};
    reduce_reduced_dims(params->axes, params->naxes, params->input->ndims,
                        reduced);
    if (reduce_leaf_settles(params->input, params->output, reduced)) {
      return reduce_canonical_ok(params->input, params->output, reduced,
                                 params->keepdim, compute);
    }
    if (!caps->dnnl_dtype_ok(compute.tag)) {
      return false;
    }
    const bool casting = !dtype_equal(params->input->dtype, compute);
    // The cast rank cap counts layout runs and needs no form; the no-cast
    // cap is the canonical rank, so both share the single form built here
    // instead of canonicalizing twice.
    if (casting && !reduce_canonical_ok(params->input, params->output, reduced,
                                        params->keepdim, compute)) {
      return false;
    }
    ReduceCanonicalForm form = {};
    if (!reduce_canonical_form(params->input, params->output, reduced,
                               params->keepdim, &form) ||
        (!casting && form.ndims > 12)) {
      return false;
    }
    return reduce_canonical_jit_ok(&form);
  }
  case kCuDNN:
    // The cuDNN rung is only safe for full reductions that fit cuDNN's
    // 32-bit element indexing. Multi-output graphs can also pick
    // engines that degrade sharply or produce wrong output for large
    // shapes; the native kernel covers those cases without overflow.
    return caps->cudnn_dtype_ok(params->input->dtype.tag) &&
           caps->cudnn_dtype_ok(params->output->dtype.tag) &&
           caps->cudnn_dtype_ok(compute.tag) && params->input->ndims <= 8 &&
           params->output->size == 1U &&
           params->input->size <= STATIC_CAST(size_t, INT32_MAX);
  case kMIOpen:
    return caps->miopen_dtype_ok(params->input->dtype.tag) &&
           caps->miopen_dtype_ok(params->output->dtype.tag) &&
           caps->miopen_dtype_ok(compute.tag) && params->input->ndims <= 6;
  default:
    return false;
  }
}

/**
 * @brief Drop rungs that cannot serve a reduction from a queue ladder.
 *
 * @param[in]  params  Traversal reduction parameters.
 * @param[in]  queue   Queue ladder to narrow in place.
 * @param[in]  count   Queue rung count.
 * @param[in]  caps    Per-operation rung capability.
 *
 * @return Number of rungs kept.
 */
static inline size_t reduce_narrow_queue(const TraversalSumOpParams *params,
                                         BackendTag queue[], size_t count,
                                         const ReductionCaps *caps) {
  size_t kept = 0;
  for (size_t i = 0; i < count; ++i) {
    if (reduce_rung_accepts(queue[i], params, caps)) {
      queue[kept++] = queue[i];
    }
  }
  return kept;
}

/**
 * @brief Select the starting rung of a queue for one call.
 *
 * @param[in] key    Dispatch key of the call.
 * @param[in] queue  Queue ladder in preference order.
 * @param[in] count  Queue rung count, at least 1.
 *
 * @return The first rung to try.
 */
static inline BackendTag reduce_select_queue_rung(const DispatchKey *key,
                                                  const BackendTag queue[],
                                                  size_t count) {
  return dispatch_select_rung(key, queue, count);
}

#ifdef __cplusplus
}
#endif

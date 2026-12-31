/**
 * @file keys.h
 * @brief Dispatch key construction for reductions.
 *
 * @details
 * The fold covers every fact the rung selection depends on: operand
 * shapes and strides, axes, keepdim, and the operand devices and
 * dtypes. Two calls with the same key must route identically.
 */

#pragma once

#include <stddef.h>
#include <stdint.h>

#include <ncore/core/backend.h>
#include <ncore/core/dtype.h>
#include <ncore/core/traversal.h>
#include <ncore/headeronly/macros.h>
#include <ncore/ops/ops.h>
#include <ncore/tensor.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Form the dispatch key of a reduction call.
 *
 * @details
 * The fold is operation-agnostic; @p kind only stamps the identity. The
 * reduction traversal params of every reduction operation share this
 * layout, so one fold serves the whole family.
 *
 * @param[in] cw    Traversal reduction parameters.
 * @param[in] kind  Operation kind to stamp.
 *
 * @return The dispatch key for the call.
 */
static inline DispatchKey reduce_dispatch_key(const TraversalSumOpParams *cw,
                                              OpKind kind) {
  uint64_t bucket = 1469598103934665603ULL;
  bucket = dispatch_fold_u64(bucket, cw->input->ndims + 1);
  bucket = dispatch_fold_u64(bucket, STATIC_CAST(uint64_t, cw->keepdim));
  bucket = dispatch_fold_u64(bucket, cw->naxes);
  bucket = dispatch_fold_u64(
      bucket,
      STATIC_CAST(uint64_t, STATIC_CAST(uint32_t, cw->input->device.id)));
  bucket = dispatch_fold_u64(bucket,
                             STATIC_CAST(uint64_t, cw->input->device.tag + 1));
  bucket = dispatch_fold_u64(bucket,
                             STATIC_CAST(uint64_t, cw->output->device.tag + 1));
  const size_t axis_count = cw->naxes == 0 ? cw->input->ndims : cw->naxes;
  for (size_t i = 0; i < axis_count; ++i) {
    const size_t axis = cw->naxes == 0 ? i : cw->axes[i];
    bucket = dispatch_fold_u64(bucket, axis + 1);
  }
  // The rung decision reads the canonical layout, so the fold carries
  // both operand shapes and strides; a coarser key would let a decision
  // made for one layout route a different one.
  for (size_t d = 0; d < cw->input->ndims; ++d) {
    bucket = dispatch_fold_u64(bucket, cw->input->shape[d]);
    bucket = dispatch_fold_u64(bucket, cw->input->strides[d]);
  }
  for (size_t d = 0; d < cw->output->ndims; ++d) {
    bucket = dispatch_fold_u64(bucket, cw->output->shape[d]);
    bucket = dispatch_fold_u64(bucket, cw->output->strides[d]);
  }
  const DType_ compute = cw->has_dtype ? cw->dtype : cw->input->dtype;
  const uint32_t dtype_tag =
      (STATIC_CAST(uint32_t, compute.tag) << 16U) |
      (STATIC_CAST(uint32_t, cw->output->dtype.tag) << 8U) |
      STATIC_CAST(uint32_t, cw->input->dtype.tag);
  const DispatchKey key = {
      .kind = kind,
      .shape_bucket = bucket,
      .dtype_tag = dtype_tag,
  };
  return key;
}

/**
 * @brief Form the dispatch key of a sum call.
 *
 * @param[in] params  Traversal sum parameters.
 *
 * @return The dispatch key for the call.
 */
static inline DispatchKey sum_key_for(const void *params) {
  const TraversalSumOpParams *cw =
      REINTERPRET_CAST(const TraversalSumOpParams *, params);
  return reduce_dispatch_key(cw, kSumOp);
}

/**
 * @brief Return the input operand a sum dispatch routes on.
 *
 * @details
 * The selector exists so the generic run() can centralize placement
 * classification; each op only says which operand it routes on.
 *
 * @param[in] params  Traversal sum parameters.
 *
 * @return The input operand.
 */
static inline const TensorTraversal *sum_input_of(const void *params) {
  const TraversalSumOpParams *cw =
      REINTERPRET_CAST(const TraversalSumOpParams *, params);
  return cw->input;
}

#ifdef __cplusplus
}
#endif

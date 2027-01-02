/**
 * @file cast.h
 * @brief Compute-dtype materialization for reductions.
 *
 * @details
 * A reduction whose compute dtype differs from the input dtype casts
 * the input first. Which rung performs that cast is
 * the rung's own choice: this helper materializes it as a temporary
 * tensor so a leaf can run its ordinary same-dtype path over the
 * result. @ref reduce_cast_acquire() hands back the original tensor when
 * no cast applies, or an owned temporary when one does;
 * @ref reduce_cast_release() frees only the owned case. Dispatch never
 * casts.
 */

#pragma once

#include <ncore/core/dtype.h>
#include <ncore/core/status.h>
#include <ncore/headeronly/tensor_utils.h>
#include <ncore/tensor.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @struct ReduceCastView
 * @brief Operand a reduction leaf reads, owned or borrowed.
 */
typedef struct {
  Tensor view; ///< Tensor to read: the input itself, or a cast temporary.
  bool owned;  ///< @c true when @c view is a temporary owned by the caller.
} ReduceCastView;

/**
 * @brief Borrow an operand, casting it to the compute dtype when needed.
 *
 * @details
 * When @p src already carries @p compute, the view aliases @p src and
 * nothing is allocated. Otherwise a temporary tensor of the same logical
 * shape in @p compute is created, filled through @ref cast(), and handed
 * back owned. The source may be strided, broadcast or offset; @ref cast()
 * reads it directly into the contiguous temporary. On failure nothing is
 * left acquired: temporaries created along the way are collected before
 * returning.
 *
 * @param[in]  src     Operand to read.
 * @param[in]  compute Compute dtype the reduction runs in.
 * @param[out] out     Acquired view; release it with
 *                     @ref reduce_cast_release() on every path after a
 *                     successful acquire. On failure nothing was
 *                     acquired and there is nothing to release.
 *
 * @return @ref novaSuccess, the allocation failure, or
 *         @ref novaCastNotSupported when no cast kernel serves the pair.
 */
static inline novaStatus_t
reduce_cast_acquire(const Tensor *src, DType_ compute, ReduceCastView *out) {
  out->view = *src;
  out->owned = false;
  if (dtype_equal(src->dtype, compute)) {
    return ok();
  }
  novaStatus_t status = {};
  Tensor temp = {};
  if (is_scalar(src)) {
    temp = create_scalar_tensor(compute, src->device, false, false, &status);
  } else {
    shape_t logical = {};
    logical_shape_(logical, src->shape, src->dtype, src->ndims);
    temp = create_tensor(logical, compute, src->device, false, false,
                         src->ndims, &status);
  }
  if (status.err != novaSuccess) {
    return status;
  }
  status = cast(src, &temp, compute);
  if (status.err != novaSuccess) {
    (void)collect(&temp);
    return status;
  }
  out->view = temp;
  out->owned = true;
  return ok();
}

/**
 * @brief Release a view from @ref reduce_cast_acquire().
 *
 * @param[in,out] view  View to release.
 */
static inline void reduce_cast_release(ReduceCastView *view) {
  if (view->owned) {
    (void)collect(&view->view);
    view->owned = false;
  }
}

#ifdef __cplusplus
}
#endif

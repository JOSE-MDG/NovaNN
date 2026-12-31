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
 * nothing is allocated. Otherwise, when @p src is strided, it is first
 * materialized into a contiguous copy because @ref cast() consumes
 * contiguous storage; then a temporary tensor of the same logical shape
 * in @p compute is created, filled through @ref cast(), and handed back
 * owned. The contiguous copy is collected before returning. On failure
 * nothing is left acquired: temporaries created along the way are
 * collected before returning.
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
    novaStatus_t ok = {};
    ok.err = novaSuccess;
    ok.message = nova_get_error_msg(novaSuccess, nullptr);
    return ok;
  }
  novaStatus_t status = {};
  const Tensor *cast_src = src;
  Tensor contiguous_src = {};
  bool materialized = false;
  if (!is_contiguous(src)) {
    contiguous_src = contiguous(src, &status);
    if (status.err != novaSuccess) {
      return status;
    }
    cast_src = &contiguous_src;
    materialized = true;
  }
  Tensor temp = {};
  if (is_scalar(cast_src)) {
    temp =
        create_scalar_tensor(compute, cast_src->device, false, false, &status);
  } else {
    shape_t logical = {};
    logical_shape_(logical, cast_src->shape, cast_src->dtype, cast_src->ndims);
    temp = create_tensor(logical, compute, cast_src->device, false, false,
                         cast_src->ndims, &status);
  }
  if (status.err != novaSuccess) {
    if (materialized) {
      (void)collect(&contiguous_src);
    }
    return status;
  }
  status = cast(cast_src, &temp, compute);
  if (materialized) {
    (void)collect(&contiguous_src);
  }
  if (status.err != novaSuccess) {
    (void)collect(&temp);
    return status;
  }
  out->view = temp;
  out->owned = true;
  status.err = novaSuccess;
  status.message = nova_get_error_msg(novaSuccess, nullptr);
  return status;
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

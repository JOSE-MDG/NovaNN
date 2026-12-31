/**
 * @file canonical.h
 * @brief Canonical descriptor form of a reduction.
 *
 * @details
 * Partitions the operand dimensions into runs of reduced and idle
 * dimensions, drops size-1 dimensions, and merges adjacent dimensions
 * of one run into a single dimension whenever they are contiguous in
 * memory. Idle runs merge only when contiguous in both operands, so
 * the canonical source and destination always share one rank: an idle
 * run becomes a dimension of the run product in both descriptors, a
 * reduced run becomes the product in the source and 1 in the
 * destination. The form only describes the same buffers. Produced by
 * @ref reduce_canonical_form(), consumed by the rung gate and by the
 * vendor leaves.
 */

#pragma once

#include <stddef.h>
#include <string.h>

#include <ncore/core/copy.h>
#include <ncore/core/dtype.h>
#include <ncore/core/status.h>
#include <ncore/headeronly/macros.h>
#include <ncore/tensor.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @struct ReduceCanonicalForm
 * @brief Canonical source and destination layout of one reduction.
 */
typedef struct ReduceCanonicalForm {
  size_t ndims;                ///< Canonical rank, common to both operands.
  bool reduced[NOVA_MAX_DIMS]; ///< Per canonical dimension: reduced or idle.
  shape_t src_dims;            ///< Source sizes of the canonical dimensions.
  strides_t src_strides;       ///< Source strides, in elements.
  shape_t dst_dims;            ///< Destination sizes (1 on reduced runs).
  strides_t dst_strides;       ///< Destination strides, in elements.
  size_t idle_size;            ///< Product of the idle canonical dimensions.
  size_t reduce_size;          ///< Product of the reduced canonical dimensions.
} ReduceCanonicalForm;

/**
 * @typedef ReduceFunc
 * @brief One native reduction map over a canonical problem.
 *
 * @details
 * The signature every reduction primitive shares, whatever the
 * operation: the map reads the already-cast source, writes the
 * destination, walks the canonical form, and reports through @p
 * status. A reduction leaf resolves the map for its canonical
 * profile and runs it.
 *
 * @param[in]  src     Cast source operand.
 * @param[out] dst     Destination operand.
 * @param[in]  form    Canonical form of the problem.
 * @param[out] status  Receives the operation status.
 */
typedef void (*ReduceFunc)(const Tensor *src, Tensor *dst,
                           const ReduceCanonicalForm *form,
                           novaStatus_t *status);

/**
 * @brief Mark the reduced dimensions of a reduction.
 *
 * @details
 * @c naxes == 0 reduces every dimension.
 *
 * @param[in]  axes     Dimensions to reduce, indices into the operand.
 * @param[in]  naxes    Axis count; 0 marks every dimension.
 * @param[in]  ndims    Operand rank.
 * @param[out] reduced  @c true on reduced dimensions.
 */
static inline void reduce_reduced_dims(const size_t axes[], size_t naxes,
                                       size_t ndims,
                                       bool reduced[NOVA_MAX_DIMS]) {
  memset(reduced, 0, NOVA_MAX_DIMS * sizeof(bool));
  if (naxes == 0) {
    for (size_t dim = 0; dim < ndims; ++dim) {
      reduced[dim] = true;
    }
    return;
  }
  for (size_t i = 0; i < naxes; ++i) {
    reduced[axes[i]] = true;
  }
}

/**
 * @brief Build the canonical form of a reduction.
 *
 * @details
 * @p src is the operand the leaf will read (already cast when a cast
 * applies) and @p dst the caller output; @p reduced marks the
 * dimensions to reduce. Dimensions of size 1 are dropped, since they
 * cannot move an address. Remaining dimensions merge into runs of one
 * class; a run merges while its dimensions are contiguous, in the
 * source for reduced runs and in both operands for idle runs. Any
 * dimension of size 0 has no descriptor form and makes the build
 * fail; callers settle those cases before canonicalizing.
 *
 * @param[in]  src      Source operand, in traversal form.
 * @param[in]  dst      Destination operand.
 * @param[in]  reduced  @c true on reduced dimensions.
 * @param[in]  keepdim  Reduced dimensions kept as size 1 in the output.
 * @param[out] form     Canonical form on success.
 *
 * @return @c true when the form was built.
 */
static inline bool reduce_canonical_form(const Tensor *src, const Tensor *dst,
                                         const bool reduced[NOVA_MAX_DIMS],
                                         bool keepdim,
                                         ReduceCanonicalForm *form) {
  memset(form, 0, sizeof(*form));
  form->idle_size = 1;
  form->reduce_size = 1;

  size_t dst_dim = 0;
  size_t group = 0;
  size_t prev_src = 0;
  size_t prev_dst = 0;
  bool prev_reduced = false;
  bool have_prev = false;

  for (size_t dim = 0; dim < src->ndims; ++dim) {
    const size_t size = src->shape[dim];
    if (size == 0) {
      return false;
    }

    size_t od = 0;
    if (!reduced[dim]) {
      od = keepdim ? dim : dst_dim++;
    }

    if (size == 1) {
      continue;
    }

    if (src->strides[dim] % src->item_size != 0) {
      return false;
    }
    if (!reduced[dim] &&
        (dst->shape[od] != size || dst->strides[od] % dst->item_size != 0)) {
      return false;
    }

    bool merge = have_prev && prev_reduced == reduced[dim];
    if (merge) {
      merge = src->strides[prev_src] == src->strides[dim] * size;
      if (merge && !reduced[dim]) {
        merge = dst->strides[prev_dst] == dst->strides[od] * dst->shape[od];
      }
    }

    if (!merge) {
      group = form->ndims++;
      form->reduced[group] = reduced[dim];
      form->src_dims[group] = size;
      form->src_strides[group] = src->strides[dim] / src->item_size;
      if (reduced[dim]) {
        form->dst_dims[group] = 1;
        form->dst_strides[group] = 1;
        form->reduce_size *= size;
      } else {
        form->dst_dims[group] = size;
        form->dst_strides[group] = dst->strides[od] / dst->item_size;
        form->idle_size *= size;
      }
    } else {
      form->src_dims[group] *= size;
      form->src_strides[group] = src->strides[dim] / src->item_size;
      if (reduced[dim]) {
        form->reduce_size *= size;
      } else {
        form->dst_dims[group] *= size;
        form->dst_strides[group] = dst->strides[od] / dst->item_size;
        form->idle_size *= size;
      }
    }

    prev_src = dim;
    prev_dst = od;
    prev_reduced = reduced[dim];
    have_prev = true;
  }

  return true;
}

/**
 * @brief Report whether a reduction settles in the leaf without a primitive.
 *
 * @details
 * An empty output, a zero-sized reduced dimension, and a reduction of
 * total size 1 (scalar operands included) need no vendor primitive:
 * the leaf answers them directly for every compute dtype, once the
 * cast acquisition (when one applies) has succeeded and within the
 * descriptor rank cap.
 *
 * @param[in] input    Source operand.
 * @param[in] output   Destination operand.
 * @param[in] reduced  @c true on reduced dimensions.
 *
 * @return @c true when no primitive execution is involved.
 */
static inline bool reduce_leaf_settles(const Tensor *input,
                                       const Tensor *output,
                                       const bool reduced[NOVA_MAX_DIMS]) {
  if (output->size == 0) {
    return true;
  }
  size_t reduce_size = 1;
  for (size_t dim = 0; dim < input->ndims; ++dim) {
    if (reduced[dim]) {
      if (input->shape[dim] == 0) {
        return true;
      }
      reduce_size *= input->shape[dim];
    }
  }
  return reduce_size == 1;
}

/**
 * @brief Report whether the oneDNN leaf can serve a reduction as dispatched.
 *
 * @details
 * An empty output and a zero-sized reduced dimension settle in the
 * leaf directly. With a cast, the operand is materialized first, so
 * the form fits within the rank cap whenever the cast pair exists and
 * the destination does not split the form past the cap (if it does,
 * the leaf descends). Anything else must canonicalize on the original
 * operand within the descriptor rank cap.
 *
 * @param[in] input    Source operand.
 * @param[in] output   Destination operand.
 * @param[in] reduced  @c true on reduced dimensions.
 * @param[in] keepdim  Reduced dimensions kept as size 1 in the output.
 * @param[in] compute  Compute dtype the reduction runs in.
 *
 * @return @c true when the leaf may serve the call.
 */
static inline bool reduce_canonical_ok(const Tensor *input,
                                       const Tensor *output,
                                       const bool reduced[NOVA_MAX_DIMS],
                                       bool keepdim, DType_ compute) {
  if (output->size == 0) {
    return true;
  }
  for (size_t dim = 0; dim < input->ndims; ++dim) {
    if (reduced[dim] && input->shape[dim] == 0) {
      return true;
    }
  }
  if (!dtype_equal(input->dtype, compute)) {
    if (get_dispatched_cast_func(input->dtype, compute) == nullptr) {
      return false;
    }
    size_t runs = 0;
    bool prev_reduced = false;
    for (size_t dim = 0; dim < input->ndims; ++dim) {
      if (input->shape[dim] <= 1) {
        continue;
      }
      if (runs == 0 || reduced[dim] != prev_reduced) {
        runs++;
      }
      prev_reduced = reduced[dim];
    }
    return runs <= 12;
  }
  ReduceCanonicalForm form = {};
  return reduce_canonical_form(input, output, reduced, keepdim, &form) &&
         form.ndims <= 12;
}

/**
 * @brief Copy a canonical problem whose reduction has total size 1.
 *
 * @details
 * Every reduced dimension has size 1, so the reduction is the
 * identity over the idle canonical dimensions: each idle coordinate
 * reads its source element at the canonical source stride and writes
 * it at the canonical destination stride.
 *
 * @param[in] src   Operand to read (already cast when a cast applies).
 * @param[in] dst   Destination operand.
 * @param[in] form  Canonical form of the problem.
 *
 * @return @ref novaSuccess on completion, or the copy failure.
 */
static inline novaStatus_t
reduce_copy_canonical(const Tensor *src, Tensor *dst,
                      const ReduceCanonicalForm *form) {
  shape_t idle_shape = {};
  strides_t src_strides = {};
  strides_t dst_strides = {};
  size_t idle_ndims = 0;
  for (size_t dim = 0; dim < form->ndims; ++dim) {
    if (form->reduced[dim]) {
      continue;
    }
    idle_shape[idle_ndims] = form->src_dims[dim];
    src_strides[idle_ndims] = form->src_strides[dim];
    dst_strides[idle_ndims] = form->dst_strides[dim];
    idle_ndims++;
  }
  strides_t src_bytes = {};
  strides_t dst_bytes = {};
  for (size_t dim = 0; dim < idle_ndims; ++dim) {
    src_bytes[dim] = src_strides[dim] * src->item_size;
    dst_bytes[dim] = dst_strides[dim] * dst->item_size;
  }
  return copy_strided_elements(src, dst, idle_shape, src_bytes, dst_bytes,
                               idle_ndims);
}

/**
 * @brief Report whether a canonical form fits the vendor JIT profile.
 *
 * @details
 * The JIT reduction kernel (oneDNN) covers a single reduced run at the
 * end of the operand, dense in the source: after canonicalization that
 * is at most two groups, idle first and reduced last, with the reduced
 * group stepping one element at a time.
 *
 * @param[in] form  Canonical form to evaluate.
 *
 * @return @c true when the form matches the JIT profile.
 */
static inline bool reduce_canonical_jit_ok(const ReduceCanonicalForm *form) {
  if (form->ndims == 0 || form->ndims > 2) {
    return false;
  }
  const size_t last = form->ndims - 1;
  if (!form->reduced[last] || form->src_strides[last] != 1) {
    return false;
  }
  for (size_t dim = 0; dim < last; ++dim) {
    if (form->reduced[dim]) {
      return false;
    }
  }
  return true;
}

/**
 * @brief Report whether the reduced run is a single dense suffix.
 *
 * @details
 * The last canonical group is the only reduced one and steps one
 * element at a time in the source, so the run reads as one dense
 * block per idle position. Canonical flags keep this decidable
 * from the form alone: reduced groups carry destination size 1,
 * kept idle groups always exceed 1.
 *
 * @param[in] form  Canonical form to evaluate.
 *
 * @return @c true when the dense-suffix maps may serve the problem.
 */
static inline bool reduce_suffix_dense(const ReduceCanonicalForm *form) {
  if (form->ndims == 0 || !form->reduced[form->ndims - 1] ||
      form->src_strides[form->ndims - 1] != 1) {
    return false;
  }
  for (size_t g = 0; g + 1 < form->ndims; ++g) {
    if (form->reduced[g]) {
      return false;
    }
  }
  return true;
}

/**
 * @brief Report whether a canonical form has an inner dense reduced run
 *        preceded by at least one other reduced group.
 *
 * @details
 * The last group is reduced and steps one element at a time in the source,
 * so it is a dense run summed once per outer reduced coordinate and idle
 * position. Closed with @ref reduce_suffix_dense: the maps for the two
 * profiles are disjoint.
 *
 * @param[in] form  Canonical form to evaluate.
 *
 * @return @c true when the chunked map may serve the problem.
 */
static inline bool reduce_chunked_ok(const ReduceCanonicalForm *form) {
  if (form->ndims == 0 || !form->reduced[form->ndims - 1] ||
      form->src_strides[form->ndims - 1] != 1) {
    return false;
  }
  for (size_t g = 0; g + 1 < form->ndims; ++g) {
    if (form->reduced[g]) {
      return true;
    }
  }
  return false;
}

/**
 * @brief Report whether a canonical form has a dense idle suffix preceded by
 *        at least one reduced group.
 *
 * @details
 * The last group is idle and steps one element at a time in both operands,
 * so its elements are accumulated across the reduced coordinates with a
 * cache-resident accumulator tile. Disjoint from @ref reduce_suffix_dense
 * and @ref reduce_chunked_ok.
 *
 * @param[in] form  Canonical form to evaluate.
 *
 * @return @c true when the column map may serve the problem.
 */
static inline bool reduce_column_ok(const ReduceCanonicalForm *form) {
  const size_t last = form->ndims;
  if (last == 0 || form->reduced[last - 1] ||
      form->src_strides[last - 1] != 1 || form->dst_strides[last - 1] != 1) {
    return false;
  }
  for (size_t g = 0; g + 1 < last; ++g) {
    if (form->reduced[g]) {
      return true;
    }
  }
  return false;
}

#ifdef __cplusplus
}
#endif

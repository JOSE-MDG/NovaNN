/**
 * @file Sum.c
 * @brief oneDNN leaf of the sum reduction.
 *
 * @details
 * Runs the vendor implementation behind the dispatch ladder. The
 * primitive comes from the reduction cache, so a repeated problem
 * skips descriptor creation entirely; this file only wraps the
 * call's buffers against the cached descriptors and executes.
 * The problem is canonicalized first (see @ref canonical.h): an
 * empty output, a zero-sized reduced dimension, a scalar operand,
 * and a reduction of total size 1 settle here without a primitive,
 * and the input is cast to the compute dtype when the call asks
 * for one (see @ref cast.h).
 *
 * @see sum.h  Leaf declaration.
 */

#include <ncore/core/status.h>
#include <ncore/headeronly/macros.h>
#include <ncore/headeronly/ops/reduction/canonical.h>
#include <ncore/headeronly/ops/reduction/cast.h>
#include <ncore/native/dnnl/reduction/sum.h>

#include "cache/CacheReduce.h"

#ifdef NOVA_HAS_DNNL

/**
 * @brief Run the oneDNN leaf of a sum.
 *
 * @details
 * Called only after dispatch selected this rung. An empty output and
 * a zero-sized reduced dimension settle directly (success, and zeros
 * respectively); so do a scalar operand and a reduction of total
 * size 1, which copy the cast operand respecting strides. Anything
 * else runs the cached primitive for its canonical problem; a
 * primitive that cannot be created is reported back for the dispatch
 * to descend.
 *
 * @param[in] params  Traversal sum parameters.
 *
 * @return @ref novaStepDown when oneDNN cannot serve the call
 *         (the dispatch descends); the rung status otherwise.
 */
novaStatus_t sum_dnnl_impl(const TraversalSumOpParams *params) {
  const Tensor *input = params->input;
  Tensor *output = params->output;
  if (output->size == 0) {
    return (novaStatus_t){
        .err = novaSuccess,
        .message = nova_get_error_msg(novaSuccess, nullptr),
    };
  }
  bool reduced[NOVA_MAX_DIMS] = {};
  reduce_reduced_dims(params->axes, params->naxes, input->ndims, reduced);
  bool zero_reduced = false;
  for (size_t dim = 0; dim < input->ndims; ++dim) {
    if (reduced[dim] && input->shape[dim] == 0) {
      zero_reduced = true;
      break;
    }
  }
  if (zero_reduced) {
    static const unsigned char zero_bytes[8] = {};
    return dnnl_reduce_fill(output, (data_ptr){.v = (void *)zero_bytes});
  }
  const DType_ compute = params->has_dtype ? params->dtype : input->dtype;
  ReduceCastView acquired = {.view = {}, .owned = false};
  novaStatus_t status = reduce_cast_acquire(input, compute, &acquired);
  if (status.err != novaSuccess) {
    return status;
  }

  const DnnlReduceCacheEntry *entry = nullptr;
  ReduceCanonicalForm form = {};
  if (!reduce_canonical_form(&acquired.view, output, reduced, params->keepdim,
                             &form) ||
      form.ndims > 12) {
    status = (novaStatus_t){
        .err = novaStepDown,
        .message = "The oneDNN sum cannot canonicalize this problem.\n",
    };
    goto cleanup;
  }
  if (form.reduce_size == 1) {
    status = dnnl_reduce_copy_canonical(&acquired.view, output, &form);
    goto cleanup;
  }

  DnnlReduceCacheKey key;
  dnnl_reduce_cache_key_from_canonical(&form, acquired.view.dtype.tag,
                                       output->dtype.tag, kDnnlReduceSum, &key);
  status = dnnl_reduce_cache_get(&key, &entry);
  if (status.err != novaSuccess) {
    goto cleanup;
  }
  status = dnnl_reduce_execute_cached(
      entry, acquired.view.data.data + acquired.view.offset, output->data.data);

cleanup:
  reduce_cast_release(&acquired);
  return status;
}

#else

/**
 * @brief Run the oneDNN leaf of a sum.
 *
 * @param[in] params  Traversal sum parameters.
 *
 * @return @ref novaStepDown when oneDNN does not serve the call
 *         (the dispatch descends).
 */
novaStatus_t sum_dnnl_impl(const TraversalSumOpParams *params) {
  (void)params;
  return (novaStatus_t){
      .err = novaStepDown,
      .message = "The oneDNN sum is not available in this build.\n",
  };
}

#endif

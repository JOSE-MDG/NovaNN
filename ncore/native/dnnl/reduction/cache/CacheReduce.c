/**
 * @file CacheReduce.c
 * @brief oneDNN cache and shared leaf helpers for reductions.
 *
 * @details
 * Translates a reduction problem into a primitive bundle: builds both
 * descriptors strided, creates the primitive of the key algorithm
 * through the oneDNN global primitive cache, and allocates the
 * scratchpad memory the primitive asks for, once, for reuse by every
 * execution on this thread. The leaf helpers a reduction shares live
 * here as well: the canonical copy, the identity fill, and the
 * execution over two buffers.
 *
 * @see CacheReduce.h  Cache and helper declarations.
 * @see cache.h The generic engine below this layer.
 */

#include <stdlib.h>
#include <string.h>

#include <ncore/core/status.h>
#include <ncore/headeronly/macros.h>
#include <ncore/headeronly/tensor_utils.h>
#include <ncore/native/cpu/layout/fill.h>
#include <ncore/native/dnnl/cache.h>
#include <ncore/tensor.h>

#include "../../Dtypes.h"
#include "../../Errors.h"
#include "CacheReduce.h"

#ifdef NOVA_HAS_DNNL
#include <oneapi/dnnl/dnnl.h>
#endif

/**
 * @brief Fill a reduction cache key from a canonical form.
 *
 * @param[in]  form       Canonical form of the problem.
 * @param[in]  src_dtype  Effective source dtype (post-cast).
 * @param[in]  dst_dtype  Destination dtype.
 * @param[in]  kind       Reduction algorithm.
 * @param[out] key        Cache key to fill.
 */
void dnnl_reduce_cache_key_from_canonical(const ReduceCanonicalForm *form,
                                          DTypeTag src_dtype,
                                          DTypeTag dst_dtype,
                                          DnnlReduceKind kind,
                                          DnnlReduceCacheKey *key) {
  memset(key, 0, sizeof(*key));
  key->kind = kind;
  key->ndims = form->ndims;
  key->src_dtype = src_dtype;
  key->dst_dtype = dst_dtype;
  const size_t bytes = form->ndims * sizeof(size_t);
  memcpy(key->src_dims, form->src_dims, bytes);
  memcpy(key->src_strides, form->src_strides, bytes);
  memcpy(key->dst_dims, form->dst_dims, bytes);
  memcpy(key->dst_strides, form->dst_strides, bytes);
}

#ifdef NOVA_HAS_DNNL

/**
 * @brief oneDNN algorithm of each reduction kind, in enum order.
 */
static const dnnl_alg_kind_t dnnl_reduce_alg_kinds[] = {
    dnnl_reduction_sum, dnnl_reduction_max,  dnnl_reduction_min,
    dnnl_reduction_mul, dnnl_reduction_mean,
};

/**
 * @brief Release a reduction payload and everything it owns.
 *
 * @details
 * The destroy callback registered with the generic cache. Runs on
 * eviction and on drain.
 *
 * @param[in] value  Payload from a successful creation.
 */
static void dnnl_reduce_cache_destroy_value(void *value) {
  DnnlReduceCacheValue *bundle = value;
  if (bundle->scratchpad != nullptr) {
    dnnl_memory_destroy(bundle->scratchpad);
  }
  dnnl_primitive_destroy(bundle->primitive);
  dnnl_memory_desc_destroy(bundle->dst_md);
  dnnl_memory_desc_destroy(bundle->src_md);
  free(bundle);
}

/**
 * @brief Create callback: build the primitive bundle for one key.
 *
 * @param[in]  context    Cache key of the problem.
 * @param[out] value_out  Receives the payload on success.
 *
 * @return @ref novaStatus_t describing the outcome.
 */
static novaStatus_t dnnl_reduce_cache_create(void *context, void **value_out) {
  const DnnlReduceCacheKey *key =
      REINTERPRET_CAST(const DnnlReduceCacheKey *, context);
  *value_out = nullptr;
  const dnnl_data_type_t src_type = dnnl_map_dtype(key->src_dtype);
  const dnnl_data_type_t dst_type = dnnl_map_dtype(key->dst_dtype);
  if (src_type == dnnl_data_type_undef || dst_type == dnnl_data_type_undef) {
    return (novaStatus_t){
        .err = novaStepDown,
        .message = "oneDNN cannot serve this reduction dtype.\n",
    };
  }
  const void *engine_handle = nullptr;
  novaStatus_t status = dnnl_cache_engine_get(&engine_handle);
  if (status.err != novaSuccess) {
    return status;
  }
  dnnl_engine_t engine = REINTERPRET_CAST(dnnl_engine_t, engine_handle);
  const void *stream_handle = nullptr;
  status = dnnl_cache_stream_get(&stream_handle);
  if (status.err != novaSuccess) {
    return status;
  }
  dnnl_stream_t stream = REINTERPRET_CAST(dnnl_stream_t, stream_handle);
  const int ndims = (int)key->ndims;
  int64_t src_dims[NOVA_MAX_DIMS] = {};
  int64_t src_strides[NOVA_MAX_DIMS] = {};
  int64_t dst_dims[NOVA_MAX_DIMS] = {};
  int64_t dst_strides[NOVA_MAX_DIMS] = {};
  for (size_t dim = 0; dim < key->ndims; ++dim) {
    src_dims[dim] = (int64_t)key->src_dims[dim];
    src_strides[dim] = (int64_t)key->src_strides[dim];
    dst_dims[dim] = (int64_t)key->dst_dims[dim];
    dst_strides[dim] = (int64_t)key->dst_strides[dim];
  }
  dnnl_memory_desc_t src_md = nullptr;
  dnnl_memory_desc_t dst_md = nullptr;
  dnnl_primitive_attr_t attr = nullptr;
  dnnl_primitive_desc_t pd = nullptr;
  dnnl_primitive_t primitive = nullptr;
  dnnl_memory_t scratchpad = nullptr;
  dnnl_status_t dstatus = dnnl_memory_desc_create_with_strides(
      &src_md, ndims, src_dims, src_type, src_strides);
  if (dstatus == dnnl_success) {
    dstatus = dnnl_memory_desc_create_with_strides(&dst_md, ndims, dst_dims,
                                                   dst_type, dst_strides);
  }
  if (dstatus == dnnl_success) {
    dstatus = dnnl_primitive_attr_create(&attr);
  }
  if (dstatus == dnnl_success) {
    dstatus = dnnl_primitive_attr_set_scratchpad_mode(
        attr, dnnl_scratchpad_mode_user);
  }
  if (dstatus == dnnl_success) {
    dstatus = dnnl_reduction_primitive_desc_create(
        &pd, engine, dnnl_reduce_alg_kinds[(unsigned)key->kind], src_md, dst_md,
        0.0f, 0.0f, attr);
  }
  if (dstatus == dnnl_success) {
    dstatus = dnnl_primitive_create(&primitive, pd);
  }
  if (dstatus == dnnl_success) {
    const const_dnnl_memory_desc_t scratch_md =
        dnnl_primitive_desc_query_md(pd, dnnl_query_scratchpad_md, 0);
    if (scratch_md == nullptr) {
      dstatus = dnnl_runtime_error;
    } else if (dnnl_memory_desc_get_size(scratch_md) > 0) {
      dstatus = dnnl_memory_create(&scratchpad, scratch_md, engine,
                                   DNNL_MEMORY_ALLOCATE);
    }
  }
  if (pd != nullptr) {
    dnnl_primitive_desc_destroy(pd);
  }
  if (attr != nullptr) {
    dnnl_primitive_attr_destroy(attr);
  }
  if (dstatus != dnnl_success) {
    if (primitive != nullptr) {
      dnnl_primitive_destroy(primitive);
    }
    if (scratchpad != nullptr) {
      dnnl_memory_destroy(scratchpad);
    }
    if (dst_md != nullptr) {
      dnnl_memory_desc_destroy(dst_md);
    }
    if (src_md != nullptr) {
      dnnl_memory_desc_destroy(src_md);
    }
    return dnnl_map_status(dstatus);
  }
  DnnlReduceCacheValue *bundle = calloc(1, sizeof(*bundle));
  if (bundle == nullptr) {
    dnnl_primitive_destroy(primitive);
    if (scratchpad != nullptr) {
      dnnl_memory_destroy(scratchpad);
    }
    dnnl_memory_desc_destroy(dst_md);
    dnnl_memory_desc_destroy(src_md);
    return (novaStatus_t){
        .err = novaOutOfMemory,
        .message = nova_get_error_msg(novaOutOfMemory, nullptr),
    };
  }
  bundle->primitive = primitive;
  bundle->scratchpad = scratchpad;
  bundle->src_md = src_md;
  bundle->dst_md = dst_md;
  bundle->engine = engine;
  bundle->stream = stream;
  *value_out = bundle;
  return (novaStatus_t){
      .err = novaSuccess,
      .message = nova_get_error_msg(novaSuccess, nullptr),
  };
}

/**
 * @brief Payload behind a reduction entry, or @c nullptr.
 *
 * @param[in] entry  Generic entry handed back by the cache.
 *
 * @return The reduction bundle.
 */
static const DnnlReduceCacheValue *
dnnl_reduce_cache_value(const DnnlReduceCacheEntry *entry) {
  return REINTERPRET_CAST(const DnnlReduceCacheValue *,
                          dnnl_cache_entry_value(entry));
}

/**
 * @brief Get the cached reduction for a problem, creating it on a miss.
 *
 * @param[in]  key    Problem identity.
 * @param[out] entry  Cached entry, borrowed from the generic cache.
 *
 * @return @ref novaStatus_t describing the outcome.
 */
novaStatus_t dnnl_reduce_cache_get(const DnnlReduceCacheKey *key,
                                   const DnnlReduceCacheEntry **entry) {
  *entry = nullptr;
  return dnnl_cache_get_or_create(key, sizeof(*key), dnnl_reduce_cache_create,
                                  dnnl_reduce_cache_destroy_value,
                                  REINTERPRET_CAST(void *, key), entry);
}

/**
 * @brief Primitive of a cached reduction, as an opaque oneDNN handle.
 *
 * @param[in] entry  Cache entry.
 *
 * @return @c dnnl_primitive_t.
 */
const void *
dnnl_reduce_cache_entry_primitive(const DnnlReduceCacheEntry *entry) {
  const DnnlReduceCacheValue *bundle = dnnl_reduce_cache_value(entry);
  return bundle->primitive;
}

/**
 * @brief Scratchpad memory of a cached reduction, as an opaque handle.
 *
 * @param[in] entry  Cache entry.
 *
 * @return @c dnnl_memory_t, or @c nullptr when none is needed.
 */
const void *
dnnl_reduce_cache_entry_scratchpad(const DnnlReduceCacheEntry *entry) {
  const DnnlReduceCacheValue *bundle = dnnl_reduce_cache_value(entry);
  return bundle->scratchpad;
}

/**
 * @brief Source descriptor of a cached reduction, as an opaque handle.
 *
 * @param[in] entry  Cache entry.
 *
 * @return @c dnnl_memory_desc_t.
 */
const void *dnnl_reduce_cache_entry_src_md(const DnnlReduceCacheEntry *entry) {
  const DnnlReduceCacheValue *bundle = dnnl_reduce_cache_value(entry);
  return bundle->src_md;
}

/**
 * @brief Destination descriptor of a cached reduction, as an opaque handle.
 *
 * @param[in] entry  Cache entry.
 *
 * @return @c dnnl_memory_desc_t.
 */
const void *dnnl_reduce_cache_entry_dst_md(const DnnlReduceCacheEntry *entry) {
  const DnnlReduceCacheValue *bundle = dnnl_reduce_cache_value(entry);
  return bundle->dst_md;
}

/**
 * @brief Engine of a cached reduction, as an opaque oneDNN handle.
 *
 * @param[in] entry  Cache entry.
 *
 * @return @c dnnl_engine_t.
 */
const void *dnnl_reduce_cache_entry_engine(const DnnlReduceCacheEntry *entry) {
  const DnnlReduceCacheValue *bundle = dnnl_reduce_cache_value(entry);
  return bundle->engine;
}

/**
 * @brief Stream of a cached reduction, as an opaque oneDNN handle.
 *
 * @param[in] entry  Cache entry.
 *
 * @return @c dnnl_stream_t.
 */
const void *dnnl_reduce_cache_entry_stream(const DnnlReduceCacheEntry *entry) {
  const DnnlReduceCacheValue *bundle = dnnl_reduce_cache_value(entry);
  return bundle->stream;
}

/**
 * @brief Copy a canonical problem whose reduction has total size 1.
 *
 * @param[in] src   Operand to read (already cast when a cast applies).
 * @param[in] dst   Destination operand.
 * @param[in] form  Canonical form of the problem.
 */
novaStatus_t dnnl_reduce_copy_canonical(const Tensor *src, Tensor *dst,
                                        const ReduceCanonicalForm *form) {
  return reduce_copy_canonical(src, dst, form);
}

/**
 * @brief Write one identity value over every element of a tensor.
 *
 * @param[in] dst    Tensor to fill.
 * @param[in] value  Identity bytes, interpreted by the tensor dtype.
 *
 * @return The fill status.
 */
novaStatus_t dnnl_reduce_fill(Tensor *dst, data_ptr value) {
  const FillParams fill = {
      .ten = dst,
      .value = value,
  };
  return fill_cpu_impl(&fill);
}

/**
 * @brief Execute one cached reduction primitive over two buffers.
 *
 * @param[in] entry     Cached reduction bundle.
 * @param[in] src_data  Source buffer, as described by the bundle.
 * @param[in] dst_data  Destination buffer, as described by the bundle.
 *
 * @return The mapped oneDNN status.
 */
novaStatus_t dnnl_reduce_execute_cached(const DnnlReduceCacheEntry *entry,
                                        void *src_data, void *dst_data) {
  const const_dnnl_primitive_t primitive = REINTERPRET_CAST(
      const_dnnl_primitive_t, dnnl_reduce_cache_entry_primitive(entry));
  dnnl_engine_t engine =
      REINTERPRET_CAST(dnnl_engine_t, dnnl_reduce_cache_entry_engine(entry));
  const const_dnnl_memory_desc_t src_md = REINTERPRET_CAST(
      const_dnnl_memory_desc_t, dnnl_reduce_cache_entry_src_md(entry));
  const const_dnnl_memory_desc_t dst_md = REINTERPRET_CAST(
      const_dnnl_memory_desc_t, dnnl_reduce_cache_entry_dst_md(entry));
  dnnl_memory_t scratchpad = REINTERPRET_CAST(
      dnnl_memory_t, dnnl_reduce_cache_entry_scratchpad(entry));
  dnnl_stream_t stream =
      REINTERPRET_CAST(dnnl_stream_t, dnnl_reduce_cache_entry_stream(entry));

  dnnl_memory_t src_mem = nullptr;
  dnnl_status_t dstatus =
      dnnl_memory_create(&src_mem, src_md, engine, src_data);
  dnnl_memory_t dst_mem = nullptr;
  if (dstatus == dnnl_success) {
    dstatus = dnnl_memory_create(&dst_mem, dst_md, engine, dst_data);
  }
  if (dstatus == dnnl_success) {
    dnnl_exec_arg_t args[3] = {
        {.arg = DNNL_ARG_SRC_0, .memory = src_mem},
        {.arg = DNNL_ARG_DST_0, .memory = dst_mem},
    };
    int nargs = 2;
    if (scratchpad != nullptr) {
      args[nargs++] =
          (dnnl_exec_arg_t){.arg = DNNL_ARG_SCRATCHPAD, .memory = scratchpad};
    }
    dstatus = dnnl_primitive_execute(primitive, stream, nargs, args);
  }
  if (dst_mem != nullptr) {
    dnnl_memory_destroy(dst_mem);
  }
  if (src_mem != nullptr) {
    dnnl_memory_destroy(src_mem);
  }
  return dnnl_map_status(dstatus);
}

#else

/** @brief Get the cached reduction for a problem. Unavailable in this build. */
novaStatus_t dnnl_reduce_cache_get(const DnnlReduceCacheKey *key,
                                   const DnnlReduceCacheEntry **entry) {
  (void)key;
  *entry = nullptr;
  return (novaStatus_t){
      .err = novaBackendNotCompiled,
      .message = "oneDNN is not compiled into this build.\n",
  };
}

/** @brief Primitive of a cached reduction. Unavailable in this build. */
const void *
dnnl_reduce_cache_entry_primitive(const DnnlReduceCacheEntry *entry) {
  (void)entry;
  return nullptr;
}

/** @brief Scratchpad memory of a cached reduction. Unavailable in this build. */
const void *
dnnl_reduce_cache_entry_scratchpad(const DnnlReduceCacheEntry *entry) {
  (void)entry;
  return nullptr;
}

/** @brief Source descriptor of a cached reduction. Unavailable in this build. */
const void *dnnl_reduce_cache_entry_src_md(const DnnlReduceCacheEntry *entry) {
  (void)entry;
  return nullptr;
}

/** @brief Destination descriptor of a cached reduction. Unavailable in this build. */
const void *dnnl_reduce_cache_entry_dst_md(const DnnlReduceCacheEntry *entry) {
  (void)entry;
  return nullptr;
}

/** @brief Engine of a cached reduction. Unavailable in this build. */
const void *dnnl_reduce_cache_entry_engine(const DnnlReduceCacheEntry *entry) {
  (void)entry;
  return nullptr;
}

/** @brief Stream of a cached reduction. Unavailable in this build. */
const void *dnnl_reduce_cache_entry_stream(const DnnlReduceCacheEntry *entry) {
  (void)entry;
  return nullptr;
}

/** @brief Copy a canonical problem whose reduction has total size 1. */
novaStatus_t dnnl_reduce_copy_canonical(const Tensor *src, Tensor *dst,
                                        const ReduceCanonicalForm *form) {
  return reduce_copy_canonical(src, dst, form);
}

/** @brief Write one identity value over every element of a tensor. Unavailable in this build. */
novaStatus_t dnnl_reduce_fill(Tensor *dst, data_ptr value) {
  (void)dst;
  (void)value;
  return (novaStatus_t){
      .err = novaBackendNotCompiled,
      .message = "oneDNN is not compiled into this build.\n",
  };
}

/** @brief Execute one cached reduction primitive over two buffers. Unavailable in this build. */
novaStatus_t dnnl_reduce_execute_cached(const DnnlReduceCacheEntry *entry,
                                        void *src_data, void *dst_data) {
  (void)entry;
  (void)src_data;
  (void)dst_data;
  return (novaStatus_t){
      .err = novaBackendNotCompiled,
      .message = "oneDNN is not compiled into this build.\n",
  };
}

#endif

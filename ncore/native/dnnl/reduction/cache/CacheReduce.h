/**
 * @file CacheReduce.h
 * @brief oneDNN primitive cache and shared leaf helpers for reductions.
 *
 * @details
 * The reduction-shaped layer over the generic cache of @ref cache.h:
 * the identity of one reduction problem (algorithm, canonical layout,
 * effective dtypes), its translation to oneDNN descriptors, and the
 * payload a cached execution needs. The helpers a reduction leaf
 * shares live here too: the canonical copy of a size-1 reduction, the
 * identity fill of an empty reduction, and the execution of one
 * cached primitive over two buffers. Storage, eviction, the shared
 * engine, and the drain stay in the generic layer.
 *
 * @see cache.h  The generic cache engine below this layer.
 */

#pragma once

#include <stddef.h>
#include <stdint.h>

#include <ncore/core/dtype.h>
#include <ncore/core/status.h>
#include <ncore/headeronly/macros.h>
#include <ncore/headeronly/ops/reduction/canonical.h>
#include <ncore/native/dnnl/cache.h>
#include <ncore/tensor.h>

#ifdef NOVA_HAS_DNNL
#include <oneapi/dnnl/dnnl_types.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @enum DnnlReduceKind
 * @brief Reduction algorithm of one cached problem.
 *
 * @details
 * The key folds the algorithm so the same canonical problem cached
 * under two algorithms never collides. Each leaf passes its own
 * member; the cache creator maps it to @c dnnl_alg_kind_t.
 */
typedef enum {
  kDnnlReduceSum = 0, ///< Reduction sum.
  kDnnlReduceMax,     ///< Reduction max.
  kDnnlReduceMin,     ///< Reduction min.
  kDnnlReduceMul,     ///< Reduction mul.
  kDnnlReduceMean,    ///< Reduction mean.
} DnnlReduceKind;

#ifdef NOVA_HAS_DNNL
/**
 * @struct DnnlReduceCacheValue
 * @brief Payload stored in the generic cache for one reduction.
 */
typedef struct {
  dnnl_primitive_t primitive; ///< The reduction primitive.
  dnnl_memory_t scratchpad;   ///< User scratchpad, or nullptr.
  dnnl_memory_desc_t src_md;  ///< Source descriptor.
  dnnl_memory_desc_t dst_md;  ///< Destination descriptor.
  dnnl_engine_t engine;       ///< Engine that created the bundle.
  dnnl_stream_t stream;       ///< Shared stream, owned by the generic cache.
} DnnlReduceCacheValue;
#endif

/**
 * @struct DnnlReduceCacheKey
 * @brief Identity of one cached reduction problem.
 */
typedef struct {
  DnnlReduceKind kind;   ///< Reduction algorithm.
  size_t ndims;          ///< Rank of both operands.
  DTypeTag src_dtype;    ///< Source element type.
  DTypeTag dst_dtype;    ///< Destination element type.
  shape_t src_dims;      ///< Source sizes per dimension.
  strides_t src_strides; ///< Source element strides.
  shape_t dst_dims;      ///< Destination sizes per dimension.
  strides_t dst_strides; ///< Destination element strides.
} DnnlReduceCacheKey;

/**
 * @typedef DnnlReduceCacheEntry
 * @brief A cached reduction, handled through the generic entry type.
 */
typedef DnnlCacheEntry DnnlReduceCacheEntry;

/**
 * @brief Fill a reduction cache key from a canonical form.
 *
 * @details
 * Zeroes the whole key first, so padding and unused array tails
 * compare equal for equivalent problems, then records the algorithm,
 * the canonical rank, both effective dtypes, and the canonical sizes
 * and strides of both operands in element units. The key records the
 * effective, post-cast source dtype, so two calls that differ only in
 * a pre-cast input dtype form the same problem and share one entry.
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
                                          DnnlReduceCacheKey *key);

/**
 * @brief Get the cached reduction for a problem, creating it on a miss.
 *
 * @details
 * On a miss the creator maps both dtypes, builds strided
 * descriptors, creates the primitive of the key algorithm with a
 * user-managed scratchpad, and queries a scratchpad memory when the
 * primitive asks for one. A problem oneDNN cannot serve on this
 * machine caches nothing and reports @ref novaStepDown, which the
 * dispatch reads as a descent to the next rung.
 *
 * @param[in]  key    Problem identity.
 * @param[out] entry  Cached entry, borrowed from the generic cache.
 *
 * @return @ref novaSuccess, @ref novaStepDown,
 *         @ref novaOutOfMemory, @ref novaInvalidValue,
 *         @ref novaRuntimeError, or @ref novaInternalError.
 */
novaStatus_t dnnl_reduce_cache_get(const DnnlReduceCacheKey *key,
                                   const DnnlReduceCacheEntry **entry);

/**
 * @brief Primitive of a cached reduction, as an opaque oneDNN handle.
 *
 * @param[in] entry  Cache entry.
 *
 * @return @c dnnl_primitive_t.
 */
const void *
dnnl_reduce_cache_entry_primitive(const DnnlReduceCacheEntry *entry);

/**
 * @brief Scratchpad memory of a cached reduction, as an opaque handle.
 *
 * @param[in] entry  Cache entry.
 *
 * @return @c dnnl_memory_t, or @c nullptr when none is needed.
 */
const void *
dnnl_reduce_cache_entry_scratchpad(const DnnlReduceCacheEntry *entry);

/**
 * @brief Source descriptor of a cached reduction, as an opaque handle.
 *
 * @param[in] entry  Cache entry.
 *
 * @return @c dnnl_memory_desc_t.
 */
const void *dnnl_reduce_cache_entry_src_md(const DnnlReduceCacheEntry *entry);

/**
 * @brief Destination descriptor of a cached reduction, as an opaque handle.
 *
 * @param[in] entry  Cache entry.
 *
 * @return @c dnnl_memory_desc_t.
 */
const void *dnnl_reduce_cache_entry_dst_md(const DnnlReduceCacheEntry *entry);

/**
 * @brief Engine of a cached reduction, as an opaque oneDNN handle.
 *
 * @param[in] entry  Cache entry.
 *
 * @return @c dnnl_engine_t.
 */
const void *dnnl_reduce_cache_entry_engine(const DnnlReduceCacheEntry *entry);

/**
 * @brief Stream of a cached reduction, as an opaque oneDNN handle.
 *
 * @param[in] entry  Cache entry.
 *
 * @return @c dnnl_stream_t.
 */
const void *dnnl_reduce_cache_entry_stream(const DnnlReduceCacheEntry *entry);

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
novaStatus_t dnnl_reduce_copy_canonical(const Tensor *src, Tensor *dst,
                                        const ReduceCanonicalForm *form);

/**
 * @brief Write one identity value over every element of a tensor.
 *
 * @details
 * Delegates to the CPU fill kernel, whose strided path honors the
 * destination layout. Each leaf supplies the identity of its
 * algorithm (zero bits for sum and mean, one for mul, and so on)
 * through
 * @p value, which must hold at least @c item_size readable bytes.
 *
 * @param[in] dst    Tensor to fill.
 * @param[in] value  Identity bytes, interpreted by the tensor dtype.
 *
 * @return The fill status.
 */
novaStatus_t dnnl_reduce_fill(Tensor *dst, data_ptr value);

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
                                        void *src_data, void *dst_data);

#ifdef __cplusplus
}
#endif

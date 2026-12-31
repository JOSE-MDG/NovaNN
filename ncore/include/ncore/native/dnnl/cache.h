/**
 * @file cache.h
 * @brief Generic oneDNN object cache shared by the dnnl backend.
 *
 * @details
 * Thread-local hash tables with fixed capacity and LRU eviction,
 * keyed by opaque byte strings, over a process-wide CPU engine.
 * This layer knows nothing about operations: specialized layers
 * translate a problem into key bytes plus creator/destroyer callbacks
 * and read the cached value back through @ref dnnl_cache_entry_value.
 * On a miss the creator builds its object through the oneDNN global
 * primitive cache, so JIT cost is paid once per problem per process;
 * a hit here skips descriptor creation entirely. Registered tables live
 * for the life of the process: a thread that once used the cache
 * keeps its table until exit, a small fixed cost per thread.
 *
 * @see Cache.c  Table, registry, and drain implementation.
 */

#pragma once

#include <stddef.h>

#include <ncore/core/status.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @def DNNL_CACHE_CAPACITY
 * @brief Entries held by each thread's cache table.
 */
#define DNNL_CACHE_CAPACITY 1024

/**
 * @typedef DnnlCacheCreateFn
 * @brief Build the value of a missing key.
 *
 * @param[in]  context    Opaque creator context from the insertion call.
 * @param[out] value_out  Receives the new value, owned by the cache.
 *
 * @return @ref novaSuccess, or the refusal status (nothing is cached).
 */
typedef novaStatus_t (*DnnlCacheCreateFn)(void *context, void **value_out);

/**
 * @typedef DnnlCacheDestroyFn
 * @brief Release a cached value on eviction or drain.
 *
 * @param[in] value  Value exactly as the creator handed it over.
 */
typedef void (*DnnlCacheDestroyFn)(void *value);

/**
 * @struct DnnlCacheEntry
 * @brief One stored key, its value, and the bookkeeping around both.
 *
 * @details
 * Owned by the cache and borrowed by callers: the pointer stays
 * valid while the entry remains cached and dies on eviction or
 * drain, together with the value behind it.
 */
typedef struct {
  unsigned char *key_bytes;   ///< Owned copy of the key.
  size_t key_size;            ///< Size of the key copy.
  void *value;                ///< Creator-owned payload.
  DnnlCacheDestroyFn destroy; ///< Releases the payload.
  int32_t bucket_next;        ///< Next slot in the bucket chain.
  uint64_t last_use;          ///< LRU stamp, from the table tick.
} DnnlCacheEntry;

/**
 * @struct DnnlCacheTable
 * @brief One thread's cache: hash buckets over fixed entry slots.
 */
typedef struct DnnlCacheTable {
  DnnlCacheEntry *slots[DNNL_CACHE_CAPACITY]; ///< Owned entries.
  int32_t buckets[DNNL_CACHE_CAPACITY];       ///< Bucket head slot indices.
  size_t count;                               ///< Live entry count.
  uint64_t tick;                              ///< Monotonic use counter.
  uint64_t generation;                        ///< Drain generation seen.
  struct DnnlCacheTable *next_registered;     ///< Process-wide table list.
} DnnlCacheTable;

/**
 * @brief Get the shared CPU engine, creating it on first use.
 *
 * @details
 * One engine per process, created once under a spinlock and never
 * destroyed: cached primitives reference it, and the library's own
 * primitive cache holds objects against it too.
 *
 * @param[out] engine_out  Receives the engine as an opaque
 *                         @c dnnl_engine_t.
 *
 * @return @ref novaSuccess, @ref novaBackendNotCompiled, or the
 *         mapped creation failure (@ref novaOutOfMemory,
 *         @ref novaInvalidValue, @ref novaStepDown,
 *         @ref novaRuntimeError, or @ref novaInternalError).
 */
novaStatus_t dnnl_cache_engine_get(const void **engine_out);

/**
 * @brief Get the shared execution stream, creating it with the engine.
 *
 * @details
 * One stream per process, bound to the shared engine. Primitives of
 * this build reject a @c nullptr stream at execution, so creators
 * store this handle in their payloads and executions pass it
 * explicitly. The stream is never destroyed, like the engine.
 *
 * @param[out] stream_out  Receives the stream as an opaque
 *                         @c dnnl_stream_t.
 *
 * @return @ref novaSuccess, @ref novaBackendNotCompiled, or the
 *         mapped engine creation failure.
 */
novaStatus_t dnnl_cache_stream_get(const void **stream_out);

/**
 * @brief Get the entry for a key, creating and caching its value on a miss.
 *
 * @details
 * Keys compare by size and content, so the specialized layer owns
 * the identity of a problem: it hands fixed-size key bytes, zeroed
 * before filling, and this function copies them. On a miss the
 * creator runs and the new entry becomes most recently used; a
 * full table evicts its least recently used entry first. The
 * returned entry is borrowed; see @ref DnnlCacheEntry.
 *
 * @param[in]  key_bytes      Key bytes identifying the value.
 * @param[in]  key_size       Size of @p key_bytes, at least 1.
 * @param[in]  create         Creator for a missing key.
 * @param[in]  destroy        Destructor for the value, or @c nullptr.
 * @param[in]  create_context Opaque context handed to @p create.
 * @param[out] entry_out      Receives the borrowed entry.
 *
 * @return @ref novaSuccess, @ref novaBackendNotCompiled,
 *         @ref novaOutOfMemory, or the creator's refusal status.
 */
novaStatus_t dnnl_cache_get_or_create(const void *key_bytes, size_t key_size,
                                      DnnlCacheCreateFn create,
                                      DnnlCacheDestroyFn destroy,
                                      void *create_context,
                                      const DnnlCacheEntry **entry_out);

/**
 * @brief Value stored in a cache entry, as an opaque pointer.
 *
 * @param[in] entry  Cache entry.
 *
 * @return The cached value.
 */
const void *dnnl_cache_entry_value(const DnnlCacheEntry *entry);

/**
 * @brief Destroy every cached value in every thread's table.
 *
 * @details
 * Empties all registered tables and bumps the drain generation so
 * each table resynchronizes on its next access. The engine stays
 * alive. Must not run while any thread is inside
 * @ref dnnl_cache_get_or_create or executing with a borrowed entry:
 * the drain destroys the values those entries point at.
 */
void dnnl_cache_drain();

#ifdef __cplusplus
}
#endif

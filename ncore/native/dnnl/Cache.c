/**
 * @file Cache.c
 * @brief Generic oneDNN object cache: thread tables, eviction, drain.
 *
 * @details
 * One lazily created table per thread, registered process-wide so
 * the drain reaches every thread. Tables are emptied in place and
 * resynchronize through the drain generation on their next access,
 * so no TLS pointer ever dangles. The hit path takes no lock: each
 * thread touches only its own table.
 *
 * @see cache.h  Public cache API.
 */

#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <ncore/native/dnnl/cache.h>

#include "Errors.h"

#ifdef NOVA_HAS_DNNL
#include <oneapi/dnnl/dnnl.h>

/**
 * @var dnnl_cache_generation
 * @brief Drain epoch counter, bumped by every drain.
 */
static _Atomic uint64_t dnnl_cache_generation;

/**
 * @var dnnl_cache_registry_lock
 * @brief Spinlock guarding table registration and the drain walk.
 */
static atomic_flag dnnl_cache_registry_lock = ATOMIC_FLAG_INIT;

/**
 * @var dnnl_cache_engine_lock
 * @brief Spinlock guarding one-time engine creation.
 */
static atomic_flag dnnl_cache_engine_lock = ATOMIC_FLAG_INIT;

/**
 * @var dnnl_cache_engine
 * @brief Process-wide CPU engine shared by every table and layer.
 */
static _Atomic(dnnl_engine_t) dnnl_cache_engine;

/**
 * @var dnnl_cache_stream
 * @brief Process-wide execution stream bound to the shared engine.
 */
static _Atomic(dnnl_stream_t) dnnl_cache_stream;

/**
 * @var dnnl_cache_tables
 * @brief Head of the registered thread tables.
 */
static DnnlCacheTable *dnnl_cache_tables;

/**
 * @var dnnl_cache_tls_table
 * @brief The calling thread's cache table.
 */
static thread_local DnnlCacheTable *dnnl_cache_tls_table;

/**
 * @brief Acquire a cache spinlock.
 *
 * @param[in] lock  Lock to acquire.
 */
static inline void dnnl_cache_lock(atomic_flag *lock) {
  while (atomic_flag_test_and_set_explicit(lock, memory_order_acquire)) {
  }
}

/**
 * @brief Release a cache spinlock.
 *
 * @param[in] lock  Lock to release.
 */
static inline void dnnl_cache_unlock(atomic_flag *lock) {
  atomic_flag_clear_explicit(lock, memory_order_release);
}

/**
 * @brief FNV-1a hash of a key byte string.
 *
 * @param[in] key_bytes  Key bytes to hash.
 * @param[in] key_size   Size of the key.
 *
 * @return Hash value, reduced modulo the bucket count by the caller.
 */
static inline uint64_t dnnl_cache_hash(const unsigned char *key_bytes,
                                       size_t key_size) {
  uint64_t hash = 14695981039346656037ULL;
  for (size_t i = 0; i < key_size; ++i) {
    hash ^= key_bytes[i];
    hash *= 1099511628211ULL;
  }
  return hash;
}

/**
 * @brief Destroy one entry: value, key copy, and the entry itself.
 *
 * @param[in] entry  Entry to tear down.
 */
static inline void dnnl_cache_destroy_entry(DnnlCacheEntry *entry) {
  if (entry->destroy != nullptr) {
    entry->destroy(entry->value);
  }
  free(entry->key_bytes);
  free(entry);
}

/**
 * @brief Empty one table: destroy its entries and clear its buckets.
 *
 * @param[in] table  Table to empty.
 */
static inline void dnnl_cache_clear_table(DnnlCacheTable *table) {
  for (size_t i = 0; i < DNNL_CACHE_CAPACITY; ++i) {
    if (table->slots[i] != nullptr) {
      dnnl_cache_destroy_entry(table->slots[i]);
      table->slots[i] = nullptr;
    }
    table->buckets[i] = -1;
  }
  table->count = 0;
}

/**
 * @brief Get the calling thread's table, creating and registering it once.
 *
 * @return The thread table, or @c nullptr on allocation failure.
 */
static inline DnnlCacheTable *dnnl_cache_tls_table_get() {
  if (dnnl_cache_tls_table != nullptr) {
    return dnnl_cache_tls_table;
  }
  DnnlCacheTable *table = calloc(1, sizeof(*table));
  if (table == nullptr) {
    return nullptr;
  }
  for (size_t i = 0; i < DNNL_CACHE_CAPACITY; ++i) {
    table->buckets[i] = -1;
  }
  table->generation =
      atomic_load_explicit(&dnnl_cache_generation, memory_order_relaxed);
  dnnl_cache_lock(&dnnl_cache_registry_lock);
  table->next_registered = dnnl_cache_tables;
  dnnl_cache_tables = table;
  dnnl_cache_unlock(&dnnl_cache_registry_lock);
  dnnl_cache_tls_table = table;
  return table;
}

/**
 * @brief Unlink one slot from its bucket chain.
 *
 * @param[in] table  Owning table.
 * @param[in] slot   Slot index to unlink.
 */
static inline void dnnl_cache_unlink(DnnlCacheTable *table, int32_t slot) {
  const uint64_t bucket = dnnl_cache_hash(table->slots[slot]->key_bytes,
                                          table->slots[slot]->key_size) %
                          DNNL_CACHE_CAPACITY;
  int32_t *link = &table->buckets[bucket];
  while (*link != -1 && *link != slot) {
    link = &table->slots[*link]->bucket_next;
  }
  if (*link == slot) {
    *link = table->slots[slot]->bucket_next;
  }
}

/**
 * @brief Evict the least recently used entry of a full table.
 *
 * @param[in] table  Full table.
 */
static inline void dnnl_cache_evict_lru(DnnlCacheTable *table) {
  int32_t victim = -1;
  uint64_t oldest = UINT64_MAX;
  for (size_t i = 0; i < DNNL_CACHE_CAPACITY; ++i) {
    if (table->slots[i] != nullptr && table->slots[i]->last_use < oldest) {
      oldest = table->slots[i]->last_use;
      victim = (int32_t)i;
    }
  }
  dnnl_cache_unlink(table, victim);
  dnnl_cache_destroy_entry(table->slots[victim]);
  table->slots[victim] = nullptr;
  --table->count;
}

/**
 * @brief Get the shared CPU engine, creating it on first use.
 *
 * @param[out] engine_out  Receives the engine.
 *
 * @return @ref novaStatus_t describing the outcome.
 */
novaStatus_t dnnl_cache_engine_get(const void **engine_out) {
  dnnl_engine_t engine =
      atomic_load_explicit(&dnnl_cache_engine, memory_order_acquire);
  if (engine == nullptr) {
    dnnl_cache_lock(&dnnl_cache_engine_lock);
    engine = atomic_load_explicit(&dnnl_cache_engine, memory_order_relaxed);
    dnnl_status_t create_status = dnnl_success;
    if (engine == nullptr) {
      create_status = dnnl_engine_create(&engine, dnnl_cpu, 0);
      dnnl_stream_t stream = nullptr;
      if (create_status == dnnl_success) {
        create_status =
            dnnl_stream_create(&stream, engine, dnnl_stream_default_flags);
      }
      if (create_status == dnnl_success) {
        atomic_store_explicit(&dnnl_cache_stream, stream, memory_order_release);
        atomic_store_explicit(&dnnl_cache_engine, engine, memory_order_release);
      } else {
        if (stream != nullptr) {
          dnnl_stream_destroy(stream);
        }
        if (engine != nullptr) {
          dnnl_engine_destroy(engine);
        }
        engine = nullptr;
      }
    }
    dnnl_cache_unlock(&dnnl_cache_engine_lock);
    if (engine == nullptr) {
      return dnnl_map_status(create_status);
    }
  }
  *engine_out = engine;
  return (novaStatus_t){
      .err = novaSuccess,
      .message = nova_get_error_msg(novaSuccess, nullptr),
  };
}

/**
 * @brief Get the shared execution stream, creating it with the engine.
 *
 * @param[out] stream_out  Receives the stream.
 *
 * @return @ref novaStatus_t describing the outcome.
 */
novaStatus_t dnnl_cache_stream_get(const void **stream_out) {
  const void *engine_handle = nullptr;
  novaStatus_t status = dnnl_cache_engine_get(&engine_handle);
  if (status.err != novaSuccess) {
    return status;
  }
  dnnl_stream_t stream =
      atomic_load_explicit(&dnnl_cache_stream, memory_order_acquire);
  *stream_out = stream;
  return (novaStatus_t){
      .err = novaSuccess,
      .message = nova_get_error_msg(novaSuccess, nullptr),
  };
}

/**
 * @brief Get the entry for a key, creating and caching its value on a miss.
 *
 * @param[in]  key_bytes      Key bytes identifying the value.
 * @param[in]  key_size       Size of @p key_bytes, at least 1.
 * @param[in]  create         Creator for a missing key.
 * @param[in]  destroy        Destructor for the value, or @c nullptr.
 * @param[in]  create_context Opaque context handed to @p create.
 * @param[out] entry_out      Receives the borrowed entry.
 *
 * @return @ref novaStatus_t describing the outcome.
 */
novaStatus_t dnnl_cache_get_or_create(const void *key_bytes, size_t key_size,
                                      DnnlCacheCreateFn create,
                                      DnnlCacheDestroyFn destroy,
                                      void *create_context,
                                      const DnnlCacheEntry **entry_out) {
  *entry_out = nullptr;
  DnnlCacheTable *table = dnnl_cache_tls_table_get();
  if (table == nullptr) {
    return (novaStatus_t){
        .err = novaOutOfMemory,
        .message = nova_get_error_msg(novaOutOfMemory, nullptr),
    };
  }
  const uint64_t generation =
      atomic_load_explicit(&dnnl_cache_generation, memory_order_relaxed);
  if (table->generation != generation) {
    dnnl_cache_clear_table(table);
    table->generation = generation;
  }
  const unsigned char *key = key_bytes;
  const uint64_t bucket = dnnl_cache_hash(key, key_size) % DNNL_CACHE_CAPACITY;
  for (int32_t slot = table->buckets[bucket]; slot != -1;
       slot = table->slots[slot]->bucket_next) {
    DnnlCacheEntry *candidate = table->slots[slot];
    if (candidate->key_size == key_size &&
        memcmp(candidate->key_bytes, key, key_size) == 0) {
      candidate->last_use = ++table->tick;
      *entry_out = candidate;
      return (novaStatus_t){
          .err = novaSuccess,
          .message = nova_get_error_msg(novaSuccess, nullptr),
      };
    }
  }
  void *value = nullptr;
  auto status = create(create_context, &value);
  if (status.err != novaSuccess) {
    return status;
  }
  DnnlCacheEntry *entry = calloc(1, sizeof(*entry));
  unsigned char *key_copy = malloc(key_size);
  if (entry == nullptr || key_copy == nullptr) {
    free(entry);
    free(key_copy);
    if (destroy != nullptr) {
      destroy(value);
    }
    return (novaStatus_t){
        .err = novaOutOfMemory,
        .message = nova_get_error_msg(novaOutOfMemory, nullptr),
    };
  }
  memcpy(key_copy, key, key_size);
  entry->key_bytes = key_copy;
  entry->key_size = key_size;
  entry->value = value;
  entry->destroy = destroy;
  if (table->count == DNNL_CACHE_CAPACITY) {
    dnnl_cache_evict_lru(table);
  }
  int32_t slot = 0;
  while (table->slots[slot] != nullptr) {
    ++slot;
  }
  entry->last_use = ++table->tick;
  entry->bucket_next = table->buckets[bucket];
  table->buckets[bucket] = slot;
  table->slots[slot] = entry;
  ++table->count;
  *entry_out = entry;
  return (novaStatus_t){
      .err = novaSuccess,
      .message = nova_get_error_msg(novaSuccess, nullptr),
  };
}

/**
 * @brief Value stored in a cache entry, as an opaque pointer.
 *
 * @param[in] entry  Cache entry.
 *
 * @return The cached value.
 */
const void *dnnl_cache_entry_value(const DnnlCacheEntry *entry) {
  return entry->value;
}

/// @brief Destroy every cached value in every thread's table.
void dnnl_cache_drain() {
  dnnl_cache_lock(&dnnl_cache_registry_lock);
  const uint64_t generation =
      atomic_fetch_add_explicit(&dnnl_cache_generation, 1,
                                memory_order_relaxed) +
      1;
  for (DnnlCacheTable *table = dnnl_cache_tables; table != nullptr;
       table = table->next_registered) {
    dnnl_cache_clear_table(table);
    table->generation = generation;
  }
  dnnl_cache_unlock(&dnnl_cache_registry_lock);
}

#else

/** @brief Get the shared CPU engine. Unavailable in this build. */
novaStatus_t dnnl_cache_engine_get(const void **engine_out) {
  (void)engine_out;
  return (novaStatus_t){
      .err = novaBackendNotCompiled,
      .message = "oneDNN is not compiled into this build.\n",
  };
}

/** @brief Get the shared execution stream. Unavailable in this build. */
novaStatus_t dnnl_cache_stream_get(const void **stream_out) {
  (void)stream_out;
  return (novaStatus_t){
      .err = novaBackendNotCompiled,
      .message = "oneDNN is not compiled into this build.\n",
  };
}

/** @brief Get the entry for a key, creating it on a miss. Unavailable in this build. */
novaStatus_t dnnl_cache_get_or_create(const void *key_bytes, size_t key_size,
                                      DnnlCacheCreateFn create,
                                      DnnlCacheDestroyFn destroy,
                                      void *create_context,
                                      const DnnlCacheEntry **entry_out) {
  (void)key_bytes;
  (void)key_size;
  (void)create;
  (void)destroy;
  (void)create_context;
  *entry_out = nullptr;
  return (novaStatus_t){
      .err = novaBackendNotCompiled,
      .message = "oneDNN is not compiled into this build.\n",
  };
}

/** @brief Value stored in a cache entry. Unavailable in this build. */
const void *dnnl_cache_entry_value(const DnnlCacheEntry *entry) {
  (void)entry;
  return nullptr;
}

/** @brief Destroy every cached value in every thread's table. */
void dnnl_cache_drain() {}

#endif

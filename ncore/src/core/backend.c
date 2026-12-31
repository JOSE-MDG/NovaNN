/**
 * @file backend.c
 * @brief Definitions of the backend rung registry and operation dispatch.
 *
 * @details
 * One @ref Backend descriptor per @ref BackendTag, indexed by tag in
 * C99 designated-initializer form. The native rungs are always
 * available; each rung carries the probe and drain hook of its own
 * backend.
 *
 * Dispatch keeps one mutable @ref DispatchVariant per @ref OpKind,
 * filled by registration from each operation's translation unit, and
 * a fixed thread-local decision cache from @ref DispatchKey to the
 * selected @ref BackendTag.
 *
 * @see backend.h  Public API declarations.
 */

#include <ncore/core/backend.h>
#include <ncore/core/status.h>
#include <ncore/core/traversal.h>
#include <ncore/headeronly/macros.h>
#include <ncore/tensor.h>

#ifdef NOVA_HAS_DNNL
#include <ncore/native/dnnl/cache.h>
#endif

#ifdef NOVA_HAS_CUDNN
#include <ncore/native/cudnn/cache.h>
#endif

#ifdef NOVA_HAS_MIOPEN
#include <ncore/native/miopen/cache.h>
#endif

/* =========================================================================
 * Backend lifecycle hooks
 * ========================================================================= */

/**
 * @brief Availability probe for rungs not wired into this build.
 *
 * @return @c false always.
 */
static inline bool backend_unavailable() { return false; }

/**
 * @brief Report whether the native CPU rung is compiled in.
 *
 * @return @c true always.
 */
static inline bool backend_natcpu_available() { return true; }

/**
 * @brief Report whether the oneDNN rung is compiled in.
 *
 * @return @c true when the build defined @c NOVA_HAS_DNNL.
 */
static inline bool backend_dnnl_available() {
#ifdef NOVA_HAS_DNNL
  return true;
#else
  return false;
#endif
}

#ifdef NOVA_HAS_DNNL
/**
* @brief Drain the oneDNN rung for one device.
*
* @details
* Empties every thread's primitive cache through @ref dnnl_cache_drain.
* The shared engine stays alive for the process; only cached
* primitives go away, and later calls recreate what they need.
* The ordinal is unused: the cache engine is the process-wide CPU
* singleton, not per-device state.
*
* @param[in] device_id  Device ordinal to drain.
*/
static inline void backend_dnnl_drain(int32_t device_id) {
  (void)device_id;
  dnnl_cache_drain();
}
#endif

/**
 * @brief Report whether the cuDNN rung is compiled in.
 *
 * @return @c true when the build defined @c NOVA_HAS_CUDNN.
 */
static inline bool backend_cudnn_available() {
#ifdef NOVA_HAS_CUDNN
  return true;
#else
  return false;
#endif
}

#ifdef NOVA_HAS_CUDNN
/**
 * @brief Drain the cuDNN rung for one device.
 *
 * @param[in] device_id  Device ordinal to drain.
 */
static inline void backend_cudnn_drain(int32_t device_id) {
  cudnn_cache_drain(device_id);
}
#endif

/**
 * @brief Report whether the MIOpen rung is compiled in.
 *
 * @return @c true when the build defined @c NOVA_HAS_MIOPEN.
 */
static inline bool backend_miopen_available() {
#ifdef NOVA_HAS_MIOPEN
  return true;
#else
  return false;
#endif
}

#ifdef NOVA_HAS_MIOPEN
/**
 * @brief Drain the MIOpen rung for one device.
 *
 * @param[in] device_id  Device ordinal to drain.
 */
static inline void backend_miopen_drain(int32_t device_id) {
  miopen_cache_drain(device_id);
}
#endif

/* =========================================================================
 * Backend capability lookup table
 * ========================================================================= */

/**
 * @var backend_supports_table
 * @brief Operation kinds served by each backend rung.
 *
 * Indexed by @ref BackendTag then @ref OpKind. Entries default to
 * @c false; a new operation kind appends a column and every rung that
 * serves it sets the entry to @c true. Native rungs serve every
 * dispatched kind, the reduction vendors serve @ref kSumOp, and the
 * BLAS rungs serve no currently dispatched kind.
 */
static const bool backend_supports_table[NUM_BACKENDS][kOpKindCount] = {
    [kNatCPU] = {[kSumOp] = true}, [kNatGPU] = {[kSumOp] = true},
    [kDnnl] = {[kSumOp] = true},   [kBLAS] = {[kSumOp] = false},
    [kCuDNN] = {[kSumOp] = true},  [kCuBLAS] = {[kSumOp] = false},
    [kMIOpen] = {[kSumOp] = true}, [kHipBLAS] = {[kSumOp] = false},
};

/* =========================================================================
 * Backend registry
 * ========================================================================= */

/**
 * @var backend_registry
 * @brief One descriptor per rung, indexed by @ref BackendTag.
 *
 * The native rungs carry no probe. Each descriptor points at its
 * operation support row and carries the drain hook of its backend when
 * it owns cached device or host state.
 */
static const Backend backend_registry[NUM_BACKENDS] = {
    [kNatCPU] =
        {
            .tag = kNatCPU,
            .is_available = backend_natcpu_available,
            .supports = backend_supports_table[kNatCPU],
            .drain = nullptr,
            .priority = 20,
        },
    [kNatGPU] =
        {
            .tag = kNatGPU,
            .is_available = nullptr,
            .supports = backend_supports_table[kNatGPU],
            .drain = nullptr,
            .priority = 20,
        },
    [kDnnl] =
        {
            .tag = kDnnl,
            .is_available = backend_dnnl_available,
            .supports = backend_supports_table[kDnnl],
#ifdef NOVA_HAS_DNNL
            .drain = backend_dnnl_drain,
#else
            .drain = nullptr,
#endif
            .priority = 10,
        },
    [kBLAS] =
        {
            .tag = kBLAS,
            .is_available = backend_unavailable,
            .supports = backend_supports_table[kBLAS],
            .drain = nullptr,
            .priority = 10,
        },
    [kCuDNN] =
        {
            .tag = kCuDNN,
            .is_available = backend_cudnn_available,
            .supports = backend_supports_table[kCuDNN],
#ifdef NOVA_HAS_CUDNN
            .drain = backend_cudnn_drain,
#else
            .drain = nullptr,
#endif
            .priority = 10,
        },
    [kCuBLAS] =
        {
            .tag = kCuBLAS,
            .is_available = backend_unavailable,
            .supports = backend_supports_table[kCuBLAS],
            .drain = nullptr,
            .priority = 10,
        },
    [kMIOpen] =
        {
            .tag = kMIOpen,
            .is_available = backend_miopen_available,
            .supports = backend_supports_table[kMIOpen],
#ifdef NOVA_HAS_MIOPEN
            .drain = backend_miopen_drain,
#else
            .drain = nullptr,
#endif
            .priority = 10,
        },
    [kHipBLAS] =
        {
            .tag = kHipBLAS,
            .is_available = backend_unavailable,
            .supports = backend_supports_table[kHipBLAS],
            .drain = nullptr,
            .priority = 10,
        },
};

/* =========================================================================
 * Backend queries
 * ========================================================================= */

/**
 * @brief Return the descriptor of a rung.
 *
 * @details
 * Tags are sequential in @ref BackendTag order, so the registry
 * indexes directly; an out-of-range tag has no descriptor and yields
 * @c nullptr instead of reading past the table.
 *
 * @param[in] tag  Rung to look up.
 *
 * @return The @ref Backend descriptor for @p tag, or @c nullptr when
 *         @p tag is outside @ref BackendTag.
 */
const Backend *backend_get(BackendTag tag) {
  if (tag >= NUM_BACKENDS) {
    return nullptr;
  }
  return &backend_registry[tag];
}

/**
 * @brief Report whether a rung can run in this build.
 *
 * @details
 * The descriptor resolves the tag first: an out-of-range tag never
 * reports available. A @c nullptr probe marks the native rungs, which
 * are always available; a vendor probe reports whether its library is
 * linked and the hardware supports it.
 *
 * @param[in] tag  Rung to query.
 *
 * @return @c true when the rung is available.
 */
bool backend_is_available(BackendTag tag) {
  const Backend *backend = backend_get(tag);
  if (backend == nullptr) {
    return false;
  }
  return backend->is_available == nullptr || backend->is_available();
}

/**
 * @brief Run every rung's teardown hook for one device.
 *
 * @details
 * Each descriptor's @c drain runs once, in registry order, when
 * present. Rungs without device state carry no hook and are skipped.
 *
 * @param[in] device_id  Device ordinal to drain.
 */
void backend_drain_device(int32_t device_id) {
  for (size_t i = 0; i < NUM_BACKENDS; ++i) {
    const Backend *backend = &backend_registry[i];
    if (backend->drain != nullptr) {
      backend->drain(device_id);
    }
  }
}

/**
 * @brief Build the default ladder of an operation kind.
 *
 * @details
 * Collects the rungs that report available and serve @p kind, ordered
 * by ascending @c priority. Per-operation capability beyond the kind
 * (dtypes, layouts, shapes) stays with the caller, which narrows the
 * ladder before selecting.
 *
 * @param[in]  kind      Operation kind.
 * @param[out] out       Receives the ladder.
 * @param[in]  capacity  Slots in @p out, at least @ref NUM_BACKENDS
 *                       for the full ladder.
 *
 * @return Number of rungs written to @p out.
 */
size_t backend_ladder_for(OpKind kind, BackendTag *out, size_t capacity) {
  if ((size_t)kind >= (size_t)kOpKindCount) {
    return 0;
  }
  BackendTag found[NUM_BACKENDS];
  size_t count = 0;
  for (size_t i = 0; i < NUM_BACKENDS; ++i) {
    const Backend *backend = &backend_registry[i];
    if (!backend_is_available(backend->tag) || !backend->supports[kind]) {
      continue;
    }
    found[count++] = backend->tag;
  }
  for (size_t i = 1; i < count; ++i) {
    const BackendTag tag = found[i];
    size_t j = i;
    while (j > 0 && backend_registry[found[j - 1]].priority >
                        backend_registry[tag].priority) {
      found[j] = found[j - 1];
      --j;
    }
    found[j] = tag;
  }
  const size_t written = count < capacity ? count : capacity;
  for (size_t i = 0; i < written; ++i) {
    out[i] = found[i];
  }
  return written;
}

/* =========================================================================
 * Operation dispatch
 * ========================================================================= */

/**
 * @brief Report a dispatch path that has no entry point.
 *
 * @details
 * Shared by every missing-entry outcome of run(): unregistered kind
 * or absent placement impl.
 *
 * @return Status with @c err set to @ref novaNotImplemented.
 */
static inline novaStatus_t dispatch_not_implemented() {
  return (novaStatus_t){
      .err = novaNotImplemented,
      .message = "The operation has no entry point for this dispatch.\n",
  };
}

/**
 * @var dispatch_variants
 * @brief One variant per operation kind, filled by registration.
 */
static DispatchVariant dispatch_variants[kOpKindCount];

/**
 * @brief Register the variant of an operation kind.
 *
 * @details
 * Copies @p variant into the dispatch table slot of @p kind. The
 * functions in the variant receive the operation's opaque parameters
 * at call time; registration itself never calls them. Each kind is
 * registered once, before its first dispatch.
 *
 * @param[in] kind     Operation kind to register.
 * @param[in] variant  Entry points to copy.
 */
void dispatch_register_variant(OpKind kind, const DispatchVariant *variant) {
  if (kind >= kOpKindCount) {
    return;
  }
  dispatch_variants[kind] = *variant;
}

/**
 * @brief Form the dispatch key of an operation call.
 *
 * @details
 * An unregistered kind yields a key holding only the kind; an
 * out-of-range kind is rejected by run() as invalid, an in-range
 * unregistered kind as not implemented.
 *
 * @param[in] kind    Operation kind.
 * @param[in] params  Operation parameters.
 *
 * @return The key built by the registered variant, or a key holding
 *         only @p kind when no variant is registered for it.
 */
DispatchKey dispatch_key_for(OpKind kind, const void *params) {
  if (kind >= kOpKindCount) {
    return (DispatchKey){.kind = kind};
  }
  const DispatchVariant *variant = &dispatch_variants[kind];
  if (variant->key_for == nullptr) {
    return (DispatchKey){.kind = kind};
  }
  return variant->key_for(params);
}

/**
 * @brief Hand a traversal config's parameters to an operation impl.
 *
 * @details
 * The trampoline between @ref TensorTraversalConfig and the typed
 * operation entry points: the impl receives @c cfg->params and casts
 * it to its own parameter type.
 *
 * @param[in] cfg   Built traversal config.
 * @param[in] impl  Operation entry point.
 *
 * @return The status reported by @p impl.
 */
novaStatus_t with_op(const TensorTraversalConfig *cfg, OpImpl impl) {
  return impl(cfg->params);
}

/**
 * @brief Route an operation call by its source operand placement.
 *
 * @details
 * Looks up the variant of @p kind and dispatches on the placement of
 * the operand its @c input_of selects: meta to @c meta_impl, host to
 * @c cpu_dispatch, device to @c gpu_dispatch. An unregistered kind or
 * a missing entry point reports @ref novaNotImplemented; an
 * out-of-range kind reports @ref novaInvalidValue; a source operand
 * resident on none of the three placements reports
 * @ref novaInvalidDevice. Routing needs only the kind; the dispatch
 * key is formed once by the selected dispatch function.
 *
 * @param[in] kind    Operation kind of the call.
 * @param[in] params  Operation parameters.
 *
 * @return The status reported by the routed entry point.
 */
novaStatus_t run(OpKind kind, const void *params) {
  if (kind >= kOpKindCount) {
    return (novaStatus_t){
        .err = novaInvalidValue,
        .message = "The operation kind is out of range.\n",
    };
  }
  const DispatchVariant *variant = &dispatch_variants[kind];
  if (variant->input_of == nullptr) {
    return dispatch_not_implemented();
  }

  auto source = variant->input_of(params);
  if (is_meta(source)) {
    return variant->meta_impl != nullptr ? variant->meta_impl(params)
                                         : dispatch_not_implemented();
  }
  if (in_host(source)) {
    return variant->cpu_dispatch != nullptr ? variant->cpu_dispatch(params)
                                            : dispatch_not_implemented();
  }
  if (in_device(source)) {
    return variant->gpu_dispatch != nullptr ? variant->gpu_dispatch(params)
                                            : dispatch_not_implemented();
  }
  return (novaStatus_t){
      .err = novaInvalidDevice,
      .message = "The source operand is not resident on meta, host, or "
                 "device memory.\n",
  };
}

/**
 * @var dispatch_cache
 * @brief Recent dispatch decisions of this thread.
 */
static thread_local DispatchCacheEntry dispatch_cache[DISPATCH_CACHE_CAPACITY];

/**
 * @brief Hash of a dispatch key.
 *
 * @param[in] key  Key to hash.
 *
 * @return The hash value.
 */
static inline uint64_t dispatch_hash_key(const DispatchKey *key) {
  uint64_t hash = 1469598103934665603ULL;
  hash = dispatch_fold_u64(hash, (uint64_t)key->kind);
  hash = dispatch_fold_u64(hash, key->shape_bucket);
  hash = dispatch_fold_u64(hash, (uint64_t)key->dtype_tag);
  return hash;
}

/**
 * @brief Report whether two dispatch keys are identical.
 *
 * @param[in] a  First key.
 * @param[in] b  Second key.
 *
 * @return @c true when kind, shape bucket, and dtype tag all match.
 */
static inline bool dispatch_same_key(const DispatchKey *a,
                                     const DispatchKey *b) {
  return a->kind == b->kind && a->shape_bucket == b->shape_bucket &&
         a->dtype_tag == b->dtype_tag;
}

/**
 * @brief Look up the rung previously selected for a dispatch key.
 *
 * @details
 * Probes linearly from the key hash; the first empty slot ends the
 * probe, mirroring the store path.
 *
 * @param[in]  key  Dispatch key to probe.
 * @param[out] out  Receives the selected rung on a hit.
 *
 * @return @c true on a hit, @c false on a miss.
 */
bool dispatch_cache_lookup(const DispatchKey *key, BackendTag *out) {
  const uint32_t start =
      (uint32_t)(dispatch_hash_key(key) % DISPATCH_CACHE_CAPACITY);
  for (uint32_t probe = 0; probe < DISPATCH_CACHE_CAPACITY; ++probe) {
    const uint32_t index = (start + probe) % DISPATCH_CACHE_CAPACITY;
    const DispatchCacheEntry *entry = &dispatch_cache[index];
    if (!entry->occupied) {
      return false;
    }
    if (dispatch_same_key(&entry->key, key)) {
      *out = entry->tag;
      return true;
    }
  }
  return false;
}

/**
 * @brief Record the rung selected for a dispatch key.
 *
 * @details
 * The cache is a fixed thread-local table with linear probing; a full
 * table overwrites the probe's start slot, so recent decisions stay
 * reachable. Entries carry no invalidation: a key routes identically
 * for the life of the process.
 *
 * @param[in] key  Dispatch key of the decision.
 * @param[in] tag  Selected rung.
 */
void dispatch_cache_store(const DispatchKey *key, BackendTag tag) {
  const uint32_t start =
      (uint32_t)(dispatch_hash_key(key) % DISPATCH_CACHE_CAPACITY);
  for (uint32_t probe = 0; probe < DISPATCH_CACHE_CAPACITY; ++probe) {
    const uint32_t index = (start + probe) % DISPATCH_CACHE_CAPACITY;
    DispatchCacheEntry *entry = &dispatch_cache[index];
    if (!entry->occupied) {
      entry->occupied = true;
      entry->key = *key;
      entry->tag = tag;
      return;
    }
    if (dispatch_same_key(&entry->key, key)) {
      entry->tag = tag;
      return;
    }
  }
  dispatch_cache[start].key = *key;
  dispatch_cache[start].tag = tag;
}

/**
 * @brief Select the rung for a dispatch key from ordered candidates.
 *
 * @details
 * A cached rung wins while its descriptor still reports available.
 * Otherwise the first available candidate wins and is stored. The
 * last candidate is the fallback and is expected to always report
 * available. Per-operation capability beyond availability stays with
 * the caller, which narrows its candidate list before selecting.
 *
 * @param[in] key        Decision key.
 * @param[in] candidates Rungs in preference order.
 * @param[in] count      Candidate count, at least 1.
 *
 * @return The selected rung.
 */
BackendTag dispatch_select_rung(const DispatchKey *key,
                                const BackendTag candidates[], size_t count) {
  BackendTag tag = kNatCPU;
  if (dispatch_cache_lookup(key, &tag) && backend_is_available(tag)) {
    for (size_t i = 0; i < count; ++i) {
      if (candidates[i] == tag) {
        return tag;
      }
    }
  }
  tag = candidates[count - 1];
  for (size_t i = 0; i < count; ++i) {
    if (backend_is_available(candidates[i])) {
      tag = candidates[i];
      break;
    }
  }
  dispatch_cache_store(key, tag);
  return tag;
}

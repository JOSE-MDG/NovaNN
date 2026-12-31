/**
 * @file backend.h
 * @brief Implementation-rung identity and descriptor for dispatch.
 *
 * Each @ref BackendTag names one implementation rung: the native paths
 * plus the vendor libraries. The rung is the code path that runs an
 * operation, orthogonal to @ref DeviceKind, which detects the GPU
 * runtime present. A @ref Backend is the static descriptor of a rung:
 * whether it is available in this build, which operation kinds it
 * serves, and how to drain the device state it holds.
 *
 * The same header carries operation dispatch. Each operation registers
 * a @ref DispatchVariant under its @ref OpKind, and @ref run() routes
 * the call by the source operand's placement: meta, host, or device.
 * The per-queue dispatch functions select a rung through the
 * @ref dispatch_cache_lookup() decision cache.
 */

#pragma once

#include <stddef.h>
#include <stdint.h>

#include <ncore/core/status.h>
#include <ncore/core/traversal.h>
#include <ncore/ops/ops.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Backend descriptors
 * ========================================================================= */

/**
 * @enum BackendTag
 * @brief Implementation rung of an operation.
 *
 * Backed by a @c uint8_t underlying type and pinned to sequential
 * values so the registry in backend.c indexes them directly.
 */
typedef enum BackendTag : uint8_t {
  kNatCPU,  ///< Portable CPU kernels.
  kNatGPU,  ///< Portable GPU kernels.
  kDnnl,    ///< oneDNN CPU library.
  kBLAS,    ///< OpenBLAS CPU library.
  kCuDNN,   ///< cuDNN library.
  kCuBLAS,  ///< cuBLAS library.
  kMIOpen,  ///< MIOpen library.
  kHipBLAS, ///< HipBLAS library.
} BackendTag;

/**
 * @struct Backend
 * @brief Static descriptor of one @ref BackendTag rung.
 *
 * @c is_available reports whether the rung can run in this build.
 * @c nullptr marks the native rungs, which are always available; a
 * vendor probe reports whether its library is linked and the hardware
 * supports it. @c supports points to the rung's lookup row indexed by
 * @ref OpKind, where @c false marks a kind the rung does not serve.
 * @c drain releases the device state a rung holds before its device
 * pool is destroyed. @c priority orders the rung in a ladder,
 * ascending; the native rungs carry the highest values and run last.
 */
typedef struct Backend {
  BackendTag tag;                   ///< Rung identity.
  bool (*is_available)();           ///< Availability probe.
  const bool *supports;             ///< Operation support row by OpKind.
  void (*drain)(int32_t device_id); ///< Device-state teardown.
  uint8_t priority;                 ///< Ladder position, ascending.
} Backend;

/**
 * @brief Report whether a rung belongs to the CPU queue.
 *
 * @param[in] tag  Rung to classify.
 *
 * @return @c true for the CPU rungs.
 */
static inline bool backend_is_cpu_rung(BackendTag tag) {
  return tag == kNatCPU || tag == kDnnl || tag == kBLAS;
}

/**
 * @brief Report whether a rung belongs to the GPU queue.
 *
 * @param[in] tag  Rung to classify.
 *
 * @return @c true for the GPU rungs.
 */
static inline bool backend_is_gpu_rung(BackendTag tag) {
  return tag == kNatGPU || tag == kCuDNN || tag == kCuBLAS || tag == kMIOpen ||
         tag == kHipBLAS;
}

/**
 * @brief Fold one value into a dispatch hash.
 *
 * @param[in] hash   Running hash.
 * @param[in] value  Value to fold.
 *
 * @return The updated hash.
 */
static inline uint64_t dispatch_fold_u64(uint64_t hash, uint64_t value) {
  return (hash ^ value) * 1099511628211ULL;
}

/**
 * @brief Return the descriptor of a rung.
 *
 * @param[in] tag  Rung to look up.
 *
 * @return The @ref Backend descriptor for @p tag, or @c nullptr when
 *         @p tag is outside @ref BackendTag.
 */
const Backend *backend_get(BackendTag tag);

/**
 * @brief Report whether a rung can run in this build.
 *
 * @param[in] tag  Rung to query.
 *
 * @return @c true when the rung has a descriptor and its probe (if
 *         any) passes; native rungs carry no probe and always pass.
 */
bool backend_is_available(BackendTag tag);

/**
 * @brief Run every rung's teardown hook for one device.
 *
 * @details
 * Each descriptor's @c drain runs once, in registry order, when
 * present. Rungs without device state carry no hook and are skipped.
 * Hooks must run quiescent: no call may be using the state being
 * torn down on any thread.
 *
 * @param[in] device_id  Device ordinal to drain.
 */
void backend_drain_device(int32_t device_id);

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
size_t backend_ladder_for(OpKind kind, BackendTag *out, size_t capacity);

/* =========================================================================
 * Operation dispatch
 * ========================================================================= */

/**
 * @struct DispatchKey
 * @brief Identity of one dispatch decision.
 *
 * Formed by the operation from its parameters: the kind, a fold of
 * the shape facts the selection depends on, and a fold of the operand
 * dtypes. The folds must cover every fact the rung selection depends
 * on. Two parameter sets with the same key route identically.
 */
typedef struct DispatchKey {
  OpKind kind;           ///< Operation kind.
  uint64_t shape_bucket; ///< Fold of shape facts.
  uint32_t dtype_tag;    ///< Fold of operand dtypes.
} DispatchKey;

/**
 * @def DISPATCH_CACHE_CAPACITY
 * @brief Slot count of the thread-local decision cache.
 */
#define DISPATCH_CACHE_CAPACITY 64

/**
 * @struct DispatchCacheEntry
 * @brief One slot of the decision cache.
 */
typedef struct DispatchCacheEntry {
  bool occupied;   ///< Slot holds a decision.
  DispatchKey key; ///< Key of the decision.
  BackendTag tag;  ///< Selected rung.
} DispatchCacheEntry;

/**
 * @typedef OpImpl
 * @brief Operation entry point receiving opaque parameters.
 *
 * @param[in] params  Operation parameters, cast by the implementation.
 *
 * @return @ref novaStatus_t describing the outcome.
 */
typedef novaStatus_t (*OpImpl)(const void *params);

/**
 * @typedef OpKeyFn
 * @brief Forms the @ref DispatchKey of an operation call.
 *
 * @param[in] params  Operation parameters.
 * @return The dispatch key for the call.
 */
typedef DispatchKey (*OpKeyFn)(const void *params);

/**
 * @typedef OpInputFn
 * @brief Returns the source operand a dispatch routes on.
 *
 * @param[in] params  Operation parameters.
 * @return The input operand whose placement selects the branch.
 */
typedef const TensorTraversal *(*OpInputFn)(const void *params);

/**
 * @struct DispatchVariant
 * @brief The per-operation entry points @ref run() routes between.
 *
 * @c key_for forms the dispatch key, @c input_of returns the source
 * operand, and the three impls run per placement: @c meta_impl
 * confirms the call without touching storage, @c cpu_dispatch and
 * @c gpu_dispatch select a @ref BackendTag rung for their queue. A
 * @c nullptr entry means that path is not provided.
 */
typedef struct DispatchVariant {
  OpKeyFn key_for;     ///< Key builder.
  OpInputFn input_of;  ///< Source operand selector.
  OpImpl meta_impl;    ///< Meta placement entry point.
  OpImpl cpu_dispatch; ///< Host placement entry point.
  OpImpl gpu_dispatch; ///< Device placement entry point.
} DispatchVariant;

/**
 * @brief Register the variant of an operation kind.
 *
 * Copies @p variant into the dispatch table slot of @p kind. The
 * functions in the variant receive the operation's opaque parameters
 * at call time; registration itself never calls them. Each kind is
 * registered once, before its first dispatch. An out-of-range
 * @p kind is ignored.
 *
 * @param[in] kind     Operation kind to register.
 * @param[in] variant  Entry points to copy.
 */
void dispatch_register_variant(OpKind kind, const DispatchVariant *variant);

/**
 * @brief Form the dispatch key of an operation call.
 *
 * @param[in] kind    Operation kind.
 * @param[in] params  Operation parameters.
 * @return The key built by the registered variant, or a key holding
 *         only @p kind when no variant is registered for it.
 */
DispatchKey dispatch_key_for(OpKind kind, const void *params);

/**
 * @brief Hand a traversal config's parameters to an operation impl.
 *
 * The trampoline between @ref TensorTraversalConfig and the typed
 * operation entry points: the impl receives @c cfg->params and casts
 * it to its own parameter type.
 *
 * @param[in] cfg   Built traversal config.
 * @param[in] impl  Operation entry point.
 * @return The status reported by @p impl.
 */
novaStatus_t with_op(const TensorTraversalConfig *cfg, OpImpl impl);

/**
 * @brief Route an operation call by its source operand placement.
 *
 * Looks up the variant of @p kind and dispatches on the placement of
 * the operand its @c input_of selects: meta to @c meta_impl, host to
 * @c cpu_dispatch, device to @c gpu_dispatch. An unregistered kind or
 * a missing entry point reports @ref novaNotImplemented; an
 * out-of-range kind reports @ref novaInvalidValue; a source operand
 * resident on none of the three placements reports
 * @ref novaInvalidDevice.
 *
 * Routing needs only the operation kind; the dispatch key is formed
 * once by the selected dispatch function for the decision cache.
 *
 * @param[in] kind    Operation kind of the call.
 * @param[in] params  Operation parameters.
 * @return The status reported by the routed entry point.
 */
novaStatus_t run(OpKind kind, const void *params);

/**
 * @brief Look up the rung previously selected for a dispatch key.
 *
 * @param[in]  key  Dispatch key to probe.
 * @param[out] out  Receives the selected rung on a hit.
 * @return @c true on a hit, @c false on a miss.
 */
bool dispatch_cache_lookup(const DispatchKey *key, BackendTag *out);

/**
 * @brief Record the rung selected for a dispatch key.
 *
 * The cache is a fixed thread-local table with linear probing; a full
 * table overwrites the probe's start slot, so recent decisions stay
 * reachable. Entries carry no invalidation: a key routes identically
 * for the life of the process.
 *
 * @param[in] key  Dispatch key of the decision.
 * @param[in] tag  Selected rung.
 */
void dispatch_cache_store(const DispatchKey *key, BackendTag tag);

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
                                const BackendTag candidates[], size_t count);

#ifdef __cplusplus
}
#endif

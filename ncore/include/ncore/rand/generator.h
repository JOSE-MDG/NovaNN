/**
 * @file generator.h
 * @brief Generator handle and bulk fill facade over engine state.
 *
 * @details
 * A @ref Generator_ names one reproducible stream.
 */

#pragma once

#include <stddef.h>
#include <stdint.h>

#include <ncore/core/device.h>
#include <ncore/core/status.h>
#include <ncore/headeronly/macros.h>
#include <ncore/rand/philox.h>
#include <ncore/rand/xoshiro256.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @enum RngEngine
 * @brief Engine backing a handle.
 */
typedef enum : uint8_t {
  Philox4x32, ///< Counter blocks, GPU-capable. Offset counts emitted values.
  Xoshiro256, ///< Sequential recurrence, host only. Offset counts values.
} RngEngine;

/**
 * @def RAND_LANE_CACHE_CAP
 * @brief Lanes a fill may park in the handle cache between fills.
 *
 * @details
 * Philox parks at most three mask lanes of its last block; Xoshiro
 * parks at most one sample half.
 */
#define RAND_LANE_CACHE_CAP 3U

/**
 * @struct Generator_
 * @brief Caller-owned handle naming one reproducible stream.
 *
 * @details
 * The handle is plain value state with no allocation: copying it forks
 * the stream at the current position. User handles carry no lock and
 * must not be mutated concurrently without external synchronization;
 * process defaults serialize through their own static mutexes.
 */
typedef struct {
  uint64_t seed;        ///< Run seed selecting the key material.
  uint64_t subsequence; ///< Stream index within the seed.
  uint64_t offset;      ///< Values emitted so far; Philox counts blocks in ctr.
  Device_ device;       ///< Placement the stream fills.
  RngEngine engine;     ///< Engine backing this handle.
  union {
    PhiloxState philox;   ///< Live state when @c engine is Philox4x32.
    XoshiroState xoshiro; ///< Live state when @c engine is Xoshiro256.
  } state;                ///< Active union member selected by @c engine.
  uint32_t lane_cache[RAND_LANE_CACHE_CAP]; ///< Parked raw lanes in draw order.
  uint32_t lane_count; ///< Active parked lanes in @c lane_cache (0 to cap).
} Generator_;

/**
 * @brief Initialize a handle from seed and subsequence.
 *
 * @details
 * Xoshiro reaches a subsequence by walking one jump from a fresh
 * state per unit, so initialization costs O(subsequence) time; worker
 * indices should stay small, or prefer Philox4x32 whose subsequence
 * lands directly in the key. Impossible engine/device pairs are
 * rejected before the handle is touched. An explicit GPU ordinal is
 * accepted without probing; the GPU sentinel resolves through the
 * calling thread's current device.
 *
 * @param[out] gen         Destination handle. Must not be nullptr.
 * @param[in]  engine      Engine backing the handle.
 * @param[in]  device      Placement the handle fills.
 * @param[in]  seed        Seed value. Zero is valid.
 * @param[in]  subsequence Stream index. Worker @c w uses @c w.
 *
 * @return Status with @c err set to @c novaSuccess on success,
 *         @c novaInvalidPointer when @p gen is nullptr,
 *         @c novaInvalidValue for an unknown engine or Xoshiro on
 *         device, @c novaInvalidDevice for an unknown placement,
 *         @c novaInvalidDeviceId for an invalid ordinal, or
 *         @c novaDeviceNotAvailable when the sentinel has no current GPU.
 */
novaStatus_t generator_init(Generator_ *gen, RngEngine engine, Device_ device,
                            uint64_t seed, uint64_t subsequence);

/**
 * @brief Fill with 64-bit values, advancing the handle.
 *
 * @details
 * Consecutive fills never repeat. Philox packs lane pairs little
 * end first. GPU placements fill device memory through the native
 * bridge. Offset advances only on success. Zero demand succeeds
 * without touching state or validating the engine.
 *
 * @param[in,out] gen  Handle, advanced in place. Must not be nullptr.
 * @param[out]    out  Caller-owned buffer. Must not be nullptr when
 *                     @p n is nonzero.
 * @param[in]     n    Values to emit.
 *
 * @return Status with @c err set to @c novaSuccess on success,
 *         @c novaInvalidPointer on null arguments,
 *         @c novaInvalidValue for xoshiro on device, or the bridge
 *         status for GPU placements.
 *
 * @pre @p gen is exclusively owned by the caller for the call.
 */
novaStatus_t generator_fill_u64(Generator_ *gen, uint64_t *out, size_t n);

/**
 * @brief Fill with 32-bit values, advancing the handle.
 *
 * @details
 * The xoshiro path emits the upper half first, where the scrambler
 * is strongest. Philox emits blocks in lane order. GPU placements
 * fill device memory through the native bridge. Offset advances
 * only on success. Zero demand succeeds without touching state or
 * validating the engine.
 *
 * @param[in,out] gen  Handle, advanced in place. Must not be nullptr.
 * @param[out]    out  Caller-owned buffer. Must not be nullptr when
 *                     @p n is nonzero.
 * @param[in]     n    Values to emit.
 *
 * @return Status with @c err set to @c novaSuccess on success,
 *         @c novaInvalidPointer on null arguments,
 *         @c novaInvalidValue for xoshiro on device, or the bridge
 *         status for GPU placements.
 *
 * @pre @p gen is exclusively owned by the caller for the call.
 */
novaStatus_t generator_fill_u32(Generator_ *gen, uint32_t *out, size_t n);

/**
 * @struct GeneratorGpuFillPlan
 * @brief State transition of one GPU fill split into prepare and commit.
 *
 * @details
 * Prepare reads the handle without mutating it and fixes the parked
 * lanes, fresh demand, counter block count and lanes to park from the
 * last generated block. Commit applies that transition only after the
 * caller's transfer and kernel launch succeeds.
 */
typedef struct {
  size_t n;        ///< Total output values requested by the fill.
  size_t take;     ///< Parked output units consumed (u32 lanes or u64 pair).
  size_t fresh;    ///< Output values produced by the kernel.
  uint64_t blocks; ///< Philox blocks consumed by the kernel.
  uint32_t key[2]; ///< Stream key copied from the handle.
  uint32_t base_ctr[4];   ///< Counter at the start of the kernel fill.
  uint32_t last_block[4]; ///< Lanes of the last generated block.
  uint32_t leftover;      ///< Lanes to park from @c last_block.
  uint32_t park_start;    ///< First lane of @c last_block to park.
} GeneratorGpuFillPlan;

/**
 * @brief Plan a 32-bit-sourced GPU fill without mutating @p gen.
 *
 * @details
 * Consumes up to all parked lanes first, then covers the remaining
 * demand with whole four-lane Philox blocks. The last block is evaluated
 * on the host so its unused lanes can be parked by the commit step.
 *
 * @param[in]  gen  GPU handle to inspect.
 * @param[in]  n    Total values requested.
 * @param[out] plan Receives the planned transition.
 *
 * @pre @p gen uses Philox4x32 on a GPU placement.
 */
void generator_gpu_plan_u32(const Generator_ *gen, size_t n,
                            GeneratorGpuFillPlan *plan);

/**
 * @brief Plan a 64-bit-sourced GPU fill without mutating @p gen.
 *
 * @details
 * A complete parked lane pair supplies one value; an odd trailing lane
 * stays parked and does not join the fresh blocks. Each fresh block
 * contributes two packed 64-bit values and a partial block parks its
 * second pair.
 *
 * @param[in]  gen  GPU handle to inspect.
 * @param[in]  n    Total values requested.
 * @param[out] plan Receives the planned transition.
 *
 * @pre @p gen uses Philox4x32 on a GPU placement.
 */
void generator_gpu_plan_u64(const Generator_ *gen, size_t n,
                            GeneratorGpuFillPlan *plan);

/**
 * @brief Apply a planned 32-bit-sourced GPU fill transition.
 *
 * @details
 * Drops consumed parked lanes, parks leftovers from the final block,
 * advances the counter by the planned block count and adds @c n to the
 * offset.
 *
 * @param[in,out] gen  Handle to advance.
 * @param[in]     plan Plan produced by @ref generator_gpu_plan_u32().
 */
void generator_gpu_commit_u32(Generator_ *gen,
                              const GeneratorGpuFillPlan *plan);

/**
 * @brief Apply a planned 64-bit-sourced GPU fill transition.
 *
 * @details
 * Drops a consumed parked pair, parks the leftover pair from an odd
 * fresh block, advances the counter and adds @c n to the offset.
 *
 * @param[in,out] gen  Handle to advance.
 * @param[in]     plan Plan produced by @ref generator_gpu_plan_u64().
 */
void generator_gpu_commit_u64(Generator_ *gen,
                              const GeneratorGpuFillPlan *plan);

/**
 * @brief Copy the engine state and offset out of a handle.
 *
 * @details
 * The snapshot serializes live state plus the emitted offset: five
 * entries for Xoshiro256 (state then offset), seven for Philox4x32
 * (counter, key, then offset). @p n_snapshot travels both ways: pass
 * the buffer's capacity in; on success it holds the entries written,
 * and for an undersized buffer nothing is written, the call fails
 * with @c novaInvalidValue and it holds the required count. Parked
 * lanes of a mid-block fill do not travel: a restored handle resumes
 * on the next block boundary, so a snapshot taken mid-block cannot
 * reproduce its in-flight lanes.
 *
 * @param[in]     gen         Source handle. Must not be nullptr.
 * @param[out]    snapshot    Destination for the serialized state. Must
 *                            not be nullptr and hold @c *n_snapshot
 *                            entries.
 * @param[in,out] n_snapshot  Capacity in, entries written or required
 *                            out. Must not be nullptr.
 *
 * @return Status with @c err set to @c novaSuccess on success,
 *         @c novaInvalidPointer on null arguments, or
 *         @c novaInvalidValue when the buffer is undersized.
 */
novaStatus_t generator_get_state(const Generator_ *gen, uint64_t *snapshot,
                                 size_t *n_snapshot);

/**
 * @brief Restore the engine state and offset of a handle.
 *
 * @details
 * Passing the snapshot back reproduces the stream only when the
 * snapshot was taken at a block boundary: five entries for
 * Xoshiro256 (state then offset), seven for Philox4x32 (counter,
 * key, then offset). Philox counter and key entries beyond the 32-bit
 * range are rejected instead of silently truncated. A restore lands
 * on a block boundary: mid-block parked lanes do not travel, so they
 * are dropped and the next fill continues from the restored counter.
 * Failure leaves prior state untouched.
 *
 * @param[in,out] gen         Destination handle. Must not be nullptr.
 * @param[in]     snapshot    Serialized state to restore. Must not be
 *                            nullptr.
 * @param[in]     n_snapshot  5 for Xoshiro256 or 7 for Philox4x32,
 *                            matching @p gen engine.
 *
 * @return Status with @c err set to @c novaSuccess on success,
 *         @c novaInvalidPointer on null arguments, or
 *         @c novaInvalidValue on wrong size or out-of-range Philox
 *         entries (also for all-zero xoshiro state).
 */
novaStatus_t generator_set_state(Generator_ *gen, const uint64_t *snapshot,
                                 size_t n_snapshot);

/**
 * @brief Duplicate a handle including its live state.
 *
 * @param[in]  src  Source handle. Must not be nullptr.
 * @param[out] dst  Destination handle. Must not be nullptr.
 *
 * @return Status with @c err set to @c novaSuccess on success or
 *         @c novaInvalidPointer on null arguments.
 */
novaStatus_t generator_clone(const Generator_ *src, Generator_ *dst);

/**
 * @brief Copy the default handle for a device.
 *
 * @details
 * The copy is a frozen snapshot: filling it advances the copy, never
 * the underlying default. Two copies of the default therefore draw
 * identical values, and successive fills through @ref default_fill_u32()
 * or @ref default_fill_u64() are the way to consume the shared stream.
 * Each GPU ordinal owns a separate default. A GPU sentinel resolves to
 * the calling thread's current device before selecting that default.
 *
 * @param[in]  device Placement selecting which default to copy.
 * @param[out] gen    Destination handle. Must not be nullptr.
 *
 * @return Status with @c err set to @c novaSuccess on success,
 *         @c novaInvalidPointer when @p gen is nullptr, or a placement
 *         error when the requested GPU sentinel cannot be resolved.
 */
novaStatus_t default_generator(Device_ device, Generator_ *gen);

/**
 * @struct DefaultGeneratorLease
 * @brief Exclusive hold on a process default across a multi-step fill.
 *
 * @details
 * A fill that draws in several calls cannot use
 * @ref default_fill_u32() per call without letting another thread
 * interleave. The lease keeps the default mutex for the whole fill.
 */
typedef struct {
  Generator_ *gen; ///< Live default while held, null otherwise.
  Device_ device;  ///< Placement the lease covers.
} DefaultGeneratorLease;

/**
 * @brief Take a process default for a device and hold its mutex.
 *
 * @details
 * The lease carries a pointer to the live default, so the caller draws
 * from it directly and releases the lease once the whole fill is done.
 * The lease records the concrete GPU ordinal selected at acquisition.
 * A lease covers one fill: nested leases on the same device deadlock
 * under the non-recursive POSIX mutex and nest silently under the
 * recursive Windows one, so neither is supported.
 *
 * @param[in]  device Placement whose default is taken.
 * @param[out] lease  Destination lease. Must not be nullptr.
 *
 * @return Status with @c err set to @c novaSuccess on success,
 *         @c novaInvalidPointer when @p lease is nullptr, or
 *         @c novaInvalidDevice for a placement without a default, or
 *         a placement error when a GPU sentinel cannot be resolved.
 */
novaStatus_t default_generator_lease(Device_ device,
                                     DefaultGeneratorLease *lease);

/**
 * @brief Release a lease and unlock the default it covers.
 *
 * @param[in,out] lease  Lease to release. A null @c gen is a no-op.
 *
 * @return Status with @c err set to @c novaSuccess on success or
 *         @c novaInvalidPointer when @p lease is nullptr.
 */
novaStatus_t default_generator_return(DefaultGeneratorLease *lease);

/**
 * @brief Position a copy of a handle at a value offset of its stream.
 *
 * @details
 * Filling the copy yields exactly the values the source would emit
 * from @p offset on, so contiguous offsets reproduce a serial fill bit
 * for bit. Parked lanes travel: an offset inside the cached tail keeps
 * the remaining lanes in the copy.
 *
 * @param[in]  gen     Source handle. Must not be nullptr and must fill
 *                     the CPU.
 * @param[in]  offset  Values to skip. Counts 32-bit values for
 *                     @ref generator_u32_stream_at() and 64-bit values
 *                     for @ref generator_u64_stream_at().
 * @param[out] cursor  Copy positioned at @p offset. Must not be
 *                     nullptr.
 *
 * @return Status with @c err set to @c novaSuccess on success,
 *         @c novaInvalidPointer on null arguments, or
 *         @c novaInvalidDevice for a handle that does not fill the CPU.
 */
novaStatus_t generator_u32_stream_at(const Generator_ *gen, size_t offset,
                                     Generator_ *cursor);

/**
 * @copydetails generator_u32_stream_at()
 */
novaStatus_t generator_u64_stream_at(const Generator_ *gen, size_t offset,
                                     Generator_ *cursor);

/**
 * @brief Seed the CPU and GPU defaults together.
 *
 * @details
 * Reseeds the CPU default and every per-ordinal GPU default. This only
 * updates generator state and does not require a GPU to be present.
 *
 * @param[in] seed Seed value. Zero is valid.
 *
 * @return Status with @c err set to @c novaSuccess on success.
 */
novaStatus_t manual_seed(uint64_t seed);

/**
 * @brief Fill @p out with 32-bit draws flowing through the process
 *        default.
 *
 * @details
 * Runs a full fill on the live default for @p device under its mutex,
 * so the shared state advances across calls and repeated calls hand
 * out fresh values. Prefer @c subsequence via @ref generator_init()
 * when a private stream is needed; this entry point is the shared
 * one.
 *
 * @param[in]  device Placement of @p out. A GPU sentinel resolves to
 *                    the calling thread's current device.
 * @param[out] out    Destination values. Must not be nullptr when
 *                    @p n is greater than zero.
 * @param[in]  n      Values to draw. Zero draws nothing.
 *
 * @return Status with @c err set to @c novaSuccess on success,
 *         @c novaInvalidDevice for other placements, or the fill
 *         error.
 */
novaStatus_t default_fill_u32(Device_ device, uint32_t *out, size_t n);

/**
 * @brief Fill @p out with 64-bit draws flowing through the process
 *        default.
 *
 * @copydetails default_fill_u32()
 *
 * @param[in]  device Placement of @p out (kDeviceCPU or kDeviceGPU).
 * @param[out] out    Destination values. Must not be nullptr when
 *                    @p n is greater than zero.
 * @param[in]  n      Values to draw. Zero draws nothing.
 *
 * @return Status with @c err set to @c novaSuccess on success,
 *         @c novaInvalidDevice for other placements, or the fill
 *         error.
 */
novaStatus_t default_fill_u64(Device_ device, uint64_t *out, size_t n);

#ifdef __cplusplus
}
#endif

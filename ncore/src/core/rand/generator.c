/**
 * @file generator.c
 * @brief Generator handle lifecycle, bulk fills, and process defaults.
 *
 * @details
 * Locking follows one rule: a single lock covers a whole fill or init,
 * never a single sample. User handles carry no lock and are not
 * thread-safe when shared, the two process defaults serialize through
 * their own static mutexes. Each GPU ordinal owns a default stream and
 * mutex. Device fills run in device memory through the native bridge.
 * The host only derives the base block and advances the offset on success.
 */

#include <stddef.h>
#include <stdint.h>

#include <ncore/core/device.h>
#include <ncore/core/status.h>
#include <ncore/headeronly/macros.h>
#include <ncore/headeronly/mtx.h>
#include <ncore/native/kernels/random/rng.h>
#include <ncore/rand/generator.h>
#include <ncore/rand/philox.h>
#include <ncore/rand/xoshiro256.h>
#include <ncore/threading/threads.h>

#ifdef NOVA_OPENMP
#include <ncore/threading/parallel.h>
#endif

/// @brief Lanes produced by one Philox4x32 block.
#define RAND_PHILOX_LANES 4
/// @brief 32-bit values emitted per Philox block.
#define RAND_U32_PER_BLOCK 4
/// @brief 64-bit values emitted per Philox block.
#define RAND_U64_PER_BLOCK 2
/// @brief Bit width of one raw lane and Xoshiro sample half.
#define RAND_LANE_BITS 32
/// @brief Snapshot entries for Xoshiro256: four state words plus offset.
#define RAND_XOSHIRO256_SNAPSHOT 5
/// @brief Snapshot entries for Philox4x32: counter, key, then offset.
#define RAND_PHILOX_SNAPSHOT 7

#ifdef __linux__
/// @brief Cross-thread once guard for default-stream initialization.
static once_flag defaults_once = {};
#elifdef _WIN64
/// @brief Cross-thread once guard for default-stream initialization.
static INIT_ONCE defaults_once = INIT_ONCE_STATIC_INIT;
#endif

/// @brief Mutex protecting the CPU default stream.
static MTX_T cpu_default_mtx;
/// @brief Per-GPU-ordinal mutexes protecting the default streams.
static MTX_T gpu_default_mtx[NCORE_COMPILE_TIME_MAX_GPUS];
/// @brief Process default stream for CPU fills.
static Generator_ cpu_default = {};
/// @brief Per-GPU-ordinal process default streams.
static Generator_ gpu_defaults[NCORE_COMPILE_TIME_MAX_GPUS] = {};

#ifdef __linux__
/**
 * @brief Initialize process defaults and their mutexes.
 *
 * @details
 * The CPU default uses Xoshiro256 and every GPU ordinal starts a fresh
 * Philox4x32 stream at seed zero. The once guard ensures mutexes exist
 * before any default can be leased.
 */
static void init_defaults() {
  (void)mtx_init(&cpu_default_mtx, mtx_plain);
  (void)generator_init(&cpu_default, Xoshiro256, kDeviceCPU, 0, 0);
  for (int32_t id = 0; id < NCORE_COMPILE_TIME_MAX_GPUS; ++id) {
    (void)mtx_init(&gpu_default_mtx[id], mtx_plain);
    const Device_ device = {
        .tag = DeviceGPU,
        .id = id,
        .repr = nullptr,
    };
    (void)generator_init(&gpu_defaults[id], Philox4x32, device, 0, 0);
  }
}
#elifdef _WIN64
/**
 * @brief Initialize process defaults and their critical sections.
 *
 * @details
 * Windows one-shot variant of the default setup. It returns @c TRUE so
 * @c InitOnceExecuteOnce publishes completion to waiting threads.
 */
static BOOL CALLBACK init_defaults(PINIT_ONCE once, PVOID param, PVOID *ctx) {
  (void)once;
  (void)param;
  (void)ctx;
  InitializeCriticalSection(&cpu_default_mtx);
  (void)generator_init(&cpu_default, Xoshiro256, kDeviceCPU, 0, 0);
  for (int32_t id = 0; id < NCORE_COMPILE_TIME_MAX_GPUS; ++id) {
    InitializeCriticalSection(&gpu_default_mtx[id]);
    const Device_ device = {
        .tag = DeviceGPU,
        .id = id,
        .repr = nullptr,
    };
    (void)generator_init(&gpu_defaults[id], Philox4x32, device, 0, 0);
  }
  return TRUE;
}
#endif

/**
 * @brief Run process default initialization once across all threads.
 */
static void ensure_defaults() {
#ifdef __linux__
  call_once(&defaults_once, init_defaults);
#elifdef _WIN64
  InitOnceExecuteOnce(&defaults_once, init_defaults, nullptr, nullptr);
#endif
}

/**
 * @brief Append @p count lanes starting at @p first to the handle cache.
 *
 * @details
 * Lanes are kept in stream order after any lanes already parked. The
 * caller guarantees the active count stays within
 * @c RAND_LANE_CACHE_CAP; slots past the new count are left untouched.
 *
 * @param[in,out] gen   Handle receiving the lanes.
 * @param[in]     lanes Four Philox lanes of the block.
 * @param[in]     first First lane index to park.
 * @param[in]     count Number of lanes to park.
 *
 * @pre @p first + @p count does not exceed four.
 * @pre @p gen has room for @p count more parked lanes.
 */
static inline void lane_cache_put(Generator_ *gen, const uint32_t lanes[4],
                                  uint32_t first, uint32_t count) {
  for (uint32_t lane = first; lane < first + count; ++lane) {
    gen->lane_cache[gen->lane_count++] = lanes[lane];
  }
}

/**
 * @brief Drop @p count emitted lanes from the front of the cache.
 *
 * @details
 * Remaining active lanes shift down in order. Inactive slots past the
 * new count retain their previous bytes; consumers always gate on
 * @c lane_count.
 *
 * @param[in,out] gen   Handle whose cache is consumed.
 * @param[in]     count Number of leading lanes to remove.
 *
 * @pre @p count does not exceed @c gen->lane_count.
 */
static inline void lane_cache_drop(Generator_ *gen, uint32_t count) {
  gen->lane_count -= count;
  for (uint32_t lane = 0; lane < gen->lane_count; ++lane) {
    gen->lane_cache[lane] = gen->lane_cache[count + lane];
  }
}

/**
 * @brief Plan a 32-bit-sourced GPU fill without mutating @p gen.
 *
 * @details
 * Consumes up to all parked lanes first, then covers the remaining
 * demand with whole four-lane Philox blocks. The last block is evaluated
 * on the host so unused lanes can be parked by the commit step.
 *
 * @param[in]  gen  GPU handle to inspect.
 * @param[in]  n    Total values requested.
 * @param[out] plan Receives the planned transition.
 *
 * @pre @p gen uses Philox4x32 on a GPU placement.
 */
void generator_gpu_plan_u32(const Generator_ *gen, size_t n,
                            GeneratorGpuFillPlan *plan) {
  *plan = (GeneratorGpuFillPlan){};
  plan->n = n;
  plan->key[0] = gen->state.philox.key[0];
  plan->key[1] = gen->state.philox.key[1];
  plan->base_ctr[0] = gen->state.philox.ctr[0];
  plan->base_ctr[1] = gen->state.philox.ctr[1];
  plan->base_ctr[2] = gen->state.philox.ctr[2];
  plan->base_ctr[3] = gen->state.philox.ctr[3];
  if (n == 0U) {
    return;
  }
  const size_t take = n < (size_t)gen->lane_count ? n : (size_t)gen->lane_count;
  const size_t fresh = n - take;
  plan->take = take;
  plan->fresh = fresh;
  if (fresh == 0U) {
    return;
  }
  const uint64_t blocks =
      (fresh + (RAND_U32_PER_BLOCK - 1U)) / RAND_U32_PER_BLOCK;
  plan->blocks = blocks;
  uint32_t last_ctr[4] = {};
  philox_ctr_add(gen->state.philox.ctr, blocks - 1U, last_ctr);
  philox4x32_10(last_ctr, plan->key, plan->last_block);
  plan->leftover = (uint32_t)((RAND_U32_PER_BLOCK * blocks) - fresh);
  plan->park_start = (uint32_t)(fresh % RAND_U32_PER_BLOCK);
}

/**
 * @brief Plan a 64-bit-sourced GPU fill without mutating @p gen.
 *
 * @details
 * A complete parked pair supplies one value; an odd trailing lane stays
 * parked and does not join fresh blocks. Each fresh block contributes
 * two packed 64-bit values, and a partial block parks its second pair.
 *
 * @param[in]  gen  GPU handle to inspect.
 * @param[in]  n    Total values requested.
 * @param[out] plan Receives the planned transition.
 *
 * @pre @p gen uses Philox4x32 on a GPU placement.
 */
void generator_gpu_plan_u64(const Generator_ *gen, size_t n,
                            GeneratorGpuFillPlan *plan) {
  *plan = (GeneratorGpuFillPlan){};
  plan->n = n;
  plan->key[0] = gen->state.philox.key[0];
  plan->key[1] = gen->state.philox.key[1];
  plan->base_ctr[0] = gen->state.philox.ctr[0];
  plan->base_ctr[1] = gen->state.philox.ctr[1];
  plan->base_ctr[2] = gen->state.philox.ctr[2];
  plan->base_ctr[3] = gen->state.philox.ctr[3];
  if (n == 0U) {
    return;
  }
  const size_t take = gen->lane_count >= 2U ? 1U : 0U;
  const size_t fresh = n - take;
  plan->take = take;
  plan->fresh = fresh;
  if (fresh == 0U) {
    return;
  }
  const uint64_t blocks =
      (fresh + (RAND_U64_PER_BLOCK - 1U)) / RAND_U64_PER_BLOCK;
  plan->blocks = blocks;
  uint32_t last_ctr[4] = {};
  philox_ctr_add(gen->state.philox.ctr, blocks - 1U, last_ctr);
  philox4x32_10(last_ctr, plan->key, plan->last_block);
  plan->leftover = (uint32_t)((RAND_PHILOX_LANES * blocks) - (2U * fresh));
  plan->park_start = 2U;
}

/**
 * @brief Apply a planned 32-bit-sourced GPU fill transition.
 *
 * @details
 * Drops consumed parked lanes, parks leftovers from the final block,
 * advances the counter by the planned block count and adds @c n to the
 * handle offset.
 *
 * @param[in,out] gen  Handle to advance.
 * @param[in]     plan Plan produced by @ref generator_gpu_plan_u32().
 */
void generator_gpu_commit_u32(Generator_ *gen,
                              const GeneratorGpuFillPlan *plan) {
  if (plan->take > 0U) {
    lane_cache_drop(gen, (uint32_t)plan->take);
  }
  if (plan->leftover > 0U) {
    lane_cache_put(gen, plan->last_block, plan->park_start, plan->leftover);
  }
  if (plan->blocks > 0U) {
    uint32_t next[4] = {};
    philox_ctr_add(gen->state.philox.ctr, plan->blocks, next);
    for (size_t c = 0; c < 4U; ++c) {
      gen->state.philox.ctr[c] = next[c];
    }
  }
  gen->offset += plan->n;
}

/**
 * @brief Apply a planned 64-bit-sourced GPU fill transition.
 *
 * @details
 * Drops a consumed parked pair, parks the leftover pair from an odd
 * fresh block, advances the counter and adds @c n to the handle offset.
 *
 * @param[in,out] gen  Handle to advance.
 * @param[in]     plan Plan produced by @ref generator_gpu_plan_u64().
 */
void generator_gpu_commit_u64(Generator_ *gen,
                              const GeneratorGpuFillPlan *plan) {
  if (plan->take > 0U) {
    lane_cache_drop(gen, 2U);
  }
  if (plan->leftover > 0U) {
    lane_cache_put(gen, plan->last_block, 2U, plan->leftover);
  }
  if (plan->blocks > 0U) {
    uint32_t next[4] = {};
    philox_ctr_add(gen->state.philox.ctr, plan->blocks, next);
    for (size_t c = 0; c < 4U; ++c) {
      gen->state.philox.ctr[c] = next[c];
    }
  }
  gen->offset += plan->n;
}

/**
 * @brief Build the module standard success status.
 *
 * @return Status with @c err set to @c novaSuccess and the shared
 *         success message.
 */
static inline novaStatus_t ok() {
  return (novaStatus_t){
      .err = novaSuccess,
      .message = nova_get_error_msg(novaSuccess, nullptr),
  };
}

/**
 * @brief Shared fill preflight: handle, destination, demand, placement.
 *
 * @details
 * Returns @c false with @p st set whenever the fill must stop without
 * running: a null handle, a null destination under a live demand (the
 * message text belongs to the caller, which knows its value width),
 * an empty demand (success travels in @p st so callers forward it and
 * skip state validation, matching the documented zero-demand
 * behavior), or a placement without a fill path. Passing checks leave
 * @p st untouched.
 *
 * @param[in]  gen      Handle; must not be nullptr for a live demand.
 * @param[in]  out      Destination; must not be nullptr when n > 0.
 * @param[in]  n        Demand values.
 * @param[in]  no_room  Message reported for a null destination.
 * @param[out] st       Status forwarded when returning @c false.
 *
 * @return @c true when validation passed and the fill may run, @c false
 *         when @p st already carries the result to return.
 */
static inline bool fill_demand_ok(Generator_ *gen, const void *out, size_t n,
                                  const char *no_room, novaStatus_t *st) {
  if (gen == nullptr) {
    *st = (novaStatus_t){
        .err = novaInvalidPointer,
        .message = "Fills need a live generator. Got null.\n",
    };
    return false;
  }
  if (out == nullptr && n > 0) {
    *st = (novaStatus_t){
        .err = novaInvalidPointer,
        .message = no_room,
    };
    return false;
  }
  if (n == 0) {
    *st = ok();
    return false;
  }
  if (!device_tag_equal(gen->device, kDeviceCPU) &&
      !device_tag_equal(gen->device, kDeviceGPU)) {
    *st = (novaStatus_t){
        .err = novaInvalidDevice,
        .message = "Unknown placement for a fill. Fills use cpu or gpu "
                   "memory.\n",
    };
    return false;
  }
  if (device_tag_equal(gen->device, kDeviceGPU) &&
      (gen->device.id < 0 || gen->device.id >= NCORE_COMPILE_TIME_MAX_GPUS)) {
    *st = (novaStatus_t){
        .err = novaInvalidDeviceId,
        .message = "A GPU generator must name a concrete ordinal within the "
                   "executable limit.\n",
    };
    return false;
  }
  return true;
}

/**
 * @brief Resolve a generator placement to a concrete device value.
 *
 * @details
 * CPU ids normalize to zero. A GPU sentinel of -1 resolves through the
 * calling thread's current device; an explicit GPU ordinal is kept if it
 * fits the executable device limit. No runtime probe is performed for an
 * explicit ordinal.
 *
 * @param[in,out] device Placement to normalize. Must not be nullptr.
 *
 * @return @c novaSuccess when valid, @c novaInvalidDevice for an unknown
 *         placement, @c novaInvalidDeviceId for a bad ordinal,
 *         @c novaDeviceNotAvailable when the GPU sentinel has no current
 *         device, or @c novaInvalidPointer when @p device is nullptr.
 */
static inline novaStatus_t resolve_generator_device(Device_ *device) {
  if (device == nullptr) {
    return (novaStatus_t){
        .err = novaInvalidPointer,
        .message = "Resolving a generator placement needs a live value.\n",
    };
  }
  if (device_tag_equal(*device, kDeviceCPU)) {
    device->id = 0;
    return ok();
  }
  if (!device_tag_equal(*device, kDeviceGPU)) {
    return (novaStatus_t){
        .err = novaInvalidDevice,
        .message = "Unknown placement for a generator handle. Use cpu or "
                   "gpu.\n",
    };
  }
  if (device->id < -1) {
    return (novaStatus_t){
        .err = novaInvalidDeviceId,
        .message = "Only -1 is a valid GPU device sentinel.\n",
    };
  }
  if (device->id == -1) {
    device->id = get_device_id();
    if (device->id < 0) {
      return (novaStatus_t){
          .err = novaDeviceNotAvailable,
          .message = "The current GPU ordinal could not be resolved.\n",
      };
    }
  }
  if (device->id >= NCORE_COMPILE_TIME_MAX_GPUS) {
    return (novaStatus_t){
        .err = novaInvalidDeviceId,
        .message = "The generator ordinal exceeds the executable limit.\n",
    };
  }
  return ok();
}

/**
 * @brief Initialize a handle from seed and subsequence.
 *
 * @details
 * Xoshiro walks one jump per subsequence unit from a fresh state, so
 * initialization costs O(subsequence) time; prefer Philox4x32 when many
 * workers need distinct streams because its subsequence lands directly
 * in the key. Impossible engine/device pairs are rejected before the
 * destination is touched.
 *
 * @param[out] gen         Destination handle. Must not be nullptr.
 * @param[in]  engine      Engine backing the handle.
 * @param[in]  device      Placement the handle fills.
 * @param[in]  seed        Seed value. Zero is valid.
 * @param[in]  subsequence Stream index; worker @c w uses @c w.
 *
 * @return Status with @c err set to @c novaSuccess on success, or
 *         @c novaInvalidPointer, @c novaInvalidValue, @c novaInvalidDevice,
 *         @c novaInvalidDeviceId, or @c novaDeviceNotAvailable.
 */
novaStatus_t generator_init(Generator_ *gen, RngEngine engine, Device_ device,
                            uint64_t seed, uint64_t subsequence) {
  if (gen == nullptr) {
    return (novaStatus_t){
        .err = novaInvalidPointer,
        .message = "Initialization needs a live Generator_. Got null.\n",
    };
  }
  if (engine != Philox4x32 && engine != Xoshiro256) {
    return (novaStatus_t){
        .err = novaInvalidValue,
        .message = "Unknown engine. Use Philox4x32 or Xoshiro256.\n",
    };
  }
  if (engine == Xoshiro256 && device_tag_equal(device, kDeviceGPU)) {
    return (novaStatus_t){
        .err = novaInvalidValue,
        .message = "Xoshiro owns no device fill path. Philox4x32 backs "
                   "GPU streams.\n",
    };
  }
  if (!device_tag_equal(device, kDeviceCPU) &&
      !device_tag_equal(device, kDeviceGPU)) {
    return (novaStatus_t){
        .err = novaInvalidDevice,
        .message = "Unknown placement for a generator handle. Use "
                   "cpu or gpu.\n",
    };
  }

  auto resolved = resolve_generator_device(&device);
  if (resolved.err != novaSuccess) {
    return resolved;
  }

  Generator_ tmp = {};
  tmp.seed = seed;
  tmp.subsequence = subsequence;
  tmp.device = device;
  tmp.engine = engine;
  if (engine == Xoshiro256) {
    auto init = xoshiro256_init(&tmp.state.xoshiro, seed);
    if (init.err != novaSuccess) {
      return init;
    }
    for (uint64_t w = 0; w < subsequence; ++w) {
      xoshiro256_jump(&tmp.state.xoshiro);
    }
  } else {
    auto init = philox_init(&tmp.state.philox, seed, subsequence);
    if (init.err != novaSuccess) {
      return init;
    }
  }
  *gen = tmp;
  return ok();
}

/**
 * @brief Fill with 64-bit values, advancing the handle.
 *
 * @details
 * Philox packs lane pairs little end first. GPU placements fill device
 * memory through the native bridge and stage a parked pair when one
 * exists. Consecutive fills never repeat and offset advances only on
 * success; zero demand succeeds without touching state or validating the
 * engine.
 *
 * @param[in,out] gen Handle, advanced in place. Must not be nullptr.
 * @param[out]    out Caller-owned buffer. Must not be nullptr when
 *                    @p n is nonzero.
 * @param[in]     n   Values to emit.
 *
 * @return Status with @c err set to @c novaSuccess on success,
 *         @c novaInvalidPointer on null arguments, @c novaInvalidValue
 *         for Xoshiro on a device, or the bridge status for GPU work.
 *
 * @pre @p gen is exclusively owned by the caller for the call.
 */
novaStatus_t generator_fill_u64(Generator_ *gen, uint64_t *out, size_t n) {
  novaStatus_t st = {};
  if (!fill_demand_ok(
          gen, out, n,
          "Nowhere to write 64-bit values. Provide storage for n values.\n",
          &st)) {
    return st;
  }
  if (device_tag_equal(gen->device, kDeviceGPU)) {
    if (gen->engine != Philox4x32) {
      return (novaStatus_t){
          .err = novaInvalidValue,
          .message = "Xoshiro cannot run on device. Use Philox4x32 for GPU "
                     "streams.\n",
      };
    }
    GeneratorGpuFillPlan plan = {};
    generator_gpu_plan_u64(gen, n, &plan);
    uint64_t pair = 0;
    if (plan.take > 0U) {
      pair =
          (uint64_t)gen->lane_cache[0] | ((uint64_t)gen->lane_cache[1] << 32);
    }
    if (plan.take > 0U) {
      auto staged = transfer_to(kDeviceCPU, gen->device, &pair, out,
                                sizeof(uint64_t), false);
      if (staged.err != novaSuccess) {
        return staged;
      }
    }
    if (plan.fresh > 0U) {
      auto launched = launchRngFillU64Kernel(
          plan.key, plan.base_ctr, out + plan.take, plan.fresh, gen->device.id);
      if (launched.err != novaSuccess) {
        return launched;
      }
    }
    generator_gpu_commit_u64(gen, &plan);
    return ok();
  }
  if (gen->engine == Xoshiro256) {
    for (size_t i = 0; i < n; ++i) {
      out[i] = xoshiro256_next(&gen->state.xoshiro);
    }
    gen->offset += n;
    return ok();
  }
  {
    size_t i = 0;
    while (gen->lane_count >= 2U && i < n) {
      out[i++] =
          (uint64_t)gen->lane_cache[0] | ((uint64_t)gen->lane_cache[1] << 32);
      lane_cache_drop(gen, 2U);
    }
    const uint32_t key[2] = {
        gen->state.philox.key[0],
        gen->state.philox.key[1],
    };
    const uint32_t ctr0[4] = {
        gen->state.philox.ctr[0],
        gen->state.philox.ctr[1],
        gen->state.philox.ctr[2],
        gen->state.philox.ctr[3],
    };
    const size_t fresh = n - i;
    const size_t full = fresh / RAND_U64_PER_BLOCK;
    const size_t tail = fresh % RAND_U64_PER_BLOCK;
#ifdef NOVA_OPENMP
    const uint32 threads = get_num_threads_from(ParallelComputeGroup, &st);
    if (st.err != novaSuccess) {
      return st;
    }
    const RngWork work = {
        .lanes = fresh,
        .cost_per_elem = 4U,
        .valid = true,
    };
    const ParallelDecision decision = decide_rng(&work, threads);
#pragma omp parallel for num_threads(decision.num_threads)                     \
    schedule(static) if (decision.go)
#endif
    for (size_t b = 0; b < full; ++b) {
      uint32_t local[4] = {};
      philox_ctr_add(ctr0, b, local);
      uint32_t block[4] = {};
      philox4x32_10(local, key, block);
      uint64_t *const block_out = out + i + (b * RAND_U64_PER_BLOCK);
      block_out[0] = (uint64_t)block[0] | ((uint64_t)block[1] << 32);
      block_out[1] = (uint64_t)block[2] | ((uint64_t)block[3] << 32);
    }
    i += full * RAND_U64_PER_BLOCK;
    if (tail > 0U) {
      uint32_t local[4] = {};
      philox_ctr_add(ctr0, full, local);
      uint32_t block[4] = {};
      philox4x32_10(local, key, block);
      out[i++] = (uint64_t)block[0] | ((uint64_t)block[1] << 32);
      lane_cache_put(gen, block, 2U, 2U);
    }
    philox_ctr_add(ctr0, full + (tail > 0U ? 1U : 0U), gen->state.philox.ctr);
  }
  gen->offset += n;
  return ok();
}

/**
 * @brief Fill with 32-bit values, advancing the handle.
 *
 * @details
 * Xoshiro emits the upper half of a 64-bit sample first where its
 * scrambler is strongest. Philox emits blocks in lane order. GPU
 * placements fill device memory through the native bridge. Offset
 * advances only on success; zero demand succeeds without touching state
 * or validating the engine.
 *
 * @param[in,out] gen Handle, advanced in place. Must not be nullptr.
 * @param[out]    out Caller-owned buffer. Must not be nullptr when
 *                    @p n is nonzero.
 * @param[in]     n   Values to emit.
 *
 * @return Status with @c err set to @c novaSuccess on success,
 *         @c novaInvalidPointer on null arguments, @c novaInvalidValue
 *         for Xoshiro on a device, or the bridge status for GPU work.
 *
 * @pre @p gen is exclusively owned by the caller for the call.
 */
novaStatus_t generator_fill_u32(Generator_ *gen, uint32_t *out, size_t n) {
  novaStatus_t st = {};
  if (!fill_demand_ok(
          gen, out, n,
          "Nowhere to write 32-bit values. Provide storage for n values.\n",
          &st)) {
    return st;
  }
  if (device_tag_equal(gen->device, kDeviceGPU)) {
    if (gen->engine != Philox4x32) {
      return (novaStatus_t){
          .err = novaInvalidValue,
          .message = "Xoshiro cannot run on device. Use Philox4x32 for GPU "
                     "streams.\n",
      };
    }
    GeneratorGpuFillPlan plan = {};
    generator_gpu_plan_u32(gen, n, &plan);
    if (plan.take > 0U) {
      auto staged = transfer_to(kDeviceCPU, gen->device, gen->lane_cache, out,
                                plan.take * sizeof(uint32_t), false);
      if (staged.err != novaSuccess) {
        return staged;
      }
    }
    if (plan.fresh > 0U) {
      auto launched = launchRngFillU32Kernel(
          plan.key, plan.base_ctr, out + plan.take, plan.fresh, gen->device.id);
      if (launched.err != novaSuccess) {
        return launched;
      }
    }
    generator_gpu_commit_u32(gen, &plan);
    return ok();
  }
  if (gen->engine == Xoshiro256) {
    size_t i = 0;
    if (gen->lane_count > 0U) {
      out[i++] = gen->lane_cache[0];
      lane_cache_drop(gen, 1U);
    }
    const size_t pairs = (n - i) / 2U;
    for (size_t p = 0; p < pairs; ++p) {
      const uint64_t sample = xoshiro256_next(&gen->state.xoshiro);
      out[i++] = (uint32_t)(sample >> RAND_LANE_BITS);
      out[i++] = (uint32_t)sample;
    }
    if (i < n) {
      const uint64_t sample = xoshiro256_next(&gen->state.xoshiro);
      out[i++] = (uint32_t)(sample >> RAND_LANE_BITS);
      gen->lane_cache[gen->lane_count++] = (uint32_t)sample;
    }
    gen->offset += n;
    return ok();
  }
  {
    size_t i = 0;
    while (gen->lane_count > 0U && i < n) {
      out[i++] = gen->lane_cache[0];
      lane_cache_drop(gen, 1U);
    }
    const uint32_t key[2] = {
        gen->state.philox.key[0],
        gen->state.philox.key[1],
    };
    const uint32_t ctr0[4] = {
        gen->state.philox.ctr[0],
        gen->state.philox.ctr[1],
        gen->state.philox.ctr[2],
        gen->state.philox.ctr[3],
    };
    const size_t fresh = n - i;
    const size_t full = fresh / RAND_U32_PER_BLOCK;
    const size_t tail = fresh % RAND_U32_PER_BLOCK;
#ifdef NOVA_OPENMP
    const uint32 threads = get_num_threads_from(ParallelComputeGroup, &st);
    if (st.err != novaSuccess) {
      return st;
    }
    const RngWork work = {
        .lanes = fresh,
        .cost_per_elem = 2U,
        .valid = true,
    };
    const ParallelDecision decision = decide_rng(&work, threads);
#pragma omp parallel for num_threads(decision.num_threads)                     \
    schedule(static) if (decision.go)
#endif
    for (size_t b = 0; b < full; ++b) {
      uint32_t local[4] = {};
      philox_ctr_add(ctr0, b, local);
      uint32_t block[4] = {};
      philox4x32_10(local, key, block);
      uint32_t *const block_out = out + i + (b * RAND_U32_PER_BLOCK);
      for (size_t l = 0; l < RAND_U32_PER_BLOCK; ++l) {
        block_out[l] = block[l];
      }
    }
    i += full * RAND_U32_PER_BLOCK;
    if (tail > 0U) {
      uint32_t local[4] = {};
      philox_ctr_add(ctr0, full, local);
      uint32_t block[4] = {};
      philox4x32_10(local, key, block);
      for (size_t l = 0; l < tail; ++l) {
        out[i++] = block[l];
      }
      lane_cache_put(gen, block, (uint32_t)tail,
                     (uint32_t)(RAND_PHILOX_LANES - tail));
    }
    philox_ctr_add(ctr0, full + (tail > 0U ? 1U : 0U), gen->state.philox.ctr);
  }
  gen->offset += n;
  return ok();
}

/**
 * @brief Validates the shared preconditions of the stream cursor calls.
 *
 * @param[in]  gen     Source handle.
 * @param[in]  cursor  Destination cursor.
 * @param[in]  offset  Values to skip.
 * @param[out] end     Source offset plus @p offset.
 *
 * @return @c novaSuccess when the call may proceed; otherwise the
 *         rejection status.
 */
static inline novaStatus_t stream_at_prepare(const Generator_ *gen,
                                             const Generator_ *cursor,
                                             size_t offset, uint64_t *end) {
  if (gen == nullptr || cursor == nullptr) {
    return (novaStatus_t){
        .err = novaInvalidPointer,
        .message = "Stream positioning needs a live source and a cursor. Got "
                   "null.\n",
    };
  }
  if (!device_tag_equal(gen->device, kDeviceCPU)) {
    return (novaStatus_t){
        .err = novaInvalidDevice,
        .message = "Stream positioning only splits CPU fills.\n",
    };
  }
  const uint64_t skip = offset;
  if (skip > UINT64_MAX - gen->offset) {
    return (novaStatus_t){
        .err = novaInvalidValue,
        .message = "The offset overflows the emitted-value counter.\n",
    };
  }
  *end = gen->offset + skip;
  return ok();
}

/**
 * @brief Position a copy of a handle at a 32-bit value offset.
 *
 * @details
 * Filling the copy yields exactly the values the source would emit from
 * @p offset on, so contiguous offsets reproduce a serial fill bit for
 * bit. Parked lanes travel: an offset inside the cached tail keeps the
 * remaining lanes in the copy.
 *
 * @param[in]  gen    Source handle. Must not be nullptr and must fill
 *                    the CPU.
 * @param[in]  offset 32-bit values to skip.
 * @param[out] cursor Copy positioned at @p offset. Must not be nullptr.
 *
 * @return Status with @c err set to @c novaSuccess on success,
 *         @c novaInvalidPointer on null arguments,
 *         @c novaInvalidDevice for a non-CPU handle, or
 *         @c novaInvalidValue on offset overflow.
 */
novaStatus_t generator_u32_stream_at(const Generator_ *gen, size_t offset,
                                     Generator_ *cursor) {
  uint64_t end = 0;
  auto ready = stream_at_prepare(gen, cursor, offset, &end);
  if (ready.err != novaSuccess) {
    return ready;
  }
  const size_t take = gen->engine == Xoshiro256
                          ? (gen->lane_count > 0U ? 1U : 0U)
                          : (size_t)gen->lane_count;
  *cursor = *gen;
  cursor->offset = end;
  if (offset < take) {
    lane_cache_drop(cursor, (uint32_t)offset);
    return ok();
  }

  const size_t fresh = offset - take;
  cursor->lane_count = 0U;
  if (gen->engine == Xoshiro256) {
    const uint64_t calls = fresh / 2U;
    auto jumped = xoshiro256_jump_to(&cursor->state.xoshiro, calls);
    if (jumped.err != novaSuccess) {
      return jumped;
    }
    if ((fresh % 2U) != 0U) {
      const uint64_t sample = xoshiro256_next(&cursor->state.xoshiro);
      cursor->lane_cache[0] = (uint32_t)sample;
      cursor->lane_count = 1U;
    }
    return ok();
  }

  const uint64_t block = fresh / RAND_U32_PER_BLOCK;
  const uint32_t lane = (uint32_t)(fresh % RAND_U32_PER_BLOCK);
  if (block > 0U) {
    uint32_t next[4] = {};
    philox_ctr_add(gen->state.philox.ctr, block, next);
    for (size_t i = 0; i < 4U; ++i) {
      cursor->state.philox.ctr[i] = next[i];
    }
  }
  if (lane > 0U) {
    uint32_t block_out[4] = {};
    philox4x32_10(cursor->state.philox.ctr, cursor->state.philox.key,
                  block_out);
    for (uint32_t i = lane; i < RAND_U32_PER_BLOCK; ++i) {
      cursor->lane_cache[i - lane] = block_out[i];
    }
    cursor->lane_count = RAND_U32_PER_BLOCK - lane;
    uint32_t next[4] = {};
    philox_ctr_add(cursor->state.philox.ctr, 1U, next);
    for (size_t i = 0; i < 4U; ++i) {
      cursor->state.philox.ctr[i] = next[i];
    }
  }
  return ok();
}

/**
 * @brief Position a copy of a handle at a 64-bit value offset.
 *
 * @details
 * Mirrors @ref generator_u32_stream_at() for 64-bit values. For Philox,
 * only a whole parked pair can be consumed; an odd trailing lane
 * survives and a fresh partial block parks behind it. Xoshiro ignores a
 * single parked 32-bit half because its 64-bit fill advances whole
 * samples.
 *
 * @param[in]  gen    Source handle. Must not be nullptr and must fill
 *                    the CPU.
 * @param[in]  offset 64-bit values to skip.
 * @param[out] cursor Copy positioned at @p offset. Must not be nullptr.
 *
 * @return Status with @c err set to @c novaSuccess on success, or the
 *         rejection status from the shared cursor preflight.
 */
novaStatus_t generator_u64_stream_at(const Generator_ *gen, size_t offset,
                                     Generator_ *cursor) {
  uint64_t end = 0;
  auto ready = stream_at_prepare(gen, cursor, offset, &end);
  if (ready.err != novaSuccess) {
    return ready;
  }
  *cursor = *gen;
  cursor->offset = end;
  if (gen->engine == Xoshiro256) {
    /* A 64-bit fill ignores and keeps a single parked 32-bit lane. */
    const uint64_t calls = offset;
    return xoshiro256_jump_to(&cursor->state.xoshiro, calls);
  }
  if (offset == 0U) {
    return ok();
  }

  /* Only a whole parked pair can be consumed by a 64-bit fill; an odd
     trailing lane survives, and a fresh tail parks behind it. */
  const size_t pairs = gen->lane_count >= 2U ? 1U : 0U;
  if (pairs > 0U) {
    lane_cache_drop(cursor, 2U);
  }
  const size_t fresh = offset - pairs;
  const uint64_t block = fresh / RAND_U64_PER_BLOCK;
  const size_t lane = fresh % RAND_U64_PER_BLOCK;
  if (block > 0U) {
    uint32_t next[4] = {};
    philox_ctr_add(gen->state.philox.ctr, block, next);
    for (size_t i = 0; i < 4U; ++i) {
      cursor->state.philox.ctr[i] = next[i];
    }
  }
  if (lane != 0U) {
    uint32_t block_out[4] = {};
    philox4x32_10(cursor->state.philox.ctr, cursor->state.philox.key,
                  block_out);
    lane_cache_put(cursor, block_out, 2U, 2U);
    uint32_t next[4] = {};
    philox_ctr_add(cursor->state.philox.ctr, 1U, next);
    for (size_t i = 0; i < 4U; ++i) {
      cursor->state.philox.ctr[i] = next[i];
    }
  }
  return ok();
}

/**
 * @brief Copy the engine state and offset out of a handle.
 *
 * @details
 * The snapshot serializes live state plus the emitted offset: five
 * entries for Xoshiro256 (state then offset), seven for Philox4x32
 * (counter, key, then offset). @p n_snapshot travels both ways: pass
 * the capacity in; on success it holds the entries written, and for an
 * undersized buffer nothing is written and it holds the required count.
 * Parked lanes of a mid-block fill do not travel; a restored handle
 * resumes on the next block boundary.
 *
 * @param[in]     gen        Source handle. Must not be nullptr.
 * @param[out]    snapshot   Destination for the serialized state.
 * @param[in,out] n_snapshot Capacity in, entries written or required out.
 *
 * @return Status with @c err set to @c novaSuccess on success,
 *         @c novaInvalidPointer on null arguments, or @c novaInvalidValue
 *         when the buffer is undersized.
 */
novaStatus_t generator_get_state(const Generator_ *gen, uint64_t *snapshot,
                                 size_t *n_snapshot) {
  if (gen == nullptr || snapshot == nullptr || n_snapshot == nullptr) {
    return (novaStatus_t){
        .err = novaInvalidPointer,
        .message = "Snapshotting needs a live handle, snapshot storage and a "
                   "count slot. Got null.\n",
    };
  }
  const size_t need = gen->engine == Xoshiro256 ? RAND_XOSHIRO256_SNAPSHOT
                                                : RAND_PHILOX_SNAPSHOT;
  if (*n_snapshot < need) {
    *n_snapshot = need;
    return (novaStatus_t){
        .err = novaInvalidValue,
        .message = "Snapshot storage too small for this engine. Pass a "
                   "buffer of the reported count.\n",
    };
  }
  if (gen->engine == Xoshiro256) {
    auto copy = xoshiro256_get_state(&gen->state.xoshiro, snapshot);
    if (copy.err != novaSuccess) {
      return copy;
    }
    snapshot[RAND_XOSHIRO256_SNAPSHOT - 1U] = gen->offset;
    *n_snapshot = RAND_XOSHIRO256_SNAPSHOT;
  } else {
    uint32_t ctr[4] = {};
    uint32_t key[2] = {};
    auto copy = philox_get_state(&gen->state.philox, ctr, key);
    if (copy.err != novaSuccess) {
      return copy;
    }
    snapshot[0] = ctr[0];
    snapshot[1] = ctr[1];
    snapshot[2] = ctr[2];
    snapshot[3] = ctr[3];
    snapshot[4] = key[0];
    snapshot[5] = key[1];
    snapshot[6] = gen->offset;
    *n_snapshot = RAND_PHILOX_SNAPSHOT;
  }
  return ok();
}

/**
 * @brief Restore the engine state and offset of a handle.
 *
 * @details
 * Passing the snapshot back reproduces the stream only when the snapshot
 * was taken at a block boundary: five entries for Xoshiro256 (state then
 * offset), seven for Philox4x32 (counter, key, then offset). Philox
 * counter and key entries beyond the 32-bit range are rejected instead
 * of silently truncated. Restore drops parked lanes and resumes from the
 * restored counter; failure leaves prior state untouched.
 *
 * @param[in,out] gen        Destination handle. Must not be nullptr.
 * @param[in]     snapshot   Serialized state to restore.
 * @param[in]     n_snapshot 5 for Xoshiro256 or 7 for Philox4x32.
 *
 * @return Status with @c err set to @c novaSuccess on success,
 *         @c novaInvalidPointer on null arguments, or @c novaInvalidValue
 *         on wrong size, out-of-range Philox entries, or all-zero state.
 */
novaStatus_t generator_set_state(Generator_ *gen, const uint64_t *snapshot,
                                 size_t n_snapshot) {
  if (gen == nullptr || snapshot == nullptr) {
    return (novaStatus_t){
        .err = novaInvalidPointer,
        .message = "Restoring needs a live handle with a serialized state. "
                   "Got null.\n",
    };
  }
  if (gen->engine == Xoshiro256) {
    if (n_snapshot != RAND_XOSHIRO256_SNAPSHOT) {
      return (novaStatus_t){
          .err = novaInvalidValue,
          .message = "Wrong snapshot size for Xoshiro256. Pass the 5 entries "
                     "holding state then offset.\n",
      };
    }
    auto restored = xoshiro256_set_state(&gen->state.xoshiro, snapshot);
    if (restored.err != novaSuccess) {
      return restored;
    }
    gen->lane_count = 0U;
    gen->offset = snapshot[4];
    return ok();
  }
  if (n_snapshot != RAND_PHILOX_SNAPSHOT) {
    return (novaStatus_t){
        .err = novaInvalidValue,
        .message = "Wrong snapshot size for Philox4x32. Pass the 7 entries "
                   "holding counter, key, then offset.\n",
    };
  }
  for (size_t entry = 0; entry < 6U; ++entry) {
    if (snapshot[entry] > 0xFFFFFFFFULL) {
      return (novaStatus_t){
          .err = novaInvalidValue,
          .message = "A counter or key entry lies outside the 32-bit range "
                     "Philox carries. Use values up to 0xFFFFFFFF.\n",
      };
    }
  }
  const uint32_t ctr[4] = {
      (uint32_t)snapshot[0],
      (uint32_t)snapshot[1],
      (uint32_t)snapshot[2],
      (uint32_t)snapshot[3],
  };
  const uint32_t key[2] = {(uint32_t)snapshot[4], (uint32_t)snapshot[5]};
  auto restored = philox_set_state(&gen->state.philox, ctr, key);
  if (restored.err != novaSuccess) {
    return restored;
  }
  gen->lane_count = 0U;
  gen->offset = snapshot[6];
  return ok();
}

/**
 * @brief Duplicate a handle including its live state.
 *
 * @details
 * The copy owns the same stream position and parked lanes as @p src and
 * advances independently afterward. Parked lane slots are copied in full
 * so identical operation histories remain bit-for-bit reproducible.
 *
 * @param[in]  src Source handle. Must not be nullptr.
 * @param[out] dst Destination handle. Must not be nullptr.
 *
 * @return Status with @c err set to @c novaSuccess on success or
 *         @c novaInvalidPointer on null arguments.
 */
novaStatus_t generator_clone(const Generator_ *src, Generator_ *dst) {
  if (src == nullptr || dst == nullptr) {
    return (novaStatus_t){
        .err = novaInvalidPointer,
        .message = "Cloning needs two live handles; got null, pass valid "
                   "source and destination.\n",
    };
  }
  dst->seed = src->seed;
  dst->subsequence = src->subsequence;
  dst->offset = src->offset;
  dst->device = src->device;
  dst->engine = src->engine;
  if (src->engine == Xoshiro256) {
    dst->state.xoshiro = src->state.xoshiro;
  } else {
    dst->state.philox = src->state.philox;
  }
  dst->lane_count = src->lane_count;
  for (size_t lane = 0; lane < RAND_LANE_CACHE_CAP; ++lane) {
    dst->lane_cache[lane] = src->lane_cache[lane];
  }
  return ok();
}

/**
 * @brief Copy the process default handle for a placement.
 *
 * @details
 * The copy is a frozen snapshot: filling it advances the copy, never the
 * underlying default. Each GPU ordinal owns a separate default, and a
 * GPU sentinel resolves to the calling thread's current device before
 * selecting that default.
 *
 * @param[in]  device Placement selecting which default to copy.
 * @param[out] gen    Destination handle. Must not be nullptr.
 *
 * @return Status with @c err set to @c novaSuccess on success,
 *         @c novaInvalidPointer when @p gen is nullptr, or a placement
 *         error when the requested GPU sentinel cannot be resolved.
 */
novaStatus_t default_generator(Device_ device, Generator_ *gen) {
  if (gen == nullptr) {
    return (novaStatus_t){
        .err = novaInvalidPointer,
        .message = "Copying the default needs a live handle. Got null.\n",
    };
  }
  auto resolved = resolve_generator_device(&device);
  if (resolved.err != novaSuccess) {
    return resolved;
  }
  ensure_defaults();
  if (device_tag_equal(device, kDeviceGPU)) {
    MTX_LOCK(&gpu_default_mtx[device.id]);
    *gen = gpu_defaults[device.id];
    MTX_UNLOCK(&gpu_default_mtx[device.id]);
  } else {
    MTX_LOCK(&cpu_default_mtx);
    *gen = cpu_default;
    MTX_UNLOCK(&cpu_default_mtx);
  }
  return ok();
}

/**
 * @brief Take a process default for a placement and hold its mutex.
 *
 * @details
 * The lease carries a pointer to the live default, so the caller draws
 * through the full fill before releasing it. The recorded device holds
 * the concrete GPU ordinal selected at acquisition. Nested leases on the
 * same placement are unsupported: they deadlock with the non-recursive
 * POSIX mutex and nest silently on the recursive Windows one.
 *
 * @param[in]  device Placement whose default is taken.
 * @param[out] lease  Destination lease. Must not be nullptr.
 *
 * @return Status with @c err set to @c novaSuccess on success,
 *         @c novaInvalidPointer when @p lease is nullptr,
 *         @c novaInvalidDevice for a placement without a default, or a
 *         placement error when a GPU sentinel cannot be resolved.
 */
novaStatus_t default_generator_lease(Device_ device,
                                     DefaultGeneratorLease *lease) {
  if (lease == nullptr) {
    return (novaStatus_t){
        .err = novaInvalidPointer,
        .message = "Leasing a default needs a live lease slot. Got null.\n",
    };
  }
  auto resolved = resolve_generator_device(&device);
  if (resolved.err != novaSuccess) {
    return resolved;
  }
  ensure_defaults();
  lease->device = device;
  if (device_tag_equal(device, kDeviceCPU)) {
    MTX_LOCK(&cpu_default_mtx);
    lease->gen = &cpu_default;
  } else {
    MTX_LOCK(&gpu_default_mtx[device.id]);
    lease->gen = &gpu_defaults[device.id];
  }
  return ok();
}

/**
 * @brief Release a lease and unlock the default it covers.
 *
 * @details
 * A null @c lease->gen makes the call a no-op, which permits cleanup
 * paths to release unconditionally. The device tag must match CPU or a
 * valid GPU ordinal; otherwise the lease is cleared without unlocking
 * and an error is reported.
 *
 * @param[in,out] lease Lease to release. Must not be nullptr.
 *
 * @return Status with @c err set to @c novaSuccess on success,
 *         @c novaInvalidPointer when @p lease is nullptr, or
 *         @c novaInvalidDevice for a malformed lease placement.
 */
novaStatus_t default_generator_return(DefaultGeneratorLease *lease) {
  if (lease == nullptr) {
    return (novaStatus_t){
        .err = novaInvalidPointer,
        .message = "Returning a default needs a live lease. Got null.\n",
    };
  }
  if (lease->gen == nullptr) {
    return ok();
  }
  if (device_tag_equal(lease->device, kDeviceCPU)) {
    MTX_UNLOCK(&cpu_default_mtx);
  } else if (device_tag_equal(lease->device, kDeviceGPU) &&
             lease->device.id >= 0 &&
             lease->device.id < NCORE_COMPILE_TIME_MAX_GPUS) {
    MTX_UNLOCK(&gpu_default_mtx[lease->device.id]);
  } else {
    lease->gen = nullptr;
    return (novaStatus_t){
        .err = novaInvalidDevice,
        .message = "A lease can only cover cpu or gpu.\n",
    };
  }
  lease->gen = nullptr;
  return ok();
}

/**
 * @brief Seed the CPU and GPU defaults together.
 *
 * @details
 * Reseeds the CPU default and every per-ordinal GPU default under all
 * default mutexes so no concurrent default fill observes a partial
 * reseed. State is built before locking and the call does not require
 * a GPU to be present.
 *
 * @param[in] seed Seed value. Zero is valid.
 *
 * @return Status with @c err set to @c novaSuccess on success, or the
 *         initialization status if a default handle could not be built.
 */
novaStatus_t manual_seed(uint64_t seed) {
  Generator_ next_cpu = {};
  Generator_ next_gpu[NCORE_COMPILE_TIME_MAX_GPUS] = {};
  auto cpu = generator_init(&next_cpu, Xoshiro256, kDeviceCPU, seed, 0);
  if (cpu.err != novaSuccess) {
    return cpu;
  }
  for (int32_t id = 0; id < NCORE_COMPILE_TIME_MAX_GPUS; ++id) {
    const Device_ device = {
        .tag = DeviceGPU,
        .id = id,
        .repr = nullptr,
    };
    auto gpu = generator_init(&next_gpu[id], Philox4x32, device, seed, 0);
    if (gpu.err != novaSuccess) {
      return gpu;
    }
  }

  ensure_defaults();
  MTX_LOCK(&cpu_default_mtx);
  for (int32_t id = 0; id < NCORE_COMPILE_TIME_MAX_GPUS; ++id) {
    MTX_LOCK(&gpu_default_mtx[id]);
  }
  cpu_default = next_cpu;
  for (int32_t id = 0; id < NCORE_COMPILE_TIME_MAX_GPUS; ++id) {
    gpu_defaults[id] = next_gpu[id];
  }
  for (int32_t id = NCORE_COMPILE_TIME_MAX_GPUS - 1; id >= 0; --id) {
    MTX_UNLOCK(&gpu_default_mtx[id]);
  }
  MTX_UNLOCK(&cpu_default_mtx);
  return ok();
}

/**
 * @brief Validate placement and demand shared by the default fills.
 *
 * @details
 * A zero demand resolves the placement tag without probing a GPU. A live
 * GPU demand resolves the sentinel to a concrete ordinal and checks that
 * the ordinal is currently available.
 *
 * @param[in]  device          Default to draw from.
 * @param[in]  out             Destination values.
 * @param[in]  n               Values to draw.
 * @param[out] resolved_device Concrete placement for the fill.
 *
 * @return @c novaSuccess when the call may proceed; otherwise the
 *         rejection status for a null destination with a live demand,
 *         an unknown placement, an unresolved sentinel, or an
 *         unavailable GPU ordinal.
 */
static inline novaStatus_t default_fill_check(Device_ device, const void *out,
                                              size_t n,
                                              Device_ *resolved_device) {
  if (out == nullptr && n > 0) {
    return (novaStatus_t){
        .err = novaInvalidPointer,
        .message = "Default draws need somewhere to land. Provide storage "
                   "for n values.\n",
    };
  }
  if (!device_tag_equal(device, kDeviceCPU) &&
      !device_tag_equal(device, kDeviceGPU)) {
    return (novaStatus_t){
        .err = novaInvalidDevice,
        .message = "No default generator exists for this placement. Use "
                   "cpu or gpu.\n",
    };
  }
  if (n == 0) {
    *resolved_device = device;
    return ok();
  }
  auto resolved = resolve_generator_device(&device);
  if (resolved.err != novaSuccess) {
    return resolved;
  }
  *resolved_device = device;
  if (device_tag_equal(device, kDeviceGPU) && device.id >= get_device_count()) {
    return (novaStatus_t){
        .err = novaInvalidDeviceId,
        .message = "The default generator ordinal is not available.\n",
    };
  }
  return ok();
}

/**
 * @brief Fill @p out with 32-bit draws from the process default.
 *
 * @details
 * Holds the selected default mutex across the complete fill so the
 * shared stream advances atomically. A GPU sentinel resolves to the
 * calling thread's current device. Zero demand succeeds before the
 * default is leased.
 *
 * @param[in]  device Placement of @p out.
 * @param[out] out    Destination values. Must not be nullptr when
 *                    @p n is greater than zero.
 * @param[in]  n      Values to draw.
 *
 * @return Status with @c err set to @c novaSuccess on success, or the
 *         validation or fill error.
 */
novaStatus_t default_fill_u32(Device_ device, uint32_t *out, size_t n) {
  Device_ resolved_device = {};
  auto checked = default_fill_check(device, out, n, &resolved_device);
  if (checked.err != novaSuccess) {
    return checked;
  }
  if (n == 0) {
    return ok();
  }
  ensure_defaults();
  if (device_tag_equal(resolved_device, kDeviceGPU)) {
    MTX_LOCK(&gpu_default_mtx[resolved_device.id]);
    auto filled = generator_fill_u32(&gpu_defaults[resolved_device.id], out, n);
    MTX_UNLOCK(&gpu_default_mtx[resolved_device.id]);
    return filled;
  }
  MTX_LOCK(&cpu_default_mtx);
  auto filled = generator_fill_u32(&cpu_default, out, n);
  MTX_UNLOCK(&cpu_default_mtx);
  return filled;
}

/**
 * @brief Fill @p out with 64-bit draws from the process default.
 *
 * @details
 * Holds the selected default mutex across the complete fill so the
 * shared stream advances atomically. Zero demand succeeds before the
 * default is leased.
 *
 * @param[in]  device Placement of @p out.
 * @param[out] out    Destination values. Must not be nullptr when
 *                    @p n is greater than zero.
 * @param[in]  n      Values to draw.
 *
 * @return Status with @c err set to @c novaSuccess on success, or the
 *         validation or fill error.
 */
novaStatus_t default_fill_u64(Device_ device, uint64_t *out, size_t n) {
  Device_ resolved_device = {};
  auto checked = default_fill_check(device, out, n, &resolved_device);
  if (checked.err != novaSuccess) {
    return checked;
  }
  if (n == 0) {
    return ok();
  }
  ensure_defaults();
  if (device_tag_equal(resolved_device, kDeviceGPU)) {
    MTX_LOCK(&gpu_default_mtx[resolved_device.id]);
    auto filled = generator_fill_u64(&gpu_defaults[resolved_device.id], out, n);
    MTX_UNLOCK(&gpu_default_mtx[resolved_device.id]);
    return filled;
  }
  MTX_LOCK(&cpu_default_mtx);
  auto filled = generator_fill_u64(&cpu_default, out, n);
  MTX_UNLOCK(&cpu_default_mtx);
  return filled;
}

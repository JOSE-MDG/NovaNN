/**
 * @file Uniform.c
 * @brief CPU uniform sampling operation.
 *
 * @details
 * Fills a tensor that already exists with samples drawn uniformly from
 * the half-open interval [low, high). The destination storage is
 * neither replaced nor resized.
 *
 * The fill is fused and chunked: one chunk of raw words is drawn into a
 * small thread-local buffer, mapped into the destination, and the same
 * buffer serves the next chunk. The raw words never occupy a buffer the
 * size of the destination, and the chunk stays in cache between the draw
 * and the map. The buffer is per-thread and capped at 256 KB.
 *
 * A serial fill walks the stream chunk after chunk. A parallel fill
 * gives every worker its own cursor into the same stream, positioned at
 * the worker's offset, so contiguous chunks reproduce the serial
 * sequence bit for bit. The handle advances once per fill, never once
 * per chunk.
 *
 * A draw keeps 24 mantissa bits and forces the low bit, so the unit
 * sample can never reach zero or one. The 64-bit mapper keeps 53 bits
 * for the same reason.
 *
 * The sample is computed with a fused multiply-add, so the scalar and
 * the vector variants agree bit for bit and the result does not depend
 * on the rounding the compiler picks for a plain multiply-add.
 *
 * The reduced-precision formats convert into a coarser grid, where the
 * outermost rounding cells can fall outside [low, high). Samples clamp
 * to the largest grid points inside the interval; the sampling span then
 * overshoots the edge whose clamp gap is larger to balance the endpoints,
 * keeping the interval mean centered.
 */

#include <math.h>
#include <stdint.h>
#include <string.h>

#include <immintrin.h>

#include <ncore/core/device.h>
#include <ncore/core/dtype.h>
#include <ncore/core/fp_utils.h>
#include <ncore/core/status.h>
#include <ncore/headeronly/macros.h>
#include <ncore/headeronly/rand/uniform_math.h>
#include <ncore/headeronly/tensor_utils.h>
#include <ncore/native/cpu/random/uniform.h>
#include <ncore/rand/generator.h>
#include <ncore/rand/uniform.h>
#include <ncore/tensor.h>
#include <ncore/threading/parallel.h>
#include <ncore/threading/threads.h>

#ifdef NOVA_OPENMP
#include <omp.h>
#endif

/**
 * @def UNIFORM_CHUNK_U32
 * @brief Raw 32-bit words held by the thread-local draw buffer.
 */
#define UNIFORM_CHUNK_U32 65536U

/**
 * @def UNIFORM_CHUNK_U64
 * @brief Raw 64-bit words held by the thread-local draw buffer.
 */
#define UNIFORM_CHUNK_U64 32768U

/**
 * @def UNIFORM_PARALLEL_FLOOR_CHEAP_MAP
 * @brief Storage units below which a fill whose map is cheaper than its
 *        draw stays serial. Covers f32, f16 and bf16.
 *
 * @details
 * Every extra worker costs one arbitrary jump, so a fill has to be long
 * enough for the fork to repay the jump before the split pays off. Maps
 * this cheap only win from the parallel draw itself, which needs millions
 * of units to amortize the fork. Measured on Zen 4, the split wins 6x
 * at the floor.
 */
#define UNIFORM_PARALLEL_FLOOR_CHEAP_MAP (1U << 20)

/**
 * @def UNIFORM_PARALLEL_FLOOR_F64
 * @brief Same floor for the 64-bit path, whose draw covers twice the
 *        samples per call.
 *
 * @details
 * Measured on Zen 4, the split wins 13x at twice the floor.
 */
#define UNIFORM_PARALLEL_FLOOR_F64 (1U << 19)

/**
 * @def UNIFORM_PARALLEL_FLOOR_FP8
 * @brief Storage units below which a byte-wide fill stays serial.
 *
 * @details
 * The fp8 maps cost a few scalar nanoseconds per unit. Measured on
 * Zen 4, the split wins 3.5x at the floor and 7x at six times it.
 */
#define UNIFORM_PARALLEL_FLOOR_FP8 (1U << 17)

/**
 * @brief Status describing a successful call.
 *
 * @return Status with @c err set to @c novaSuccess.
 */
static inline novaStatus_t uniform_ok() {
  return (novaStatus_t){
      .err = novaSuccess,
      .message = nova_get_error_msg(novaSuccess, nullptr),
  };
}

/**
 * @union UniformScratch
 * @brief Thread-local draw buffer backing every chunked fill.
 *
 * @details
 * The 32-bit and 64-bit views cover the same 256 KB, so a fill uses
 * whichever width its engine emits without reserving two buffers. The
 * union is aligned to a cache line so the vector maps read whole lines.
 * Native TLS backs the buffer; its 256 KB per-thread footprint is the
 * accepted cost on toolchains with small static TLS reserves.
 */
typedef union {
  ALIGN(64) uint32_t u32[UNIFORM_CHUNK_U32]; ///< 32-bit engine words.
  ALIGN(64) uint64_t u64[UNIFORM_CHUNK_U64]; ///< 64-bit engine words.
} UniformScratch;

static thread_local UniformScratch uniform_scratch;

/**
 * @typedef UniformMapU32
 * @brief Maps a chunk of raw 32-bit words into destination units.
 *
 * @return The destination pointer advanced past the written units.
 */
typedef void *(*UniformMapU32)(const uint32_t *raw, void *out, size_t units,
                               const UniformRangeU32 *range);

/**
 * @typedef UniformMapU64
 * @brief Maps a chunk of raw 64-bit words into destination samples.
 *
 * @return The destination pointer advanced past the written samples.
 */
typedef void *(*UniformMapU64)(const uint64_t *raw, void *out, size_t units,
                               double base, double span);

/**
 * @struct UniformPlanU32
 * @brief Chunk schedule of a 32-bit-sourced fill.
 */
typedef struct {
  UniformMapU32 map;     ///< Turns raw words into destination units.
  size_t raw_per_unit;   ///< Raw words consumed by one destination unit.
  size_t out_bytes;      ///< Destination bytes written by one unit.
  size_t parallel_floor; ///< Xoshiro units below which the fill stays serial.
} UniformPlanU32;

/**
 * @struct UniformPlanU64
 * @brief Chunk schedule of a 64-bit-sourced fill.
 */
typedef struct {
  UniformMapU64 map;     ///< Turns raw words into destination samples.
  size_t out_bytes;      ///< Destination bytes written by one sample.
  size_t parallel_floor; ///< Xoshiro units below which the fill stays serial.
} UniformPlanU64;

/**
 * @struct UniformGenerator
 * @brief Live handle backing one fill.
 *
 * @details
 * A private handle is used as is. A null handle leases the process
 * default for the whole fill, so another thread cannot interleave
 * between two chunks.
 */
typedef struct {
  Generator_ *gen;             ///< Handle the draw advances.
  DefaultGeneratorLease lease; ///< Held default, null for a private handle.
} UniformGenerator;

/**
 * @brief Resolve the handle a fill draws from.
 *
 * @param[in]  generator  Private generator, or null for the default.
 * @param[out] held       Resolved handle and lease storage.
 *
 * @return Status with @c err set to @c novaSuccess on success.
 */
static novaStatus_t uniform_generator_acquire(Generator_ *generator,
                                              UniformGenerator *held) {
  if (generator != nullptr) {
    held->gen = generator;
    held->lease.gen = nullptr;
    return uniform_ok();
  }
  const novaStatus_t leased = default_generator_lease(kDeviceCPU, &held->lease);
  if (leased.err != novaSuccess) {
    return leased;
  }
  held->gen = held->lease.gen;
  return uniform_ok();
}

/**
 * @brief Release the handle a fill drew from.
 *
 * @param[in,out] held  Handle and lease resolved by
 *                      @ref uniform_generator_acquire().
 *
 * @return Status with @c err set to @c novaSuccess on success.
 */
static novaStatus_t uniform_generator_release(UniformGenerator *held) {
  return default_generator_return(&held->lease);
}

#ifdef NOVA_OPENMP
/**
 * @brief Number of workers a fused fill should fork.
 *
 * @param[in] gen           Handle the fill draws from.
 * @param[in] units         Destination units in the fill.
 * @param[in] threads       Compute threads available to the caller.
 * @param[in] xoshiro_floor Demand below which a Xoshiro fill stays serial.
 * @param[in] cost_per_unit Draw cost of one unit.
 *
 * @return Worker count, at least one.
 */
static size_t uniform_worker_count(const Generator_ *gen, size_t units,
                                   uint32 threads, size_t xoshiro_floor,
                                   uint32 cost_per_unit) {
  if (threads < 2U) {
    return 1U;
  }
  const RngWork work = {
      .lanes = units,
      .cost_per_elem = cost_per_unit,
      .valid = true,
  };
  const ParallelDecision decision = decide_rng(&work, threads);
  if (!decision.go) {
    return 1U;
  }
  if (gen->engine == Xoshiro256 && units < xoshiro_floor) {
    return 1U;
  }
  return (size_t)decision.num_threads;
}
#endif

/**
 * @brief Draw and map a 32-bit-sourced fill.
 *
 * @details
 * A serial fill draws one chunk into the thread-local buffer, maps it,
 * and repeats. A parallel fill seats one cursor per worker at the
 * worker's stream offset; the last worker's cursor carries the final
 * state back to the handle.
 *
 * @param[in,out] gen      Live handle. Advanced by the fill.
 * @param[in]     plan     Chunk schedule.
 * @param[out]    out      Destination storage.
 * @param[in]     units    Destination units to produce.
 * @param[in]     range    Sampling interval and narrow clamp bounds.
 * @param[in]     threads  Compute threads available to the caller.
 *
 * @return Status with @c err set to @c novaSuccess on success.
 */
static novaStatus_t uniform_draw_map_u32(Generator_ *gen,
                                         const UniformPlanU32 *plan, void *out,
                                         size_t units,
                                         const UniformRangeU32 *range,
                                         uint32 threads) {
  const size_t chunk = UNIFORM_CHUNK_U32 / plan->raw_per_unit;
  size_t workers = 1U;
#ifdef NOVA_OPENMP
  workers = uniform_worker_count(gen, units, threads, plan->parallel_floor, 2U);
#endif
  if (workers <= 1U) {
    size_t done = 0U;
    void *dst = out;
    while (done < units) {
      const size_t take = units - done < chunk ? units - done : chunk;
      const size_t raws = take * plan->raw_per_unit;
      const novaStatus_t drawn =
          generator_fill_u32(gen, uniform_scratch.u32, raws);
      if (drawn.err != novaSuccess) {
        return drawn;
      }
      dst = plan->map(uniform_scratch.u32, dst, take, range);
      done += take;
    }
    return uniform_ok();
  }
#ifdef NOVA_OPENMP
  const Generator_ source = *gen;
  Generator_ tail = {};
  int failed = 0;
  novaStatus_t failure = {};
#pragma omp parallel for num_threads(workers) schedule(static)
  for (size_t w = 0; w < workers; ++w) {
    const size_t begin = (units * w) / workers;
    const size_t end = (units * (w + 1U)) / workers;
    Generator_ cursor = {};
    const novaStatus_t seated =
        generator_u32_stream_at(&source, begin * plan->raw_per_unit, &cursor);
    if (seated.err != novaSuccess) {
#pragma omp critical(uniform_stream_error)
      {
        if (failed == 0) {
          failed = 1;
          failure = seated;
        }
      }
      continue;
    }
    void *dst = (char *)out + (begin * plan->out_bytes);
    size_t done = begin;
    while (done < end) {
      const size_t take = end - done < chunk ? end - done : chunk;
      const size_t raws = take * plan->raw_per_unit;
      const novaStatus_t drawn =
          generator_fill_u32(&cursor, uniform_scratch.u32, raws);
      if (drawn.err != novaSuccess) {
#pragma omp critical(uniform_stream_error)
        {
          if (failed == 0) {
            failed = 1;
            failure = drawn;
          }
        }
        break;
      }
      dst = plan->map(uniform_scratch.u32, dst, take, range);
      done += take;
    }
    if (w + 1U == workers) {
      tail = cursor;
    }
  }
  if (failed != 0) {
    return failure;
  }
  *gen = tail;
  return uniform_ok();
#else
  return uniform_ok();
#endif
}

/**
 * @brief Draw and map a 64-bit-sourced fill.
 *
 * @copydetails uniform_draw_map_u32()
 *
 * @param[in,out] gen      Live handle. Advanced by the fill.
 * @param[in]     plan     Chunk schedule.
 * @param[out]    out      Destination storage.
 * @param[in]     units    Destination samples to produce.
 * @param[in]     base     Lower end of the sampling interval.
 * @param[in]     span     Width of the sampling interval.
 * @param[in]     threads  Compute threads available to the caller.
 *
 * @return Status with @c err set to @c novaSuccess on success.
 */
static novaStatus_t uniform_draw_map_u64(Generator_ *gen,
                                         const UniformPlanU64 *plan, void *out,
                                         size_t units, double base, double span,
                                         uint32 threads) {
  const size_t chunk = UNIFORM_CHUNK_U64;
  size_t workers = 1U;
#ifdef NOVA_OPENMP
  if (gen->engine == Philox4x32 && (gen->lane_count & 1U) != 0U) {
    workers = 1U;
  } else {
    workers =
        uniform_worker_count(gen, units, threads, plan->parallel_floor, 4U);
  }
#endif
  if (workers <= 1U) {
    size_t done = 0U;
    void *dst = out;
    while (done < units) {
      const size_t take = units - done < chunk ? units - done : chunk;
      const novaStatus_t drawn =
          generator_fill_u64(gen, uniform_scratch.u64, take);
      if (drawn.err != novaSuccess) {
        return drawn;
      }
      dst = plan->map(uniform_scratch.u64, dst, take, base, span);
      done += take;
    }
    return uniform_ok();
  }
#ifdef NOVA_OPENMP
  const Generator_ source = *gen;
  Generator_ tail = {};
  int failed = 0;
  novaStatus_t failure = {};
#pragma omp parallel for num_threads(workers) schedule(static)
  for (size_t w = 0; w < workers; ++w) {
    const size_t begin = (units * w) / workers;
    const size_t end = (units * (w + 1U)) / workers;
    Generator_ cursor = {};
    const novaStatus_t seated =
        generator_u64_stream_at(&source, begin, &cursor);
    if (seated.err != novaSuccess) {
#pragma omp critical(uniform_stream_error)
      {
        if (failed == 0) {
          failed = 1;
          failure = seated;
        }
      }
      continue;
    }
    void *dst = (char *)out + (begin * plan->out_bytes);
    size_t done = begin;
    while (done < end) {
      const size_t take = end - done < chunk ? end - done : chunk;
      const novaStatus_t drawn =
          generator_fill_u64(&cursor, uniform_scratch.u64, take);
      if (drawn.err != novaSuccess) {
#pragma omp critical(uniform_stream_error)
        {
          if (failed == 0) {
            failed = 1;
            failure = drawn;
          }
        }
        break;
      }
      dst = plan->map(uniform_scratch.u64, dst, take, base, span);
      done += take;
    }
    if (w + 1U == workers) {
      tail = cursor;
    }
  }
  if (failed != 0) {
    return failure;
  }
  *gen = tail;
  return uniform_ok();
#else
  return uniform_ok();
#endif
}

/**
 * @brief Resolve the handle, run a 32-bit fill, and release the handle.
 *
 * @param[out] out        Destination storage.
 * @param[in]  units      Destination units to produce.
 * @param[in]  plan       Chunk schedule.
 * @param[in]  range      Sampling interval and narrow clamp bounds.
 * @param[in]  generator  Private generator, or null for the default.
 * @param[out] st         Caller-owned status.
 */
static void uniform_run_u32(void *out, size_t units, const UniformPlanU32 *plan,
                            const UniformRangeU32 *range, Generator_ *generator,
                            novaStatus_t *st) {
  UniformGenerator held = {};
  *st = uniform_generator_acquire(generator, &held);
  if (st->err != novaSuccess) {
    return;
  }
  uint32 threads = 1U;
#ifdef NOVA_OPENMP
  threads = get_num_threads_from(ParallelComputeGroup, st);
#endif
  if (st->err == novaSuccess) {
    *st = uniform_draw_map_u32(held.gen, plan, out, units, range, threads);
  }
  const novaStatus_t released = uniform_generator_release(&held);
  if (st->err == novaSuccess) {
    *st = released;
  }
}

/**
 * @brief Resolve the handle, run a 64-bit fill, and release the handle.
 *
 * @copydetails uniform_run_u32()
 *
 * @param[out] out        Destination storage.
 * @param[in]  units      Destination samples to produce.
 * @param[in]  plan       Chunk schedule.
 * @param[in]  base       Lower end of the sampling interval.
 * @param[in]  span       Width of the sampling interval.
 * @param[in]  generator  Private generator, or null for the default.
 * @param[out] st         Caller-owned status.
 */
static void uniform_run_u64(void *out, size_t units, const UniformPlanU64 *plan,
                            double base, double span, Generator_ *generator,
                            novaStatus_t *st) {
  UniformGenerator held = {};
  *st = uniform_generator_acquire(generator, &held);
  if (st->err != novaSuccess) {
    return;
  }
  uint32 threads = 1U;
#ifdef NOVA_OPENMP
  threads = get_num_threads_from(ParallelComputeGroup, st);
#endif
  if (st->err == novaSuccess) {
    *st = uniform_draw_map_u64(held.gen, plan, out, units, base, span, threads);
  }
  const novaStatus_t released = uniform_generator_release(&held);
  if (st->err == novaSuccess) {
    *st = released;
  }
}

/**
 * @def UNIFORM_MAP_U32(name, dst_type, convert_expr)
 * @brief Define one scalar 32-bit uniform map.
 *
 * @details
 * The loop is the portable shape shared by every 32-bit scalar map:
 * draw the unit sample, fuse the span in, convert, store. Only the
 * destination type and the conversion expression differ per format.
 *
 * @param name          Map function name.
 * @param dst_type      Destination element type.
 * @param convert_expr  Sample expression for element @c i.
 */
#define UNIFORM_MAP_U32(name, dst_type, convert_expr)                          \
  static void *name(const uint32_t *raw, void *out, size_t units,              \
                    const UniformRangeU32 *range) {                            \
    dst_type *dst = out;                                                       \
    for (size_t i = 0; i < units; ++i) {                                       \
      dst[i] = convert_expr;                                                   \
    }                                                                          \
    return dst + units;                                                        \
  }

/**
 * @typedef UniformStoreU32
 * @brief Writes one mapped 32-bit-sourced sample to any address.
 */
typedef void (*UniformStoreU32)(void *dst, uint32_t raw,
                                const UniformRangeU32 *range);

/**
 * @typedef UniformStoreU64
 * @brief Writes one mapped 64-bit-sourced sample to any address.
 */
typedef void (*UniformStoreU64)(void *dst, uint64_t raw, double base,
                                double span);

/**
 * @def UNIFORM_IMPL_U32(name, target, map_fn, raw_words, out_type, floor)
 * @brief Define one 32-bit-sourced uniform variant.
 *
 * @details
 * Every variant shares one skeleton: resolve the destination address,
 * then run the chunked draw with its static plan. Validation and the
 * resolved sampling range are owned by @ref uniform().
 *
 * @param name          Entrypoint name matching its declaration.
 * @param target        Target attribute text, empty when portable.
 * @param map_fn        Chunk map of the variant.
 * @param raw_words     Raw words consumed by one destination unit.
 * @param out_type      Destination unit type, for its byte size.
 * @param floor         Xoshiro units below which the fill stays serial.
 */
#define UNIFORM_IMPL_U32(name, target, map_fn, raw_words, out_type, floor)     \
  target static void name(const UniformCpuExecParams *exec,                    \
                          novaStatus_t *st) {                                  \
    Tensor *ten = exec->ten;                                                   \
    const size_t n = ten->size;                                                \
    static const UniformPlanU32 plan = {                                       \
        .map = (map_fn),                                                       \
        .raw_per_unit = (raw_words),                                           \
        .out_bytes = sizeof(out_type),                                         \
        .parallel_floor = (floor),                                             \
    };                                                                         \
    const uintptr_t addr = (uintptr_t)(ten->data.data + ten->offset);          \
    if (exec->contiguous && (addr % sizeof(out_type)) == 0U) {                 \
      void *out = ten->data.data + ten->offset;                                \
      uniform_run_u32(out, n, &plan, &exec->range32, exec->generator, st);     \
    } else {                                                                   \
      uniform_run_strided_u32(ten, exec->layout, &plan, &exec->range32,        \
                              exec->generator, st);                            \
    }                                                                          \
  }

/**
 * @def UNIFORM_IMPL_U64(name, target, map_fn, out_type, floor)
 * @brief Define one 64-bit-sourced uniform variant.
 *
 * @copydetails UNIFORM_IMPL_U32()
 *
 * @param name       Entrypoint name matching its declaration.
 * @param target     Target attribute text, empty when portable.
 * @param map_fn     Chunk map of the variant.
 * @param out_type   Destination sample type, for its byte size.
 * @param floor      Xoshiro units below which the fill stays serial.
 */
#define UNIFORM_IMPL_U64(name, target, map_fn, out_type, floor)                \
  target static void name(const UniformCpuExecParams *exec,                    \
                          novaStatus_t *st) {                                  \
    Tensor *ten = exec->ten;                                                   \
    const size_t n = ten->size;                                                \
    static const UniformPlanU64 plan = {                                       \
        .map = (map_fn),                                                       \
        .out_bytes = sizeof(out_type),                                         \
        .parallel_floor = (floor),                                             \
    };                                                                         \
    const uintptr_t addr = (uintptr_t)(ten->data.data + ten->offset);          \
    if (exec->contiguous && (addr % sizeof(out_type)) == 0U) {                 \
      void *out = ten->data.data + ten->offset;                                \
      uniform_run_u64(out, n, &plan, exec->base64, exec->span64,               \
                      exec->generator, st);                                    \
    } else {                                                                   \
      uniform_run_strided_u64(ten, exec->layout, &plan, exec->base64,          \
                              exec->span64, exec->generator, st);              \
    }                                                                          \
  }

/* =========================================================================
 * Scalar maps
 * ========================================================================= */

/**
 * @brief Map raw words into float32 samples using portable code.
 *
 * @param[in]  raw   Drawn words to map.
 * @param[out] out   Destination storage.
 * @param[in]  units Destination samples to produce.
 * @param[in]  range Sampling interval and narrow clamp bounds.
 *
 * @return The destination pointer advanced past @p units samples.
 */
UNIFORM_MAP_U32(uniform_map_f32_scalar, float,
                uniform_sample_f32(raw[i], range))

/**
 * @brief Map raw words into float64 samples using portable code.
 *
 * @param[in]  raw   Drawn words to map.
 * @param[out] out   Destination storage.
 * @param[in]  units Destination samples to produce.
 * @param[in]  base  Lower end of the sampling interval.
 * @param[in]  span  Width of the sampling interval.
 *
 * @return The destination pointer advanced past @p units samples.
 */
static void *uniform_map_f64_scalar(const uint64_t *raw, void *out,
                                    size_t units, double base, double span) {
  double *dst = out;
  for (size_t i = 0; i < units; ++i) {
    dst[i] = uniform_sample_f64(raw[i], base, span);
  }
  return dst + units;
}

/**
 * @brief Map raw words into float16 samples using portable code.
 *
 * @param[in]  raw   Drawn words to map.
 * @param[out] out   Destination storage.
 * @param[in]  units Destination samples to produce.
 * @param[in]  range Sampling interval and narrow clamp bounds.
 *
 * @return The destination pointer advanced past @p units samples.
 */
UNIFORM_MAP_U32(uniform_map_fp16_scalar, float16,
                uniform_sample_fp16(raw[i], range))

/**
 * @brief Map raw words into bfloat16 samples using portable code.
 *
 * @param[in]  raw   Drawn words to map.
 * @param[out] out   Destination storage.
 * @param[in]  units Destination samples to produce.
 * @param[in]  range Sampling interval and narrow clamp bounds.
 *
 * @return The destination pointer advanced past @p units samples.
 */
static void *uniform_map_bf16_scalar(const uint32_t *raw, void *out,
                                     size_t units,
                                     const UniformRangeU32 *range) {
  unsigned char *dst = out;
  for (size_t i = 0; i < units; ++i) {
    const uint16_t bits =
        uniform_bf16_pattern(uniform_clamped_sample_f32(raw[i], range));
    memcpy(dst + (i * sizeof(bfloat16)), &bits, sizeof bits);
  }
  return dst + (units * sizeof(bfloat16));
}

/**
 * @brief Map raw words into float8_e4m3fn samples using portable code.
 *
 * @param[in]  raw   Drawn words to map.
 * @param[out] out   Destination storage.
 * @param[in]  units Destination samples to produce.
 * @param[in]  range Sampling interval and narrow clamp bounds.
 *
 * @return The destination pointer advanced past @p units samples.
 */
UNIFORM_MAP_U32(uniform_map_fp8e4m3_scalar, float8_e4m3fn,
                uniform_sample_fp8e4m3(raw[i], range))

/**
 * @brief Map raw words into float8_e5m2 samples using portable code.
 *
 * @param[in]  raw   Drawn words to map.
 * @param[out] out   Destination storage.
 * @param[in]  units Destination samples to produce.
 * @param[in]  range Sampling interval and narrow clamp bounds.
 *
 * @return The destination pointer advanced past @p units samples.
 */
UNIFORM_MAP_U32(uniform_map_fp8e5m2_scalar, float8_e5m2,
                uniform_sample_fp8e5m2(raw[i], range))

/**
 * @brief Write one float32 sample to an arbitrary destination address.
 */
static inline void uniform_store_f32(void *dst, uint32_t raw,
                                     const UniformRangeU32 *range) {
  const float value = uniform_sample_f32(raw, range);
  memcpy(dst, &value, sizeof value);
}

/**
 * @brief Write one float64 sample to an arbitrary destination address.
 */
static inline void uniform_store_f64(void *dst, uint64_t raw, double base,
                                     double span) {
  const double value = uniform_sample_f64(raw, base, span);
  memcpy(dst, &value, sizeof value);
}

/**
 * @brief Write one float16 sample to an arbitrary destination address.
 */
static inline void uniform_store_fp16(void *dst, uint32_t raw,
                                      const UniformRangeU32 *range) {
  const float16 value = uniform_sample_fp16(raw, range);
  memcpy(dst, &value, sizeof value);
}

/**
 * @brief Write one bfloat16 sample to an arbitrary destination address.
 */
static inline void uniform_store_bf16(void *dst, uint32_t raw,
                                      const UniformRangeU32 *range) {
  const uint16_t bits =
      uniform_bf16_pattern(uniform_clamped_sample_f32(raw, range));
  memcpy(dst, &bits, sizeof bits);
}

/**
 * @brief Write one float8_e4m3fn sample to an arbitrary destination address.
 */
static inline void uniform_store_fp8e4m3(void *dst, uint32_t raw,
                                         const UniformRangeU32 *range) {
  const float8_e4m3fn value = uniform_sample_fp8e4m3(raw, range);
  memcpy(dst, &value, sizeof value);
}

/**
 * @brief Write one float8_e5m2 sample to an arbitrary destination address.
 */
static inline void uniform_store_fp8e5m2(void *dst, uint32_t raw,
                                         const UniformRangeU32 *range) {
  const float8_e5m2 value = uniform_sample_fp8e5m2(raw, range);
  memcpy(dst, &value, sizeof value);
}

/**
 * @brief Pick the scalar store for a 32-bit-sourced dtype.
 *
 * @param[in] dtype Destination dtype tag.
 *
 * @return Store function, or null when the dtype is not supported.
 */
static UniformStoreU32 uniform_pick_store_u32(DTypeTag dtype) {
  switch (dtype) {
  case Float32:
    return uniform_store_f32;
  case Float16:
    return uniform_store_fp16;
  case BFloat16:
    return uniform_store_bf16;
  case Float8E4M3fn:
    return uniform_store_fp8e4m3;
  case Float8E5M2:
    return uniform_store_fp8e5m2;
  default:
    return nullptr;
  }
}

/**
 * @brief Draw and scatter 32-bit-sourced samples over a collapsed layout.
 *
 * @param[in,out] gen      Live handle, advanced by the fill.
 * @param[in]     plan     Chunk schedule.
 * @param[in]     ten      Destination tensor (base and offset).
 * @param[in]     layout   Collapsed row-major layout.
 * @param[in]     units    Destination samples to produce.
 * @param[in]     range    Sampling interval and narrow clamp bounds.
 * @param[in]     threads  Compute threads available to the caller.
 *
 * @return Status with @c err set to @c novaSuccess on success.
 */
static novaStatus_t
uniform_draw_scatter_u32(Generator_ *gen, const UniformPlanU32 *plan,
                         const Tensor *ten, const CollapsedView *layout,
                         size_t units, const UniformRangeU32 *range,
                         uint32 threads) {
  const UniformStoreU32 store = uniform_pick_store_u32(ten->dtype.tag);
  if (store == nullptr) {
    return (novaStatus_t){
        .err = novaDtypeNotSupported,
        .message = "No uniform operation for this data type.\n",
    };
  }
  unsigned char *base = ten->data.data + ten->offset;
  const size_t raw_per_unit = plan->raw_per_unit;
  const size_t chunk = UNIFORM_CHUNK_U32 / raw_per_unit;
  size_t workers = 1U;
#ifdef NOVA_OPENMP
  workers = uniform_worker_count(gen, units, threads, plan->parallel_floor, 2U);
#endif
  if (workers <= 1U) {
    size_t done = 0U;
    while (done < units) {
      const size_t take = units - done < chunk ? units - done : chunk;
      const size_t raws = take * raw_per_unit;
      const novaStatus_t drawn =
          generator_fill_u32(gen, uniform_scratch.u32, raws);
      if (drawn.err != novaSuccess) {
        return drawn;
      }
      for (size_t i = 0; i < take; ++i) {
        const size_t offset = uniform_layout_offset(layout, done + i);
        store(base + offset, uniform_scratch.u32[i * raw_per_unit], range);
      }
      done += take;
    }
    return uniform_ok();
  }
#ifdef NOVA_OPENMP
  const Generator_ source = *gen;
  Generator_ tail = {};
  int failed = 0;
  novaStatus_t failure = {};
#pragma omp parallel for num_threads(workers) schedule(static)
  for (size_t w = 0; w < workers; ++w) {
    const size_t begin = (units * w) / workers;
    const size_t end = (units * (w + 1U)) / workers;
    Generator_ cursor = {};
    const novaStatus_t seated =
        generator_u32_stream_at(&source, begin * raw_per_unit, &cursor);
    if (seated.err != novaSuccess) {
#pragma omp critical(uniform_stream_error)
      {
        if (failed == 0) {
          failed = 1;
          failure = seated;
        }
      }
      continue;
    }
    size_t done = begin;
    while (done < end) {
      const size_t take = end - done < chunk ? end - done : chunk;
      const size_t raws = take * raw_per_unit;
      const novaStatus_t drawn =
          generator_fill_u32(&cursor, uniform_scratch.u32, raws);
      if (drawn.err != novaSuccess) {
#pragma omp critical(uniform_stream_error)
        {
          if (failed == 0) {
            failed = 1;
            failure = drawn;
          }
        }
        break;
      }
      for (size_t i = 0; i < take; ++i) {
        const size_t offset = uniform_layout_offset(layout, done + i);
        store(base + offset, uniform_scratch.u32[i * raw_per_unit], range);
      }
      done += take;
    }
    if (w + 1U == workers) {
      tail = cursor;
    }
  }
  if (failed != 0) {
    return failure;
  }
  *gen = tail;
  return uniform_ok();
#else
  return uniform_ok();
#endif
}

/**
 * @brief Draw and scatter 64-bit-sourced samples over a collapsed layout.
 *
 * @copydetails uniform_draw_scatter_u32()
 */
static novaStatus_t uniform_draw_scatter_u64(Generator_ *gen,
                                             const UniformPlanU64 *plan,
                                             const Tensor *ten,
                                             const CollapsedView *layout,
                                             size_t units, double base,
                                             double span, uint32 threads) {
  unsigned char *dst = ten->data.data + ten->offset;
  const size_t chunk = UNIFORM_CHUNK_U64;
  size_t workers = 1U;
#ifdef NOVA_OPENMP
  if (gen->engine == Philox4x32 && (gen->lane_count & 1U) != 0U) {
    workers = 1U;
  } else {
    workers =
        uniform_worker_count(gen, units, threads, plan->parallel_floor, 4U);
  }
#endif
  if (workers <= 1U) {
    size_t done = 0U;
    while (done < units) {
      const size_t take = units - done < chunk ? units - done : chunk;
      const novaStatus_t drawn =
          generator_fill_u64(gen, uniform_scratch.u64, take);
      if (drawn.err != novaSuccess) {
        return drawn;
      }
      for (size_t i = 0; i < take; ++i) {
        const size_t offset = uniform_layout_offset(layout, done + i);
        uniform_store_f64(dst + offset, uniform_scratch.u64[i], base, span);
      }
      done += take;
    }
    return uniform_ok();
  }
#ifdef NOVA_OPENMP
  const Generator_ source = *gen;
  Generator_ tail = {};
  int failed = 0;
  novaStatus_t failure = {};
#pragma omp parallel for num_threads(workers) schedule(static)
  for (size_t w = 0; w < workers; ++w) {
    const size_t begin = (units * w) / workers;
    const size_t end = (units * (w + 1U)) / workers;
    Generator_ cursor = {};
    const novaStatus_t seated =
        generator_u64_stream_at(&source, begin, &cursor);
    if (seated.err != novaSuccess) {
#pragma omp critical(uniform_stream_error)
      {
        if (failed == 0) {
          failed = 1;
          failure = seated;
        }
      }
      continue;
    }
    size_t done = begin;
    while (done < end) {
      const size_t take = end - done < chunk ? end - done : chunk;
      const novaStatus_t drawn =
          generator_fill_u64(&cursor, uniform_scratch.u64, take);
      if (drawn.err != novaSuccess) {
#pragma omp critical(uniform_stream_error)
        {
          if (failed == 0) {
            failed = 1;
            failure = drawn;
          }
        }
        break;
      }
      for (size_t i = 0; i < take; ++i) {
        const size_t offset = uniform_layout_offset(layout, done + i);
        uniform_store_f64(dst + offset, uniform_scratch.u64[i], base, span);
      }
      done += take;
    }
    if (w + 1U == workers) {
      tail = cursor;
    }
  }
  if (failed != 0) {
    return failure;
  }
  *gen = tail;
  return uniform_ok();
#else
  return uniform_ok();
#endif
}

/**
 * @brief Resolve the handle, scatter a 32-bit-sourced strided fill, release.
 */
static void uniform_run_strided_u32(Tensor *ten, const CollapsedView *layout,
                                    const UniformPlanU32 *plan,
                                    const UniformRangeU32 *range,
                                    Generator_ *generator, novaStatus_t *st) {
  UniformGenerator held = {};
  *st = uniform_generator_acquire(generator, &held);
  if (st->err != novaSuccess) {
    return;
  }
  uint32 threads = 1U;
#ifdef NOVA_OPENMP
  threads = get_num_threads_from(ParallelComputeGroup, st);
#endif
  if (st->err == novaSuccess) {
    *st = uniform_draw_scatter_u32(held.gen, plan, ten, layout, ten->size,
                                   range, threads);
  }
  const novaStatus_t released = uniform_generator_release(&held);
  if (st->err == novaSuccess) {
    *st = released;
  }
}

/**
 * @brief Resolve the handle, scatter a 64-bit-sourced strided fill, release.
 *
 * @copydetails uniform_run_strided_u32()
 */
static void uniform_run_strided_u64(Tensor *ten, const CollapsedView *layout,
                                    const UniformPlanU64 *plan, double base,
                                    double span, Generator_ *generator,
                                    novaStatus_t *st) {
  UniformGenerator held = {};
  *st = uniform_generator_acquire(generator, &held);
  if (st->err != novaSuccess) {
    return;
  }
  uint32 threads = 1U;
#ifdef NOVA_OPENMP
  threads = get_num_threads_from(ParallelComputeGroup, st);
#endif
  if (st->err == novaSuccess) {
    *st = uniform_draw_scatter_u64(held.gen, plan, ten, layout, ten->size, base,
                                   span, threads);
  }
  const novaStatus_t released = uniform_generator_release(&held);
  if (st->err == novaSuccess) {
    *st = released;
  }
}

/* =========================================================================
 * Scalar variants
 * ========================================================================= */

/**
 * @brief Fill @p ten with uniform float32 samples using portable code.
 *
 * @param[in]  ten        Destination tensor, filled in place.
 * @param[in]  generator  Private generator, or null for the default.
 * @param[out] st         Caller-owned status.
 *
 * @pre @p st must not be @c nullptr.
 */
UNIFORM_IMPL_U32(uniform_cpu_impl_f32_scalar, , uniform_map_f32_scalar, 1U,
                 float, UNIFORM_PARALLEL_FLOOR_CHEAP_MAP)

/**
 * @brief Fill @p ten with uniform float64 samples using portable code.
 *
 * @param[in]  ten        Destination tensor, filled in place.
 * @param[in]  generator  Private generator, or null for the default.
 * @param[out] st         Caller-owned status.
 *
 * @pre @p st must not be @c nullptr.
 */
UNIFORM_IMPL_U64(uniform_cpu_impl_f64_scalar, , uniform_map_f64_scalar, double,
                 UNIFORM_PARALLEL_FLOOR_F64)

/**
 * @brief Fill @p ten with uniform float16 samples using portable code.
 *
 * @param[in]  ten        Destination tensor, filled in place.
 * @param[in]  generator  Private generator, or null for the default.
 * @param[out] st         Caller-owned status.
 *
 * @pre @p st must not be @c nullptr.
 */
UNIFORM_IMPL_U32(uniform_cpu_impl_fp16_scalar, , uniform_map_fp16_scalar, 1U,
                 float16, UNIFORM_PARALLEL_FLOOR_CHEAP_MAP)

/**
 * @brief Fill @p ten with uniform bfloat16 samples using portable code.
 *
 * @param[in]  ten        Destination tensor, filled in place.
 * @param[in]  generator  Private generator, or null for the default.
 * @param[out] st         Caller-owned status.
 *
 * @pre @p st must not be @c nullptr.
 */
UNIFORM_IMPL_U32(uniform_cpu_impl_bf16_scalar, , uniform_map_bf16_scalar, 1U,
                 bfloat16, UNIFORM_PARALLEL_FLOOR_CHEAP_MAP)

/**
 * @brief Fill @p ten with uniform float8_e4m3fn samples using portable code.
 *
 * @param[in]  ten        Destination tensor, filled in place.
 * @param[in]  generator  Private generator, or null for the default.
 * @param[out] st         Caller-owned status.
 *
 * @pre @p st must not be @c nullptr.
 */
UNIFORM_IMPL_U32(uniform_cpu_impl_fp8e4m3_scalar, , uniform_map_fp8e4m3_scalar,
                 1U, float8_e4m3fn, UNIFORM_PARALLEL_FLOOR_FP8)

/**
 * @brief Fill @p ten with uniform float8_e5m2 samples using portable code.
 *
 * @param[in]  ten        Destination tensor, filled in place.
 * @param[in]  generator  Private generator, or null for the default.
 * @param[out] st         Caller-owned status.
 *
 * @pre @p st must not be @c nullptr.
 */
UNIFORM_IMPL_U32(uniform_cpu_impl_fp8e5m2_scalar, , uniform_map_fp8e5m2_scalar,
                 1U, float8_e5m2, UNIFORM_PARALLEL_FLOOR_FP8)

/* =========================================================================
 * SIMD maps and variants
 * ========================================================================= */

/**
 * @brief Clamp an AVX-512 sample vector to representable endpoints.
 *
 * Requires: AVX512F
 *
 * @details
 * Ordered compares plus masked selection match @ref uniform_clamp_f32,
 * including signed-zero preservation and NaN passthrough. @c min/@c max
 * would replace a zero sample with the sign of the bound.
 *
 * @param[in] value  Sample vector before conversion.
 * @param[in] lo     Lower representable clamp bound.
 * @param[in] hi     Upper representable clamp bound.
 *
 * @return @p value clamped to [@p lo, @p hi].
 */
[[gnu::target("avx512f")]] static inline __m512
uniform_clamp_f32_avx512(__m512 value, __m512 lo, __m512 hi) {
  const __mmask16 below = _mm512_cmp_ps_mask(value, lo, _CMP_LT_OQ);
  value = _mm512_mask_blend_ps(below, value, lo);
  const __mmask16 above = _mm512_cmp_ps_mask(value, hi, _CMP_GT_OQ);
  return _mm512_mask_blend_ps(above, value, hi);
}

/**
 * @brief Clamp an AVX/AVX2 sample vector to representable endpoints.
 *
 * Requires: AVX/AVX2
 *
 * @copydetails uniform_clamp_f32_avx512()
 */
[[gnu::target("avx,avx2")]] static inline __m256
uniform_clamp_f32_avx(__m256 value, __m256 lo, __m256 hi) {
  const __m256 below = _mm256_cmp_ps(value, lo, _CMP_LT_OQ);
  value = _mm256_blendv_ps(value, lo, below);
  const __m256 above = _mm256_cmp_ps(value, hi, _CMP_GT_OQ);
  return _mm256_blendv_ps(value, hi, above);
}

/**
 * @brief Map raw words into float32 samples using AVX-512.
 *
 * Requires: AVX512F
 *
 * @param[in]  raw   Drawn words to map.
 * @param[out] out   Destination storage.
 * @param[in]  units Destination samples to produce.
 * @param[in]  range Sampling interval and narrow clamp bounds.
 *
 * @return The destination pointer advanced past @p units samples.
 */
[[gnu::target("avx512f")]] static void *
uniform_map_f32_avx512(const uint32_t *raw, void *out, size_t units,
                       const UniformRangeU32 *range) {
  float *dst = out;
  const float base = range->base;
  const float span = range->span;
  const size_t step = NOVA_SIMD_U32_WITH_AVX512F;
  const __m512i v_one = _mm512_set1_epi32(1);
  const __m512 v_scale = _mm512_set1_ps(0x1p-24f);
  const __m512 v_base = _mm512_set1_ps(base);
  const __m512 v_span = _mm512_set1_ps(span);
  const uintptr_t addr = (uintptr_t)dst;
  const size_t head = ((64u - (addr & 63u)) & 63u) / sizeof(float);
  const size_t head_units = head < units ? head : units;
  size_t i = 0;
  for (; i < head_units; ++i) {
    dst[i] = fmaf(uniform_unit_f32(raw[i]), span, base);
  }
  const size_t rem = i + ((units - i) - ((units - i) % step));
  for (; i < rem; i += step) {
    const __m512i v_raw = _mm512_loadu_si512((const void *)&raw[i]);
    const __m512i v_mant = _mm512_or_si512(_mm512_srli_epi32(v_raw, 8), v_one);
    const __m512 v_unit = _mm512_mul_ps(_mm512_cvtepi32_ps(v_mant), v_scale);
    _mm512_stream_ps(&dst[i], _mm512_fmadd_ps(v_unit, v_span, v_base));
  }
  for (; i < units; ++i) {
    dst[i] = fmaf(uniform_unit_f32(raw[i]), span, base);
  }
  _mm_sfence();
  return dst + units;
}

/**
 * @brief Map raw words into float32 samples using AVX/AVX2.
 *
 * Requires: AVX/AVX2, FMA
 *
 * @param[in]  raw   Drawn words to map.
 * @param[out] out   Destination storage.
 * @param[in]  units Destination samples to produce.
 * @param[in]  range Sampling interval and narrow clamp bounds.
 *
 * @return The destination pointer advanced past @p units samples.
 */
[[gnu::target("avx,avx2,fma")]] static void *
uniform_map_f32_avx_avx2_fma(const uint32_t *raw, void *out, size_t units,
                             const UniformRangeU32 *range) {
  float *dst = out;
  const float base = range->base;
  const float span = range->span;
  const size_t step = NOVA_SIMD_U32_WITH_AVX_AVX2;
  const __m256i v_one = _mm256_set1_epi32(1);
  const __m256 v_scale = _mm256_set1_ps(0x1p-24f);
  const __m256 v_base = _mm256_set1_ps(base);
  const __m256 v_span = _mm256_set1_ps(span);
  const uintptr_t addr = (uintptr_t)dst;
  const size_t head = ((32u - (addr & 31u)) & 31u) / sizeof(float);
  const size_t head_units = head < units ? head : units;
  size_t i = 0;
  for (; i < head_units; ++i) {
    dst[i] = fmaf(uniform_unit_f32(raw[i]), span, base);
  }
  const size_t rem = i + ((units - i) - ((units - i) % step));
  for (; i < rem; i += step) {
    const __m256i v_raw = _mm256_loadu_si256((const __m256i_u *)&raw[i]);
    const __m256i v_mant = _mm256_or_si256(_mm256_srli_epi32(v_raw, 8), v_one);
    const __m256 v_unit = _mm256_mul_ps(_mm256_cvtepi32_ps(v_mant), v_scale);
    _mm256_stream_ps(&dst[i], _mm256_fmadd_ps(v_unit, v_span, v_base));
  }
  for (; i < units; ++i) {
    dst[i] = fmaf(uniform_unit_f32(raw[i]), span, base);
  }
  _mm_sfence();
  return dst + units;
}

/**
 * @brief Map raw words into float64 samples using AVX-512.
 *
 * Requires: AVX512F, AVX512DQ
 *
 * @param[in]  raw   Drawn words to map.
 * @param[out] out   Destination storage.
 * @param[in]  units Destination samples to produce.
 * @param[in]  base  Lower end of the sampling interval.
 * @param[in]  span  Width of the sampling interval.
 *
 * @return The destination pointer advanced past @p units samples.
 */
[[gnu::target("avx512f,avx512dq")]] static void *
uniform_map_f64_avx512dq(const uint64_t *raw, void *out, size_t units,
                         double base, double span) {
  double *dst = out;
  const size_t step = NOVA_SIMD_U64_WITH_AVX512F;
  const __m512i v_one = _mm512_set1_epi64(1);
  const __m512d v_scale = _mm512_set1_pd(0x1p-53);
  const __m512d v_base = _mm512_set1_pd(base);
  const __m512d v_span = _mm512_set1_pd(span);
  const uintptr_t addr = (uintptr_t)dst;
  const size_t head = ((64u - (addr & 63u)) & 63u) / sizeof(double);
  const size_t head_units = head < units ? head : units;
  size_t i = 0;
  for (; i < head_units; ++i) {
    dst[i] = fma(uniform_unit_f64(raw[i]), span, base);
  }
  const size_t rem = i + ((units - i) - ((units - i) % step));
  for (; i < rem; i += step) {
    const __m512i v_raw = _mm512_loadu_si512((const void *)&raw[i]);
    const __m512i v_mant = _mm512_or_si512(_mm512_srli_epi64(v_raw, 11), v_one);
    const __m512d v_unit = _mm512_mul_pd(_mm512_cvtepu64_pd(v_mant), v_scale);
    _mm512_stream_pd(&dst[i], _mm512_fmadd_pd(v_unit, v_span, v_base));
  }
  for (; i < units; ++i) {
    dst[i] = fma(uniform_unit_f64(raw[i]), span, base);
  }
  _mm_sfence();
  return dst + units;
}

/**
 * @brief Map raw words into float64 samples using AVX/AVX2.
 *
 * Requires: AVX/AVX2, FMA
 *
 * @details
 * AVX2 has no unsigned quadword to double conversion, so the 53-bit
 * mantissa is rebuilt from its two halves. The split is exact: the
 * high part holds 21 bits, the low part 32 bits, and every integer
 * below 2^53 is representable as a double.
 *
 * @param[in]  raw   Drawn words to map.
 * @param[out] out   Destination storage.
 * @param[in]  units Destination samples to produce.
 * @param[in]  base  Lower end of the sampling interval.
 * @param[in]  span  Width of the sampling interval.
 *
 * @return The destination pointer advanced past @p units samples.
 */
[[gnu::target("avx,avx2,fma")]] static void *
uniform_map_f64_avx_avx2_fma(const uint64_t *raw, void *out, size_t units,
                             double base, double span) {
  double *dst = out;
  const size_t step = NOVA_SIMD_U64_WITH_AVX_AVX2;
  const __m256i v_one = _mm256_set1_epi64x(1);
  const __m256i v_low32 = _mm256_set1_epi64x(0xFFFFFFFFLL);
  const __m256i v_pick = _mm256_setr_epi32(0, 2, 4, 6, 0, 0, 0, 0);
  const __m128i v_flip = _mm_set1_epi32(INT32_MIN);
  const __m256d v_magic = _mm256_set1_pd(2147483648.0);
  const __m256d v_two32 = _mm256_set1_pd(4294967296.0);
  const __m256d v_one_pd = _mm256_set1_pd(1.0);
  const __m256d v_scale = _mm256_set1_pd(0x1p-53);
  const __m256d v_base = _mm256_set1_pd(base);
  const __m256d v_span = _mm256_set1_pd(span);
  const uintptr_t addr = (uintptr_t)dst;
  const size_t head = ((32u - (addr & 31u)) & 31u) / sizeof(double);
  const size_t head_units = head < units ? head : units;
  size_t i = 0;
  for (; i < head_units; ++i) {
    dst[i] = fma(uniform_unit_f64(raw[i]), span, base);
  }
  const size_t rem = i + ((units - i) - ((units - i) % step));
  for (; i < rem; i += step) {
    const __m256i v_raw = _mm256_loadu_si256((const __m256i_u *)&raw[i]);
    const __m256i v_mant = _mm256_or_si256(_mm256_srli_epi64(v_raw, 11), v_one);
    const __m256i v_high = _mm256_srli_epi64(v_mant, 32);
    const __m256i v_low = _mm256_and_si256(v_mant, v_low32);
    const __m128i v_high_words =
        _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(v_high, v_pick));
    const __m128i v_low_words =
        _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(v_low, v_pick));
    /* The unsigned low half is read as signed and repaired by adding
       2^31, which keeps the value exact. */
    const __m256d v_high_d = _mm256_cvtepi32_pd(v_high_words);
    const __m256d v_low_d =
        _mm256_fmadd_pd(_mm256_cvtepi32_pd(_mm_xor_si128(v_low_words, v_flip)),
                        v_one_pd, v_magic);
    const __m256d v_value = _mm256_fmadd_pd(v_high_d, v_two32, v_low_d);
    const __m256d v_unit = _mm256_mul_pd(v_value, v_scale);
    _mm256_stream_pd(&dst[i], _mm256_fmadd_pd(v_unit, v_span, v_base));
  }
  for (; i < units; ++i) {
    dst[i] = fma(uniform_unit_f64(raw[i]), span, base);
  }
  _mm_sfence();
  return dst + units;
}

/**
 * @brief Map raw words into float16 samples using AVX-512.
 *
 * Requires: AVX512F
 *
 * @param[in]  raw   Drawn words to map.
 * @param[out] out   Destination storage.
 * @param[in]  units Destination samples to produce.
 * @param[in]  range Sampling interval and narrow clamp bounds.
 *
 * @return The destination pointer advanced past @p units samples.
 */
[[gnu::target("avx512f")]] static void *
uniform_map_fp16_avx512(const uint32_t *raw, void *out, size_t units,
                        const UniformRangeU32 *range) {
  float16 *dst = out;
  const float base = range->base;
  const float span = range->span;
  const size_t step = NOVA_SIMD_U32_WITH_AVX512F;
  const __m512i v_one = _mm512_set1_epi32(1);
  const __m512 v_scale = _mm512_set1_ps(0x1p-24f);
  const __m512 v_base = _mm512_set1_ps(base);
  const __m512 v_span = _mm512_set1_ps(span);
  const __m512 v_lo = _mm512_set1_ps(range->clamp_lo);
  const __m512 v_hi = _mm512_set1_ps(range->clamp_hi);
  const uintptr_t addr = (uintptr_t)dst;
  const size_t head = ((32u - (addr & 31u)) & 31u) / sizeof(float16);
  const size_t head_units = head < units ? head : units;
  size_t i = 0;
  for (; i < head_units; ++i) {
    dst[i] = fp16_from_float(
        uniform_clamp_f32(fmaf(uniform_unit_f32(raw[i]), span, base), range));
  }
  const size_t rem = i + ((units - i) - ((units - i) % step));
  for (; i < rem; i += step) {
    const __m512i v_raw = _mm512_loadu_si512((const void *)&raw[i]);
    const __m512i v_mant = _mm512_or_si512(_mm512_srli_epi32(v_raw, 8), v_one);
    const __m512 v_unit = _mm512_mul_ps(_mm512_cvtepi32_ps(v_mant), v_scale);
    const __m512 v_sample = _mm512_fmadd_ps(v_unit, v_span, v_base);
    const __m512 v_out = uniform_clamp_f32_avx512(v_sample, v_lo, v_hi);
    const __m256i v_half =
        _mm512_cvtps_ph(v_out, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    _mm256_stream_si256((__m256i_u *)&dst[i], v_half);
  }
  for (; i < units; ++i) {
    dst[i] = fp16_from_float(
        uniform_clamp_f32(fmaf(uniform_unit_f32(raw[i]), span, base), range));
  }
  _mm_sfence();
  return dst + units;
}

/**
 * @brief Map raw words into float16 samples using AVX/AVX2 and F16C.
 *
 * Requires: AVX/AVX2, FMA, F16C
 *
 * @param[in]  raw   Drawn words to map.
 * @param[out] out   Destination storage.
 * @param[in]  units Destination samples to produce.
 * @param[in]  range Sampling interval and narrow clamp bounds.
 *
 * @return The destination pointer advanced past @p units samples.
 */
[[gnu::target("avx,avx2,fma,f16c")]] static void *
uniform_map_fp16_avx_avx2_fma_f16c(const uint32_t *raw, void *out, size_t units,
                                   const UniformRangeU32 *range) {
  float16 *dst = out;
  const float base = range->base;
  const float span = range->span;
  const size_t step = NOVA_SIMD_U32_WITH_AVX_AVX2;
  const __m256i v_one = _mm256_set1_epi32(1);
  const __m256 v_scale = _mm256_set1_ps(0x1p-24f);
  const __m256 v_base = _mm256_set1_ps(base);
  const __m256 v_span = _mm256_set1_ps(span);
  const __m256 v_lo = _mm256_set1_ps(range->clamp_lo);
  const __m256 v_hi = _mm256_set1_ps(range->clamp_hi);
  const uintptr_t addr = (uintptr_t)dst;
  const size_t head = ((16u - (addr & 15u)) & 15u) / sizeof(float16);
  const size_t head_units = head < units ? head : units;
  size_t i = 0;
  for (; i < head_units; ++i) {
    dst[i] = fp16_from_float(
        uniform_clamp_f32(fmaf(uniform_unit_f32(raw[i]), span, base), range));
  }
  const size_t rem = i + ((units - i) - ((units - i) % step));
  for (; i < rem; i += step) {
    const __m256i v_raw = _mm256_loadu_si256((const __m256i_u *)&raw[i]);
    const __m256i v_mant = _mm256_or_si256(_mm256_srli_epi32(v_raw, 8), v_one);
    const __m256 v_unit = _mm256_mul_ps(_mm256_cvtepi32_ps(v_mant), v_scale);
    const __m256 v_sample = _mm256_fmadd_ps(v_unit, v_span, v_base);
    const __m256 v_out = uniform_clamp_f32_avx(v_sample, v_lo, v_hi);
    const __m128i v_half =
        _mm256_cvtps_ph(v_out, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    _mm_stream_si128((__m128i_u *)&dst[i], v_half);
  }
  for (; i < units; ++i) {
    dst[i] = fp16_from_float(
        uniform_clamp_f32(fmaf(uniform_unit_f32(raw[i]), span, base), range));
  }
  _mm_sfence();
  return dst + units;
}

/**
 * @brief Map raw words into bfloat16 samples using AVX-512.
 *
 * Requires: AVX512F, AVX512BF16, AVX512BW, AVX512VL
 *
 * @details
 * AVX512BF16 has no rounding instruction that preserves bfloat16
 * subnormals: @c vcvtneps2bf16 flushes denormals regardless of MXCSR.
 * The integer round-to-nearest-even path keeps subnormal outputs equal
 * to the scalar and AVX2 encoders.
 *
 * @param[in]  raw   Drawn words to map.
 * @param[out] out   Destination storage.
 * @param[in]  units Destination samples to produce.
 * @param[in]  range Sampling interval and narrow clamp bounds.
 *
 * @return The destination pointer advanced past @p units samples.
 */
[[gnu::target("avx512f,avx512bw,avx512vl,avx512bf16")]] static void *
uniform_map_bf16_avx512bf16(const uint32_t *raw, void *out, size_t units,
                            const UniformRangeU32 *range) {
  bfloat16 *dst = out;
  const float base = range->base;
  const float span = range->span;
  const size_t step = NOVA_SIMD_U32_WITH_AVX512F;
  const __m512i v_one = _mm512_set1_epi32(1);
  const __m512 v_scale = _mm512_set1_ps(0x1p-24f);
  const __m512 v_base = _mm512_set1_ps(base);
  const __m512 v_span = _mm512_set1_ps(span);
  const __m512 v_lo = _mm512_set1_ps(range->clamp_lo);
  const __m512 v_hi = _mm512_set1_ps(range->clamp_hi);
  const __m512i v_bias = _mm512_set1_epi32(0x7FFF);
  const __m512i v_lsb = _mm512_set1_epi32(1);
  const __m512i v_nan = _mm512_set1_epi32(0x7FC0);
  const uintptr_t addr = (uintptr_t)dst;
  const size_t head = ((32u - (addr & 31u)) & 31u) / sizeof(bfloat16);
  const size_t head_units = head < units ? head : units;
  size_t i = 0;
  for (; i < head_units; ++i) {
    const uint16_t bits = uniform_bf16_pattern(
        uniform_clamp_f32(fmaf(uniform_unit_f32(raw[i]), span, base), range));
    memcpy(&dst[i], &bits, sizeof bits);
  }
  const size_t rem = i + ((units - i) - ((units - i) % step));
  for (; i < rem; i += step) {
    const __m512i v_raw = _mm512_loadu_si512((const void *)&raw[i]);
    const __m512i v_mant = _mm512_or_si512(_mm512_srli_epi32(v_raw, 8), v_one);
    const __m512 v_unit = _mm512_mul_ps(_mm512_cvtepi32_ps(v_mant), v_scale);
    const __m512 v_sample = _mm512_fmadd_ps(v_unit, v_span, v_base);
    const __m512 v_out = uniform_clamp_f32_avx512(v_sample, v_lo, v_hi);
    const __m512i v_bits = _mm512_castps_si512(v_out);
    const __m512i v_tie =
        _mm512_and_si512(_mm512_srli_epi32(v_bits, 16), v_lsb);
    const __m512i v_round =
        _mm512_add_epi32(v_bits, _mm512_add_epi32(v_bias, v_tie));
    const __m512i v_upper = _mm512_srli_epi32(v_round, 16);
    const __mmask16 v_isnan = _mm512_cmp_ps_mask(v_out, v_out, _CMP_UNORD_Q);
    const __m512i v_fixed = _mm512_mask_blend_epi32(v_isnan, v_upper, v_nan);
    const __m256i v_packed = _mm512_cvtepi32_epi16(v_fixed);
    _mm256_stream_si256((__m256i_u *)&dst[i], v_packed);
  }
  for (; i < units; ++i) {
    const uint16_t bits = uniform_bf16_pattern(
        uniform_clamp_f32(fmaf(uniform_unit_f32(raw[i]), span, base), range));
    memcpy(&dst[i], &bits, sizeof bits);
  }
  _mm_sfence();
  return dst + units;
}

/**
 * @brief Map raw words into bfloat16 samples using AVX/AVX2.
 *
 * Requires: AVX/AVX2, FMA
 *
 * @details
 * AVX2 has no bfloat16 conversion, so the rounding is integer: add the
 * nearest-even bias to the float pattern, shift the low half away, and
 * pack the eight upper halves into eight 16-bit samples. NaNs are
 * canonicalized to match the scalar encoder.
 *
 * @param[in]  raw   Drawn words to map.
 * @param[out] out   Destination storage.
 * @param[in]  units Destination samples to produce.
 * @param[in]  range Sampling interval and narrow clamp bounds.
 *
 * @return The destination pointer advanced past @p units samples.
 */
[[gnu::target("avx,avx2,fma")]] static void *
uniform_map_bf16_avx_avx2_fma(const uint32_t *raw, void *out, size_t units,
                              const UniformRangeU32 *range) {
  bfloat16 *dst = out;
  const float base = range->base;
  const float span = range->span;
  const size_t step = NOVA_SIMD_U32_WITH_AVX_AVX2;
  const __m256i v_one = _mm256_set1_epi32(1);
  const __m256 v_scale = _mm256_set1_ps(0x1p-24f);
  const __m256 v_base = _mm256_set1_ps(base);
  const __m256 v_span = _mm256_set1_ps(span);
  const __m256 v_lo = _mm256_set1_ps(range->clamp_lo);
  const __m256 v_hi = _mm256_set1_ps(range->clamp_hi);
  const __m256i v_bias = _mm256_set1_epi32(0x7FFF);
  const __m256i v_lsb = _mm256_set1_epi32(1);
  const __m256i v_nan = _mm256_set1_epi32(0x7FC0);
  const uintptr_t addr = (uintptr_t)dst;
  const size_t head = ((16u - (addr & 15u)) & 15u) / sizeof(bfloat16);
  const size_t head_units = head < units ? head : units;
  size_t i = 0;
  for (; i < head_units; ++i) {
    const uint16_t bits = uniform_bf16_pattern(
        uniform_clamp_f32(fmaf(uniform_unit_f32(raw[i]), span, base), range));
    memcpy(&dst[i], &bits, sizeof bits);
  }
  const size_t rem = i + ((units - i) - ((units - i) % step));
  for (; i < rem; i += step) {
    const __m256i v_raw = _mm256_loadu_si256((const __m256i_u *)&raw[i]);
    const __m256i v_mant = _mm256_or_si256(_mm256_srli_epi32(v_raw, 8), v_one);
    const __m256 v_unit = _mm256_mul_ps(_mm256_cvtepi32_ps(v_mant), v_scale);
    const __m256 v_sample = _mm256_fmadd_ps(v_unit, v_span, v_base);
    const __m256 v_out = uniform_clamp_f32_avx(v_sample, v_lo, v_hi);
    const __m256i v_bits = _mm256_castps_si256(v_out);
    const __m256i v_tie =
        _mm256_and_si256(_mm256_srli_epi32(v_bits, 16), v_lsb);
    const __m256i v_round =
        _mm256_add_epi32(v_bits, _mm256_add_epi32(v_bias, v_tie));
    const __m256i v_upper = _mm256_srli_epi32(v_round, 16);
    const __m256 v_isnan = _mm256_cmp_ps(v_out, v_out, _CMP_UNORD_Q);
    const __m256i v_fixed =
        _mm256_blendv_epi8(v_upper, v_nan, _mm256_castps_si256(v_isnan));
    const __m256i v_packed = _mm256_packus_epi32(v_fixed, v_fixed);
    const __m256i v_ordered = _mm256_permute4x64_epi64(v_packed, 0xD8);
    _mm_stream_si128((__m128i_u *)&dst[i], _mm256_castsi256_si128(v_ordered));
  }
  for (; i < units; ++i) {
    const uint16_t bits = uniform_bf16_pattern(
        uniform_clamp_f32(fmaf(uniform_unit_f32(raw[i]), span, base), range));
    memcpy(&dst[i], &bits, sizeof bits);
  }
  _mm_sfence();
  return dst + units;
}

/**
 * @brief Convert 16 floats to FP8 E4M3FN bit patterns with AVX-512.
 *
 * Requires: AVX512F
 *
 * @details
 * Branchless vector form of the scalar @c fp8e4m3fn_from_fp32_value
 * encoder. Every lane follows the same sign strip, denormal magic-add,
 * and normal round-to-nearest-even path. The caller clamps samples to
 * the finite grid bounds of the interval, so no saturation step is
 * needed.
 *
 * @param[in] value Sample vector after clamping.
 *
 * @return 16 packed FP8 E4M3FN bytes.
 */
[[gnu::target("avx512f")]] static inline __m128i
uniform_fp8e4m3_from_f32_avx512(__m512 value) {
  const __m512i bits = _mm512_castps_si512(value);
  const __m512i sign = _mm512_and_si512(bits, _mm512_set1_epi32(INT32_MIN));
  const __m512i mag = _mm512_xor_si512(bits, sign);
  const __m512i v_ff = _mm512_set1_epi32(0xFF);
  const __m512i v_one = _mm512_set1_epi32(1);
  const __m512i v_denorm_thresh = _mm512_set1_epi32(0x3C800000);
  const __m512i v_denorm_mask = _mm512_set1_epi32(0x46800000);
  const __m512i v_norm_bias = _mm512_set1_epi32((int32_t)UINT32_C(0xC407FFFF));
  const __mmask16 lt_denorm =
      _mm512_cmp_epi32_mask(mag, v_denorm_thresh, _MM_CMPINT_LT);
  const __m512i mant_odd = _mm512_and_si512(_mm512_srli_epi32(mag, 20), v_one);
  const __m512i shifted =
      _mm512_add_epi32(_mm512_add_epi32(mag, v_norm_bias), mant_odd);
  __m512i result = _mm512_and_si512(_mm512_srli_epi32(shifted, 20), v_ff);
  const __m512 denorm_float = _mm512_add_ps(_mm512_castsi512_ps(mag),
                                            _mm512_castsi512_ps(v_denorm_mask));
  const __m512i denorm = _mm512_and_si512(
      _mm512_sub_epi32(_mm512_castps_si512(denorm_float), v_denorm_mask), v_ff);
  result = _mm512_mask_blend_epi32(lt_denorm, result, denorm);
  result = _mm512_or_si512(result, _mm512_srli_epi32(sign, 24));
  return _mm512_cvtepi32_epi8(result);
}

/**
 * @brief Convert 16 floats to FP8 E5M2 bit patterns with AVX-512.
 *
 * Requires: AVX512F
 *
 * @details
 * Branchless vector form of the scalar @c fp8e5m2_from_fp32_value
 * encoder, matching its sign strip, denormal magic-add, and normal
 * round-to-nearest-even path. The caller clamps samples to the finite
 * grid bounds of the interval, so saturation cannot trigger.
 *
 * @param[in] value Sample vector after clamping.
 *
 * @return 16 packed FP8 E5M2 bytes.
 */
[[gnu::target("avx512f")]] static inline __m128i
uniform_fp8e5m2_from_f32_avx512(__m512 value) {
  const __m512i bits = _mm512_castps_si512(value);
  const __m512i sign = _mm512_and_si512(bits, _mm512_set1_epi32(INT32_MIN));
  const __m512i mag = _mm512_xor_si512(bits, sign);
  const __m512i v_ff = _mm512_set1_epi32(0xFF);
  const __m512i v_one = _mm512_set1_epi32(1);
  const __m512i v_denorm_thresh = _mm512_set1_epi32(0x38800000);
  const __m512i v_denorm_mask = _mm512_set1_epi32(0x43000000);
  const __m512i v_norm_bias = _mm512_set1_epi32((int32_t)UINT32_C(0xC80FFFFF));
  const __mmask16 lt_denorm =
      _mm512_cmp_epi32_mask(mag, v_denorm_thresh, _MM_CMPINT_LT);
  const __m512i mant_odd = _mm512_and_si512(_mm512_srli_epi32(mag, 21), v_one);
  const __m512i shifted =
      _mm512_add_epi32(_mm512_add_epi32(mag, v_norm_bias), mant_odd);
  __m512i result = _mm512_and_si512(_mm512_srli_epi32(shifted, 21), v_ff);
  const __m512 denorm_float = _mm512_add_ps(_mm512_castsi512_ps(mag),
                                            _mm512_castsi512_ps(v_denorm_mask));
  const __m512i denorm = _mm512_and_si512(
      _mm512_sub_epi32(_mm512_castps_si512(denorm_float), v_denorm_mask), v_ff);
  result = _mm512_mask_blend_epi32(lt_denorm, result, denorm);
  result = _mm512_or_si512(result, _mm512_srli_epi32(sign, 24));
  return _mm512_cvtepi32_epi8(result);
}

/**
 * @brief Map raw words into fp8e4m3 samples using AVX-512.
 *
 * Requires: AVX512F
 *
 * @param[in]  raw   Drawn words to map.
 * @param[out] out   Destination storage.
 * @param[in]  units Destination samples to produce.
 * @param[in]  range Sampling interval and narrow clamp bounds.
 *
 * @return The destination pointer advanced past @p units samples.
 */
[[gnu::target("avx512f")]] static void *
uniform_map_fp8e4m3_avx512(const uint32_t *raw, void *out, size_t units,
                           const UniformRangeU32 *range) {
  float8_e4m3fn *dst = out;
  const float base = range->base;
  const float span = range->span;
  const size_t step = 16;
  const __m512i v_one = _mm512_set1_epi32(1);
  const __m512 v_scale = _mm512_set1_ps(0x1p-24f);
  const __m512 v_base = _mm512_set1_ps(base);
  const __m512 v_span = _mm512_set1_ps(span);
  const __m512 v_lo = _mm512_set1_ps(range->clamp_lo);
  const __m512 v_hi = _mm512_set1_ps(range->clamp_hi);
  const uintptr_t addr = (uintptr_t)dst;
  const size_t head = ((16u - (addr & 15u)) & 15u);
  const size_t head_units = head < units ? head : units;
  size_t i = 0;
  for (; i < head_units; ++i) {
    dst[i] = fp8e4m3fn_from_float(
        uniform_clamp_f32(fmaf(uniform_unit_f32(raw[i]), span, base), range));
  }
  const size_t rem = i + ((units - i) - ((units - i) % step));
  for (; i < rem; i += step) {
    const __m512i v_raw = _mm512_loadu_si512((const void *)&raw[i]);
    const __m512i v_mant = _mm512_or_si512(_mm512_srli_epi32(v_raw, 8), v_one);
    const __m512 v_unit = _mm512_mul_ps(_mm512_cvtepi32_ps(v_mant), v_scale);
    const __m512 v_sample = _mm512_fmadd_ps(v_unit, v_span, v_base);
    const __m512 v_out = uniform_clamp_f32_avx512(v_sample, v_lo, v_hi);
    const __m128i v_packed = uniform_fp8e4m3_from_f32_avx512(v_out);
    _mm_stream_si128((__m128i_u *)&dst[i], v_packed);
  }
  for (; i < units; ++i) {
    dst[i] = fp8e4m3fn_from_float(
        uniform_clamp_f32(fmaf(uniform_unit_f32(raw[i]), span, base), range));
  }
  _mm_sfence();
  return dst + units;
}

/**
 * @brief Map raw words into fp8e5m2 samples using AVX-512.
 *
 * Requires: AVX512F
 *
 * @param[in]  raw   Drawn words to map.
 * @param[out] out   Destination storage.
 * @param[in]  units Destination samples to produce.
 * @param[in]  range Sampling interval and narrow clamp bounds.
 *
 * @return The destination pointer advanced past @p units samples.
 */
[[gnu::target("avx512f")]] static void *
uniform_map_fp8e5m2_avx512(const uint32_t *raw, void *out, size_t units,
                           const UniformRangeU32 *range) {
  float8_e5m2 *dst = out;
  const float base = range->base;
  const float span = range->span;
  const size_t step = 16;
  const __m512i v_one = _mm512_set1_epi32(1);
  const __m512 v_scale = _mm512_set1_ps(0x1p-24f);
  const __m512 v_base = _mm512_set1_ps(base);
  const __m512 v_span = _mm512_set1_ps(span);
  const __m512 v_lo = _mm512_set1_ps(range->clamp_lo);
  const __m512 v_hi = _mm512_set1_ps(range->clamp_hi);
  const uintptr_t addr = (uintptr_t)dst;
  const size_t head = ((16u - (addr & 15u)) & 15u);
  const size_t head_units = head < units ? head : units;
  size_t i = 0;
  for (; i < head_units; ++i) {
    dst[i] = fp8e5m2_from_float(
        uniform_clamp_f32(fmaf(uniform_unit_f32(raw[i]), span, base), range));
  }
  const size_t rem = i + ((units - i) - ((units - i) % step));
  for (; i < rem; i += step) {
    const __m512i v_raw = _mm512_loadu_si512((const void *)&raw[i]);
    const __m512i v_mant = _mm512_or_si512(_mm512_srli_epi32(v_raw, 8), v_one);
    const __m512 v_unit = _mm512_mul_ps(_mm512_cvtepi32_ps(v_mant), v_scale);
    const __m512 v_sample = _mm512_fmadd_ps(v_unit, v_span, v_base);
    const __m512 v_out = uniform_clamp_f32_avx512(v_sample, v_lo, v_hi);
    const __m128i v_packed = uniform_fp8e5m2_from_f32_avx512(v_out);
    _mm_stream_si128((__m128i_u *)&dst[i], v_packed);
  }
  for (; i < units; ++i) {
    dst[i] = fp8e5m2_from_float(
        uniform_clamp_f32(fmaf(uniform_unit_f32(raw[i]), span, base), range));
  }
  _mm_sfence();
  return dst + units;
}

/**
 * @brief Fill @p ten with uniform float32 samples using AVX-512.
 *
 * Requires: AVX512F
 *
 * @param[in]  ten        Destination tensor, filled in place.
 * @param[in]  generator  Private generator, or null for the default.
 * @param[out] st         Caller-owned status.
 *
 * @pre @p st must not be @c nullptr.
 */
UNIFORM_IMPL_U32(uniform_cpu_impl_f32_avx512, [[gnu::target("avx512f")]],
                 uniform_map_f32_avx512, 1U, float,
                 UNIFORM_PARALLEL_FLOOR_CHEAP_MAP)

/**
 * @brief Fill @p ten with uniform float32 samples using AVX/AVX2.
 *
 * Requires: AVX/AVX2, FMA
 *
 * @param[in]  ten        Destination tensor, filled in place.
 * @param[in]  generator  Private generator, or null for the default.
 * @param[out] st         Caller-owned status.
 *
 * @pre @p st must not be @c nullptr.
 */
UNIFORM_IMPL_U32(uniform_cpu_impl_f32_avx_avx2_fma,
                 [[gnu::target("avx,avx2,fma")]], uniform_map_f32_avx_avx2_fma,
                 1U, float, UNIFORM_PARALLEL_FLOOR_CHEAP_MAP)

/**
 * @brief Fill @p ten with uniform float64 samples using AVX-512.
 *
 * Requires: AVX512F, AVX512DQ
 *
 * @param[in]  ten        Destination tensor, filled in place.
 * @param[in]  generator  Private generator, or null for the default.
 * @param[out] st         Caller-owned status.
 *
 * @pre @p st must not be @c nullptr.
 */
UNIFORM_IMPL_U64(uniform_cpu_impl_f64_avx512dq,
                 [[gnu::target("avx512f,avx512dq")]], uniform_map_f64_avx512dq,
                 double, UNIFORM_PARALLEL_FLOOR_F64)

/**
 * @brief Fill @p ten with uniform float64 samples using AVX/AVX2.
 *
 * Requires: AVX/AVX2, FMA
 *
 * @param[in]  ten        Destination tensor, filled in place.
 * @param[in]  generator  Private generator, or null for the default.
 * @param[out] st         Caller-owned status.
 *
 * @pre @p st must not be @c nullptr.
 */
UNIFORM_IMPL_U64(uniform_cpu_impl_f64_avx_avx2_fma,
                 [[gnu::target("avx,avx2,fma")]], uniform_map_f64_avx_avx2_fma,
                 double, UNIFORM_PARALLEL_FLOOR_F64)

/**
 * @brief Fill @p ten with uniform float16 samples using AVX-512.
 *
 * Requires: AVX512F
 *
 * @param[in]  ten        Destination tensor, filled in place.
 * @param[in]  generator  Private generator, or null for the default.
 * @param[out] st         Caller-owned status.
 *
 * @pre @p st must not be @c nullptr.
 */
UNIFORM_IMPL_U32(uniform_cpu_impl_fp16_avx512, [[gnu::target("avx512f")]],
                 uniform_map_fp16_avx512, 1U, float16,
                 UNIFORM_PARALLEL_FLOOR_CHEAP_MAP)

/**
 * @brief Fill @p ten with uniform float16 samples using AVX/AVX2 and F16C.
 *
 * Requires: AVX/AVX2, FMA, F16C
 *
 * @param[in]  ten        Destination tensor, filled in place.
 * @param[in]  generator  Private generator, or null for the default.
 * @param[out] st         Caller-owned status.
 *
 * @pre @p st must not be @c nullptr.
 */
UNIFORM_IMPL_U32(uniform_cpu_impl_fp16_avx_avx2_fma_f16c,
                 [[gnu::target("avx,avx2,fma,f16c")]],
                 uniform_map_fp16_avx_avx2_fma_f16c, 1U, float16,
                 UNIFORM_PARALLEL_FLOOR_CHEAP_MAP)

/**
 * @brief Fill @p ten with uniform bfloat16 samples using AVX-512.
 *
 * Requires: AVX512F, AVX512BF16, AVX512BW, AVX512VL
 *
 * @param[in]  ten        Destination tensor, filled in place.
 * @param[in]  generator  Private generator, or null for the default.
 * @param[out] st         Caller-owned status.
 *
 * @pre @p st must not be @c nullptr.
 */
UNIFORM_IMPL_U32(uniform_cpu_impl_bf16_avx512bf16,
                 [[gnu::target("avx512f,avx512bw,avx512vl,avx512bf16")]],
                 uniform_map_bf16_avx512bf16, 1U, bfloat16,
                 UNIFORM_PARALLEL_FLOOR_CHEAP_MAP)

/**
 * @brief Fill @p ten with uniform bfloat16 samples using AVX/AVX2.
 *
 * Requires: AVX/AVX2, FMA
 *
 * @param[in]  ten        Destination tensor, filled in place.
 * @param[in]  generator  Private generator, or null for the default.
 * @param[out] st         Caller-owned status.
 *
 * @pre @p st must not be @c nullptr.
 */
UNIFORM_IMPL_U32(uniform_cpu_impl_bf16_avx_avx2_fma,
                 [[gnu::target("avx,avx2,fma")]], uniform_map_bf16_avx_avx2_fma,
                 1U, bfloat16, UNIFORM_PARALLEL_FLOOR_CHEAP_MAP)

/**
 * @brief Fill @p ten with uniform fp8e4m3 samples using AVX-512.
 *
 * Requires: AVX512F
 *
 * @param[in]  ten        Destination tensor, filled in place.
 * @param[in]  generator  Private generator, or null for the default.
 * @param[out] st         Caller-owned status.
 *
 * @pre @p st must not be @c nullptr.
 */
UNIFORM_IMPL_U32(uniform_cpu_impl_fp8e4m3_avx512, [[gnu::target("avx512f")]],
                 uniform_map_fp8e4m3_avx512, 1U, float8_e4m3fn,
                 UNIFORM_PARALLEL_FLOOR_FP8)

/**
 * @brief Fill @p ten with uniform fp8e5m2 samples using AVX-512.
 *
 * Requires: AVX512F
 *
 * @param[in]  ten        Destination tensor, filled in place.
 * @param[in]  generator  Private generator, or null for the default.
 * @param[out] st         Caller-owned status.
 *
 * @pre @p st must not be @c nullptr.
 */
UNIFORM_IMPL_U32(uniform_cpu_impl_fp8e5m2_avx512, [[gnu::target("avx512f")]],
                 uniform_map_fp8e5m2_avx512, 1U, float8_e5m2,
                 UNIFORM_PARALLEL_FLOOR_FP8)

/* =========================================================================
 * Dispatch
 * ========================================================================= */

static const UniformVariant uniform_variants_f32[] = {
    {.base = {.isa = SimdIsaAVX512F}, .fn = uniform_cpu_impl_f32_avx512},
    {.base = {.isa = SimdIsaAVX2FMA}, .fn = uniform_cpu_impl_f32_avx_avx2_fma},
    {.base = {.isa = SimdIsaNone}, .fn = uniform_cpu_impl_f32_scalar},
};

static const UniformVariant uniform_variants_f64[] = {
    {.base = {.isa = SimdIsaAVX512FDQ}, .fn = uniform_cpu_impl_f64_avx512dq},
    {.base = {.isa = SimdIsaAVX2FMA}, .fn = uniform_cpu_impl_f64_avx_avx2_fma},
    {.base = {.isa = SimdIsaNone}, .fn = uniform_cpu_impl_f64_scalar},
};

static const UniformVariant uniform_variants_fp16[] = {
    {.base = {.isa = SimdIsaAVX512F}, .fn = uniform_cpu_impl_fp16_avx512},
    {
        .base = {.isa = SimdIsaAVX2FMAF16C},
        .fn = uniform_cpu_impl_fp16_avx_avx2_fma_f16c,
    },
    {.base = {.isa = SimdIsaNone}, .fn = uniform_cpu_impl_fp16_scalar},
};

static const UniformVariant uniform_variants_bf16[] = {
    {
        .base = {.isa = SimdIsaAVX512FBF16 | SimdIsaAVX512BW | SimdIsaAVX512VL},
        .fn = uniform_cpu_impl_bf16_avx512bf16,
    },
    {.base = {.isa = SimdIsaAVX2FMA}, .fn = uniform_cpu_impl_bf16_avx_avx2_fma},
    {.base = {.isa = SimdIsaNone}, .fn = uniform_cpu_impl_bf16_scalar},
};

static const UniformVariant uniform_variants_fp8e4m3[] = {
    {.base = {.isa = SimdIsaAVX512F}, .fn = uniform_cpu_impl_fp8e4m3_avx512},
    {.base = {.isa = SimdIsaNone}, .fn = uniform_cpu_impl_fp8e4m3_scalar},
};

static const UniformVariant uniform_variants_fp8e5m2[] = {
    {.base = {.isa = SimdIsaAVX512F}, .fn = uniform_cpu_impl_fp8e5m2_avx512},
    {.base = {.isa = SimdIsaNone}, .fn = uniform_cpu_impl_fp8e5m2_scalar},
};

/**
 * @struct UniformVariantTable
 * @brief One variant table with its entry count.
 */
typedef struct {
  const UniformVariant *variants; ///< Entries, fastest first.
  size_t count;                   ///< Number of entries.
} UniformVariantTable;

/**
 * @brief Variant tables indexed by the tensor data type.
 *
 * @details
 * The table spans every data type, so a type without a variant reads
 * as a null entry instead of stepping past the end of the table. Every
 * table ends with a portable fallback that requires no instruction set.
 */
static const UniformVariantTable uniform_variant_tables[NUM_DTYPES] = {
    [Float32] =
        {
            .variants = uniform_variants_f32,
            .count = SIMD_VARIANT_COUNT(uniform_variants_f32),
        },
    [Float64] =
        {
            .variants = uniform_variants_f64,
            .count = SIMD_VARIANT_COUNT(uniform_variants_f64),
        },
    [Float16] =
        {
            .variants = uniform_variants_fp16,
            .count = SIMD_VARIANT_COUNT(uniform_variants_fp16),
        },
    [BFloat16] =
        {
            .variants = uniform_variants_bf16,
            .count = SIMD_VARIANT_COUNT(uniform_variants_bf16),
        },
    [Float8E4M3fn] =
        {
            .variants = uniform_variants_fp8e4m3,
            .count = SIMD_VARIANT_COUNT(uniform_variants_fp8e4m3),
        },
    [Float8E5M2] =
        {
            .variants = uniform_variants_fp8e5m2,
            .count = SIMD_VARIANT_COUNT(uniform_variants_fp8e5m2),
        },
};

/**
 * @brief Select the fastest variant the host can run for @p dtype.
 *
 * @param[in] dtype  Data type of the destination tensor.
 *
 * @return The chosen variant, or null when the data type has none.
 */
static const UniformVariant *uniform_pick_variant(DType_ dtype) {
  if (dtype.tag >= NUM_DTYPES) {
    return nullptr;
  }
  const UniformVariantTable *table = &uniform_variant_tables[dtype.tag];
  if (table->variants == nullptr) {
    return nullptr;
  }
  return (const UniformVariant *)SIMD_SELECT(table->variants, table->count,
                                             get_simd_capabilities());
}

/**
 * @brief Fill @p params->ten with uniform samples.
 *
 * @details
 * The tensor is filled in place: the storage is neither replaced nor
 * resized. The public @ref uniform() entry owns validation and resolves
 * the sampling range; this leaf performs only the contiguous or strided
 * computation. Contiguous layouts use the SIMD variants; strided
 * layouts scatter samples in logical row-major order after collapsing
 * the layout. Both honor the tensor's byte offset.
 *
 * @param[in] params Validated execution values.
 *
 * @return Status with @c err set to @c novaSuccess on success.
 */
novaStatus_t uniform_cpu_impl(const UniformCpuExecParams *params) {
  Tensor *ten = params->ten;
  const UniformVariant *variant = uniform_pick_variant(ten->dtype);
  if (variant == nullptr) {
    return (novaStatus_t){
        .err = novaDtypeNotSupported,
        .message = "No uniform operation for this data type.\n",
    };
  }
  novaStatus_t result = {0};
  variant->fn(params, &result);
  return result;
}

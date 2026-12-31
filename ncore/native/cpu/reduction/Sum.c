/**
 * @file Sum.c
 * @brief CPU leaf of the sum reduction.
 *
 * @details
 * Runs the portable implementation behind the dispatch ladder over
 * the canonical problem (see @c canonical.h ): the cast operand is
 * acquired first, empty and size-1 reductions settle directly, and
 * every other problem resolves its map from the canonical profile and
 * runs it.
 *
 * @see sum.h  Leaf declaration.
 */

#include <stdint.h>
#include <stdlib.h>

#include <immintrin.h>

#include <ncore/core/dtype.h>
#include <ncore/core/fp_utils.h>
#include <ncore/core/status.h>
#include <ncore/headeronly/macros.h>
#include <ncore/headeronly/ops/reduction/canonical.h>
#include <ncore/headeronly/ops/reduction/cast.h>
#include <ncore/headeronly/tensor_utils.h>
#include <ncore/native/cpu/layout/fill.h>
#include <ncore/native/cpu/reduction/sum.h>
#include <ncore/ops/reduction/punary.h>
#include <ncore/simd/simd.h>
#include <ncore/tensor.h>
#include <ncore/threading/parallel.h>
#include <ncore/threading/threads.h>

#include "FP8Tables.h"

typedef struct {
  const SumVariant *variants;
  size_t count;
} SumVariantTable;

/* =========================================================================
 * Macros
 * ========================================================================= */

/**
 * @def SUM_VARIANT
 * @brief One dispatch entry pairing an ISA mask with a map function.
 *
 * @param isa_mask  Instruction set mask the map requires.
 * @param map_fn    Map function invoked when the mask is supported.
 */
#define SUM_VARIANT(isa_mask, map_fn)                                          \
  {.base = {.isa = (isa_mask)}, .fn = (map_fn)}

/**
 * @def SUM_VARIANTS_WIDE
 * @brief Defines a four-tier contiguous variant table for a float type.
 *
 * @details
 * The wide tier pairs @ref SimdIsaAVX | @ref SimdIsaAVX2 with the
 * @c _avx_avx2 map, the pair every float wide map was compiled against.
 *
 * @param type  Dtype suffix of the generated table and map names.
 */
#define SUM_VARIANTS_WIDE(type)                                                \
  static const SumVariant sum_contiguous_variants_##type[] = {                 \
      SUM_VARIANT(SimdIsaAVX512F, sum_contiguous_map_##type##_avx512),         \
      SUM_VARIANT(SimdIsaAVX | SimdIsaAVX2,                                    \
                  sum_contiguous_map_##type##_avx_avx2),                       \
      SUM_VARIANT(SimdIsaSSE4_2, sum_contiguous_map_##type##_sse),             \
      SUM_VARIANT(SimdIsaNone, sum_contiguous_map_##type##_scalar),            \
  };

/**
 * @def SUM_VARIANTS_WIDE_AVX2
 * @brief Defines a four-tier contiguous variant table for a 32/64-bit integer type.
 *
 * @details
 * The wide tier pairs @ref SimdIsaAVX2 with the @c _avx2 map, the pair
 * every 32/64-bit integer wide map was compiled against; the AVX-512 tier
 * needs only the foundation ISA.
 *
 * @param type  Dtype suffix of the generated table and map names.
 */
#define SUM_VARIANTS_WIDE_AVX2(type)                                           \
  static const SumVariant sum_contiguous_variants_##type[] = {                 \
      SUM_VARIANT(SimdIsaAVX512F, sum_contiguous_map_##type##_avx512),         \
      SUM_VARIANT(SimdIsaAVX2, sum_contiguous_map_##type##_avx2),              \
      SUM_VARIANT(SimdIsaSSE4_2, sum_contiguous_map_##type##_sse),             \
      SUM_VARIANT(SimdIsaNone, sum_contiguous_map_##type##_scalar),            \
  };

/**
 * @def SUM_VARIANTS_WIDE_BW
 * @brief Defines a four-tier contiguous variant table for a byte/word type.
 *
 * @details
 * The AVX-512 tier needs the byte/word ISA; the wide tier pairs
 * @ref SimdIsaAVX2 with the @c _avx2 map.
 *
 * @param type  Dtype suffix of the generated table and map names.
 */
#define SUM_VARIANTS_WIDE_BW(type)                                             \
  static const SumVariant sum_contiguous_variants_##type[] = {                 \
      SUM_VARIANT(SimdIsaAVX512F | SimdIsaAVX512BW,                            \
                  sum_contiguous_map_##type##_avx512),                         \
      SUM_VARIANT(SimdIsaAVX2, sum_contiguous_map_##type##_avx2),              \
      SUM_VARIANT(SimdIsaSSE4_2, sum_contiguous_map_##type##_sse),             \
      SUM_VARIANT(SimdIsaNone, sum_contiguous_map_##type##_scalar),            \
  };

/**
 * @def SUM_VARIANTS_AVX512DQ
 * @brief Defines an AVX-512 DQ contiguous variant table for one type.
 *
 * @param type  Dtype suffix of the generated table and map names.
 */
#define SUM_VARIANTS_AVX512DQ(type)                                            \
  static const SumVariant sum_contiguous_variants_##type[] = {                 \
      SUM_VARIANT(SimdIsaAVX512F | SimdIsaAVX512DQ,                            \
                  sum_contiguous_map_##type##_avx512),                         \
      SUM_VARIANT(SimdIsaNone, sum_contiguous_map_##type##_scalar),            \
  };

/**
 * @def SUM_VARIANTS_AVX512F
 * @brief Defines an AVX-512F contiguous variant table for one type.
 *
 * @param type  Dtype suffix of the generated table and map names.
 */
#define SUM_VARIANTS_AVX512F(type)                                             \
  static const SumVariant sum_contiguous_variants_##type[] = {                 \
      SUM_VARIANT(SimdIsaAVX512F, sum_contiguous_map_##type##_avx512),         \
      SUM_VARIANT(SimdIsaNone, sum_contiguous_map_##type##_scalar),            \
  };

/**
 * @def SUM_VARIANTS_BF16_AVX10
 * @brief Defines the AVX10.2 contiguous variant table for bf16.
 */
#define SUM_VARIANTS_BF16_AVX10()                                              \
  static const SumVariant sum_contiguous_variants_bf16[] = {                   \
      SUM_VARIANT(SimdIsaAVX10_2 | SimdIsaAVX512F | SimdIsaAVX512DQ |          \
                      SimdIsaAVX512BF16,                                       \
                  sum_contiguous_map_bf16_avx10_2),                            \
      SUM_VARIANT(SimdIsaNone, sum_contiguous_map_bf16_scalar),                \
  };

/**
 * @def SUM_VARIANTS_SCALAR
 * @brief Defines a contiguous variant table with one portable scalar entry.
 *
 * @param type  Dtype suffix of the generated table and map names.
 */
#define SUM_VARIANTS_SCALAR(type)                                              \
  static const SumVariant sum_contiguous_variants_##type[] = {                 \
      SUM_VARIANT(SimdIsaNone, sum_contiguous_map_##type##_scalar),            \
  };

/**
 * @def SUM_VARIANT_TABLE_ENTRY
 * @brief One dtype entry of the contiguous variant table.
 *
 * @param dtype  Dtype tag enumerator used as the index.
 * @param type   Dtype suffix of the variant array to reference.
 */
#define SUM_VARIANT_TABLE_ENTRY(dtype, type)                                   \
  [dtype] = {.variants = sum_contiguous_variants_##type,                       \
             .count = SIMD_VARIANT_COUNT(sum_contiguous_variants_##type)},

/**
 * @def SUM_VARIANT_TABLES
 * @brief Defines the dtype-indexed table of contiguous variant arrays.
 */
#define SUM_VARIANT_TABLES()                                                   \
  static const SumVariantTable sum_contiguous_variant_tables[NUM_DTYPES] = {   \
      SUM_VARIANT_TABLE_ENTRY(Float64, f64) SUM_VARIANT_TABLE_ENTRY(           \
          Float32, f32) SUM_VARIANT_TABLE_ENTRY(Float16, fp16)                 \
          SUM_VARIANT_TABLE_ENTRY(BFloat16, bf16) SUM_VARIANT_TABLE_ENTRY(     \
              Float8E4M3fn, fp8e4m3) SUM_VARIANT_TABLE_ENTRY(Float8E5M2,       \
                                                             fp8e5m2)          \
              SUM_VARIANT_TABLE_ENTRY(Signed8, s8) SUM_VARIANT_TABLE_ENTRY(    \
                  UnSigned8, u8) SUM_VARIANT_TABLE_ENTRY(Signed16, s16)        \
                  SUM_VARIANT_TABLE_ENTRY(UnSigned16, u16)                     \
                      SUM_VARIANT_TABLE_ENTRY(Signed32, s32)                   \
                          SUM_VARIANT_TABLE_ENTRY(UnSigned32, u32)             \
                              SUM_VARIANT_TABLE_ENTRY(Signed64, s64)           \
                                  SUM_VARIANT_TABLE_ENTRY(UnSigned64, u64)};

/* =========================================================================
 * Accumulation families
 * ========================================================================= */

/**
 * @def DEFINE_SUM_CONVERT
 * @brief Emit the load and store conversions of one accumulation family.
 *
 * @details
 * Load widens one source element into the family accumulator; store narrows
 * the finished accumulator once, applying the family saturation rules. Every
 * native map shares these two helpers, so conversion and saturation are
 * defined once per dtype.
 */
#define DEFINE_SUM_CONVERT(suffix, acc_t, src_t, dst_t, load_expr, store_expr) \
  static inline acc_t sum_load_##suffix(src_t v) {                             \
    return STATIC_CAST(acc_t, load_expr);                                      \
  }                                                                            \
  static inline dst_t sum_store_##suffix(acc_t v) {                            \
    return STATIC_CAST(dst_t, store_expr);                                     \
  }

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wuseless-cast"

DEFINE_SUM_CONVERT(f64, float64, float64, float64, v, v)
DEFINE_SUM_CONVERT(f32, float32, float32, float32, v, v)
DEFINE_SUM_CONVERT(fp16, float32, float16, float16, fp16_to_float(v),
                   fp16_from_float(v))
DEFINE_SUM_CONVERT(bf16, float32, bfloat16, bfloat16, bf16_to_float(v),
                   bf16_from_float(v))
DEFINE_SUM_CONVERT(fp8e4m3, float32, float8_e4m3fn, float8_e4m3fn,
                   fp8e4m3fn_to_float(v), fp8e4m3fn_from_float(v))
DEFINE_SUM_CONVERT(fp8e5m2, float32, float8_e5m2, float8_e5m2,
                   fp8e5m2_to_float(v), fp8e5m2_from_float(v))
DEFINE_SUM_CONVERT(s8, int64, int8, int8, v,
                   (v < -128 ? -128 : (v > 127 ? 127 : v)))
DEFINE_SUM_CONVERT(u8, uint64, uint8, uint8, v, (v > 255 ? 255 : v))
DEFINE_SUM_CONVERT(s16, int64, int16, int16, v, v)
DEFINE_SUM_CONVERT(u16, uint64, uint16, uint16, v, v)
DEFINE_SUM_CONVERT(s32, int64, int32, int32, v, v)
DEFINE_SUM_CONVERT(u32, uint64, uint32, uint32, v, v)
DEFINE_SUM_CONVERT(s64, int64, int64, int64, v, v)
DEFINE_SUM_CONVERT(u64, uint64, uint64, uint64, v, v)

#pragma GCC diagnostic pop

#undef DEFINE_SUM_CONVERT

/**
 * @brief Advance one row-major odometer over a compacted group list.
 *
 * @details
 * Maintains the incremental source element offset alongside the coordinates,
 * so stepping to the next reduced coordinate is O(1) instead of a full
 * offset recomputation.
 *
 * @param[in,out] coords   Coordinates of the compacted groups.
 * @param[in]     dims     Size of each compacted group.
 * @param[in]     strides  Source element stride of each compacted group.
 * @param[in]     ndims    Number of compacted groups.
 * @param[in,out] off      Incremental source element offset.
 */
static inline void reduce_odometer_step(size_t *coords, const size_t *dims,
                                        const size_t *strides, size_t ndims,
                                        size_t *off) {
  for (size_t k = ndims; k-- > 0;) {
    if (++coords[k] < dims[k]) {
      *off += strides[k];
      return;
    }
    *off -= (dims[k] - 1) * strides[k];
    coords[k] = 0;
  }
}

/**
 * @def DEFINE_SUM_STRIDED_LOOP
 * @brief Emit a scalar strided loop for one accumulation family.
 *
 * @details
 * Walks the idle dims (one step per output element) and, for each,
 * accumulates every reduced element in @p acc_t (the widest type of
 * the family). Conversion and saturation come from the family helpers,
 * so they apply to the final result only.
 */
#define DEFINE_SUM_STRIDED_LOOP(suffix, acc_t, src_t, dst_t, member)           \
  static inline void sum_strided_loop_##suffix(                                \
      const Tensor *src, Tensor *dst, const ReduceCanonicalForm *form,         \
      novaStatus_t *status) {                                                  \
    const src_t *s = src->data.member + (src->offset / src->item_size);        \
    dst_t *d = dst->data.member + (dst->offset / dst->item_size);              \
    shape_t idle_dims = {};                                                    \
    shape_t reduce_dims = {};                                                  \
    for (size_t g = 0; g < form->ndims; ++g) {                                 \
      idle_dims[g] = form->reduced[g] ? 1 : form->src_dims[g];                 \
      reduce_dims[g] = form->reduced[g] ? form->src_dims[g] : 1;               \
    }                                                                          \
    coords_t idle_coords = {};                                                 \
    coords_t reduce_coords = {};                                               \
    for (size_t idle = 0; idle < form->idle_size; ++idle) {                    \
      size_t base_off = 0;                                                     \
      size_t dst_off = 0;                                                      \
      for (size_t g = 0; g < form->ndims; ++g) {                               \
        base_off += idle_coords[g] * form->src_strides[g];                     \
        if (!form->reduced[g]) {                                               \
          dst_off += idle_coords[g] * form->dst_strides[g];                    \
        }                                                                      \
      }                                                                        \
      acc_t acc = 0;                                                           \
      for (size_t item = 0; item < form->reduce_size; ++item) {                \
        size_t src_off = base_off;                                             \
        for (size_t g = 0; g < form->ndims; ++g) {                             \
          src_off += reduce_coords[g] * form->src_strides[g];                  \
        }                                                                      \
        acc += sum_load_##suffix(s[src_off]);                                  \
        odometer(reduce_coords, form->ndims, reduce_dims);                     \
      }                                                                        \
      d[dst_off] = sum_store_##suffix(acc);                                    \
      odometer(idle_coords, form->ndims, idle_dims);                           \
    }                                                                          \
    status->err = novaSuccess;                                                 \
    status->message = nova_get_error_msg(novaSuccess, nullptr);                \
  }

/**
 * @brief Compute the source and destination element offsets of one flat
 *        idle index.
 *
 * @details
 * Dense-suffix maps have every idle group as a prefix of the canonical
 * form, so the decomposition needs no group mask. This is the prefix
 * specialization of @ref reduce_group_offsets; both walk groups
 * innermost first.
 */
static inline void compute_offsets(size_t *offsets[2], size_t idle_ndims,
                                   size_t remaining,
                                   const ReduceCanonicalForm *form) {
  coords_t coords = {};
  for (size_t g = idle_ndims; g-- > 0;) {
    const size_t extent = form->src_dims[g];
    coords[g] = extent != 0 ? remaining % extent : 0;
    remaining = extent != 0 ? remaining / extent : 0;
    *offsets[0] += coords[g] * form->src_strides[g];
    *offsets[1] += coords[g] * form->dst_strides[g];
  }
}

/* =========================================================================
 * Chunked and column implementations
 * ========================================================================= */

#define SUM_STR1(x) #x
#define SUM_STR(x) SUM_STR1(x)

#ifdef NOVA_OPENMP
#define SUM_OPENMP_SETUP(status, dst, extent, batch)                           \
  auto threads = get_num_threads_from(ParallelComputeGroup, status);           \
  if ((status)->err != novaSuccess) {                                          \
    return;                                                                    \
  }                                                                            \
  const ReductionWork work = make_reduction_work(dst, extent, batch);          \
  const ParallelDecision decision = decide_reduction(&work, threads);          \
  _Pragma(SUM_STR(omp parallel for num_threads(decision.num_threads)           \
                  schedule(static) if (decision.go)))
#else
#define SUM_OPENMP_SETUP(status, dst, extent, batch)
#endif

/**
 * @brief Decompose a flat index over selected canonical groups.
 *
 * @details
 * Walks groups from the innermost outward; only groups marked in @p include
 * consume a digit of @p flat. Row-major order matches compute_offsets(),
 * while allowing idle groups that are not a contiguous prefix.
 *
 * @param[in]  flat        Flat index over the selected groups.
 * @param[in]  form        Canonical form of the problem.
 * @param[in]  upto        Exclusive upper group bound.
 * @param[in]  include     Per-group selection mask.
 * @param[out] src_off     Accumulated source element offset.
 * @param[out] dst_off     Accumulated destination element offset.
 */
static inline void reduce_group_offsets(size_t flat,
                                        const ReduceCanonicalForm *form,
                                        size_t upto,
                                        const bool include[NOVA_MAX_DIMS],
                                        size_t *src_off, size_t *dst_off) {
  for (size_t g = upto; g-- > 0;) {
    const size_t extent = form->src_dims[g];
    const bool selected = include[g] && extent != 0;
    const size_t coord = selected ? flat % extent : 0;
    if (selected) {
      flat /= extent;
    }
    *src_off += coord * form->src_strides[g];
    *dst_off += coord * form->dst_strides[g];
  }
}

/**
 * @def DEFINE_SUM_CHUNKED_MAP
 * @brief Emit a chunked reduction map for one accumulation family.
 *
 * @details
 * Requires @ref reduce_chunked_ok. The last group is a dense reduced run
 * of length L; earlier reduced groups are walked by an O(1) incremental
 * odometer, and each run is summed with four unrolled accumulators. Idle
 * elements are distributed across the compute pool.
 */
#define DEFINE_SUM_CHUNKED_MAP(suffix, acc_t, src_t, dst_t, member)            \
  static inline void sum_chunked_map_##suffix(const Tensor *src, Tensor *dst,  \
                                              const ReduceCanonicalForm *form, \
                                              novaStatus_t *status) {          \
    const src_t *s = src->data.member + (src->offset / src->item_size);        \
    dst_t *d = dst->data.member + (dst->offset / dst->item_size);              \
    const size_t last = form->ndims - 1;                                       \
    const size_t run = form->src_dims[last];                                   \
    const size_t run4 = run - (run % 4);                                       \
    size_t outer_dims[NOVA_MAX_DIMS] = {};                                     \
    size_t outer_strides[NOVA_MAX_DIMS] = {};                                  \
    size_t outer_nd = 0;                                                       \
    for (size_t g = 0; g < last; ++g) {                                        \
      if (form->reduced[g]) {                                                  \
        outer_dims[outer_nd] = form->src_dims[g];                              \
        outer_strides[outer_nd] = form->src_strides[g];                        \
        ++outer_nd;                                                            \
      }                                                                        \
    }                                                                          \
    size_t outer_count = 1;                                                    \
    for (size_t k = 0; k < outer_nd; ++k) {                                    \
      outer_count *= outer_dims[k];                                            \
    }                                                                          \
    bool idle_include[NOVA_MAX_DIMS] = {};                                     \
    for (size_t g = 0; g < form->ndims; ++g) {                                 \
      idle_include[g] = !form->reduced[g];                                     \
    }                                                                          \
    SUM_OPENMP_SETUP(status, dst, form->reduce_size, form->idle_size)          \
    for (size_t idle = 0; idle < form->idle_size; ++idle) {                    \
      size_t src_idle_off = 0;                                                 \
      size_t dst_off = 0;                                                      \
      reduce_group_offsets(idle, form, form->ndims, idle_include,              \
                           &src_idle_off, &dst_off);                           \
      acc_t total = 0;                                                         \
      size_t ocoord[NOVA_MAX_DIMS] = {};                                       \
      size_t ooff = 0;                                                         \
      for (size_t o = 0; o < outer_count; ++o) {                               \
        const src_t *row = s + src_idle_off + ooff;                            \
        acc_t a0 = 0;                                                          \
        acc_t a1 = 0;                                                          \
        acc_t a2 = 0;                                                          \
        acc_t a3 = 0;                                                          \
        size_t i = 0;                                                          \
        for (; i < run4; i += 4) {                                             \
          a0 += sum_load_##suffix(row[i]);                                     \
          a1 += sum_load_##suffix(row[i + 1]);                                 \
          a2 += sum_load_##suffix(row[i + 2]);                                 \
          a3 += sum_load_##suffix(row[i + 3]);                                 \
        }                                                                      \
        total += (a0 + a1) + (a2 + a3);                                        \
        for (; i < run; ++i) {                                                 \
          total += sum_load_##suffix(row[i]);                                  \
        }                                                                      \
        reduce_odometer_step(ocoord, outer_dims, outer_strides, outer_nd,      \
                             &ooff);                                           \
      }                                                                        \
      d[dst_off] = sum_store_##suffix(total);                                  \
    }                                                                          \
    status->err = novaSuccess;                                                 \
    status->message = nova_get_error_msg(novaSuccess, nullptr);                \
  }

/**
 * @def DEFINE_SUM_COLUMN_MAP
 * @brief Emit a column reduction map for one accumulation family.
 *
 * @details
 * Requires @ref reduce_column_ok. The last group is a dense idle run of
 * length J; reduced coordinates are walked by an O(1) incremental odometer
 * while a fixed accumulator tile of at most 1024 elements accumulates each
 * J-block. Output tiles are distributed across the compute pool.
 */
#define DEFINE_SUM_COLUMN_MAP(suffix, acc_t, src_t, dst_t, member)             \
  static inline void sum_column_map_##suffix(const Tensor *src, Tensor *dst,   \
                                             const ReduceCanonicalForm *form,  \
                                             novaStatus_t *status) {           \
    const src_t *s = src->data.member + (src->offset / src->item_size);        \
    dst_t *d = dst->data.member + (dst->offset / dst->item_size);              \
    const size_t last = form->ndims - 1;                                       \
    const size_t j_len = form->src_dims[last];                                 \
    const size_t block = j_len < 256 ? j_len : 256;                            \
    const size_t tiles_per_outer = (j_len + block - 1) / block;                \
    const size_t outer_idle = form->idle_size / j_len;                         \
    const size_t tiles = outer_idle * tiles_per_outer;                         \
    bool idle_include[NOVA_MAX_DIMS] = {};                                     \
    for (size_t g = 0; g < last; ++g) {                                        \
      idle_include[g] = !form->reduced[g];                                     \
    }                                                                          \
    size_t red_dims[NOVA_MAX_DIMS] = {};                                       \
    size_t red_strides[NOVA_MAX_DIMS] = {};                                    \
    size_t red_nd = 0;                                                         \
    for (size_t g = 0; g < last; ++g) {                                        \
      if (form->reduced[g]) {                                                  \
        red_dims[red_nd] = form->src_dims[g];                                  \
        red_strides[red_nd] = form->src_strides[g];                            \
        ++red_nd;                                                              \
      }                                                                        \
    }                                                                          \
    SUM_OPENMP_SETUP(status, dst, form->reduce_size * block, tiles)            \
    for (size_t tile = 0; tile < tiles; ++tile) {                              \
      const size_t oi = tile / tiles_per_outer;                                \
      const size_t tb = tile % tiles_per_outer;                                \
      const size_t j0 = tb * block;                                            \
      const size_t b = j_len - j0 < block ? j_len - j0 : block;                \
      size_t src_outer_off = 0;                                                \
      size_t dst_outer_off = 0;                                                \
      reduce_group_offsets(oi, form, last, idle_include, &src_outer_off,       \
                           &dst_outer_off);                                    \
      const src_t *base = s + src_outer_off + j0;                              \
      dst_t *out = d + dst_outer_off + j0;                                     \
      acc_t acc[256];                                                          \
      for (size_t j = 0; j < b; ++j) {                                         \
        acc[j] = 0;                                                            \
      }                                                                        \
      size_t rcoord[NOVA_MAX_DIMS] = {};                                       \
      size_t roff = 0;                                                         \
      for (size_t r = 0; r < form->reduce_size; ++r) {                         \
        const src_t *row = base + roff;                                        \
        for (size_t j = 0; j < b; ++j) {                                       \
          acc[j] += sum_load_##suffix(row[j]);                                 \
        }                                                                      \
        reduce_odometer_step(rcoord, red_dims, red_strides, red_nd, &roff);    \
      }                                                                        \
      for (size_t j = 0; j < b; ++j) {                                         \
        out[j] = sum_store_##suffix(acc[j]);                                   \
      }                                                                        \
    }                                                                          \
    status->err = novaSuccess;                                                 \
    status->message = nova_get_error_msg(novaSuccess, nullptr);                \
  }

/**
 * @def DEFINE_SUM_MAPS
 * @brief Emit the strided, chunked, and column maps of one dtype family.
 */
#define DEFINE_SUM_MAPS(suffix, acc_t, src_t, dst_t, member)                   \
  DEFINE_SUM_STRIDED_LOOP(suffix, acc_t, src_t, dst_t, member)                 \
  DEFINE_SUM_CHUNKED_MAP(suffix, acc_t, src_t, dst_t, member)                  \
  DEFINE_SUM_COLUMN_MAP(suffix, acc_t, src_t, dst_t, member)

DEFINE_SUM_MAPS(f64, float64, float64, float64, f64)
DEFINE_SUM_MAPS(f32, float32, float32, float32, f32)
DEFINE_SUM_MAPS(fp16, float32, float16, float16, half)
DEFINE_SUM_MAPS(bf16, float32, bfloat16, bfloat16, bf16)
DEFINE_SUM_MAPS(fp8e4m3, float32, float8_e4m3fn, float8_e4m3fn, fp8e4m3fn)
DEFINE_SUM_MAPS(fp8e5m2, float32, float8_e5m2, float8_e5m2, fp8e5m2)
DEFINE_SUM_MAPS(s8, int64, int8, int8, s8)
DEFINE_SUM_MAPS(u8, uint64, uint8, uint8, u8)
DEFINE_SUM_MAPS(s16, int64, int16, int16, s16)
DEFINE_SUM_MAPS(u16, uint64, uint16, uint16, u16)
DEFINE_SUM_MAPS(s32, int64, int32, int32, s32)
DEFINE_SUM_MAPS(u32, uint64, uint32, uint32, u32)
DEFINE_SUM_MAPS(s64, int64, int64, int64, s64)
DEFINE_SUM_MAPS(u64, uint64, uint64, uint64, u64)
#undef DEFINE_SUM_MAPS
#undef DEFINE_SUM_STRIDED_LOOP
#undef DEFINE_SUM_CHUNKED_MAP
#undef DEFINE_SUM_COLUMN_MAP

/**
 * @struct SumMapFamily
 * @brief Variant descriptors of the non-suffix-dense canonical profiles.
 */
typedef struct {
  SumVariant strided; ///< Portable fallback for any canonical form.
  SumVariant chunked; ///< Dense reduced inner run.
  SumVariant column;  ///< Dense idle suffix.
} SumMapFamily;

/**
 * @var sum_map_families
 * @brief Variant descriptors of each dtype accumulation family, by tag.
 */
static const SumMapFamily sum_map_families[NUM_DTYPES] = {
    [Float64] =
        {
            .strided = SUM_VARIANT(SimdIsaNone, sum_strided_loop_f64),
            .chunked = SUM_VARIANT(SimdIsaNone, sum_chunked_map_f64),
            .column = SUM_VARIANT(SimdIsaNone, sum_column_map_f64),
        },
    [Float32] =
        {
            .strided = SUM_VARIANT(SimdIsaNone, sum_strided_loop_f32),
            .chunked = SUM_VARIANT(SimdIsaNone, sum_chunked_map_f32),
            .column = SUM_VARIANT(SimdIsaNone, sum_column_map_f32),
        },
    [Float16] =
        {
            .strided = SUM_VARIANT(SimdIsaNone, sum_strided_loop_fp16),
            .chunked = SUM_VARIANT(SimdIsaNone, sum_chunked_map_fp16),
            .column = SUM_VARIANT(SimdIsaNone, sum_column_map_fp16),
        },
    [BFloat16] =
        {
            .strided = SUM_VARIANT(SimdIsaNone, sum_strided_loop_bf16),
            .chunked = SUM_VARIANT(SimdIsaNone, sum_chunked_map_bf16),
            .column = SUM_VARIANT(SimdIsaNone, sum_column_map_bf16),
        },
    [Float8E4M3fn] =
        {
            .strided = SUM_VARIANT(SimdIsaNone, sum_strided_loop_fp8e4m3),
            .chunked = SUM_VARIANT(SimdIsaNone, sum_chunked_map_fp8e4m3),
            .column = SUM_VARIANT(SimdIsaNone, sum_column_map_fp8e4m3),
        },
    [Float8E5M2] =
        {
            .strided = SUM_VARIANT(SimdIsaNone, sum_strided_loop_fp8e5m2),
            .chunked = SUM_VARIANT(SimdIsaNone, sum_chunked_map_fp8e5m2),
            .column = SUM_VARIANT(SimdIsaNone, sum_column_map_fp8e5m2),
        },
    [Signed8] =
        {
            .strided = SUM_VARIANT(SimdIsaNone, sum_strided_loop_s8),
            .chunked = SUM_VARIANT(SimdIsaNone, sum_chunked_map_s8),
            .column = SUM_VARIANT(SimdIsaNone, sum_column_map_s8),
        },
    [UnSigned8] =
        {
            .strided = SUM_VARIANT(SimdIsaNone, sum_strided_loop_u8),
            .chunked = SUM_VARIANT(SimdIsaNone, sum_chunked_map_u8),
            .column = SUM_VARIANT(SimdIsaNone, sum_column_map_u8),
        },
    [Signed16] =
        {
            .strided = SUM_VARIANT(SimdIsaNone, sum_strided_loop_s16),
            .chunked = SUM_VARIANT(SimdIsaNone, sum_chunked_map_s16),
            .column = SUM_VARIANT(SimdIsaNone, sum_column_map_s16),
        },
    [UnSigned16] =
        {
            .strided = SUM_VARIANT(SimdIsaNone, sum_strided_loop_u16),
            .chunked = SUM_VARIANT(SimdIsaNone, sum_chunked_map_u16),
            .column = SUM_VARIANT(SimdIsaNone, sum_column_map_u16),
        },
    [Signed32] =
        {
            .strided = SUM_VARIANT(SimdIsaNone, sum_strided_loop_s32),
            .chunked = SUM_VARIANT(SimdIsaNone, sum_chunked_map_s32),
            .column = SUM_VARIANT(SimdIsaNone, sum_column_map_s32),
        },
    [UnSigned32] =
        {
            .strided = SUM_VARIANT(SimdIsaNone, sum_strided_loop_u32),
            .chunked = SUM_VARIANT(SimdIsaNone, sum_chunked_map_u32),
            .column = SUM_VARIANT(SimdIsaNone, sum_column_map_u32),
        },
    [Signed64] =
        {
            .strided = SUM_VARIANT(SimdIsaNone, sum_strided_loop_s64),
            .chunked = SUM_VARIANT(SimdIsaNone, sum_chunked_map_s64),
            .column = SUM_VARIANT(SimdIsaNone, sum_column_map_s64),
        },
    [UnSigned64] =
        {
            .strided = SUM_VARIANT(SimdIsaNone, sum_strided_loop_u64),
            .chunked = SUM_VARIANT(SimdIsaNone, sum_chunked_map_u64),
            .column = SUM_VARIANT(SimdIsaNone, sum_column_map_u64),
        },
};

/**
 * @brief Report whether the native CPU sum supports a compute dtype.
 *
 * @param[in] dtype  Compute dtype tag to evaluate.
 *
 * @return @c true when a map family exists for @p dtype.
 */
static inline bool sum_dtype_supported(DTypeTag dtype) {
  return dtype < NUM_DTYPES && sum_map_families[dtype].strided.fn != nullptr;
}

/* =========================================================================
 * Contiguous implementations
 * ========================================================================= */

/**
 * @typedef SumRunFn
 * @brief Vector body for a range of contiguous reduction rows.
 */
typedef void (*SumRunFn)(const Tensor *src, Tensor *dst,
                         const ReduceCanonicalForm *form, size_t idle_begin,
                         size_t idle_end);

/**
 * @brief Dispatch a contiguous reduction body across idle-row ranges.
 *
 * @details
 * Keeps OpenMP in baseline code and calls @p run through a function pointer,
 * so an outlined parallel loop never contains instructions for a stronger
 * target than the build baseline.
 *
 * @param[in]     run     Target-specific body for one range of idle rows.
 * @param[in]     src     Source operand.
 * @param[in,out] dst     Destination operand.
 * @param[in]     form    Canonical form of the problem.
 * @param[in,out] status  Receives the operation status.
 */
static inline void sum_dispatch_runs(SumRunFn run, const Tensor *src,
                                     Tensor *dst,
                                     const ReduceCanonicalForm *form,
                                     novaStatus_t *status) {
  const size_t idle_count = form->idle_size;
#ifdef NOVA_OPENMP
  auto threads = get_num_threads_from(ParallelComputeGroup, status);
  if (status->err != novaSuccess) {
    return;
  }
  const ReductionWork work =
      make_reduction_work(dst, form->reduce_size, idle_count);
  const ParallelDecision decision = decide_reduction(&work, threads);
  if (decision.go && decision.num_threads > 1 && idle_count > 1) {
    const size_t chunk =
        (idle_count + decision.num_threads - 1) / decision.num_threads;
#pragma omp parallel for num_threads(decision.num_threads) schedule(static)
    for (size_t idle_begin = 0; idle_begin < idle_count; idle_begin += chunk) {
      const size_t idle_end =
          idle_begin + chunk < idle_count ? idle_begin + chunk : idle_count;
      run(src, dst, form, idle_begin, idle_end);
    }
    status->err = novaSuccess;
    status->message = nova_get_error_msg(novaSuccess, nullptr);
    return;
  }
#endif
  run(src, dst, form, 0, idle_count);
  status->err = novaSuccess;
  status->message = nova_get_error_msg(novaSuccess, nullptr);
}

/**
 * @brief Sum a contiguous f64 range over reduced dims.
 *
 * Requires: SSE4.2
 *
 * @param[in]      src         Source operand, dense reduced runs.
 * @param[in,out]  dst         Destination operand.
 * @param[in]      form        Canonical form of the problem.
 * @param[in]      idle_begin  First idle row in the range.
 * @param[in]      idle_end    One past the last idle row in the range.
 */
[[gnu::target("sse4.2")]] static void
sum_f64_run_sse(const Tensor *src, Tensor *dst, const ReduceCanonicalForm *form,
                size_t idle_begin, size_t idle_end) {
  const size_t step = NOVA_SIMD_F64_WITH_SSE;
  const size_t unroll_step = step * 4;
  const float64 *s = src->data.f64 + (src->offset / src->item_size);
  float64 *d = dst->data.f64 + (dst->offset / dst->item_size);
  const size_t run = form->reduce_size;
  const size_t n_unroll = run - (run % unroll_step);
  const size_t n = run - (run % step);
  const size_t idle_ndims = form->ndims != 0 ? form->ndims - 1 : 0;

  for (size_t idle = idle_begin; idle < idle_end; ++idle) {
    size_t src_off = 0;
    size_t dst_off = 0;
    size_t *offsets[2] = {&src_off, &dst_off};
    compute_offsets(offsets, idle_ndims, idle, form);
    const float64 *row = s + src_off;

    __m128d r0 = _mm_setzero_pd();
    __m128d r1 = _mm_setzero_pd();
    __m128d r2 = _mm_setzero_pd();
    __m128d r3 = _mm_setzero_pd();

    size_t i = 0;
    for (; i < n_unroll; i += unroll_step) {
      r0 = _mm_add_pd(r0, _mm_loadu_pd(&row[i]));
      r1 = _mm_add_pd(r1, _mm_loadu_pd(&row[i + step]));
      r2 = _mm_add_pd(r2, _mm_loadu_pd(&row[i + (step * 2)]));
      r3 = _mm_add_pd(r3, _mm_loadu_pd(&row[i + (step * 3)]));
    }

    r0 = _mm_add_pd(_mm_add_pd(r0, r1), _mm_add_pd(r2, r3));

    for (; i < n; i += step) {
      r0 = _mm_add_pd(r0, _mm_loadu_pd(&row[i]));
    }

    __m128d high = _mm_unpackhi_pd(r0, r0);
    float64 total = _mm_cvtsd_f64(_mm_add_sd(r0, high));

    for (; i < run; ++i) {
      total += row[i];
    }
    d[dst_off] = total;
  }
}

/**
 * @brief Sum a contiguous f64 tensor over reduced dims.
 *
 * @param[in]      src    Source operand, dense reduced run.
 * @param[in,out]  dst    Destination operand.
 * @param[in]      form   Canonical form of the problem.
 * @param[in,out]  status Receives the operation status.
 *
 * @pre @p status must not be @c nullptr.
 */
static inline void sum_contiguous_map_f64_sse(const Tensor *src, Tensor *dst,
                                              const ReduceCanonicalForm *form,
                                              novaStatus_t *status) {
  sum_dispatch_runs(sum_f64_run_sse, src, dst, form, status);
}

/**
 * @brief Sum a contiguous f32 range over reduced dims.
 *
 * Requires: SSE4.2
 *
 * @param[in]      src         Source operand, dense reduced runs.
 * @param[in,out]  dst         Destination operand.
 * @param[in]      form        Canonical form of the problem.
 * @param[in]      idle_begin  First idle row in the range.
 * @param[in]      idle_end    One past the last idle row in the range.
 */
[[gnu::target("sse4.2")]] static void
sum_f32_run_sse(const Tensor *src, Tensor *dst, const ReduceCanonicalForm *form,
                size_t idle_begin, size_t idle_end) {
  const size_t step = NOVA_SIMD_F32_WITH_SSE;
  const size_t unroll_step = step * 4;
  const float32 *s = src->data.f32 + (src->offset / src->item_size);
  float32 *d = dst->data.f32 + (dst->offset / dst->item_size);
  const size_t run = form->reduce_size;
  const size_t n_unroll = run - (run % unroll_step);
  const size_t n = run - (run % step);
  const size_t idle_ndims = form->ndims != 0 ? form->ndims - 1 : 0;

  for (size_t idle = idle_begin; idle < idle_end; ++idle) {
    size_t src_off = 0;
    size_t dst_off = 0;
    size_t *offsets[2] = {&src_off, &dst_off};
    compute_offsets(offsets, idle_ndims, idle, form);
    const float32 *row = s + src_off;

    __m128 r0 = _mm_setzero_ps();
    __m128 r1 = _mm_setzero_ps();
    __m128 r2 = _mm_setzero_ps();
    __m128 r3 = _mm_setzero_ps();

    size_t i = 0;
    for (; i < n_unroll; i += unroll_step) {
      r0 = _mm_add_ps(r0, _mm_loadu_ps(&row[i]));
      r1 = _mm_add_ps(r1, _mm_loadu_ps(&row[i + step]));
      r2 = _mm_add_ps(r2, _mm_loadu_ps(&row[i + (step * 2)]));
      r3 = _mm_add_ps(r3, _mm_loadu_ps(&row[i + (step * 3)]));
    }

    r0 = _mm_add_ps(_mm_add_ps(r0, r1), _mm_add_ps(r2, r3));

    for (; i < n; i += step) {
      r0 = _mm_add_ps(r0, _mm_loadu_ps(&row[i]));
    }

    __m128 r0_hadd = _mm_hadd_ps(r0, r0);
    r0_hadd = _mm_hadd_ps(r0_hadd, r0_hadd);
    float32 total = _mm_cvtss_f32(r0_hadd);

    for (; i < run; ++i) {
      total += row[i];
    }
    d[dst_off] = total;
  }
}

/**
 * @brief Sum a contiguous f32 tensor over reduced dims.
 *
 * @param[in]      src    Source operand, dense reduced run.
 * @param[in,out]  dst    Destination operand.
 * @param[in]      form   Canonical form of the problem.
 * @param[in,out]  status Receives the operation status.
 *
 * @pre @p status must not be @c nullptr.
 */
static inline void sum_contiguous_map_f32_sse(const Tensor *src, Tensor *dst,
                                              const ReduceCanonicalForm *form,
                                              novaStatus_t *status) {
  sum_dispatch_runs(sum_f32_run_sse, src, dst, form, status);
}

/**
 * @brief Sum a contiguous f64 range over reduced dims.
 *
 * Requires: AVX/AVX2
 *
 * @param[in]      src         Source operand, dense reduced runs.
 * @param[in,out]  dst         Destination operand.
 * @param[in]      form        Canonical form of the problem.
 * @param[in]      idle_begin  First idle row in the range.
 * @param[in]      idle_end    One past the last idle row in the range.
 */
[[gnu::target("avx,avx2")]] static void
sum_f64_run_avx_avx2(const Tensor *src, Tensor *dst,
                     const ReduceCanonicalForm *form, size_t idle_begin,
                     size_t idle_end) {
  const size_t step = NOVA_SIMD_F64_WITH_AVX_AVX2;
  const size_t unroll_step = step * 4;
  const float64 *s = src->data.f64 + (src->offset / src->item_size);
  float64 *d = dst->data.f64 + (dst->offset / dst->item_size);
  const size_t run = form->reduce_size;
  const size_t n_unroll = run - (run % unroll_step);
  const size_t n = run - (run % step);
  const size_t idle_ndims = form->ndims != 0 ? form->ndims - 1 : 0;

  for (size_t idle = idle_begin; idle < idle_end; ++idle) {
    size_t src_off = 0;
    size_t dst_off = 0;
    size_t *offsets[2] = {&src_off, &dst_off};
    compute_offsets(offsets, idle_ndims, idle, form);
    const float64 *row = s + src_off;

    __m256d r0 = _mm256_setzero_pd();
    __m256d r1 = _mm256_setzero_pd();
    __m256d r2 = _mm256_setzero_pd();
    __m256d r3 = _mm256_setzero_pd();

    size_t i = 0;
    for (; i < n_unroll; i += unroll_step) {
      r0 = _mm256_add_pd(r0, _mm256_loadu_pd(&row[i]));
      r1 = _mm256_add_pd(r1, _mm256_loadu_pd(&row[i + step]));
      r2 = _mm256_add_pd(r2, _mm256_loadu_pd(&row[i + (step * 2)]));
      r3 = _mm256_add_pd(r3, _mm256_loadu_pd(&row[i + (step * 3)]));
    }

    r0 = _mm256_add_pd(_mm256_add_pd(r0, r1), _mm256_add_pd(r2, r3));

    for (; i < n; i += step) {
      r0 = _mm256_add_pd(r0, _mm256_loadu_pd(&row[i]));
    }

    __m128d half =
        _mm_add_pd(_mm256_castpd256_pd128(r0), _mm256_extractf128_pd(r0, 1));
    __m128d high = _mm_unpackhi_pd(half, half);
    float64 total = _mm_cvtsd_f64(_mm_add_sd(half, high));

    for (; i < run; ++i) {
      total += row[i];
    }
    d[dst_off] = total;
  }
}

/**
 * @brief Sum a contiguous f64 tensor over reduced dims.
 *
 * @param[in]      src    Source operand, dense reduced run.
 * @param[in,out]  dst    Destination operand.
 * @param[in]      form   Canonical form of the problem.
 * @param[in,out]  status Receives the operation status.
 *
 * @pre @p status must not be @c nullptr.
 */
static inline void
sum_contiguous_map_f64_avx_avx2(const Tensor *src, Tensor *dst,
                                const ReduceCanonicalForm *form,
                                novaStatus_t *status) {
  sum_dispatch_runs(sum_f64_run_avx_avx2, src, dst, form, status);
}

/**
 * @brief Sum a contiguous f32 range over reduced dims.
 *
 * Requires: AVX/AVX2
 *
 * @param[in]      src         Source operand, dense reduced runs.
 * @param[in,out]  dst         Destination operand.
 * @param[in]      form        Canonical form of the problem.
 * @param[in]      idle_begin  First idle row in the range.
 * @param[in]      idle_end    One past the last idle row in the range.
 */
[[gnu::target("avx,avx2")]] static void
sum_f32_run_avx_avx2(const Tensor *src, Tensor *dst,
                     const ReduceCanonicalForm *form, size_t idle_begin,
                     size_t idle_end) {
  const size_t step = NOVA_SIMD_F32_WITH_AVX_AVX2;
  const size_t unroll_step = step * 4;
  const float32 *s = src->data.f32 + (src->offset / src->item_size);
  float32 *d = dst->data.f32 + (dst->offset / dst->item_size);
  const size_t run = form->reduce_size;
  const size_t n_unroll = run - (run % unroll_step);
  const size_t n = run - (run % step);
  const size_t idle_ndims = form->ndims != 0 ? form->ndims - 1 : 0;

  for (size_t idle = idle_begin; idle < idle_end; ++idle) {
    size_t src_off = 0;
    size_t dst_off = 0;
    size_t *offsets[2] = {&src_off, &dst_off};
    compute_offsets(offsets, idle_ndims, idle, form);
    const float32 *row = s + src_off;

    __m256 r0 = _mm256_setzero_ps();
    __m256 r1 = _mm256_setzero_ps();
    __m256 r2 = _mm256_setzero_ps();
    __m256 r3 = _mm256_setzero_ps();

    size_t i = 0;
    for (; i < n_unroll; i += unroll_step) {
      r0 = _mm256_add_ps(r0, _mm256_loadu_ps(&row[i]));
      r1 = _mm256_add_ps(r1, _mm256_loadu_ps(&row[i + step]));
      r2 = _mm256_add_ps(r2, _mm256_loadu_ps(&row[i + (step * 2)]));
      r3 = _mm256_add_ps(r3, _mm256_loadu_ps(&row[i + (step * 3)]));
    }

    r0 = _mm256_add_ps(_mm256_add_ps(r0, r1), _mm256_add_ps(r2, r3));

    for (; i < n; i += step) {
      r0 = _mm256_add_ps(r0, _mm256_loadu_ps(&row[i]));
    }

    __m128 half =
        _mm_add_ps(_mm256_castps256_ps128(r0), _mm256_extractf128_ps(r0, 1));
    half = _mm_hadd_ps(half, half);
    half = _mm_hadd_ps(half, half);
    float32 total = _mm_cvtss_f32(half);

    for (; i < run; ++i) {
      total += row[i];
    }
    d[dst_off] = total;
  }
}

/**
 * @brief Sum a contiguous f32 tensor over reduced dims.
 *
 * @param[in]      src    Source operand, dense reduced run.
 * @param[in,out]  dst    Destination operand.
 * @param[in]      form   Canonical form of the problem.
 * @param[in,out]  status Receives the operation status.
 *
 * @pre @p status must not be @c nullptr.
 */
static inline void
sum_contiguous_map_f32_avx_avx2(const Tensor *src, Tensor *dst,
                                const ReduceCanonicalForm *form,
                                novaStatus_t *status) {
  sum_dispatch_runs(sum_f32_run_avx_avx2, src, dst, form, status);
}

/**
 * @brief Sum a contiguous f64 range over reduced dims.
 *
 * Requires: AVX512F
 *
 * @param[in]      src         Source operand, dense reduced runs.
 * @param[in,out]  dst         Destination operand.
 * @param[in]      form        Canonical form of the problem.
 * @param[in]      idle_begin  First idle row in the range.
 * @param[in]      idle_end    One past the last idle row in the range.
 */
[[gnu::target("avx512f")]] static void
sum_f64_run_avx512(const Tensor *src, Tensor *dst,
                   const ReduceCanonicalForm *form, size_t idle_begin,
                   size_t idle_end) {
  const size_t step = NOVA_SIMD_F64_WITH_AVX512F;
  const size_t unroll_step = step * 8;
  const float64 *s = src->data.f64 + (src->offset / src->item_size);
  float64 *d = dst->data.f64 + (dst->offset / dst->item_size);
  const size_t run = form->reduce_size;
  const size_t n_unroll = run - (run % unroll_step);
  const size_t n = run - (run % step);
  const size_t idle_ndims = form->ndims != 0 ? form->ndims - 1 : 0;

  for (size_t idle = idle_begin; idle < idle_end; ++idle) {
    size_t src_off = 0;
    size_t dst_off = 0;
    size_t *offsets[2] = {&src_off, &dst_off};
    compute_offsets(offsets, idle_ndims, idle, form);
    const float64 *row = s + src_off;

    __m512d r0 = _mm512_setzero_pd();
    __m512d r1 = _mm512_setzero_pd();
    __m512d r2 = _mm512_setzero_pd();
    __m512d r3 = _mm512_setzero_pd();
    __m512d r4 = _mm512_setzero_pd();
    __m512d r5 = _mm512_setzero_pd();
    __m512d r6 = _mm512_setzero_pd();
    __m512d r7 = _mm512_setzero_pd();

    size_t i = 0;
    for (; i < n_unroll; i += unroll_step) {
      r0 = _mm512_add_pd(r0, _mm512_loadu_pd(&row[i]));
      r1 = _mm512_add_pd(r1, _mm512_loadu_pd(&row[i + step]));
      r2 = _mm512_add_pd(r2, _mm512_loadu_pd(&row[i + (step * 2)]));
      r3 = _mm512_add_pd(r3, _mm512_loadu_pd(&row[i + (step * 3)]));
      r4 = _mm512_add_pd(r4, _mm512_loadu_pd(&row[i + (step * 4)]));
      r5 = _mm512_add_pd(r5, _mm512_loadu_pd(&row[i + (step * 5)]));
      r6 = _mm512_add_pd(r6, _mm512_loadu_pd(&row[i + (step * 6)]));
      r7 = _mm512_add_pd(r7, _mm512_loadu_pd(&row[i + (step * 7)]));
    }

    r0 = _mm512_add_pd(
        _mm512_add_pd(_mm512_add_pd(r0, r1), _mm512_add_pd(r2, r3)),
        _mm512_add_pd(_mm512_add_pd(r4, r5), _mm512_add_pd(r6, r7)));

    for (; i < n; i += step) {
      r0 = _mm512_add_pd(r0, _mm512_loadu_pd(&row[i]));
    }

    float64 total = _mm512_reduce_add_pd(r0);

    for (; i < run; ++i) {
      total += row[i];
    }
    d[dst_off] = total;
  }
}

/**
 * @brief Sum a contiguous f64 tensor over reduced dims.
 *
 * @param[in]      src    Source operand, dense reduced run.
 * @param[in,out]  dst    Destination operand.
 * @param[in]      form   Canonical form of the problem.
 * @param[in,out]  status Receives the operation status.
 *
 * @pre @p status must not be @c nullptr.
 */
static inline void
sum_contiguous_map_f64_avx512(const Tensor *src, Tensor *dst,
                              const ReduceCanonicalForm *form,
                              novaStatus_t *status) {
  sum_dispatch_runs(sum_f64_run_avx512, src, dst, form, status);
}

/**
 * @brief Sum a contiguous f32 range over reduced dims.
 *
 * Requires: AVX512F
 *
 * @param[in]      src         Source operand, dense reduced runs.
 * @param[in,out]  dst         Destination operand.
 * @param[in]      form        Canonical form of the problem.
 * @param[in]      idle_begin  First idle row in the range.
 * @param[in]      idle_end    One past the last idle row in the range.
 */
[[gnu::target("avx512f")]] static void
sum_f32_run_avx512(const Tensor *src, Tensor *dst,
                   const ReduceCanonicalForm *form, size_t idle_begin,
                   size_t idle_end) {
  const size_t step = NOVA_SIMD_F32_WITH_AVX512F;
  const size_t unroll_step = step * 8;
  const float32 *s = src->data.f32 + (src->offset / src->item_size);
  float32 *d = dst->data.f32 + (dst->offset / dst->item_size);
  const size_t run = form->reduce_size;
  const size_t n_unroll = run - (run % unroll_step);
  const size_t n = run - (run % step);
  const size_t idle_ndims = form->ndims != 0 ? form->ndims - 1 : 0;

  for (size_t idle = idle_begin; idle < idle_end; ++idle) {
    size_t src_off = 0;
    size_t dst_off = 0;
    size_t *offsets[2] = {&src_off, &dst_off};
    compute_offsets(offsets, idle_ndims, idle, form);
    const float32 *row = s + src_off;

    __m512 r0 = _mm512_setzero_ps();
    __m512 r1 = _mm512_setzero_ps();
    __m512 r2 = _mm512_setzero_ps();
    __m512 r3 = _mm512_setzero_ps();
    __m512 r4 = _mm512_setzero_ps();
    __m512 r5 = _mm512_setzero_ps();
    __m512 r6 = _mm512_setzero_ps();
    __m512 r7 = _mm512_setzero_ps();

    size_t i = 0;
    for (; i < n_unroll; i += unroll_step) {
      r0 = _mm512_add_ps(r0, _mm512_loadu_ps(&row[i]));
      r1 = _mm512_add_ps(r1, _mm512_loadu_ps(&row[i + step]));
      r2 = _mm512_add_ps(r2, _mm512_loadu_ps(&row[i + (step * 2)]));
      r3 = _mm512_add_ps(r3, _mm512_loadu_ps(&row[i + (step * 3)]));
      r4 = _mm512_add_ps(r4, _mm512_loadu_ps(&row[i + (step * 4)]));
      r5 = _mm512_add_ps(r5, _mm512_loadu_ps(&row[i + (step * 5)]));
      r6 = _mm512_add_ps(r6, _mm512_loadu_ps(&row[i + (step * 6)]));
      r7 = _mm512_add_ps(r7, _mm512_loadu_ps(&row[i + (step * 7)]));
    }

    r0 = _mm512_add_ps(
        _mm512_add_ps(_mm512_add_ps(r0, r1), _mm512_add_ps(r2, r3)),
        _mm512_add_ps(_mm512_add_ps(r4, r5), _mm512_add_ps(r6, r7)));

    for (; i < n; i += step) {
      r0 = _mm512_add_ps(r0, _mm512_loadu_ps(&row[i]));
    }

    float32 total = _mm512_reduce_add_ps(r0);

    for (; i < run; ++i) {
      total += row[i];
    }
    d[dst_off] = total;
  }
}

/**
 * @brief Sum a contiguous f32 tensor over reduced dims.
 *
 * @param[in]      src    Source operand, dense reduced run.
 * @param[in,out]  dst    Destination operand.
 * @param[in]      form   Canonical form of the problem.
 * @param[in,out]  status Receives the operation status.
 *
 * @pre @p status must not be @c nullptr.
 */
static inline void
sum_contiguous_map_f32_avx512(const Tensor *src, Tensor *dst,
                              const ReduceCanonicalForm *form,
                              novaStatus_t *status) {
  sum_dispatch_runs(sum_f32_run_avx512, src, dst, form, status);
}

/**
 * @brief Sum a contiguous fp16 range over reduced dims.
 *
 * Requires: AVX512F,  AVX512DQ
 *
 * @param[in]      src         Source operand, dense reduced runs.
 * @param[in,out]  dst         Destination operand.
 * @param[in]      form        Canonical form of the problem.
 * @param[in]      idle_begin  First idle row in the range.
 * @param[in]      idle_end    One past the last idle row in the range.
 */
[[gnu::target("avx512f,avx512dq")]] static void
sum_fp16_run_avx512(const Tensor *src, Tensor *dst,
                    const ReduceCanonicalForm *form, size_t idle_begin,
                    size_t idle_end) {
  const size_t step = NOVA_SIMD_FP16_WITH_AVX512F;
  const size_t unroll_step = step * 8;
  const float16 *s = src->data.half + (src->offset / src->item_size);
  float16 *d = dst->data.half + (dst->offset / dst->item_size);
  const size_t run = form->reduce_size;
  const size_t n_unroll = run - (run % unroll_step);
  const size_t n = run - (run % step);
  const size_t idle_ndims = form->ndims != 0 ? form->ndims - 1 : 0;

  for (size_t idle = idle_begin; idle < idle_end; ++idle) {
    size_t src_off = 0;
    size_t dst_off = 0;
    size_t *offsets[2] = {&src_off, &dst_off};
    compute_offsets(offsets, idle_ndims, idle, form);
    const float16 *row = s + src_off;

    __m512 r0 = _mm512_setzero_ps();
    __m512 r1 = _mm512_setzero_ps();
    __m512 r2 = _mm512_setzero_ps();
    __m512 r3 = _mm512_setzero_ps();
    __m512 r4 = _mm512_setzero_ps();
    __m512 r5 = _mm512_setzero_ps();
    __m512 r6 = _mm512_setzero_ps();
    __m512 r7 = _mm512_setzero_ps();

    size_t i = 0;
    for (; i < n_unroll; i += unroll_step) {
      __m512i v0 = _mm512_loadu_si512(&row[i]);
      __m512i v1 = _mm512_loadu_si512(&row[i + step]);
      __m512i v2 = _mm512_loadu_si512(&row[i + (step * 2)]);
      __m512i v3 = _mm512_loadu_si512(&row[i + (step * 3)]);

      r0 = _mm512_add_ps(r0, _mm512_cvtph_ps(_mm512_castsi512_si256(v0)));
      r1 = _mm512_add_ps(r1, _mm512_cvtph_ps(_mm512_extracti64x4_epi64(v0, 1)));
      r2 = _mm512_add_ps(r2, _mm512_cvtph_ps(_mm512_castsi512_si256(v1)));
      r3 = _mm512_add_ps(r3, _mm512_cvtph_ps(_mm512_extracti64x4_epi64(v1, 1)));
      r4 = _mm512_add_ps(r4, _mm512_cvtph_ps(_mm512_castsi512_si256(v2)));
      r5 = _mm512_add_ps(r5, _mm512_cvtph_ps(_mm512_extracti64x4_epi64(v2, 1)));
      r6 = _mm512_add_ps(r6, _mm512_cvtph_ps(_mm512_castsi512_si256(v3)));
      r7 = _mm512_add_ps(r7, _mm512_cvtph_ps(_mm512_extracti64x4_epi64(v3, 1)));

      __m512i v4 = _mm512_loadu_si512(&row[i + (step * 4)]);
      __m512i v5 = _mm512_loadu_si512(&row[i + (step * 5)]);
      __m512i v6 = _mm512_loadu_si512(&row[i + (step * 6)]);
      __m512i v7 = _mm512_loadu_si512(&row[i + (step * 7)]);

      r0 = _mm512_add_ps(r0, _mm512_cvtph_ps(_mm512_castsi512_si256(v4)));
      r1 = _mm512_add_ps(r1, _mm512_cvtph_ps(_mm512_extracti64x4_epi64(v4, 1)));
      r2 = _mm512_add_ps(r2, _mm512_cvtph_ps(_mm512_castsi512_si256(v5)));
      r3 = _mm512_add_ps(r3, _mm512_cvtph_ps(_mm512_extracti64x4_epi64(v5, 1)));
      r4 = _mm512_add_ps(r4, _mm512_cvtph_ps(_mm512_castsi512_si256(v6)));
      r5 = _mm512_add_ps(r5, _mm512_cvtph_ps(_mm512_extracti64x4_epi64(v6, 1)));
      r6 = _mm512_add_ps(r6, _mm512_cvtph_ps(_mm512_castsi512_si256(v7)));
      r7 = _mm512_add_ps(r7, _mm512_cvtph_ps(_mm512_extracti64x4_epi64(v7, 1)));
    }

    __m512 sum01 = _mm512_add_ps(r0, r1);
    __m512 sum23 = _mm512_add_ps(r2, r3);
    __m512 sum45 = _mm512_add_ps(r4, r5);
    __m512 sum67 = _mm512_add_ps(r6, r7);
    r0 =
        _mm512_add_ps(_mm512_add_ps(sum01, sum23), _mm512_add_ps(sum45, sum67));

    for (; i < n; i += step) {
      __m512i v = _mm512_loadu_si512(&row[i]);
      r0 = _mm512_add_ps(r0, _mm512_cvtph_ps(_mm512_castsi512_si256(v)));
      r0 = _mm512_add_ps(r0, _mm512_cvtph_ps(_mm512_extracti64x4_epi64(v, 1)));
    }

    __m256 low256 = _mm512_castps512_ps256(r0);
    __m256 high256 = _mm512_extractf32x8_ps(r0, 1);
    __m256 sum256 = _mm256_add_ps(low256, high256);

    __m128 low128 = _mm256_castps256_ps128(sum256);
    __m128 high128 = _mm256_extractf128_ps(sum256, 1);
    __m128 sum128 = _mm_add_ps(low128, high128);

    __m128 shuf = _mm_movehdup_ps(sum128);
    __m128 sums = _mm_add_ps(sum128, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);

    float32 total = _mm_cvtss_f32(sums);

    for (; i < run; ++i) {
      total += fp16_to_float(row[i]);
    }
    d[dst_off] = fp16_from_float(total);
  }
}

/**
 * @brief Sum a contiguous fp16 tensor over reduced dims.
 *
 * @param[in]      src    Source operand, dense reduced run.
 * @param[in,out]  dst    Destination operand.
 * @param[in]      form   Canonical form of the problem.
 * @param[in,out]  status Receives the operation status.
 *
 * @pre @p status must not be @c nullptr.
 */
static inline void
sum_contiguous_map_fp16_avx512(const Tensor *src, Tensor *dst,
                               const ReduceCanonicalForm *form,
                               novaStatus_t *status) {
  sum_dispatch_runs(sum_fp16_run_avx512, src, dst, form, status);
}

/**
 * @brief Sum a contiguous bf16 range over reduced dims.
 *
 * Requires: AVX10.2, AVX512F, AVX512DQ, AVX512BF16
 *
 * @param[in]      src         Source operand, dense reduced runs.
 * @param[in,out]  dst         Destination operand.
 * @param[in]      form        Canonical form of the problem.
 * @param[in]      idle_begin  First idle row in the range.
 * @param[in]      idle_end    One past the last idle row in the range.
 */
[[gnu::target("avx10.2,avx512f,avx512dq,avx512bf16")]] static void
sum_bf16_run_avx10_2(const Tensor *src, Tensor *dst,
                     const ReduceCanonicalForm *form, size_t idle_begin,
                     size_t idle_end) {
  const size_t step = NOVA_SIMD_BF16_WITH_AVX512F;
  const size_t unroll_step = step * 8;
  const bfloat16 *s = src->data.bf16 + (src->offset / src->item_size);
  bfloat16 *d = dst->data.bf16 + (dst->offset / dst->item_size);
  const size_t run = form->reduce_size;
  const size_t n_unroll = run - (run % unroll_step);
  const size_t n = run - (run % step);
  const size_t idle_ndims = form->ndims != 0 ? form->ndims - 1 : 0;

  for (size_t idle = idle_begin; idle < idle_end; ++idle) {
    size_t src_off = 0;
    size_t dst_off = 0;
    size_t *offsets[2] = {&src_off, &dst_off};
    compute_offsets(offsets, idle_ndims, idle, form);
    const bfloat16 *row = s + src_off;

    __m512 r0 = _mm512_setzero_ps();
    __m512 r1 = _mm512_setzero_ps();
    __m512 r2 = _mm512_setzero_ps();
    __m512 r3 = _mm512_setzero_ps();
    __m512 r4 = _mm512_setzero_ps();
    __m512 r5 = _mm512_setzero_ps();
    __m512 r6 = _mm512_setzero_ps();
    __m512 r7 = _mm512_setzero_ps();

    size_t i = 0;
#if defined(__clang__) && __clang_major__ >= 23
    for (; i < n_unroll; i += unroll_step) {
      __m512bh v0 = _mm512_loadu_pbh(&row[i]);
      __m512bh v1 = _mm512_loadu_pbh(&row[i + step]);
      __m512bh v2 = _mm512_loadu_pbh(&row[i + (step * 2)]);
      __m512bh v3 = _mm512_loadu_pbh(&row[i + (step * 3)]);

      r0 = _mm512_add_ps(
          r0, _mm512_cvtpbh_ps((__m256bh)_mm512_castsi512_si256((__m512i)v0)));
      r1 = _mm512_add_ps(
          r1, _mm512_cvtpbh_ps(
                  (__m256bh)_mm512_extracti64x4_epi64((__m512i)v0, 1)));
      r2 = _mm512_add_ps(
          r2, _mm512_cvtpbh_ps((__m256bh)_mm512_castsi512_si256((__m512i)v1)));
      r3 = _mm512_add_ps(
          r3, _mm512_cvtpbh_ps(
                  (__m256bh)_mm512_extracti64x4_epi64((__m512i)v1, 1)));
      r4 = _mm512_add_ps(
          r4, _mm512_cvtpbh_ps((__m256bh)_mm512_castsi512_si256((__m512i)v2)));
      r5 = _mm512_add_ps(
          r5, _mm512_cvtpbh_ps(
                  (__m256bh)_mm512_extracti64x4_epi64((__m512i)v2, 1)));
      r6 = _mm512_add_ps(
          r6, _mm512_cvtpbh_ps((__m256bh)_mm512_castsi512_si256((__m512i)v3)));
      r7 = _mm512_add_ps(
          r7, _mm512_cvtpbh_ps(
                  (__m256bh)_mm512_extracti64x4_epi64((__m512i)v3, 1)));

      __m512bh v4 = _mm512_loadu_pbh(&row[i + (step * 4)]);
      __m512bh v5 = _mm512_loadu_pbh(&row[i + (step * 5)]);
      __m512bh v6 = _mm512_loadu_pbh(&row[i + (step * 6)]);
      __m512bh v7 = _mm512_loadu_pbh(&row[i + (step * 7)]);

      r0 = _mm512_add_ps(
          r0, _mm512_cvtpbh_ps((__m256bh)_mm512_castsi512_si256((__m512i)v4)));
      r1 = _mm512_add_ps(
          r1, _mm512_cvtpbh_ps(
                  (__m256bh)_mm512_extracti64x4_epi64((__m512i)v4, 1)));
      r2 = _mm512_add_ps(
          r2, _mm512_cvtpbh_ps((__m256bh)_mm512_castsi512_si256((__m512i)v5)));
      r3 = _mm512_add_ps(
          r3, _mm512_cvtpbh_ps(
                  (__m256bh)_mm512_extracti64x4_epi64((__m512i)v5, 1)));
      r4 = _mm512_add_ps(
          r4, _mm512_cvtpbh_ps((__m256bh)_mm512_castsi512_si256((__m512i)v6)));
      r5 = _mm512_add_ps(
          r5, _mm512_cvtpbh_ps(
                  (__m256bh)_mm512_extracti64x4_epi64((__m512i)v6, 1)));
      r6 = _mm512_add_ps(
          r6, _mm512_cvtpbh_ps((__m256bh)_mm512_castsi512_si256((__m512i)v7)));
      r7 = _mm512_add_ps(
          r7, _mm512_cvtpbh_ps(
                  (__m256bh)_mm512_extracti64x4_epi64((__m512i)v7, 1)));
    }

    __m512 sum01 = _mm512_add_ps(r0, r1);
    __m512 sum23 = _mm512_add_ps(r2, r3);
    __m512 sum45 = _mm512_add_ps(r4, r5);
    __m512 sum67 = _mm512_add_ps(r6, r7);
    r0 =
        _mm512_add_ps(_mm512_add_ps(sum01, sum23), _mm512_add_ps(sum45, sum67));

    for (; i < n; i += step) {
      __m512bh v = _mm512_loadu_pbh(&row[i]);
      r0 = _mm512_add_ps(
          r0, _mm512_cvtpbh_ps((__m256bh)_mm512_castsi512_si256((__m512i)v)));
      r0 = _mm512_add_ps(
          r0,
          _mm512_cvtpbh_ps((__m256bh)_mm512_extracti64x4_epi64((__m512i)v, 1)));
    }
#else
    const __m512bh ones = (__m512bh)_mm512_set1_epi16(0x3F80);

    for (; i < n_unroll; i += unroll_step) {
      r0 = _mm512_dpbf16_ps(r0, (__m512bh)_mm512_loadu_si512(&row[i]), ones);
      r1 = _mm512_dpbf16_ps(r1, (__m512bh)_mm512_loadu_si512(&row[i + step]),
                            ones);
      r2 = _mm512_dpbf16_ps(
          r2, (__m512bh)_mm512_loadu_si512(&row[i + (step * 2)]), ones);
      r3 = _mm512_dpbf16_ps(
          r3, (__m512bh)_mm512_loadu_si512(&row[i + (step * 3)]), ones);
      r4 = _mm512_dpbf16_ps(
          r4, (__m512bh)_mm512_loadu_si512(&row[i + (step * 4)]), ones);
      r5 = _mm512_dpbf16_ps(
          r5, (__m512bh)_mm512_loadu_si512(&row[i + (step * 5)]), ones);
      r6 = _mm512_dpbf16_ps(
          r6, (__m512bh)_mm512_loadu_si512(&row[i + (step * 6)]), ones);
      r7 = _mm512_dpbf16_ps(
          r7, (__m512bh)_mm512_loadu_si512(&row[i + (step * 7)]), ones);
    }

    __m512 sum01 = _mm512_add_ps(r0, r1);
    __m512 sum23 = _mm512_add_ps(r2, r3);
    __m512 sum45 = _mm512_add_ps(r4, r5);
    __m512 sum67 = _mm512_add_ps(r6, r7);
    r0 =
        _mm512_add_ps(_mm512_add_ps(sum01, sum23), _mm512_add_ps(sum45, sum67));

    for (; i < n; i += step) {
      r0 = _mm512_dpbf16_ps(r0, (__m512bh)_mm512_loadu_si512(&row[i]), ones);
    }
#endif

    __m256 low256 = _mm512_castps512_ps256(r0);
    __m256 high256 = _mm512_extractf32x8_ps(r0, 1);
    __m256 sum256 = _mm256_add_ps(low256, high256);

    __m128 low128 = _mm256_castps256_ps128(sum256);
    __m128 high128 = _mm256_extractf128_ps(sum256, 1);
    __m128 sum128 = _mm_add_ps(low128, high128);

    __m128 shuf = _mm_movehdup_ps(sum128);
    __m128 sums = _mm_add_ps(sum128, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);

    float32 total = _mm_cvtss_f32(sums);

    for (; i < run; ++i) {
      total += bf16_to_float(row[i]);
    }
    d[dst_off] = bf16_from_float(total);
  }
}

/**
 * @brief Sum a contiguous bf16 tensor over reduced dims.
 *
 * @param[in]      src    Source operand, dense reduced run.
 * @param[in,out]  dst    Destination operand.
 * @param[in]      form   Canonical form of the problem.
 * @param[in,out]  status Receives the operation status.
 *
 * @pre @p status must not be @c nullptr.
 */
static inline void
sum_contiguous_map_bf16_avx10_2(const Tensor *src, Tensor *dst,
                                const ReduceCanonicalForm *form,
                                novaStatus_t *status) {
  sum_dispatch_runs(sum_bf16_run_avx10_2, src, dst, form, status);
}

/**
 * @brief Sum a contiguous s8 range over reduced dims.
 *
 * Requires: SSE4.2
 *
 * @param[in]      src         Source operand, dense reduced runs.
 * @param[in,out]  dst         Destination operand.
 * @param[in]      form        Canonical form of the problem.
 * @param[in]      idle_begin  First idle row in the range.
 * @param[in]      idle_end    One past the last idle row in the range.
 */
[[gnu::target("sse4.2")]] static void
sum_s8_run_sse(const Tensor *src, Tensor *dst, const ReduceCanonicalForm *form,
               size_t idle_begin, size_t idle_end) {
  const size_t step = NOVA_SIMD_S8_WITH_SSE;
  const size_t unroll_step = step * 4;
  const int8 *s = src->data.s8 + (src->offset / src->item_size);
  int8 *d = dst->data.s8 + (dst->offset / dst->item_size);
  const size_t run = form->reduce_size;
  const size_t n_unroll = run - (run % unroll_step);
  const size_t n = run - (run % step);
  const size_t idle_ndims = form->ndims != 0 ? form->ndims - 1 : 0;

  for (size_t idle = idle_begin; idle < idle_end; ++idle) {
    size_t src_off = 0;
    size_t dst_off = 0;
    size_t *offsets[2] = {&src_off, &dst_off};
    compute_offsets(offsets, idle_ndims, idle, form);
    const int8 *row = s + src_off;

    const __m128i zero = _mm_setzero_si128();
    const __m128i sign_flip = _mm_set1_epi8((char)0x80);

    __m128i r0 = _mm_setzero_si128();
    __m128i r1 = _mm_setzero_si128();
    __m128i r2 = _mm_setzero_si128();
    __m128i r3 = _mm_setzero_si128();

    size_t i = 0;
    for (; i < n_unroll; i += unroll_step) {
      __m128i v0 =
          _mm_xor_si128(_mm_loadu_si128((const __m128i_u *)&row[i]), sign_flip);
      __m128i v1 = _mm_xor_si128(
          _mm_loadu_si128((const __m128i_u *)&row[i + step]), sign_flip);
      __m128i v2 = _mm_xor_si128(
          _mm_loadu_si128((const __m128i_u *)&row[i + (step * 2)]), sign_flip);
      __m128i v3 = _mm_xor_si128(
          _mm_loadu_si128((const __m128i_u *)&row[i + (step * 3)]), sign_flip);

      r0 = _mm_add_epi64(r0, _mm_sad_epu8(v0, zero));
      r1 = _mm_add_epi64(r1, _mm_sad_epu8(v1, zero));
      r2 = _mm_add_epi64(r2, _mm_sad_epu8(v2, zero));
      r3 = _mm_add_epi64(r3, _mm_sad_epu8(v3, zero));
    }

    r0 = _mm_add_epi64(_mm_add_epi64(r0, r1), _mm_add_epi64(r2, r3));

    for (; i < n; i += step) {
      __m128i v =
          _mm_xor_si128(_mm_loadu_si128((const __m128i_u *)&row[i]), sign_flip);
      r0 = _mm_add_epi64(r0, _mm_sad_epu8(v, zero));
    }

    __m128i high = _mm_unpackhi_epi64(r0, r0);
    int64 total = _mm_cvtsi128_si64(_mm_add_epi64(r0, high));
    total -= (int64)n * 128;

    for (; i < run; ++i) {
      total += (int64)row[i];
    }
    d[dst_off] = total > INT8_MAX   ? INT8_MAX
                 : total < INT8_MIN ? INT8_MIN
                                    : (int8)total;
  }
}

/**
 * @brief Sum a contiguous s8 tensor over reduced dims.
 *
 * @param[in]      src    Source operand, dense reduced run.
 * @param[in,out]  dst    Destination operand.
 * @param[in]      form   Canonical form of the problem.
 * @param[in,out]  status Receives the operation status.
 *
 * @pre @p status must not be @c nullptr.
 */
static inline void sum_contiguous_map_s8_sse(const Tensor *src, Tensor *dst,
                                             const ReduceCanonicalForm *form,
                                             novaStatus_t *status) {
  sum_dispatch_runs(sum_s8_run_sse, src, dst, form, status);
}

/**
 * @brief Sum a contiguous u8 range over reduced dims.
 *
 * Requires: SSE4.2
 *
 * @param[in]      src         Source operand, dense reduced runs.
 * @param[in,out]  dst         Destination operand.
 * @param[in]      form        Canonical form of the problem.
 * @param[in]      idle_begin  First idle row in the range.
 * @param[in]      idle_end    One past the last idle row in the range.
 */
[[gnu::target("sse4.2")]] static void
sum_u8_run_sse(const Tensor *src, Tensor *dst, const ReduceCanonicalForm *form,
               size_t idle_begin, size_t idle_end) {
  const size_t step = NOVA_SIMD_U8_WITH_SSE;
  const size_t unroll_step = step * 4;
  const uint8 *s = src->data.u8 + (src->offset / src->item_size);
  uint8 *d = dst->data.u8 + (dst->offset / dst->item_size);
  const size_t run = form->reduce_size;
  const size_t n_unroll = run - (run % unroll_step);
  const size_t n = run - (run % step);
  const size_t idle_ndims = form->ndims != 0 ? form->ndims - 1 : 0;

  for (size_t idle = idle_begin; idle < idle_end; ++idle) {
    size_t src_off = 0;
    size_t dst_off = 0;
    size_t *offsets[2] = {&src_off, &dst_off};
    compute_offsets(offsets, idle_ndims, idle, form);
    const uint8 *row = s + src_off;

    const __m128i zero = _mm_setzero_si128();

    __m128i r0 = _mm_setzero_si128();
    __m128i r1 = _mm_setzero_si128();
    __m128i r2 = _mm_setzero_si128();
    __m128i r3 = _mm_setzero_si128();

    size_t i = 0;
    for (; i < n_unroll; i += unroll_step) {
      __m128i v0 = _mm_loadu_si128((const __m128i_u *)&row[i]);
      __m128i v1 = _mm_loadu_si128((const __m128i_u *)&row[i + step]);
      __m128i v2 = _mm_loadu_si128((const __m128i_u *)&row[i + (step * 2)]);
      __m128i v3 = _mm_loadu_si128((const __m128i_u *)&row[i + (step * 3)]);

      r0 = _mm_add_epi64(r0, _mm_sad_epu8(v0, zero));
      r1 = _mm_add_epi64(r1, _mm_sad_epu8(v1, zero));
      r2 = _mm_add_epi64(r2, _mm_sad_epu8(v2, zero));
      r3 = _mm_add_epi64(r3, _mm_sad_epu8(v3, zero));
    }

    r0 = _mm_add_epi64(_mm_add_epi64(r0, r1), _mm_add_epi64(r2, r3));

    for (; i < n; i += step) {
      __m128i v = _mm_loadu_si128((const __m128i_u *)&row[i]);
      r0 = _mm_add_epi64(r0, _mm_sad_epu8(v, zero));
    }

    __m128i high = _mm_unpackhi_epi64(r0, r0);
    uint64 total = (uint64)_mm_cvtsi128_si64(_mm_add_epi64(r0, high));

    for (; i < run; ++i) {
      total += (uint64)row[i];
    }
    d[dst_off] = total > UINT8_MAX ? UINT8_MAX : (uint8)total;
  }
}

/**
 * @brief Sum a contiguous u8 tensor over reduced dims.
 *
 * @param[in]      src    Source operand, dense reduced run.
 * @param[in,out]  dst    Destination operand.
 * @param[in]      form   Canonical form of the problem.
 * @param[in,out]  status Receives the operation status.
 *
 * @pre @p status must not be @c nullptr.
 */
static inline void sum_contiguous_map_u8_sse(const Tensor *src, Tensor *dst,
                                             const ReduceCanonicalForm *form,
                                             novaStatus_t *status) {
  sum_dispatch_runs(sum_u8_run_sse, src, dst, form, status);
}

/**
 * @brief Sum a contiguous s16 range over reduced dims.
 *
 * Requires: SSE4.2
 *
 * @param[in]      src         Source operand, dense reduced runs.
 * @param[in,out]  dst         Destination operand.
 * @param[in]      form        Canonical form of the problem.
 * @param[in]      idle_begin  First idle row in the range.
 * @param[in]      idle_end    One past the last idle row in the range.
 */
[[gnu::target("sse4.2")]] static void
sum_s16_run_sse(const Tensor *src, Tensor *dst, const ReduceCanonicalForm *form,
                size_t idle_begin, size_t idle_end) {
  const size_t step = NOVA_SIMD_S16_WITH_SSE;
  const size_t unroll_step = step * 4;
  const size_t block = unroll_step * 32768;
  const int16 *s = src->data.s16 + (src->offset / src->item_size);
  int16 *d = dst->data.s16 + (dst->offset / dst->item_size);
  const size_t run = form->reduce_size;
  const size_t n_unroll = run - (run % unroll_step);
  const size_t n = run - (run % step);
  const size_t idle_ndims = form->ndims != 0 ? form->ndims - 1 : 0;

  for (size_t idle = idle_begin; idle < idle_end; ++idle) {
    size_t src_off = 0;
    size_t dst_off = 0;
    size_t *offsets[2] = {&src_off, &dst_off};
    compute_offsets(offsets, idle_ndims, idle, form);
    const int16 *row = s + src_off;

    const __m128i ones = _mm_set1_epi16(1);

    __m128i acc = _mm_setzero_si128();

    size_t i = 0;
    while (i < n_unroll) {
      const size_t end = n_unroll - i > block ? i + block : n_unroll;

      __m128i r0 = _mm_setzero_si128();
      __m128i r1 = _mm_setzero_si128();
      __m128i r2 = _mm_setzero_si128();
      __m128i r3 = _mm_setzero_si128();

      for (; i < end; i += unroll_step) {
        r0 = _mm_add_epi32(
            r0,
            _mm_madd_epi16(_mm_loadu_si128((const __m128i_u *)&row[i]), ones));
        r1 = _mm_add_epi32(
            r1, _mm_madd_epi16(
                    _mm_loadu_si128((const __m128i_u *)&row[i + step]), ones));
        r2 = _mm_add_epi32(
            r2, _mm_madd_epi16(
                    _mm_loadu_si128((const __m128i_u *)&row[i + (step * 2)]),
                    ones));
        r3 = _mm_add_epi32(
            r3, _mm_madd_epi16(
                    _mm_loadu_si128((const __m128i_u *)&row[i + (step * 3)]),
                    ones));
      }
      acc = _mm_add_epi64(acc, _mm_cvtepi32_epi64(r0));
      acc = _mm_add_epi64(acc, _mm_cvtepi32_epi64(_mm_unpackhi_epi64(r0, r0)));
      acc = _mm_add_epi64(acc, _mm_cvtepi32_epi64(r1));
      acc = _mm_add_epi64(acc, _mm_cvtepi32_epi64(_mm_unpackhi_epi64(r1, r1)));
      acc = _mm_add_epi64(acc, _mm_cvtepi32_epi64(r2));
      acc = _mm_add_epi64(acc, _mm_cvtepi32_epi64(_mm_unpackhi_epi64(r2, r2)));
      acc = _mm_add_epi64(acc, _mm_cvtepi32_epi64(r3));
      acc = _mm_add_epi64(acc, _mm_cvtepi32_epi64(_mm_unpackhi_epi64(r3, r3)));
    }

    for (; i < n; i += step) {
      __m128i p =
          _mm_madd_epi16(_mm_loadu_si128((const __m128i_u *)&row[i]), ones);
      acc = _mm_add_epi64(acc, _mm_cvtepi32_epi64(p));
      acc = _mm_add_epi64(acc, _mm_cvtepi32_epi64(_mm_unpackhi_epi64(p, p)));
    }

    __m128i high = _mm_unpackhi_epi64(acc, acc);
    int64 total = _mm_cvtsi128_si64(_mm_add_epi64(acc, high));

    for (; i < run; ++i) {
      total += (int64)row[i];
    }
    d[dst_off] = (int16)total;
  }
}

/**
 * @brief Sum a contiguous s16 tensor over reduced dims.
 *
 * @param[in]      src    Source operand, dense reduced run.
 * @param[in,out]  dst    Destination operand.
 * @param[in]      form   Canonical form of the problem.
 * @param[in,out]  status Receives the operation status.
 *
 * @pre @p status must not be @c nullptr.
 */
static inline void sum_contiguous_map_s16_sse(const Tensor *src, Tensor *dst,
                                              const ReduceCanonicalForm *form,
                                              novaStatus_t *status) {
  sum_dispatch_runs(sum_s16_run_sse, src, dst, form, status);
}

/**
 * @brief Sum a contiguous u16 range over reduced dims.
 *
 * Requires: SSE4.2
 *
 * @param[in]      src         Source operand, dense reduced runs.
 * @param[in,out]  dst         Destination operand.
 * @param[in]      form        Canonical form of the problem.
 * @param[in]      idle_begin  First idle row in the range.
 * @param[in]      idle_end    One past the last idle row in the range.
 */
[[gnu::target("sse4.2")]] static void
sum_u16_run_sse(const Tensor *src, Tensor *dst, const ReduceCanonicalForm *form,
                size_t idle_begin, size_t idle_end) {
  const size_t step = NOVA_SIMD_U16_WITH_SSE;
  const size_t unroll_step = step * 4;
  const size_t block = unroll_step * 32768;
  const uint16 *s = src->data.u16 + (src->offset / src->item_size);
  uint16 *d = dst->data.u16 + (dst->offset / dst->item_size);
  const size_t run = form->reduce_size;
  const size_t n_unroll = run - (run % unroll_step);
  const size_t n = run - (run % step);
  const size_t idle_ndims = form->ndims != 0 ? form->ndims - 1 : 0;

  for (size_t idle = idle_begin; idle < idle_end; ++idle) {
    size_t src_off = 0;
    size_t dst_off = 0;
    size_t *offsets[2] = {&src_off, &dst_off};
    compute_offsets(offsets, idle_ndims, idle, form);
    const uint16 *row = s + src_off;

    const __m128i ones = _mm_set1_epi16(1);
    const __m128i sign_flip = _mm_set1_epi16((short)0x8000);

    __m128i acc = _mm_setzero_si128();

    size_t i = 0;
    while (i < n_unroll) {
      const size_t end = n_unroll - i > block ? i + block : n_unroll;

      __m128i r0 = _mm_setzero_si128();
      __m128i r1 = _mm_setzero_si128();
      __m128i r2 = _mm_setzero_si128();
      __m128i r3 = _mm_setzero_si128();

      for (; i < end; i += unroll_step) {
        __m128i v0 = _mm_xor_si128(_mm_loadu_si128((const __m128i_u *)&row[i]),
                                   sign_flip);
        __m128i v1 = _mm_xor_si128(
            _mm_loadu_si128((const __m128i_u *)&row[i + step]), sign_flip);
        __m128i v2 = _mm_xor_si128(
            _mm_loadu_si128((const __m128i_u *)&row[i + (step * 2)]),
            sign_flip);
        __m128i v3 = _mm_xor_si128(
            _mm_loadu_si128((const __m128i_u *)&row[i + (step * 3)]),
            sign_flip);

        r0 = _mm_add_epi32(r0, _mm_madd_epi16(v0, ones));
        r1 = _mm_add_epi32(r1, _mm_madd_epi16(v1, ones));
        r2 = _mm_add_epi32(r2, _mm_madd_epi16(v2, ones));
        r3 = _mm_add_epi32(r3, _mm_madd_epi16(v3, ones));
      }

      acc = _mm_add_epi64(acc, _mm_cvtepi32_epi64(r0));
      acc = _mm_add_epi64(acc, _mm_cvtepi32_epi64(_mm_unpackhi_epi64(r0, r0)));
      acc = _mm_add_epi64(acc, _mm_cvtepi32_epi64(r1));
      acc = _mm_add_epi64(acc, _mm_cvtepi32_epi64(_mm_unpackhi_epi64(r1, r1)));
      acc = _mm_add_epi64(acc, _mm_cvtepi32_epi64(r2));
      acc = _mm_add_epi64(acc, _mm_cvtepi32_epi64(_mm_unpackhi_epi64(r2, r2)));
      acc = _mm_add_epi64(acc, _mm_cvtepi32_epi64(r3));
      acc = _mm_add_epi64(acc, _mm_cvtepi32_epi64(_mm_unpackhi_epi64(r3, r3)));
    }

    for (; i < n; i += step) {
      __m128i v =
          _mm_xor_si128(_mm_loadu_si128((const __m128i_u *)&row[i]), sign_flip);
      __m128i p = _mm_madd_epi16(v, ones);
      acc = _mm_add_epi64(acc, _mm_cvtepi32_epi64(p));
      acc = _mm_add_epi64(acc, _mm_cvtepi32_epi64(_mm_unpackhi_epi64(p, p)));
    }

    __m128i high = _mm_unpackhi_epi64(acc, acc);
    uint64 total = (uint64)(_mm_cvtsi128_si64(_mm_add_epi64(acc, high)) +
                            ((int64)n * 32768));

    for (; i < run; ++i) {
      total += (uint64)row[i];
    }
    d[dst_off] = (uint16)total;
  }
}

/**
 * @brief Sum a contiguous u16 tensor over reduced dims.
 *
 * @param[in]      src    Source operand, dense reduced run.
 * @param[in,out]  dst    Destination operand.
 * @param[in]      form   Canonical form of the problem.
 * @param[in,out]  status Receives the operation status.
 *
 * @pre @p status must not be @c nullptr.
 */
static inline void sum_contiguous_map_u16_sse(const Tensor *src, Tensor *dst,
                                              const ReduceCanonicalForm *form,
                                              novaStatus_t *status) {
  sum_dispatch_runs(sum_u16_run_sse, src, dst, form, status);
}

/**
 * @brief Sum a contiguous s32 range over reduced dims.
 *
 * Requires: SSE4.2
 *
 * @param[in]      src         Source operand, dense reduced runs.
 * @param[in,out]  dst         Destination operand.
 * @param[in]      form        Canonical form of the problem.
 * @param[in]      idle_begin  First idle row in the range.
 * @param[in]      idle_end    One past the last idle row in the range.
 */
[[gnu::target("sse4.2")]] static void
sum_s32_run_sse(const Tensor *src, Tensor *dst, const ReduceCanonicalForm *form,
                size_t idle_begin, size_t idle_end) {
  const size_t step = NOVA_SIMD_S32_WITH_SSE;
  const size_t unroll_step = step * 4;
  const int32 *s = src->data.s32 + (src->offset / src->item_size);
  int32 *d = dst->data.s32 + (dst->offset / dst->item_size);
  const size_t run = form->reduce_size;
  const size_t n_unroll = run - (run % unroll_step);
  const size_t n = run - (run % step);
  const size_t idle_ndims = form->ndims != 0 ? form->ndims - 1 : 0;

  for (size_t idle = idle_begin; idle < idle_end; ++idle) {
    size_t src_off = 0;
    size_t dst_off = 0;
    size_t *offsets[2] = {&src_off, &dst_off};
    compute_offsets(offsets, idle_ndims, idle, form);
    const int32 *row = s + src_off;

    __m128i r0 = _mm_setzero_si128();
    __m128i r1 = _mm_setzero_si128();
    __m128i r2 = _mm_setzero_si128();
    __m128i r3 = _mm_setzero_si128();

    size_t i = 0;
    for (; i < n_unroll; i += unroll_step) {
      __m128i v0 = _mm_loadu_si128((const __m128i_u *)&row[i]);
      __m128i v1 = _mm_loadu_si128((const __m128i_u *)&row[i + step]);
      __m128i v2 = _mm_loadu_si128((const __m128i_u *)&row[i + (step * 2)]);
      __m128i v3 = _mm_loadu_si128((const __m128i_u *)&row[i + (step * 3)]);

      r0 = _mm_add_epi64(
          r0, _mm_add_epi64(_mm_cvtepi32_epi64(v0),
                            _mm_cvtepi32_epi64(_mm_unpackhi_epi64(v0, v0))));
      r1 = _mm_add_epi64(
          r1, _mm_add_epi64(_mm_cvtepi32_epi64(v1),
                            _mm_cvtepi32_epi64(_mm_unpackhi_epi64(v1, v1))));
      r2 = _mm_add_epi64(
          r2, _mm_add_epi64(_mm_cvtepi32_epi64(v2),
                            _mm_cvtepi32_epi64(_mm_unpackhi_epi64(v2, v2))));
      r3 = _mm_add_epi64(
          r3, _mm_add_epi64(_mm_cvtepi32_epi64(v3),
                            _mm_cvtepi32_epi64(_mm_unpackhi_epi64(v3, v3))));
    }

    r0 = _mm_add_epi64(_mm_add_epi64(r0, r1), _mm_add_epi64(r2, r3));

    for (; i < n; i += step) {
      __m128i v = _mm_loadu_si128((const __m128i_u *)&row[i]);
      r0 = _mm_add_epi64(r0, _mm_cvtepi32_epi64(v));
      r0 = _mm_add_epi64(r0, _mm_cvtepi32_epi64(_mm_unpackhi_epi64(v, v)));
    }

    __m128i high = _mm_unpackhi_epi64(r0, r0);
    int64 total = _mm_cvtsi128_si64(_mm_add_epi64(r0, high));

    for (; i < run; ++i) {
      total += (int64)row[i];
    }
    d[dst_off] = (int32)total;
  }
}

/**
 * @brief Sum a contiguous s32 tensor over reduced dims.
 *
 * @param[in]      src    Source operand, dense reduced run.
 * @param[in,out]  dst    Destination operand.
 * @param[in]      form   Canonical form of the problem.
 * @param[in,out]  status Receives the operation status.
 *
 * @pre @p status must not be @c nullptr.
 */
static inline void sum_contiguous_map_s32_sse(const Tensor *src, Tensor *dst,
                                              const ReduceCanonicalForm *form,
                                              novaStatus_t *status) {
  sum_dispatch_runs(sum_s32_run_sse, src, dst, form, status);
}

/**
 * @brief Sum a contiguous u32 range over reduced dims.
 *
 * Requires: SSE4.2
 *
 * @param[in]      src         Source operand, dense reduced runs.
 * @param[in,out]  dst         Destination operand.
 * @param[in]      form        Canonical form of the problem.
 * @param[in]      idle_begin  First idle row in the range.
 * @param[in]      idle_end    One past the last idle row in the range.
 */
[[gnu::target("sse4.2")]] static void
sum_u32_run_sse(const Tensor *src, Tensor *dst, const ReduceCanonicalForm *form,
                size_t idle_begin, size_t idle_end) {
  const size_t step = NOVA_SIMD_U32_WITH_SSE;
  const size_t unroll_step = step * 4;
  const uint32 *s = src->data.u32 + (src->offset / src->item_size);
  uint32 *d = dst->data.u32 + (dst->offset / dst->item_size);
  const size_t run = form->reduce_size;
  const size_t n_unroll = run - (run % unroll_step);
  const size_t n = run - (run % step);
  const size_t idle_ndims = form->ndims != 0 ? form->ndims - 1 : 0;

  for (size_t idle = idle_begin; idle < idle_end; ++idle) {
    size_t src_off = 0;
    size_t dst_off = 0;
    size_t *offsets[2] = {&src_off, &dst_off};
    compute_offsets(offsets, idle_ndims, idle, form);
    const uint32 *row = s + src_off;

    const __m128i zero = _mm_setzero_si128();

    __m128i r0 = _mm_setzero_si128();
    __m128i r1 = _mm_setzero_si128();
    __m128i r2 = _mm_setzero_si128();
    __m128i r3 = _mm_setzero_si128();

    size_t i = 0;
    for (; i < n_unroll; i += unroll_step) {
      __m128i v0 = _mm_loadu_si128((const __m128i_u *)&row[i]);
      __m128i v1 = _mm_loadu_si128((const __m128i_u *)&row[i + step]);
      __m128i v2 = _mm_loadu_si128((const __m128i_u *)&row[i + (step * 2)]);
      __m128i v3 = _mm_loadu_si128((const __m128i_u *)&row[i + (step * 3)]);

      r0 = _mm_add_epi64(r0, _mm_add_epi64(_mm_unpacklo_epi32(v0, zero),
                                           _mm_unpackhi_epi32(v0, zero)));
      r1 = _mm_add_epi64(r1, _mm_add_epi64(_mm_unpacklo_epi32(v1, zero),
                                           _mm_unpackhi_epi32(v1, zero)));
      r2 = _mm_add_epi64(r2, _mm_add_epi64(_mm_unpacklo_epi32(v2, zero),
                                           _mm_unpackhi_epi32(v2, zero)));
      r3 = _mm_add_epi64(r3, _mm_add_epi64(_mm_unpacklo_epi32(v3, zero),
                                           _mm_unpackhi_epi32(v3, zero)));
    }

    r0 = _mm_add_epi64(_mm_add_epi64(r0, r1), _mm_add_epi64(r2, r3));

    for (; i < n; i += step) {
      __m128i v = _mm_loadu_si128((const __m128i_u *)&row[i]);
      r0 = _mm_add_epi64(r0, _mm_unpacklo_epi32(v, zero));
      r0 = _mm_add_epi64(r0, _mm_unpackhi_epi32(v, zero));
    }

    __m128i high = _mm_unpackhi_epi64(r0, r0);
    uint64 total = (uint64)_mm_cvtsi128_si64(_mm_add_epi64(r0, high));

    for (; i < run; ++i) {
      total += (uint64)row[i];
    }
    d[dst_off] = (uint32)total;
  }
}

/**
 * @brief Sum a contiguous u32 tensor over reduced dims.
 *
 * @param[in]      src    Source operand, dense reduced run.
 * @param[in,out]  dst    Destination operand.
 * @param[in]      form   Canonical form of the problem.
 * @param[in,out]  status Receives the operation status.
 *
 * @pre @p status must not be @c nullptr.
 */
static inline void sum_contiguous_map_u32_sse(const Tensor *src, Tensor *dst,
                                              const ReduceCanonicalForm *form,
                                              novaStatus_t *status) {
  sum_dispatch_runs(sum_u32_run_sse, src, dst, form, status);
}

/**
 * @brief Sum a contiguous s64 range over reduced dims.
 *
 * Requires: SSE4.2
 *
 * @param[in]      src         Source operand, dense reduced runs.
 * @param[in,out]  dst         Destination operand.
 * @param[in]      form        Canonical form of the problem.
 * @param[in]      idle_begin  First idle row in the range.
 * @param[in]      idle_end    One past the last idle row in the range.
 */
[[gnu::target("sse4.2")]] static void
sum_s64_run_sse(const Tensor *src, Tensor *dst, const ReduceCanonicalForm *form,
                size_t idle_begin, size_t idle_end) {
  const size_t step = NOVA_SIMD_S64_WITH_SSE;
  const size_t unroll_step = step * 4;
  const int64 *s = src->data.s64 + (src->offset / src->item_size);
  int64 *d = dst->data.s64 + (dst->offset / dst->item_size);
  const size_t run = form->reduce_size;
  const size_t n_unroll = run - (run % unroll_step);
  const size_t n = run - (run % step);
  const size_t idle_ndims = form->ndims != 0 ? form->ndims - 1 : 0;

  for (size_t idle = idle_begin; idle < idle_end; ++idle) {
    size_t src_off = 0;
    size_t dst_off = 0;
    size_t *offsets[2] = {&src_off, &dst_off};
    compute_offsets(offsets, idle_ndims, idle, form);
    const int64 *row = s + src_off;

    __m128i r0 = _mm_setzero_si128();
    __m128i r1 = _mm_setzero_si128();
    __m128i r2 = _mm_setzero_si128();
    __m128i r3 = _mm_setzero_si128();

    size_t i = 0;
    for (; i < n_unroll; i += unroll_step) {
      r0 = _mm_add_epi64(r0, _mm_loadu_si128((const __m128i_u *)&row[i]));
      r1 =
          _mm_add_epi64(r1, _mm_loadu_si128((const __m128i_u *)&row[i + step]));
      r2 = _mm_add_epi64(
          r2, _mm_loadu_si128((const __m128i_u *)&row[i + (step * 2)]));
      r3 = _mm_add_epi64(
          r3, _mm_loadu_si128((const __m128i_u *)&row[i + (step * 3)]));
    }

    r0 = _mm_add_epi64(_mm_add_epi64(r0, r1), _mm_add_epi64(r2, r3));

    for (; i < n; i += step) {
      r0 = _mm_add_epi64(r0, _mm_loadu_si128((const __m128i_u *)&row[i]));
    }

    __m128i high = _mm_unpackhi_epi64(r0, r0);
    int64 total = _mm_cvtsi128_si64(_mm_add_epi64(r0, high));

    for (; i < run; ++i) {
      total = (int64)((uint64)total + (uint64)row[i]);
    }
    d[dst_off] = total;
  }
}

/**
 * @brief Sum a contiguous s64 tensor over reduced dims.
 *
 * @param[in]      src    Source operand, dense reduced run.
 * @param[in,out]  dst    Destination operand.
 * @param[in]      form   Canonical form of the problem.
 * @param[in,out]  status Receives the operation status.
 *
 * @pre @p status must not be @c nullptr.
 */
static inline void sum_contiguous_map_s64_sse(const Tensor *src, Tensor *dst,
                                              const ReduceCanonicalForm *form,
                                              novaStatus_t *status) {
  sum_dispatch_runs(sum_s64_run_sse, src, dst, form, status);
}

/**
 * @brief Sum a contiguous u64 range over reduced dims.
 *
 * Requires: SSE4.2
 *
 * @param[in]      src         Source operand, dense reduced runs.
 * @param[in,out]  dst         Destination operand.
 * @param[in]      form        Canonical form of the problem.
 * @param[in]      idle_begin  First idle row in the range.
 * @param[in]      idle_end    One past the last idle row in the range.
 */
[[gnu::target("sse4.2")]] static void
sum_u64_run_sse(const Tensor *src, Tensor *dst, const ReduceCanonicalForm *form,
                size_t idle_begin, size_t idle_end) {
  const size_t step = NOVA_SIMD_U64_WITH_SSE;
  const size_t unroll_step = step * 4;
  const uint64 *s = src->data.u64 + (src->offset / src->item_size);
  uint64 *d = dst->data.u64 + (dst->offset / dst->item_size);
  const size_t run = form->reduce_size;
  const size_t n_unroll = run - (run % unroll_step);
  const size_t n = run - (run % step);
  const size_t idle_ndims = form->ndims != 0 ? form->ndims - 1 : 0;

  for (size_t idle = idle_begin; idle < idle_end; ++idle) {
    size_t src_off = 0;
    size_t dst_off = 0;
    size_t *offsets[2] = {&src_off, &dst_off};
    compute_offsets(offsets, idle_ndims, idle, form);
    const uint64 *row = s + src_off;

    __m128i r0 = _mm_setzero_si128();
    __m128i r1 = _mm_setzero_si128();
    __m128i r2 = _mm_setzero_si128();
    __m128i r3 = _mm_setzero_si128();

    size_t i = 0;
    for (; i < n_unroll; i += unroll_step) {
      r0 = _mm_add_epi64(r0, _mm_loadu_si128((const __m128i_u *)&row[i]));
      r1 =
          _mm_add_epi64(r1, _mm_loadu_si128((const __m128i_u *)&row[i + step]));
      r2 = _mm_add_epi64(
          r2, _mm_loadu_si128((const __m128i_u *)&row[i + (step * 2)]));
      r3 = _mm_add_epi64(
          r3, _mm_loadu_si128((const __m128i_u *)&row[i + (step * 3)]));
    }

    r0 = _mm_add_epi64(_mm_add_epi64(r0, r1), _mm_add_epi64(r2, r3));

    for (; i < n; i += step) {
      r0 = _mm_add_epi64(r0, _mm_loadu_si128((const __m128i_u *)&row[i]));
    }

    __m128i high = _mm_unpackhi_epi64(r0, r0);
    uint64 total = (uint64)_mm_cvtsi128_si64(_mm_add_epi64(r0, high));

    for (; i < run; ++i) {
      total += row[i];
    }
    d[dst_off] = total;
  }
}

/**
 * @brief Sum a contiguous u64 tensor over reduced dims.
 *
 * @param[in]      src    Source operand, dense reduced run.
 * @param[in,out]  dst    Destination operand.
 * @param[in]      form   Canonical form of the problem.
 * @param[in,out]  status Receives the operation status.
 *
 * @pre @p status must not be @c nullptr.
 */
static inline void sum_contiguous_map_u64_sse(const Tensor *src, Tensor *dst,
                                              const ReduceCanonicalForm *form,
                                              novaStatus_t *status) {
  sum_dispatch_runs(sum_u64_run_sse, src, dst, form, status);
}

/**
 * @brief Sum a contiguous s8 range over reduced dims.
 *
 * Requires: AVX2
 *
 * @param[in]      src         Source operand, dense reduced runs.
 * @param[in,out]  dst         Destination operand.
 * @param[in]      form        Canonical form of the problem.
 * @param[in]      idle_begin  First idle row in the range.
 * @param[in]      idle_end    One past the last idle row in the range.
 */
[[gnu::target("avx2")]] static void
sum_s8_run_avx2(const Tensor *src, Tensor *dst, const ReduceCanonicalForm *form,
                size_t idle_begin, size_t idle_end) {
  const size_t step = NOVA_SIMD_S8_WITH_AVX_AVX2;
  const size_t unroll_step = step * 4;
  const int8 *s = src->data.s8 + (src->offset / src->item_size);
  int8 *d = dst->data.s8 + (dst->offset / dst->item_size);
  const size_t run = form->reduce_size;
  const size_t n_unroll = run - (run % unroll_step);
  const size_t n = run - (run % step);
  const size_t idle_ndims = form->ndims != 0 ? form->ndims - 1 : 0;

  for (size_t idle = idle_begin; idle < idle_end; ++idle) {
    size_t src_off = 0;
    size_t dst_off = 0;
    size_t *offsets[2] = {&src_off, &dst_off};
    compute_offsets(offsets, idle_ndims, idle, form);
    const int8 *row = s + src_off;

    const __m256i zero = _mm256_setzero_si256();
    const __m256i sign_flip = _mm256_set1_epi8((char)0x80);

    __m256i r0 = _mm256_setzero_si256();
    __m256i r1 = _mm256_setzero_si256();
    __m256i r2 = _mm256_setzero_si256();
    __m256i r3 = _mm256_setzero_si256();

    size_t i = 0;
    for (; i < n_unroll; i += unroll_step) {
      __m256i v0 = _mm256_xor_si256(
          _mm256_loadu_si256((const __m256i_u *)&row[i]), sign_flip);
      __m256i v1 = _mm256_xor_si256(
          _mm256_loadu_si256((const __m256i_u *)&row[i + step]), sign_flip);
      __m256i v2 = _mm256_xor_si256(
          _mm256_loadu_si256((const __m256i_u *)&row[i + (step * 2)]),
          sign_flip);
      __m256i v3 = _mm256_xor_si256(
          _mm256_loadu_si256((const __m256i_u *)&row[i + (step * 3)]),
          sign_flip);

      r0 = _mm256_add_epi64(r0, _mm256_sad_epu8(v0, zero));
      r1 = _mm256_add_epi64(r1, _mm256_sad_epu8(v1, zero));
      r2 = _mm256_add_epi64(r2, _mm256_sad_epu8(v2, zero));
      r3 = _mm256_add_epi64(r3, _mm256_sad_epu8(v3, zero));
    }

    r0 = _mm256_add_epi64(_mm256_add_epi64(r0, r1), _mm256_add_epi64(r2, r3));

    for (; i < n; i += step) {
      __m256i v = _mm256_xor_si256(
          _mm256_loadu_si256((const __m256i_u *)&row[i]), sign_flip);
      r0 = _mm256_add_epi64(r0, _mm256_sad_epu8(v, zero));
    }

    __m128i sum = _mm_add_epi64(_mm256_castsi256_si128(r0),
                                _mm256_extracti128_si256(r0, 1));
    __m128i high = _mm_unpackhi_epi64(sum, sum);
    int64 total = _mm_cvtsi128_si64(_mm_add_epi64(sum, high));
    total -= (int64)n * 128;

    for (; i < run; ++i) {
      total += (int64)row[i];
    }
    d[dst_off] = total > INT8_MAX   ? INT8_MAX
                 : total < INT8_MIN ? INT8_MIN
                                    : (int8)total;
  }
}

/**
 * @brief Sum a contiguous s8 tensor over reduced dims.
 *
 * @param[in]      src    Source operand, dense reduced run.
 * @param[in,out]  dst    Destination operand.
 * @param[in]      form   Canonical form of the problem.
 * @param[in,out]  status Receives the operation status.
 *
 * @pre @p status must not be @c nullptr.
 */
static inline void sum_contiguous_map_s8_avx2(const Tensor *src, Tensor *dst,
                                              const ReduceCanonicalForm *form,
                                              novaStatus_t *status) {
  sum_dispatch_runs(sum_s8_run_avx2, src, dst, form, status);
}

/**
 * @brief Sum a contiguous u8 range over reduced dims.
 *
 * Requires: AVX2
 *
 * @param[in]      src         Source operand, dense reduced runs.
 * @param[in,out]  dst         Destination operand.
 * @param[in]      form        Canonical form of the problem.
 * @param[in]      idle_begin  First idle row in the range.
 * @param[in]      idle_end    One past the last idle row in the range.
 */
[[gnu::target("avx2")]] static void
sum_u8_run_avx2(const Tensor *src, Tensor *dst, const ReduceCanonicalForm *form,
                size_t idle_begin, size_t idle_end) {
  const size_t step = NOVA_SIMD_U8_WITH_AVX_AVX2;
  const size_t unroll_step = step * 4;
  const uint8 *s = src->data.u8 + (src->offset / src->item_size);
  uint8 *d = dst->data.u8 + (dst->offset / dst->item_size);
  const size_t run = form->reduce_size;
  const size_t n_unroll = run - (run % unroll_step);
  const size_t n = run - (run % step);
  const size_t idle_ndims = form->ndims != 0 ? form->ndims - 1 : 0;

  for (size_t idle = idle_begin; idle < idle_end; ++idle) {
    size_t src_off = 0;
    size_t dst_off = 0;
    size_t *offsets[2] = {&src_off, &dst_off};
    compute_offsets(offsets, idle_ndims, idle, form);
    const uint8 *row = s + src_off;

    const __m256i zero = _mm256_setzero_si256();

    __m256i r0 = _mm256_setzero_si256();
    __m256i r1 = _mm256_setzero_si256();
    __m256i r2 = _mm256_setzero_si256();
    __m256i r3 = _mm256_setzero_si256();

    size_t i = 0;
    for (; i < n_unroll; i += unroll_step) {
      __m256i v0 = _mm256_loadu_si256((const __m256i_u *)&row[i]);
      __m256i v1 = _mm256_loadu_si256((const __m256i_u *)&row[i + step]);
      __m256i v2 = _mm256_loadu_si256((const __m256i_u *)&row[i + (step * 2)]);
      __m256i v3 = _mm256_loadu_si256((const __m256i_u *)&row[i + (step * 3)]);

      r0 = _mm256_add_epi64(r0, _mm256_sad_epu8(v0, zero));
      r1 = _mm256_add_epi64(r1, _mm256_sad_epu8(v1, zero));
      r2 = _mm256_add_epi64(r2, _mm256_sad_epu8(v2, zero));
      r3 = _mm256_add_epi64(r3, _mm256_sad_epu8(v3, zero));
    }

    r0 = _mm256_add_epi64(_mm256_add_epi64(r0, r1), _mm256_add_epi64(r2, r3));

    for (; i < n; i += step) {
      __m256i v = _mm256_loadu_si256((const __m256i_u *)&row[i]);
      r0 = _mm256_add_epi64(r0, _mm256_sad_epu8(v, zero));
    }

    __m128i sum = _mm_add_epi64(_mm256_castsi256_si128(r0),
                                _mm256_extracti128_si256(r0, 1));
    __m128i high = _mm_unpackhi_epi64(sum, sum);
    uint64 total = (uint64)_mm_cvtsi128_si64(_mm_add_epi64(sum, high));

    for (; i < run; ++i) {
      total += (uint64)row[i];
    }
    d[dst_off] = total > UINT8_MAX ? UINT8_MAX : (uint8)total;
  }
}

/**
 * @brief Sum a contiguous u8 tensor over reduced dims.
 *
 * @param[in]      src    Source operand, dense reduced run.
 * @param[in,out]  dst    Destination operand.
 * @param[in]      form   Canonical form of the problem.
 * @param[in,out]  status Receives the operation status.
 *
 * @pre @p status must not be @c nullptr.
 */
static inline void sum_contiguous_map_u8_avx2(const Tensor *src, Tensor *dst,
                                              const ReduceCanonicalForm *form,
                                              novaStatus_t *status) {
  sum_dispatch_runs(sum_u8_run_avx2, src, dst, form, status);
}

/**
 * @brief Sum a contiguous s16 range over reduced dims.
 *
 * Requires: AVX2
 *
 * @param[in]      src         Source operand, dense reduced runs.
 * @param[in,out]  dst         Destination operand.
 * @param[in]      form        Canonical form of the problem.
 * @param[in]      idle_begin  First idle row in the range.
 * @param[in]      idle_end    One past the last idle row in the range.
 */
[[gnu::target("avx2")]] static void
sum_s16_run_avx2(const Tensor *src, Tensor *dst,
                 const ReduceCanonicalForm *form, size_t idle_begin,
                 size_t idle_end) {
  const size_t step = NOVA_SIMD_S16_WITH_AVX_AVX2;
  const size_t unroll_step = step * 4;
  const size_t block = unroll_step * 32768;
  const int16 *s = src->data.s16 + (src->offset / src->item_size);
  int16 *d = dst->data.s16 + (dst->offset / dst->item_size);
  const size_t run = form->reduce_size;
  const size_t n_unroll = run - (run % unroll_step);
  const size_t n = run - (run % step);
  const size_t idle_ndims = form->ndims != 0 ? form->ndims - 1 : 0;

  for (size_t idle = idle_begin; idle < idle_end; ++idle) {
    size_t src_off = 0;
    size_t dst_off = 0;
    size_t *offsets[2] = {&src_off, &dst_off};
    compute_offsets(offsets, idle_ndims, idle, form);
    const int16 *row = s + src_off;

    const __m256i ones = _mm256_set1_epi16(1);

    __m256i acc = _mm256_setzero_si256();

    size_t i = 0;
    while (i < n_unroll) {
      const size_t end = n_unroll - i > block ? i + block : n_unroll;

      __m256i r0 = _mm256_setzero_si256();
      __m256i r1 = _mm256_setzero_si256();
      __m256i r2 = _mm256_setzero_si256();
      __m256i r3 = _mm256_setzero_si256();

      for (; i < end; i += unroll_step) {
        __m256i v0 = _mm256_loadu_si256((const __m256i_u *)&row[i]);
        __m256i v1 = _mm256_loadu_si256((const __m256i_u *)&row[i + step]);
        __m256i v2 =
            _mm256_loadu_si256((const __m256i_u *)&row[i + (step * 2)]);
        __m256i v3 =
            _mm256_loadu_si256((const __m256i_u *)&row[i + (step * 3)]);

        r0 = _mm256_add_epi32(r0, _mm256_madd_epi16(v0, ones));
        r1 = _mm256_add_epi32(r1, _mm256_madd_epi16(v1, ones));
        r2 = _mm256_add_epi32(r2, _mm256_madd_epi16(v2, ones));
        r3 = _mm256_add_epi32(r3, _mm256_madd_epi16(v3, ones));
      }

      acc = _mm256_add_epi64(acc,
                             _mm256_cvtepi32_epi64(_mm256_castsi256_si128(r0)));
      acc = _mm256_add_epi64(
          acc, _mm256_cvtepi32_epi64(_mm256_extracti128_si256(r0, 1)));
      acc = _mm256_add_epi64(acc,
                             _mm256_cvtepi32_epi64(_mm256_castsi256_si128(r1)));
      acc = _mm256_add_epi64(
          acc, _mm256_cvtepi32_epi64(_mm256_extracti128_si256(r1, 1)));
      acc = _mm256_add_epi64(acc,
                             _mm256_cvtepi32_epi64(_mm256_castsi256_si128(r2)));
      acc = _mm256_add_epi64(
          acc, _mm256_cvtepi32_epi64(_mm256_extracti128_si256(r2, 1)));
      acc = _mm256_add_epi64(acc,
                             _mm256_cvtepi32_epi64(_mm256_castsi256_si128(r3)));
      acc = _mm256_add_epi64(
          acc, _mm256_cvtepi32_epi64(_mm256_extracti128_si256(r3, 1)));
    }

    for (; i < n; i += step) {
      __m256i v = _mm256_loadu_si256((const __m256i_u *)&row[i]);
      __m256i q = _mm256_madd_epi16(v, ones);
      acc = _mm256_add_epi64(acc,
                             _mm256_cvtepi32_epi64(_mm256_castsi256_si128(q)));
      acc = _mm256_add_epi64(
          acc, _mm256_cvtepi32_epi64(_mm256_extracti128_si256(q, 1)));
    }

    __m128i sum = _mm_add_epi64(_mm256_castsi256_si128(acc),
                                _mm256_extracti128_si256(acc, 1));
    __m128i high = _mm_unpackhi_epi64(sum, sum);
    int64 total = _mm_cvtsi128_si64(_mm_add_epi64(sum, high));

    for (; i < run; ++i) {
      total += (int64)row[i];
    }
    d[dst_off] = (int16)total;
  }
}

/**
 * @brief Sum a contiguous s16 tensor over reduced dims.
 *
 * @param[in]      src    Source operand, dense reduced run.
 * @param[in,out]  dst    Destination operand.
 * @param[in]      form   Canonical form of the problem.
 * @param[in,out]  status Receives the operation status.
 *
 * @pre @p status must not be @c nullptr.
 */
static inline void sum_contiguous_map_s16_avx2(const Tensor *src, Tensor *dst,
                                               const ReduceCanonicalForm *form,
                                               novaStatus_t *status) {
  sum_dispatch_runs(sum_s16_run_avx2, src, dst, form, status);
}

/**
 * @brief Sum a contiguous u16 range over reduced dims.
 *
 * Requires: AVX2
 *
 * @param[in]      src         Source operand, dense reduced runs.
 * @param[in,out]  dst         Destination operand.
 * @param[in]      form        Canonical form of the problem.
 * @param[in]      idle_begin  First idle row in the range.
 * @param[in]      idle_end    One past the last idle row in the range.
 */
[[gnu::target("avx2")]] static void
sum_u16_run_avx2(const Tensor *src, Tensor *dst,
                 const ReduceCanonicalForm *form, size_t idle_begin,
                 size_t idle_end) {
  const size_t step = NOVA_SIMD_U16_WITH_AVX_AVX2;
  const size_t unroll_step = step * 4;
  const size_t block = unroll_step * 32768;
  const uint16 *s = src->data.u16 + (src->offset / src->item_size);
  uint16 *d = dst->data.u16 + (dst->offset / dst->item_size);
  const size_t run = form->reduce_size;
  const size_t n_unroll = run - (run % unroll_step);
  const size_t n = run - (run % step);
  const size_t idle_ndims = form->ndims != 0 ? form->ndims - 1 : 0;

  for (size_t idle = idle_begin; idle < idle_end; ++idle) {
    size_t src_off = 0;
    size_t dst_off = 0;
    size_t *offsets[2] = {&src_off, &dst_off};
    compute_offsets(offsets, idle_ndims, idle, form);
    const uint16 *row = s + src_off;

    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i sign_flip = _mm256_set1_epi16((short)0x8000);

    __m256i acc = _mm256_setzero_si256();

    size_t i = 0;
    while (i < n_unroll) {
      const size_t end = n_unroll - i > block ? i + block : n_unroll;

      __m256i r0 = _mm256_setzero_si256();
      __m256i r1 = _mm256_setzero_si256();
      __m256i r2 = _mm256_setzero_si256();
      __m256i r3 = _mm256_setzero_si256();

      for (; i < end; i += unroll_step) {
        __m256i v0 = _mm256_xor_si256(
            _mm256_loadu_si256((const __m256i_u *)&row[i]), sign_flip);
        __m256i v1 = _mm256_xor_si256(
            _mm256_loadu_si256((const __m256i_u *)&row[i + step]), sign_flip);
        __m256i v2 = _mm256_xor_si256(
            _mm256_loadu_si256((const __m256i_u *)&row[i + (step * 2)]),
            sign_flip);
        __m256i v3 = _mm256_xor_si256(
            _mm256_loadu_si256((const __m256i_u *)&row[i + (step * 3)]),
            sign_flip);

        r0 = _mm256_add_epi32(r0, _mm256_madd_epi16(v0, ones));
        r1 = _mm256_add_epi32(r1, _mm256_madd_epi16(v1, ones));
        r2 = _mm256_add_epi32(r2, _mm256_madd_epi16(v2, ones));
        r3 = _mm256_add_epi32(r3, _mm256_madd_epi16(v3, ones));
      }

      acc = _mm256_add_epi64(acc,
                             _mm256_cvtepi32_epi64(_mm256_castsi256_si128(r0)));
      acc = _mm256_add_epi64(
          acc, _mm256_cvtepi32_epi64(_mm256_extracti128_si256(r0, 1)));
      acc = _mm256_add_epi64(acc,
                             _mm256_cvtepi32_epi64(_mm256_castsi256_si128(r1)));
      acc = _mm256_add_epi64(
          acc, _mm256_cvtepi32_epi64(_mm256_extracti128_si256(r1, 1)));
      acc = _mm256_add_epi64(acc,
                             _mm256_cvtepi32_epi64(_mm256_castsi256_si128(r2)));
      acc = _mm256_add_epi64(
          acc, _mm256_cvtepi32_epi64(_mm256_extracti128_si256(r2, 1)));
      acc = _mm256_add_epi64(acc,
                             _mm256_cvtepi32_epi64(_mm256_castsi256_si128(r3)));
      acc = _mm256_add_epi64(
          acc, _mm256_cvtepi32_epi64(_mm256_extracti128_si256(r3, 1)));
    }

    for (; i < n; i += step) {
      __m256i v = _mm256_xor_si256(
          _mm256_loadu_si256((const __m256i_u *)&row[i]), sign_flip);
      __m256i q = _mm256_madd_epi16(v, ones);
      acc = _mm256_add_epi64(acc,
                             _mm256_cvtepi32_epi64(_mm256_castsi256_si128(q)));
      acc = _mm256_add_epi64(
          acc, _mm256_cvtepi32_epi64(_mm256_extracti128_si256(q, 1)));
    }

    __m128i sum = _mm_add_epi64(_mm256_castsi256_si128(acc),
                                _mm256_extracti128_si256(acc, 1));
    __m128i high = _mm_unpackhi_epi64(sum, sum);
    uint64 total = (uint64)(_mm_cvtsi128_si64(_mm_add_epi64(sum, high)) +
                            ((int64)n * 32768));

    for (; i < run; ++i) {
      total += (uint64)row[i];
    }
    d[dst_off] = (uint16)total;
  }
}

/**
 * @brief Sum a contiguous u16 tensor over reduced dims.
 *
 * @param[in]      src    Source operand, dense reduced run.
 * @param[in,out]  dst    Destination operand.
 * @param[in]      form   Canonical form of the problem.
 * @param[in,out]  status Receives the operation status.
 *
 * @pre @p status must not be @c nullptr.
 */
static inline void sum_contiguous_map_u16_avx2(const Tensor *src, Tensor *dst,
                                               const ReduceCanonicalForm *form,
                                               novaStatus_t *status) {
  sum_dispatch_runs(sum_u16_run_avx2, src, dst, form, status);
}

/**
 * @brief Sum a contiguous s32 range over reduced dims.
 *
 * Requires: AVX2
 *
 * @param[in]      src         Source operand, dense reduced runs.
 * @param[in,out]  dst         Destination operand.
 * @param[in]      form        Canonical form of the problem.
 * @param[in]      idle_begin  First idle row in the range.
 * @param[in]      idle_end    One past the last idle row in the range.
 */
[[gnu::target("avx2")]] static void
sum_s32_run_avx2(const Tensor *src, Tensor *dst,
                 const ReduceCanonicalForm *form, size_t idle_begin,
                 size_t idle_end) {
  const size_t step = NOVA_SIMD_S32_WITH_AVX_AVX2;
  const size_t unroll_step = step * 4;
  const int32 *s = src->data.s32 + (src->offset / src->item_size);
  int32 *d = dst->data.s32 + (dst->offset / dst->item_size);
  const size_t run = form->reduce_size;
  const size_t n_unroll = run - (run % unroll_step);
  const size_t n = run - (run % step);
  const size_t idle_ndims = form->ndims != 0 ? form->ndims - 1 : 0;

  for (size_t idle = idle_begin; idle < idle_end; ++idle) {
    size_t src_off = 0;
    size_t dst_off = 0;
    size_t *offsets[2] = {&src_off, &dst_off};
    compute_offsets(offsets, idle_ndims, idle, form);
    const int32 *row = s + src_off;

    __m256i r0 = _mm256_setzero_si256();
    __m256i r1 = _mm256_setzero_si256();
    __m256i r2 = _mm256_setzero_si256();
    __m256i r3 = _mm256_setzero_si256();

    size_t i = 0;
    for (; i < n_unroll; i += unroll_step) {
      __m256i v0 = _mm256_loadu_si256((const __m256i_u *)&row[i]);
      __m256i v1 = _mm256_loadu_si256((const __m256i_u *)&row[i + step]);
      __m256i v2 = _mm256_loadu_si256((const __m256i_u *)&row[i + (step * 2)]);
      __m256i v3 = _mm256_loadu_si256((const __m256i_u *)&row[i + (step * 3)]);

      r0 = _mm256_add_epi64(
          r0, _mm256_add_epi64(
                  _mm256_cvtepi32_epi64(_mm256_castsi256_si128(v0)),
                  _mm256_cvtepi32_epi64(_mm256_extracti128_si256(v0, 1))));
      r1 = _mm256_add_epi64(
          r1, _mm256_add_epi64(
                  _mm256_cvtepi32_epi64(_mm256_castsi256_si128(v1)),
                  _mm256_cvtepi32_epi64(_mm256_extracti128_si256(v1, 1))));
      r2 = _mm256_add_epi64(
          r2, _mm256_add_epi64(
                  _mm256_cvtepi32_epi64(_mm256_castsi256_si128(v2)),
                  _mm256_cvtepi32_epi64(_mm256_extracti128_si256(v2, 1))));
      r3 = _mm256_add_epi64(
          r3, _mm256_add_epi64(
                  _mm256_cvtepi32_epi64(_mm256_castsi256_si128(v3)),
                  _mm256_cvtepi32_epi64(_mm256_extracti128_si256(v3, 1))));
    }

    r0 = _mm256_add_epi64(_mm256_add_epi64(r0, r1), _mm256_add_epi64(r2, r3));

    for (; i < n; i += step) {
      __m256i v = _mm256_loadu_si256((const __m256i_u *)&row[i]);
      r0 = _mm256_add_epi64(r0,
                            _mm256_cvtepi32_epi64(_mm256_castsi256_si128(v)));
      r0 = _mm256_add_epi64(
          r0, _mm256_cvtepi32_epi64(_mm256_extracti128_si256(v, 1)));
    }

    __m128i sum = _mm_add_epi64(_mm256_castsi256_si128(r0),
                                _mm256_extracti128_si256(r0, 1));
    __m128i high = _mm_unpackhi_epi64(sum, sum);
    int64 total = _mm_cvtsi128_si64(_mm_add_epi64(sum, high));

    for (; i < run; ++i) {
      total += (int64)row[i];
    }
    d[dst_off] = (int32)total;
  }
}

/**
 * @brief Sum a contiguous s32 tensor over reduced dims.
 *
 * @param[in]      src    Source operand, dense reduced run.
 * @param[in,out]  dst    Destination operand.
 * @param[in]      form   Canonical form of the problem.
 * @param[in,out]  status Receives the operation status.
 *
 * @pre @p status must not be @c nullptr.
 */
static inline void sum_contiguous_map_s32_avx2(const Tensor *src, Tensor *dst,
                                               const ReduceCanonicalForm *form,
                                               novaStatus_t *status) {
  sum_dispatch_runs(sum_s32_run_avx2, src, dst, form, status);
}

/**
 * @brief Sum a contiguous u32 range over reduced dims.
 *
 * Requires: AVX2
 *
 * @param[in]      src         Source operand, dense reduced runs.
 * @param[in,out]  dst         Destination operand.
 * @param[in]      form        Canonical form of the problem.
 * @param[in]      idle_begin  First idle row in the range.
 * @param[in]      idle_end    One past the last idle row in the range.
 */
[[gnu::target("avx2")]] static void
sum_u32_run_avx2(const Tensor *src, Tensor *dst,
                 const ReduceCanonicalForm *form, size_t idle_begin,
                 size_t idle_end) {
  const size_t step = NOVA_SIMD_U32_WITH_AVX_AVX2;
  const size_t unroll_step = step * 4;
  const uint32 *s = src->data.u32 + (src->offset / src->item_size);
  uint32 *d = dst->data.u32 + (dst->offset / dst->item_size);
  const size_t run = form->reduce_size;
  const size_t n_unroll = run - (run % unroll_step);
  const size_t n = run - (run % step);
  const size_t idle_ndims = form->ndims != 0 ? form->ndims - 1 : 0;

  for (size_t idle = idle_begin; idle < idle_end; ++idle) {
    size_t src_off = 0;
    size_t dst_off = 0;
    size_t *offsets[2] = {&src_off, &dst_off};
    compute_offsets(offsets, idle_ndims, idle, form);
    const uint32 *row = s + src_off;

    const __m256i zero = _mm256_setzero_si256();

    __m256i r0 = _mm256_setzero_si256();
    __m256i r1 = _mm256_setzero_si256();
    __m256i r2 = _mm256_setzero_si256();
    __m256i r3 = _mm256_setzero_si256();

    size_t i = 0;
    for (; i < n_unroll; i += unroll_step) {
      __m256i v0 = _mm256_loadu_si256((const __m256i_u *)&row[i]);
      __m256i v1 = _mm256_loadu_si256((const __m256i_u *)&row[i + step]);
      __m256i v2 = _mm256_loadu_si256((const __m256i_u *)&row[i + (step * 2)]);
      __m256i v3 = _mm256_loadu_si256((const __m256i_u *)&row[i + (step * 3)]);

      r0 = _mm256_add_epi64(r0,
                            _mm256_add_epi64(_mm256_unpacklo_epi32(v0, zero),
                                             _mm256_unpackhi_epi32(v0, zero)));
      r1 = _mm256_add_epi64(r1,
                            _mm256_add_epi64(_mm256_unpacklo_epi32(v1, zero),
                                             _mm256_unpackhi_epi32(v1, zero)));
      r2 = _mm256_add_epi64(r2,
                            _mm256_add_epi64(_mm256_unpacklo_epi32(v2, zero),
                                             _mm256_unpackhi_epi32(v2, zero)));
      r3 = _mm256_add_epi64(r3,
                            _mm256_add_epi64(_mm256_unpacklo_epi32(v3, zero),
                                             _mm256_unpackhi_epi32(v3, zero)));
    }

    r0 = _mm256_add_epi64(_mm256_add_epi64(r0, r1), _mm256_add_epi64(r2, r3));

    for (; i < n; i += step) {
      __m256i v = _mm256_loadu_si256((const __m256i_u *)&row[i]);
      r0 = _mm256_add_epi64(r0, _mm256_unpacklo_epi32(v, zero));
      r0 = _mm256_add_epi64(r0, _mm256_unpackhi_epi32(v, zero));
    }

    __m128i sum = _mm_add_epi64(_mm256_castsi256_si128(r0),
                                _mm256_extracti128_si256(r0, 1));
    __m128i high = _mm_unpackhi_epi64(sum, sum);
    uint64 total = (uint64)_mm_cvtsi128_si64(_mm_add_epi64(sum, high));

    for (; i < run; ++i) {
      total += (uint64)row[i];
    }
    d[dst_off] = (uint32)total;
  }
}

/**
 * @brief Sum a contiguous u32 tensor over reduced dims.
 *
 * @param[in]      src    Source operand, dense reduced run.
 * @param[in,out]  dst    Destination operand.
 * @param[in]      form   Canonical form of the problem.
 * @param[in,out]  status Receives the operation status.
 *
 * @pre @p status must not be @c nullptr.
 */
static inline void sum_contiguous_map_u32_avx2(const Tensor *src, Tensor *dst,
                                               const ReduceCanonicalForm *form,
                                               novaStatus_t *status) {
  sum_dispatch_runs(sum_u32_run_avx2, src, dst, form, status);
}

/**
 * @brief Sum a contiguous s64 range over reduced dims.
 *
 * Requires: AVX2
 *
 * @param[in]      src         Source operand, dense reduced runs.
 * @param[in,out]  dst         Destination operand.
 * @param[in]      form        Canonical form of the problem.
 * @param[in]      idle_begin  First idle row in the range.
 * @param[in]      idle_end    One past the last idle row in the range.
 */
[[gnu::target("avx2")]] static void
sum_s64_run_avx2(const Tensor *src, Tensor *dst,
                 const ReduceCanonicalForm *form, size_t idle_begin,
                 size_t idle_end) {
  const size_t step = NOVA_SIMD_S64_WITH_AVX_AVX2;
  const size_t unroll_step = step * 4;
  const int64 *s = src->data.s64 + (src->offset / src->item_size);
  int64 *d = dst->data.s64 + (dst->offset / dst->item_size);
  const size_t run = form->reduce_size;
  const size_t n_unroll = run - (run % unroll_step);
  const size_t n = run - (run % step);
  const size_t idle_ndims = form->ndims != 0 ? form->ndims - 1 : 0;

  for (size_t idle = idle_begin; idle < idle_end; ++idle) {
    size_t src_off = 0;
    size_t dst_off = 0;
    size_t *offsets[2] = {&src_off, &dst_off};
    compute_offsets(offsets, idle_ndims, idle, form);
    const int64 *row = s + src_off;

    __m256i r0 = _mm256_setzero_si256();
    __m256i r1 = _mm256_setzero_si256();
    __m256i r2 = _mm256_setzero_si256();
    __m256i r3 = _mm256_setzero_si256();

    size_t i = 0;
    for (; i < n_unroll; i += unroll_step) {
      __m256i v0 = _mm256_loadu_si256((const __m256i_u *)&row[i]);
      __m256i v1 = _mm256_loadu_si256((const __m256i_u *)&row[i + step]);
      __m256i v2 = _mm256_loadu_si256((const __m256i_u *)&row[i + (step * 2)]);
      __m256i v3 = _mm256_loadu_si256((const __m256i_u *)&row[i + (step * 3)]);

      r0 = _mm256_add_epi64(r0, v0);
      r1 = _mm256_add_epi64(r1, v1);
      r2 = _mm256_add_epi64(r2, v2);
      r3 = _mm256_add_epi64(r3, v3);
    }

    r0 = _mm256_add_epi64(_mm256_add_epi64(r0, r1), _mm256_add_epi64(r2, r3));

    for (; i < n; i += step) {
      __m256i v = _mm256_loadu_si256((const __m256i_u *)&row[i]);
      r0 = _mm256_add_epi64(r0, v);
    }

    __m128i sum = _mm_add_epi64(_mm256_castsi256_si128(r0),
                                _mm256_extracti128_si256(r0, 1));
    __m128i high = _mm_unpackhi_epi64(sum, sum);
    int64 total = _mm_cvtsi128_si64(_mm_add_epi64(sum, high));

    for (; i < run; ++i) {
      total = (int64)((uint64)total + (uint64)row[i]);
    }
    d[dst_off] = total;
  }
}

/**
 * @brief Sum a contiguous s64 tensor over reduced dims.
 *
 * @param[in]      src    Source operand, dense reduced run.
 * @param[in,out]  dst    Destination operand.
 * @param[in]      form   Canonical form of the problem.
 * @param[in,out]  status Receives the operation status.
 *
 * @pre @p status must not be @c nullptr.
 */
static inline void sum_contiguous_map_s64_avx2(const Tensor *src, Tensor *dst,
                                               const ReduceCanonicalForm *form,
                                               novaStatus_t *status) {
  sum_dispatch_runs(sum_s64_run_avx2, src, dst, form, status);
}

/**
 * @brief Sum a contiguous u64 range over reduced dims.
 *
 * Requires: AVX2
 *
 * @param[in]      src         Source operand, dense reduced runs.
 * @param[in,out]  dst         Destination operand.
 * @param[in]      form        Canonical form of the problem.
 * @param[in]      idle_begin  First idle row in the range.
 * @param[in]      idle_end    One past the last idle row in the range.
 */
[[gnu::target("avx2")]] static void
sum_u64_run_avx2(const Tensor *src, Tensor *dst,
                 const ReduceCanonicalForm *form, size_t idle_begin,
                 size_t idle_end) {
  const size_t step = NOVA_SIMD_U64_WITH_AVX_AVX2;
  const size_t unroll_step = step * 4;
  const uint64 *s = src->data.u64 + (src->offset / src->item_size);
  uint64 *d = dst->data.u64 + (dst->offset / dst->item_size);
  const size_t run = form->reduce_size;
  const size_t n_unroll = run - (run % unroll_step);
  const size_t n = run - (run % step);
  const size_t idle_ndims = form->ndims != 0 ? form->ndims - 1 : 0;

  for (size_t idle = idle_begin; idle < idle_end; ++idle) {
    size_t src_off = 0;
    size_t dst_off = 0;
    size_t *offsets[2] = {&src_off, &dst_off};
    compute_offsets(offsets, idle_ndims, idle, form);
    const uint64 *row = s + src_off;

    __m256i r0 = _mm256_setzero_si256();
    __m256i r1 = _mm256_setzero_si256();
    __m256i r2 = _mm256_setzero_si256();
    __m256i r3 = _mm256_setzero_si256();

    size_t i = 0;
    for (; i < n_unroll; i += unroll_step) {
      __m256i v0 = _mm256_loadu_si256((const __m256i_u *)&row[i]);
      __m256i v1 = _mm256_loadu_si256((const __m256i_u *)&row[i + step]);
      __m256i v2 = _mm256_loadu_si256((const __m256i_u *)&row[i + (step * 2)]);
      __m256i v3 = _mm256_loadu_si256((const __m256i_u *)&row[i + (step * 3)]);

      r0 = _mm256_add_epi64(r0, v0);
      r1 = _mm256_add_epi64(r1, v1);
      r2 = _mm256_add_epi64(r2, v2);
      r3 = _mm256_add_epi64(r3, v3);
    }

    r0 = _mm256_add_epi64(_mm256_add_epi64(r0, r1), _mm256_add_epi64(r2, r3));

    for (; i < n; i += step) {
      __m256i v = _mm256_loadu_si256((const __m256i_u *)&row[i]);
      r0 = _mm256_add_epi64(r0, v);
    }

    __m128i sum = _mm_add_epi64(_mm256_castsi256_si128(r0),
                                _mm256_extracti128_si256(r0, 1));
    __m128i high = _mm_unpackhi_epi64(sum, sum);
    uint64 total = (uint64)_mm_cvtsi128_si64(_mm_add_epi64(sum, high));

    for (; i < run; ++i) {
      total += row[i];
    }
    d[dst_off] = total;
  }
}

/**
 * @brief Sum a contiguous u64 tensor over reduced dims.
 *
 * @param[in]      src    Source operand, dense reduced run.
 * @param[in,out]  dst    Destination operand.
 * @param[in]      form   Canonical form of the problem.
 * @param[in,out]  status Receives the operation status.
 *
 * @pre @p status must not be @c nullptr.
 */
static inline void sum_contiguous_map_u64_avx2(const Tensor *src, Tensor *dst,
                                               const ReduceCanonicalForm *form,
                                               novaStatus_t *status) {
  sum_dispatch_runs(sum_u64_run_avx2, src, dst, form, status);
}

/**
 * @brief Sum a contiguous s8 range over reduced dims.
 *
 * Requires: AVX512F, AVX512BW
 *
 * @param[in]      src         Source operand, dense reduced runs.
 * @param[in,out]  dst         Destination operand.
 * @param[in]      form        Canonical form of the problem.
 * @param[in]      idle_begin  First idle row in the range.
 * @param[in]      idle_end    One past the last idle row in the range.
 */
[[gnu::target("avx512f,avx512bw")]] static void
sum_s8_run_avx512(const Tensor *src, Tensor *dst,
                  const ReduceCanonicalForm *form, size_t idle_begin,
                  size_t idle_end) {
  const size_t step = NOVA_SIMD_S8_WITH_AVX512F;
  const size_t unroll_step = step * 8;
  const int8 *s = src->data.s8 + (src->offset / src->item_size);
  int8 *d = dst->data.s8 + (dst->offset / dst->item_size);
  const size_t run = form->reduce_size;
  const size_t n_unroll = run - (run % unroll_step);
  const size_t n = run - (run % step);
  const size_t idle_ndims = form->ndims != 0 ? form->ndims - 1 : 0;

  for (size_t idle = idle_begin; idle < idle_end; ++idle) {
    size_t src_off = 0;
    size_t dst_off = 0;
    size_t *offsets[2] = {&src_off, &dst_off};
    compute_offsets(offsets, idle_ndims, idle, form);
    const int8 *row = s + src_off;

    const __m512i zero = _mm512_setzero_si512();
    const __m512i sign_flip = _mm512_set1_epi8((char)0x80);

    __m512i r0 = _mm512_setzero_si512();
    __m512i r1 = _mm512_setzero_si512();
    __m512i r2 = _mm512_setzero_si512();
    __m512i r3 = _mm512_setzero_si512();
    __m512i r4 = _mm512_setzero_si512();
    __m512i r5 = _mm512_setzero_si512();
    __m512i r6 = _mm512_setzero_si512();
    __m512i r7 = _mm512_setzero_si512();

    size_t i = 0;
    for (; i < n_unroll; i += unroll_step) {
      __m512i v0 = _mm512_xor_si512(_mm512_loadu_si512((const void *)&row[i]),
                                    sign_flip);
      __m512i v1 = _mm512_xor_si512(
          _mm512_loadu_si512((const void *)&row[i + step]), sign_flip);
      __m512i v2 = _mm512_xor_si512(
          _mm512_loadu_si512((const void *)&row[i + (step * 2)]), sign_flip);
      __m512i v3 = _mm512_xor_si512(
          _mm512_loadu_si512((const void *)&row[i + (step * 3)]), sign_flip);
      __m512i v4 = _mm512_xor_si512(
          _mm512_loadu_si512((const void *)&row[i + (step * 4)]), sign_flip);
      __m512i v5 = _mm512_xor_si512(
          _mm512_loadu_si512((const void *)&row[i + (step * 5)]), sign_flip);
      __m512i v6 = _mm512_xor_si512(
          _mm512_loadu_si512((const void *)&row[i + (step * 6)]), sign_flip);
      __m512i v7 = _mm512_xor_si512(
          _mm512_loadu_si512((const void *)&row[i + (step * 7)]), sign_flip);

      r0 = _mm512_add_epi64(r0, _mm512_sad_epu8(v0, zero));
      r1 = _mm512_add_epi64(r1, _mm512_sad_epu8(v1, zero));
      r2 = _mm512_add_epi64(r2, _mm512_sad_epu8(v2, zero));
      r3 = _mm512_add_epi64(r3, _mm512_sad_epu8(v3, zero));
      r4 = _mm512_add_epi64(r4, _mm512_sad_epu8(v4, zero));
      r5 = _mm512_add_epi64(r5, _mm512_sad_epu8(v5, zero));
      r6 = _mm512_add_epi64(r6, _mm512_sad_epu8(v6, zero));
      r7 = _mm512_add_epi64(r7, _mm512_sad_epu8(v7, zero));
    }

    r0 = _mm512_add_epi64(
        _mm512_add_epi64(_mm512_add_epi64(r0, r1), _mm512_add_epi64(r2, r3)),
        _mm512_add_epi64(_mm512_add_epi64(r4, r5), _mm512_add_epi64(r6, r7)));

    for (; i < n; i += step) {
      __m512i v = _mm512_xor_si512(_mm512_loadu_si512((const void *)&row[i]),
                                   sign_flip);
      r0 = _mm512_add_epi64(r0, _mm512_sad_epu8(v, zero));
    }

    __m256i half = _mm256_add_epi64(_mm512_castsi512_si256(r0),
                                    _mm512_extracti64x4_epi64(r0, 1));
    __m128i sum = _mm_add_epi64(_mm256_castsi256_si128(half),
                                _mm256_extracti128_si256(half, 1));
    __m128i high = _mm_unpackhi_epi64(sum, sum);
    int64 total = _mm_cvtsi128_si64(_mm_add_epi64(sum, high));
    total -= (int64)n * 128;

    for (; i < run; ++i) {
      total += (int64)row[i];
    }
    d[dst_off] = total > INT8_MAX   ? INT8_MAX
                 : total < INT8_MIN ? INT8_MIN
                                    : (int8)total;
  }
}

/**
 * @brief Sum a contiguous s8 tensor over reduced dims.
 *
 * @param[in]      src    Source operand, dense reduced run.
 * @param[in,out]  dst    Destination operand.
 * @param[in]      form   Canonical form of the problem.
 * @param[in,out]  status Receives the operation status.
 *
 * @pre @p status must not be @c nullptr.
 */
static inline void sum_contiguous_map_s8_avx512(const Tensor *src, Tensor *dst,
                                                const ReduceCanonicalForm *form,
                                                novaStatus_t *status) {
  sum_dispatch_runs(sum_s8_run_avx512, src, dst, form, status);
}

/**
 * @brief Sum a contiguous u8 range over reduced dims.
 *
 * Requires: AVX512F, AVX512BW
 *
 * @param[in]      src         Source operand, dense reduced runs.
 * @param[in,out]  dst         Destination operand.
 * @param[in]      form        Canonical form of the problem.
 * @param[in]      idle_begin  First idle row in the range.
 * @param[in]      idle_end    One past the last idle row in the range.
 */
[[gnu::target("avx512f,avx512bw")]] static void
sum_u8_run_avx512(const Tensor *src, Tensor *dst,
                  const ReduceCanonicalForm *form, size_t idle_begin,
                  size_t idle_end) {
  const size_t step = NOVA_SIMD_U8_WITH_AVX512F;
  const size_t unroll_step = step * 8;
  const uint8 *s = src->data.u8 + (src->offset / src->item_size);
  uint8 *d = dst->data.u8 + (dst->offset / dst->item_size);
  const size_t run = form->reduce_size;
  const size_t n_unroll = run - (run % unroll_step);
  const size_t n = run - (run % step);
  const size_t idle_ndims = form->ndims != 0 ? form->ndims - 1 : 0;

  for (size_t idle = idle_begin; idle < idle_end; ++idle) {
    size_t src_off = 0;
    size_t dst_off = 0;
    size_t *offsets[2] = {&src_off, &dst_off};
    compute_offsets(offsets, idle_ndims, idle, form);
    const uint8 *row = s + src_off;

    const __m512i zero = _mm512_setzero_si512();

    __m512i r0 = _mm512_setzero_si512();
    __m512i r1 = _mm512_setzero_si512();
    __m512i r2 = _mm512_setzero_si512();
    __m512i r3 = _mm512_setzero_si512();
    __m512i r4 = _mm512_setzero_si512();
    __m512i r5 = _mm512_setzero_si512();
    __m512i r6 = _mm512_setzero_si512();
    __m512i r7 = _mm512_setzero_si512();

    size_t i = 0;
    for (; i < n_unroll; i += unroll_step) {
      __m512i v0 = _mm512_loadu_si512((const void *)&row[i]);
      __m512i v1 = _mm512_loadu_si512((const void *)&row[i + step]);
      __m512i v2 = _mm512_loadu_si512((const void *)&row[i + (step * 2)]);
      __m512i v3 = _mm512_loadu_si512((const void *)&row[i + (step * 3)]);
      __m512i v4 = _mm512_loadu_si512((const void *)&row[i + (step * 4)]);
      __m512i v5 = _mm512_loadu_si512((const void *)&row[i + (step * 5)]);
      __m512i v6 = _mm512_loadu_si512((const void *)&row[i + (step * 6)]);
      __m512i v7 = _mm512_loadu_si512((const void *)&row[i + (step * 7)]);

      r0 = _mm512_add_epi64(r0, _mm512_sad_epu8(v0, zero));
      r1 = _mm512_add_epi64(r1, _mm512_sad_epu8(v1, zero));
      r2 = _mm512_add_epi64(r2, _mm512_sad_epu8(v2, zero));
      r3 = _mm512_add_epi64(r3, _mm512_sad_epu8(v3, zero));
      r4 = _mm512_add_epi64(r4, _mm512_sad_epu8(v4, zero));
      r5 = _mm512_add_epi64(r5, _mm512_sad_epu8(v5, zero));
      r6 = _mm512_add_epi64(r6, _mm512_sad_epu8(v6, zero));
      r7 = _mm512_add_epi64(r7, _mm512_sad_epu8(v7, zero));
    }

    r0 = _mm512_add_epi64(
        _mm512_add_epi64(_mm512_add_epi64(r0, r1), _mm512_add_epi64(r2, r3)),
        _mm512_add_epi64(_mm512_add_epi64(r4, r5), _mm512_add_epi64(r6, r7)));

    for (; i < n; i += step) {
      __m512i v = _mm512_loadu_si512((const void *)&row[i]);
      r0 = _mm512_add_epi64(r0, _mm512_sad_epu8(v, zero));
    }

    __m256i half = _mm256_add_epi64(_mm512_castsi512_si256(r0),
                                    _mm512_extracti64x4_epi64(r0, 1));
    __m128i sum = _mm_add_epi64(_mm256_castsi256_si128(half),
                                _mm256_extracti128_si256(half, 1));
    __m128i high = _mm_unpackhi_epi64(sum, sum);
    uint64 total = (uint64)_mm_cvtsi128_si64(_mm_add_epi64(sum, high));

    for (; i < run; ++i) {
      total += (uint64)row[i];
    }
    d[dst_off] = total > UINT8_MAX ? UINT8_MAX : (uint8)total;
  }
}

/**
 * @brief Sum a contiguous u8 tensor over reduced dims.
 *
 * @param[in]      src    Source operand, dense reduced run.
 * @param[in,out]  dst    Destination operand.
 * @param[in]      form   Canonical form of the problem.
 * @param[in,out]  status Receives the operation status.
 *
 * @pre @p status must not be @c nullptr.
 */
static inline void sum_contiguous_map_u8_avx512(const Tensor *src, Tensor *dst,
                                                const ReduceCanonicalForm *form,
                                                novaStatus_t *status) {
  sum_dispatch_runs(sum_u8_run_avx512, src, dst, form, status);
}

/**
 * @brief Sum a contiguous s16 range over reduced dims.
 *
 * Requires: AVX512F, AVX512BW
 *
 * @param[in]      src         Source operand, dense reduced runs.
 * @param[in,out]  dst         Destination operand.
 * @param[in]      form        Canonical form of the problem.
 * @param[in]      idle_begin  First idle row in the range.
 * @param[in]      idle_end    One past the last idle row in the range.
 */
[[gnu::target("avx512f,avx512bw")]] static void
sum_s16_run_avx512(const Tensor *src, Tensor *dst,
                   const ReduceCanonicalForm *form, size_t idle_begin,
                   size_t idle_end) {
  const size_t step = NOVA_SIMD_S16_WITH_AVX512F;
  const size_t unroll_step = step * 8;
  const size_t block = unroll_step * 32768;
  const int16 *s = src->data.s16 + (src->offset / src->item_size);
  int16 *d = dst->data.s16 + (dst->offset / dst->item_size);
  const size_t run = form->reduce_size;
  const size_t n_unroll = run - (run % unroll_step);
  const size_t n = run - (run % step);
  const size_t idle_ndims = form->ndims != 0 ? form->ndims - 1 : 0;

  for (size_t idle = idle_begin; idle < idle_end; ++idle) {
    size_t src_off = 0;
    size_t dst_off = 0;
    size_t *offsets[2] = {&src_off, &dst_off};
    compute_offsets(offsets, idle_ndims, idle, form);
    const int16 *row = s + src_off;

    const __m512i ones = _mm512_set1_epi16(1);

    __m512i acc = _mm512_setzero_si512();

    size_t i = 0;
    while (i < n_unroll) {
      const size_t end = n_unroll - i > block ? i + block : n_unroll;

      __m512i r0 = _mm512_setzero_si512();
      __m512i r1 = _mm512_setzero_si512();
      __m512i r2 = _mm512_setzero_si512();
      __m512i r3 = _mm512_setzero_si512();
      __m512i r4 = _mm512_setzero_si512();
      __m512i r5 = _mm512_setzero_si512();
      __m512i r6 = _mm512_setzero_si512();
      __m512i r7 = _mm512_setzero_si512();

      for (; i < end; i += unroll_step) {
        __m512i v0 = _mm512_loadu_si512((const void *)&row[i]);
        __m512i v1 = _mm512_loadu_si512((const void *)&row[i + step]);
        __m512i v2 = _mm512_loadu_si512((const void *)&row[i + (step * 2)]);
        __m512i v3 = _mm512_loadu_si512((const void *)&row[i + (step * 3)]);
        __m512i v4 = _mm512_loadu_si512((const void *)&row[i + (step * 4)]);
        __m512i v5 = _mm512_loadu_si512((const void *)&row[i + (step * 5)]);
        __m512i v6 = _mm512_loadu_si512((const void *)&row[i + (step * 6)]);
        __m512i v7 = _mm512_loadu_si512((const void *)&row[i + (step * 7)]);

        r0 = _mm512_add_epi32(r0, _mm512_madd_epi16(v0, ones));
        r1 = _mm512_add_epi32(r1, _mm512_madd_epi16(v1, ones));
        r2 = _mm512_add_epi32(r2, _mm512_madd_epi16(v2, ones));
        r3 = _mm512_add_epi32(r3, _mm512_madd_epi16(v3, ones));
        r4 = _mm512_add_epi32(r4, _mm512_madd_epi16(v4, ones));
        r5 = _mm512_add_epi32(r5, _mm512_madd_epi16(v5, ones));
        r6 = _mm512_add_epi32(r6, _mm512_madd_epi16(v6, ones));
        r7 = _mm512_add_epi32(r7, _mm512_madd_epi16(v7, ones));
      }

      acc = _mm512_add_epi64(acc,
                             _mm512_cvtepi32_epi64(_mm512_castsi512_si256(r0)));
      acc = _mm512_add_epi64(
          acc, _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(r0, 1)));
      acc = _mm512_add_epi64(acc,
                             _mm512_cvtepi32_epi64(_mm512_castsi512_si256(r1)));
      acc = _mm512_add_epi64(
          acc, _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(r1, 1)));
      acc = _mm512_add_epi64(acc,
                             _mm512_cvtepi32_epi64(_mm512_castsi512_si256(r2)));
      acc = _mm512_add_epi64(
          acc, _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(r2, 1)));
      acc = _mm512_add_epi64(acc,
                             _mm512_cvtepi32_epi64(_mm512_castsi512_si256(r3)));
      acc = _mm512_add_epi64(
          acc, _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(r3, 1)));
      acc = _mm512_add_epi64(acc,
                             _mm512_cvtepi32_epi64(_mm512_castsi512_si256(r4)));
      acc = _mm512_add_epi64(
          acc, _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(r4, 1)));
      acc = _mm512_add_epi64(acc,
                             _mm512_cvtepi32_epi64(_mm512_castsi512_si256(r5)));
      acc = _mm512_add_epi64(
          acc, _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(r5, 1)));
      acc = _mm512_add_epi64(acc,
                             _mm512_cvtepi32_epi64(_mm512_castsi512_si256(r6)));
      acc = _mm512_add_epi64(
          acc, _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(r6, 1)));
      acc = _mm512_add_epi64(acc,
                             _mm512_cvtepi32_epi64(_mm512_castsi512_si256(r7)));
      acc = _mm512_add_epi64(
          acc, _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(r7, 1)));
    }

    for (; i < n; i += step) {
      __m512i v = _mm512_loadu_si512((const void *)&row[i]);
      __m512i q = _mm512_madd_epi16(v, ones);
      acc = _mm512_add_epi64(acc,
                             _mm512_cvtepi32_epi64(_mm512_castsi512_si256(q)));
      acc = _mm512_add_epi64(
          acc, _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(q, 1)));
    }

    __m256i half = _mm256_add_epi64(_mm512_castsi512_si256(acc),
                                    _mm512_extracti64x4_epi64(acc, 1));
    __m128i sum = _mm_add_epi64(_mm256_castsi256_si128(half),
                                _mm256_extracti128_si256(half, 1));
    __m128i high = _mm_unpackhi_epi64(sum, sum);
    int64 total = _mm_cvtsi128_si64(_mm_add_epi64(sum, high));

    for (; i < run; ++i) {
      total += (int64)row[i];
    }
    d[dst_off] = (int16)total;
  }
}

/**
 * @brief Sum a contiguous s16 tensor over reduced dims.
 *
 * @param[in]      src    Source operand, dense reduced run.
 * @param[in,out]  dst    Destination operand.
 * @param[in]      form   Canonical form of the problem.
 * @param[in,out]  status Receives the operation status.
 *
 * @pre @p status must not be @c nullptr.
 */
static inline void
sum_contiguous_map_s16_avx512(const Tensor *src, Tensor *dst,
                              const ReduceCanonicalForm *form,
                              novaStatus_t *status) {
  sum_dispatch_runs(sum_s16_run_avx512, src, dst, form, status);
}

/**
 * @brief Sum a contiguous u16 range over reduced dims.
 *
 * Requires: AVX512F, AVX512BW
 *
 * @param[in]      src         Source operand, dense reduced runs.
 * @param[in,out]  dst         Destination operand.
 * @param[in]      form        Canonical form of the problem.
 * @param[in]      idle_begin  First idle row in the range.
 * @param[in]      idle_end    One past the last idle row in the range.
 */
[[gnu::target("avx512f,avx512bw")]] static void
sum_u16_run_avx512(const Tensor *src, Tensor *dst,
                   const ReduceCanonicalForm *form, size_t idle_begin,
                   size_t idle_end) {
  const size_t step = NOVA_SIMD_U16_WITH_AVX512F;
  const size_t unroll_step = step * 8;
  const size_t block = unroll_step * 32768;
  const uint16 *s = src->data.u16 + (src->offset / src->item_size);
  uint16 *d = dst->data.u16 + (dst->offset / dst->item_size);
  const size_t run = form->reduce_size;
  const size_t n_unroll = run - (run % unroll_step);
  const size_t n = run - (run % step);
  const size_t idle_ndims = form->ndims != 0 ? form->ndims - 1 : 0;

  for (size_t idle = idle_begin; idle < idle_end; ++idle) {
    size_t src_off = 0;
    size_t dst_off = 0;
    size_t *offsets[2] = {&src_off, &dst_off};
    compute_offsets(offsets, idle_ndims, idle, form);
    const uint16 *row = s + src_off;

    const __m512i ones = _mm512_set1_epi16(1);
    const __m512i sign_flip = _mm512_set1_epi16((short)0x8000);

    __m512i acc = _mm512_setzero_si512();

    size_t i = 0;
    while (i < n_unroll) {
      const size_t end = n_unroll - i > block ? i + block : n_unroll;

      __m512i r0 = _mm512_setzero_si512();
      __m512i r1 = _mm512_setzero_si512();
      __m512i r2 = _mm512_setzero_si512();
      __m512i r3 = _mm512_setzero_si512();
      __m512i r4 = _mm512_setzero_si512();
      __m512i r5 = _mm512_setzero_si512();
      __m512i r6 = _mm512_setzero_si512();
      __m512i r7 = _mm512_setzero_si512();

      for (; i < end; i += unroll_step) {
        __m512i v0 = _mm512_xor_si512(_mm512_loadu_si512((const void *)&row[i]),
                                      sign_flip);
        __m512i v1 = _mm512_xor_si512(
            _mm512_loadu_si512((const void *)&row[i + step]), sign_flip);
        __m512i v2 = _mm512_xor_si512(
            _mm512_loadu_si512((const void *)&row[i + (step * 2)]), sign_flip);
        __m512i v3 = _mm512_xor_si512(
            _mm512_loadu_si512((const void *)&row[i + (step * 3)]), sign_flip);
        __m512i v4 = _mm512_xor_si512(
            _mm512_loadu_si512((const void *)&row[i + (step * 4)]), sign_flip);
        __m512i v5 = _mm512_xor_si512(
            _mm512_loadu_si512((const void *)&row[i + (step * 5)]), sign_flip);
        __m512i v6 = _mm512_xor_si512(
            _mm512_loadu_si512((const void *)&row[i + (step * 6)]), sign_flip);
        __m512i v7 = _mm512_xor_si512(
            _mm512_loadu_si512((const void *)&row[i + (step * 7)]), sign_flip);

        r0 = _mm512_add_epi32(r0, _mm512_madd_epi16(v0, ones));
        r1 = _mm512_add_epi32(r1, _mm512_madd_epi16(v1, ones));
        r2 = _mm512_add_epi32(r2, _mm512_madd_epi16(v2, ones));
        r3 = _mm512_add_epi32(r3, _mm512_madd_epi16(v3, ones));
        r4 = _mm512_add_epi32(r4, _mm512_madd_epi16(v4, ones));
        r5 = _mm512_add_epi32(r5, _mm512_madd_epi16(v5, ones));
        r6 = _mm512_add_epi32(r6, _mm512_madd_epi16(v6, ones));
        r7 = _mm512_add_epi32(r7, _mm512_madd_epi16(v7, ones));
      }

      acc = _mm512_add_epi64(acc,
                             _mm512_cvtepi32_epi64(_mm512_castsi512_si256(r0)));
      acc = _mm512_add_epi64(
          acc, _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(r0, 1)));
      acc = _mm512_add_epi64(acc,
                             _mm512_cvtepi32_epi64(_mm512_castsi512_si256(r1)));
      acc = _mm512_add_epi64(
          acc, _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(r1, 1)));
      acc = _mm512_add_epi64(acc,
                             _mm512_cvtepi32_epi64(_mm512_castsi512_si256(r2)));
      acc = _mm512_add_epi64(
          acc, _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(r2, 1)));
      acc = _mm512_add_epi64(acc,
                             _mm512_cvtepi32_epi64(_mm512_castsi512_si256(r3)));
      acc = _mm512_add_epi64(
          acc, _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(r3, 1)));
      acc = _mm512_add_epi64(acc,
                             _mm512_cvtepi32_epi64(_mm512_castsi512_si256(r4)));
      acc = _mm512_add_epi64(
          acc, _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(r4, 1)));
      acc = _mm512_add_epi64(acc,
                             _mm512_cvtepi32_epi64(_mm512_castsi512_si256(r5)));
      acc = _mm512_add_epi64(
          acc, _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(r5, 1)));
      acc = _mm512_add_epi64(acc,
                             _mm512_cvtepi32_epi64(_mm512_castsi512_si256(r6)));
      acc = _mm512_add_epi64(
          acc, _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(r6, 1)));
      acc = _mm512_add_epi64(acc,
                             _mm512_cvtepi32_epi64(_mm512_castsi512_si256(r7)));
      acc = _mm512_add_epi64(
          acc, _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(r7, 1)));
    }

    for (; i < n; i += step) {
      __m512i v = _mm512_xor_si512(_mm512_loadu_si512((const void *)&row[i]),
                                   sign_flip);
      __m512i q = _mm512_madd_epi16(v, ones);
      acc = _mm512_add_epi64(acc,
                             _mm512_cvtepi32_epi64(_mm512_castsi512_si256(q)));
      acc = _mm512_add_epi64(
          acc, _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(q, 1)));
    }

    __m256i half = _mm256_add_epi64(_mm512_castsi512_si256(acc),
                                    _mm512_extracti64x4_epi64(acc, 1));
    __m128i sum = _mm_add_epi64(_mm256_castsi256_si128(half),
                                _mm256_extracti128_si256(half, 1));
    __m128i high = _mm_unpackhi_epi64(sum, sum);
    uint64 total = (uint64)(_mm_cvtsi128_si64(_mm_add_epi64(sum, high)) +
                            ((int64)n * 32768));

    for (; i < run; ++i) {
      total += (uint64)row[i];
    }
    d[dst_off] = (uint16)total;
  }
}

/**
 * @brief Sum a contiguous u16 tensor over reduced dims.
 *
 * @param[in]      src    Source operand, dense reduced run.
 * @param[in,out]  dst    Destination operand.
 * @param[in]      form   Canonical form of the problem.
 * @param[in,out]  status Receives the operation status.
 *
 * @pre @p status must not be @c nullptr.
 */
static inline void
sum_contiguous_map_u16_avx512(const Tensor *src, Tensor *dst,
                              const ReduceCanonicalForm *form,
                              novaStatus_t *status) {
  sum_dispatch_runs(sum_u16_run_avx512, src, dst, form, status);
}

/**
 * @brief Sum a contiguous s32 range over reduced dims.
 *
 * Requires: AVX512F
 *
 * @param[in]      src         Source operand, dense reduced runs.
 * @param[in,out]  dst         Destination operand.
 * @param[in]      form        Canonical form of the problem.
 * @param[in]      idle_begin  First idle row in the range.
 * @param[in]      idle_end    One past the last idle row in the range.
 */
[[gnu::target("avx512f")]] static void
sum_s32_run_avx512(const Tensor *src, Tensor *dst,
                   const ReduceCanonicalForm *form, size_t idle_begin,
                   size_t idle_end) {
  const size_t step = NOVA_SIMD_S32_WITH_AVX512F;
  const size_t unroll_step = step * 8;
  const int32 *s = src->data.s32 + (src->offset / src->item_size);
  int32 *d = dst->data.s32 + (dst->offset / dst->item_size);
  const size_t run = form->reduce_size;
  const size_t n_unroll = run - (run % unroll_step);
  const size_t n = run - (run % step);
  const size_t idle_ndims = form->ndims != 0 ? form->ndims - 1 : 0;

  for (size_t idle = idle_begin; idle < idle_end; ++idle) {
    size_t src_off = 0;
    size_t dst_off = 0;
    size_t *offsets[2] = {&src_off, &dst_off};
    compute_offsets(offsets, idle_ndims, idle, form);
    const int32 *row = s + src_off;

    __m512i r0 = _mm512_setzero_si512();
    __m512i r1 = _mm512_setzero_si512();
    __m512i r2 = _mm512_setzero_si512();
    __m512i r3 = _mm512_setzero_si512();
    __m512i r4 = _mm512_setzero_si512();
    __m512i r5 = _mm512_setzero_si512();
    __m512i r6 = _mm512_setzero_si512();
    __m512i r7 = _mm512_setzero_si512();

    size_t i = 0;
    for (; i < n_unroll; i += unroll_step) {
      __m512i v0 = _mm512_loadu_si512((const void *)&row[i]);
      __m512i v1 = _mm512_loadu_si512((const void *)&row[i + step]);
      __m512i v2 = _mm512_loadu_si512((const void *)&row[i + (step * 2)]);
      __m512i v3 = _mm512_loadu_si512((const void *)&row[i + (step * 3)]);
      __m512i v4 = _mm512_loadu_si512((const void *)&row[i + (step * 4)]);
      __m512i v5 = _mm512_loadu_si512((const void *)&row[i + (step * 5)]);
      __m512i v6 = _mm512_loadu_si512((const void *)&row[i + (step * 6)]);
      __m512i v7 = _mm512_loadu_si512((const void *)&row[i + (step * 7)]);

      r0 = _mm512_add_epi64(
          r0, _mm512_add_epi64(
                  _mm512_cvtepi32_epi64(_mm512_castsi512_si256(v0)),
                  _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(v0, 1))));
      r1 = _mm512_add_epi64(
          r1, _mm512_add_epi64(
                  _mm512_cvtepi32_epi64(_mm512_castsi512_si256(v1)),
                  _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(v1, 1))));
      r2 = _mm512_add_epi64(
          r2, _mm512_add_epi64(
                  _mm512_cvtepi32_epi64(_mm512_castsi512_si256(v2)),
                  _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(v2, 1))));
      r3 = _mm512_add_epi64(
          r3, _mm512_add_epi64(
                  _mm512_cvtepi32_epi64(_mm512_castsi512_si256(v3)),
                  _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(v3, 1))));
      r4 = _mm512_add_epi64(
          r4, _mm512_add_epi64(
                  _mm512_cvtepi32_epi64(_mm512_castsi512_si256(v4)),
                  _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(v4, 1))));
      r5 = _mm512_add_epi64(
          r5, _mm512_add_epi64(
                  _mm512_cvtepi32_epi64(_mm512_castsi512_si256(v5)),
                  _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(v5, 1))));
      r6 = _mm512_add_epi64(
          r6, _mm512_add_epi64(
                  _mm512_cvtepi32_epi64(_mm512_castsi512_si256(v6)),
                  _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(v6, 1))));
      r7 = _mm512_add_epi64(
          r7, _mm512_add_epi64(
                  _mm512_cvtepi32_epi64(_mm512_castsi512_si256(v7)),
                  _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(v7, 1))));
    }

    r0 = _mm512_add_epi64(
        _mm512_add_epi64(_mm512_add_epi64(r0, r1), _mm512_add_epi64(r2, r3)),
        _mm512_add_epi64(_mm512_add_epi64(r4, r5), _mm512_add_epi64(r6, r7)));

    for (; i < n; i += step) {
      __m512i v = _mm512_loadu_si512((const void *)&row[i]);
      r0 = _mm512_add_epi64(r0,
                            _mm512_cvtepi32_epi64(_mm512_castsi512_si256(v)));
      r0 = _mm512_add_epi64(
          r0, _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(v, 1)));
    }

    __m256i half = _mm256_add_epi64(_mm512_castsi512_si256(r0),
                                    _mm512_extracti64x4_epi64(r0, 1));
    __m128i sum = _mm_add_epi64(_mm256_castsi256_si128(half),
                                _mm256_extracti128_si256(half, 1));
    __m128i high = _mm_unpackhi_epi64(sum, sum);
    int64 total = _mm_cvtsi128_si64(_mm_add_epi64(sum, high));

    for (; i < run; ++i) {
      total += (int64)row[i];
    }
    d[dst_off] = (int32)total;
  }
}

/**
 * @brief Sum a contiguous s32 tensor over reduced dims.
 *
 * @param[in]      src    Source operand, dense reduced run.
 * @param[in,out]  dst    Destination operand.
 * @param[in]      form   Canonical form of the problem.
 * @param[in,out]  status Receives the operation status.
 *
 * @pre @p status must not be @c nullptr.
 */
static inline void
sum_contiguous_map_s32_avx512(const Tensor *src, Tensor *dst,
                              const ReduceCanonicalForm *form,
                              novaStatus_t *status) {
  sum_dispatch_runs(sum_s32_run_avx512, src, dst, form, status);
}

/**
 * @brief Sum a contiguous u32 range over reduced dims.
 *
 * Requires: AVX512F
 *
 * @param[in]      src         Source operand, dense reduced runs.
 * @param[in,out]  dst         Destination operand.
 * @param[in]      form        Canonical form of the problem.
 * @param[in]      idle_begin  First idle row in the range.
 * @param[in]      idle_end    One past the last idle row in the range.
 */
[[gnu::target("avx512f")]] static void
sum_u32_run_avx512(const Tensor *src, Tensor *dst,
                   const ReduceCanonicalForm *form, size_t idle_begin,
                   size_t idle_end) {
  const size_t step = NOVA_SIMD_U32_WITH_AVX512F;
  const size_t unroll_step = step * 8;
  const uint32 *s = src->data.u32 + (src->offset / src->item_size);
  uint32 *d = dst->data.u32 + (dst->offset / dst->item_size);
  const size_t run = form->reduce_size;
  const size_t n_unroll = run - (run % unroll_step);
  const size_t n = run - (run % step);
  const size_t idle_ndims = form->ndims != 0 ? form->ndims - 1 : 0;

  for (size_t idle = idle_begin; idle < idle_end; ++idle) {
    size_t src_off = 0;
    size_t dst_off = 0;
    size_t *offsets[2] = {&src_off, &dst_off};
    compute_offsets(offsets, idle_ndims, idle, form);
    const uint32 *row = s + src_off;

    const __m512i zero = _mm512_setzero_si512();

    __m512i r0 = _mm512_setzero_si512();
    __m512i r1 = _mm512_setzero_si512();
    __m512i r2 = _mm512_setzero_si512();
    __m512i r3 = _mm512_setzero_si512();
    __m512i r4 = _mm512_setzero_si512();
    __m512i r5 = _mm512_setzero_si512();
    __m512i r6 = _mm512_setzero_si512();
    __m512i r7 = _mm512_setzero_si512();

    size_t i = 0;
    for (; i < n_unroll; i += unroll_step) {
      __m512i v0 = _mm512_loadu_si512((const void *)&row[i]);
      __m512i v1 = _mm512_loadu_si512((const void *)&row[i + step]);
      __m512i v2 = _mm512_loadu_si512((const void *)&row[i + (step * 2)]);
      __m512i v3 = _mm512_loadu_si512((const void *)&row[i + (step * 3)]);
      __m512i v4 = _mm512_loadu_si512((const void *)&row[i + (step * 4)]);
      __m512i v5 = _mm512_loadu_si512((const void *)&row[i + (step * 5)]);
      __m512i v6 = _mm512_loadu_si512((const void *)&row[i + (step * 6)]);
      __m512i v7 = _mm512_loadu_si512((const void *)&row[i + (step * 7)]);

      r0 = _mm512_add_epi64(r0,
                            _mm512_add_epi64(_mm512_unpacklo_epi32(v0, zero),
                                             _mm512_unpackhi_epi32(v0, zero)));
      r1 = _mm512_add_epi64(r1,
                            _mm512_add_epi64(_mm512_unpacklo_epi32(v1, zero),
                                             _mm512_unpackhi_epi32(v1, zero)));
      r2 = _mm512_add_epi64(r2,
                            _mm512_add_epi64(_mm512_unpacklo_epi32(v2, zero),
                                             _mm512_unpackhi_epi32(v2, zero)));
      r3 = _mm512_add_epi64(r3,
                            _mm512_add_epi64(_mm512_unpacklo_epi32(v3, zero),
                                             _mm512_unpackhi_epi32(v3, zero)));
      r4 = _mm512_add_epi64(r4,
                            _mm512_add_epi64(_mm512_unpacklo_epi32(v4, zero),
                                             _mm512_unpackhi_epi32(v4, zero)));
      r5 = _mm512_add_epi64(r5,
                            _mm512_add_epi64(_mm512_unpacklo_epi32(v5, zero),
                                             _mm512_unpackhi_epi32(v5, zero)));
      r6 = _mm512_add_epi64(r6,
                            _mm512_add_epi64(_mm512_unpacklo_epi32(v6, zero),
                                             _mm512_unpackhi_epi32(v6, zero)));
      r7 = _mm512_add_epi64(r7,
                            _mm512_add_epi64(_mm512_unpacklo_epi32(v7, zero),
                                             _mm512_unpackhi_epi32(v7, zero)));
    }

    r0 = _mm512_add_epi64(
        _mm512_add_epi64(_mm512_add_epi64(r0, r1), _mm512_add_epi64(r2, r3)),
        _mm512_add_epi64(_mm512_add_epi64(r4, r5), _mm512_add_epi64(r6, r7)));

    for (; i < n; i += step) {
      __m512i v = _mm512_loadu_si512((const void *)&row[i]);
      r0 = _mm512_add_epi64(r0, _mm512_unpacklo_epi32(v, zero));
      r0 = _mm512_add_epi64(r0, _mm512_unpackhi_epi32(v, zero));
    }

    __m256i half = _mm256_add_epi64(_mm512_castsi512_si256(r0),
                                    _mm512_extracti64x4_epi64(r0, 1));
    __m128i sum = _mm_add_epi64(_mm256_castsi256_si128(half),
                                _mm256_extracti128_si256(half, 1));
    __m128i high = _mm_unpackhi_epi64(sum, sum);
    uint64 total = (uint64)_mm_cvtsi128_si64(_mm_add_epi64(sum, high));

    for (; i < run; ++i) {
      total += (uint64)row[i];
    }
    d[dst_off] = (uint32)total;
  }
}

/**
 * @brief Sum a contiguous u32 tensor over reduced dims.
 *
 * @param[in]      src    Source operand, dense reduced run.
 * @param[in,out]  dst    Destination operand.
 * @param[in]      form   Canonical form of the problem.
 * @param[in,out]  status Receives the operation status.
 *
 * @pre @p status must not be @c nullptr.
 */
static inline void
sum_contiguous_map_u32_avx512(const Tensor *src, Tensor *dst,
                              const ReduceCanonicalForm *form,
                              novaStatus_t *status) {
  sum_dispatch_runs(sum_u32_run_avx512, src, dst, form, status);
}

/**
 * @brief Sum a contiguous s64 range over reduced dims.
 *
 * Requires: AVX512F
 *
 * @param[in]      src         Source operand, dense reduced runs.
 * @param[in,out]  dst         Destination operand.
 * @param[in]      form        Canonical form of the problem.
 * @param[in]      idle_begin  First idle row in the range.
 * @param[in]      idle_end    One past the last idle row in the range.
 */
[[gnu::target("avx512f")]] static void
sum_s64_run_avx512(const Tensor *src, Tensor *dst,
                   const ReduceCanonicalForm *form, size_t idle_begin,
                   size_t idle_end) {
  const size_t step = NOVA_SIMD_S64_WITH_AVX512F;
  const size_t unroll_step = step * 8;
  const int64 *s = src->data.s64 + (src->offset / src->item_size);
  int64 *d = dst->data.s64 + (dst->offset / dst->item_size);
  const size_t run = form->reduce_size;
  const size_t n_unroll = run - (run % unroll_step);
  const size_t n = run - (run % step);
  const size_t idle_ndims = form->ndims != 0 ? form->ndims - 1 : 0;

  for (size_t idle = idle_begin; idle < idle_end; ++idle) {
    size_t src_off = 0;
    size_t dst_off = 0;
    size_t *offsets[2] = {&src_off, &dst_off};
    compute_offsets(offsets, idle_ndims, idle, form);
    const int64 *row = s + src_off;

    __m512i r0 = _mm512_setzero_si512();
    __m512i r1 = _mm512_setzero_si512();
    __m512i r2 = _mm512_setzero_si512();
    __m512i r3 = _mm512_setzero_si512();
    __m512i r4 = _mm512_setzero_si512();
    __m512i r5 = _mm512_setzero_si512();
    __m512i r6 = _mm512_setzero_si512();
    __m512i r7 = _mm512_setzero_si512();

    size_t i = 0;
    for (; i < n_unroll; i += unroll_step) {
      __m512i v0 = _mm512_loadu_si512((const void *)&row[i]);
      __m512i v1 = _mm512_loadu_si512((const void *)&row[i + step]);
      __m512i v2 = _mm512_loadu_si512((const void *)&row[i + (step * 2)]);
      __m512i v3 = _mm512_loadu_si512((const void *)&row[i + (step * 3)]);
      __m512i v4 = _mm512_loadu_si512((const void *)&row[i + (step * 4)]);
      __m512i v5 = _mm512_loadu_si512((const void *)&row[i + (step * 5)]);
      __m512i v6 = _mm512_loadu_si512((const void *)&row[i + (step * 6)]);
      __m512i v7 = _mm512_loadu_si512((const void *)&row[i + (step * 7)]);

      r0 = _mm512_add_epi64(r0, v0);
      r1 = _mm512_add_epi64(r1, v1);
      r2 = _mm512_add_epi64(r2, v2);
      r3 = _mm512_add_epi64(r3, v3);
      r4 = _mm512_add_epi64(r4, v4);
      r5 = _mm512_add_epi64(r5, v5);
      r6 = _mm512_add_epi64(r6, v6);
      r7 = _mm512_add_epi64(r7, v7);
    }

    r0 = _mm512_add_epi64(
        _mm512_add_epi64(_mm512_add_epi64(r0, r1), _mm512_add_epi64(r2, r3)),
        _mm512_add_epi64(_mm512_add_epi64(r4, r5), _mm512_add_epi64(r6, r7)));

    for (; i < n; i += step) {
      __m512i v = _mm512_loadu_si512((const void *)&row[i]);
      r0 = _mm512_add_epi64(r0, v);
    }

    __m256i half = _mm256_add_epi64(_mm512_castsi512_si256(r0),
                                    _mm512_extracti64x4_epi64(r0, 1));
    __m128i sum = _mm_add_epi64(_mm256_castsi256_si128(half),
                                _mm256_extracti128_si256(half, 1));
    __m128i high = _mm_unpackhi_epi64(sum, sum);
    int64 total = _mm_cvtsi128_si64(_mm_add_epi64(sum, high));

    for (; i < run; ++i) {
      total = (int64)((uint64)total + (uint64)row[i]);
    }
    d[dst_off] = total;
  }
}

/**
 * @brief Sum a contiguous s64 tensor over reduced dims.
 *
 * @param[in]      src    Source operand, dense reduced run.
 * @param[in,out]  dst    Destination operand.
 * @param[in]      form   Canonical form of the problem.
 * @param[in,out]  status Receives the operation status.
 *
 * @pre @p status must not be @c nullptr.
 */
static inline void
sum_contiguous_map_s64_avx512(const Tensor *src, Tensor *dst,
                              const ReduceCanonicalForm *form,
                              novaStatus_t *status) {
  sum_dispatch_runs(sum_s64_run_avx512, src, dst, form, status);
}

/**
 * @brief Sum a contiguous u64 range over reduced dims.
 *
 * Requires: AVX512F
 *
 * @param[in]      src         Source operand, dense reduced runs.
 * @param[in,out]  dst         Destination operand.
 * @param[in]      form        Canonical form of the problem.
 * @param[in]      idle_begin  First idle row in the range.
 * @param[in]      idle_end    One past the last idle row in the range.
 */
[[gnu::target("avx512f")]] static void
sum_u64_run_avx512(const Tensor *src, Tensor *dst,
                   const ReduceCanonicalForm *form, size_t idle_begin,
                   size_t idle_end) {
  const size_t step = NOVA_SIMD_U64_WITH_AVX512F;
  const size_t unroll_step = step * 8;
  const uint64 *s = src->data.u64 + (src->offset / src->item_size);
  uint64 *d = dst->data.u64 + (dst->offset / dst->item_size);
  const size_t run = form->reduce_size;
  const size_t n_unroll = run - (run % unroll_step);
  const size_t n = run - (run % step);
  const size_t idle_ndims = form->ndims != 0 ? form->ndims - 1 : 0;

  for (size_t idle = idle_begin; idle < idle_end; ++idle) {
    size_t src_off = 0;
    size_t dst_off = 0;
    size_t *offsets[2] = {&src_off, &dst_off};
    compute_offsets(offsets, idle_ndims, idle, form);
    const uint64 *row = s + src_off;

    __m512i r0 = _mm512_setzero_si512();
    __m512i r1 = _mm512_setzero_si512();
    __m512i r2 = _mm512_setzero_si512();
    __m512i r3 = _mm512_setzero_si512();
    __m512i r4 = _mm512_setzero_si512();
    __m512i r5 = _mm512_setzero_si512();
    __m512i r6 = _mm512_setzero_si512();
    __m512i r7 = _mm512_setzero_si512();

    size_t i = 0;
    for (; i < n_unroll; i += unroll_step) {
      __m512i v0 = _mm512_loadu_si512((const void *)&row[i]);
      __m512i v1 = _mm512_loadu_si512((const void *)&row[i + step]);
      __m512i v2 = _mm512_loadu_si512((const void *)&row[i + (step * 2)]);
      __m512i v3 = _mm512_loadu_si512((const void *)&row[i + (step * 3)]);
      __m512i v4 = _mm512_loadu_si512((const void *)&row[i + (step * 4)]);
      __m512i v5 = _mm512_loadu_si512((const void *)&row[i + (step * 5)]);
      __m512i v6 = _mm512_loadu_si512((const void *)&row[i + (step * 6)]);
      __m512i v7 = _mm512_loadu_si512((const void *)&row[i + (step * 7)]);

      r0 = _mm512_add_epi64(r0, v0);
      r1 = _mm512_add_epi64(r1, v1);
      r2 = _mm512_add_epi64(r2, v2);
      r3 = _mm512_add_epi64(r3, v3);
      r4 = _mm512_add_epi64(r4, v4);
      r5 = _mm512_add_epi64(r5, v5);
      r6 = _mm512_add_epi64(r6, v6);
      r7 = _mm512_add_epi64(r7, v7);
    }

    r0 = _mm512_add_epi64(
        _mm512_add_epi64(_mm512_add_epi64(r0, r1), _mm512_add_epi64(r2, r3)),
        _mm512_add_epi64(_mm512_add_epi64(r4, r5), _mm512_add_epi64(r6, r7)));

    for (; i < n; i += step) {
      __m512i v = _mm512_loadu_si512((const void *)&row[i]);
      r0 = _mm512_add_epi64(r0, v);
    }

    __m256i half = _mm256_add_epi64(_mm512_castsi512_si256(r0),
                                    _mm512_extracti64x4_epi64(r0, 1));
    __m128i sum = _mm_add_epi64(_mm256_castsi256_si128(half),
                                _mm256_extracti128_si256(half, 1));
    __m128i high = _mm_unpackhi_epi64(sum, sum);
    uint64 total = (uint64)_mm_cvtsi128_si64(_mm_add_epi64(sum, high));

    for (; i < run; ++i) {
      total += row[i];
    }
    d[dst_off] = total;
  }
}

/**
 * @brief Sum a contiguous u64 tensor over reduced dims.
 *
 * @param[in]      src    Source operand, dense reduced run.
 * @param[in,out]  dst    Destination operand.
 * @param[in]      form   Canonical form of the problem.
 * @param[in,out]  status Receives the operation status.
 *
 * @pre @p status must not be @c nullptr.
 */
static inline void
sum_contiguous_map_u64_avx512(const Tensor *src, Tensor *dst,
                              const ReduceCanonicalForm *form,
                              novaStatus_t *status) {
  sum_dispatch_runs(sum_u64_run_avx512, src, dst, form, status);
}

/**
 * @brief Sum a contiguous f64 tensor over reduced dims.
 *
 * @param[in]      src    Source operand, dense reduced run.
 * @param[in,out]  dst    Destination operand.
 * @param[in]      form   Canonical form of the problem.
 * @param[in,out]  status Receives the operation status.
 *
 * @pre @p status must not be @c nullptr.
 */
static inline void
sum_contiguous_map_f64_scalar(const Tensor *src, Tensor *dst,
                              const ReduceCanonicalForm *form,
                              novaStatus_t *status) {
  const float64 *s = src->data.f64 + (src->offset / src->item_size);
  float64 *d = dst->data.f64 + (dst->offset / dst->item_size);
  const size_t run = form->reduce_size;
  const size_t idle_ndims = form->ndims != 0 ? form->ndims - 1 : 0;
#ifdef NOVA_OPENMP
  auto threads = get_num_threads_from(ParallelComputeGroup, status);
  if (status->err != novaSuccess) {
    return;
  }
  const ReductionWork work =
      make_reduction_work(dst, form->reduce_size, form->idle_size);
  const ParallelDecision decision = decide_reduction(&work, threads);
#pragma omp parallel for num_threads(decision.num_threads)                     \
    schedule(static) if (decision.go)
#endif
  for (size_t idle = 0; idle < form->idle_size; ++idle) {
    size_t src_off = 0;
    size_t dst_off = 0;
    size_t *offsets[2] = {&src_off, &dst_off};
    compute_offsets(offsets, idle_ndims, idle, form);
    const float64 *row = s + src_off;
    float64 total = 0.0;
    for (size_t i = 0; i < run; ++i) {
      total += row[i];
    }
    d[dst_off] = total;
  }
  status->err = novaSuccess;
  status->message = nova_get_error_msg(novaSuccess, nullptr);
}

/**
 * @brief Sum a contiguous f32 tensor over reduced dims.
 *
 * @param[in]      src    Source operand, dense reduced run.
 * @param[in,out]  dst    Destination operand.
 * @param[in]      form   Canonical form of the problem.
 * @param[in,out]  status Receives the operation status.
 *
 * @pre @p status must not be @c nullptr.
 */
static inline void
sum_contiguous_map_f32_scalar(const Tensor *src, Tensor *dst,
                              const ReduceCanonicalForm *form,
                              novaStatus_t *status) {
  const float32 *s = src->data.f32 + (src->offset / src->item_size);
  float32 *d = dst->data.f32 + (dst->offset / dst->item_size);
  const size_t run = form->reduce_size;
  const size_t idle_ndims = form->ndims != 0 ? form->ndims - 1 : 0;
#ifdef NOVA_OPENMP
  auto threads = get_num_threads_from(ParallelComputeGroup, status);
  if (status->err != novaSuccess) {
    return;
  }
  const ReductionWork work =
      make_reduction_work(dst, form->reduce_size, form->idle_size);
  const ParallelDecision decision = decide_reduction(&work, threads);
#pragma omp parallel for num_threads(decision.num_threads)                     \
    schedule(static) if (decision.go)
#endif
  for (size_t idle = 0; idle < form->idle_size; ++idle) {
    size_t src_off = 0;
    size_t dst_off = 0;
    size_t *offsets[2] = {&src_off, &dst_off};
    compute_offsets(offsets, idle_ndims, idle, form);
    const float32 *row = s + src_off;
    float32 total = 0.0f;
    for (size_t i = 0; i < run; ++i) {
      total += row[i];
    }
    d[dst_off] = total;
  }
  status->err = novaSuccess;
  status->message = nova_get_error_msg(novaSuccess, nullptr);
}

/**
 * @brief Sum a contiguous fp16 tensor over reduced dims.
 *
 * @param[in]      src    Source operand, dense reduced run.
 * @param[in,out]  dst    Destination operand.
 * @param[in]      form   Canonical form of the problem.
 * @param[in,out]  status Receives the operation status.
 *
 * @pre @p status must not be @c nullptr.
 */
static inline void
sum_contiguous_map_fp16_scalar(const Tensor *src, Tensor *dst,
                               const ReduceCanonicalForm *form,
                               novaStatus_t *status) {
  const float16 *s = src->data.half + (src->offset / src->item_size);
  float16 *d = dst->data.half + (dst->offset / dst->item_size);
  const size_t run = form->reduce_size;
  const size_t idle_ndims = form->ndims != 0 ? form->ndims - 1 : 0;
#ifdef NOVA_OPENMP
  auto threads = get_num_threads_from(ParallelComputeGroup, status);
  if (status->err != novaSuccess) {
    return;
  }
  const ReductionWork work =
      make_reduction_work(dst, form->reduce_size, form->idle_size);
  const ParallelDecision decision = decide_reduction(&work, threads);
#pragma omp parallel for num_threads(decision.num_threads)                     \
    schedule(static) if (decision.go)
#endif
  for (size_t idle = 0; idle < form->idle_size; ++idle) {
    size_t src_off = 0;
    size_t dst_off = 0;
    size_t *offsets[2] = {&src_off, &dst_off};
    compute_offsets(offsets, idle_ndims, idle, form);
    const float16 *row = s + src_off;
    float32 total = 0.0f;
    for (size_t i = 0; i < run; ++i) {
      total += fp16_to_float(row[i]);
    }
    d[dst_off] = fp16_from_float(total);
  }
  status->err = novaSuccess;
  status->message = nova_get_error_msg(novaSuccess, nullptr);
}

/**
 * @brief Sum a contiguous bf16 tensor over reduced dims.
 *
 * @param[in]      src    Source operand, dense reduced run.
 * @param[in,out]  dst    Destination operand.
 * @param[in]      form   Canonical form of the problem.
 * @param[in,out]  status Receives the operation status.
 *
 * @pre @p status must not be @c nullptr.
 */
static inline void
sum_contiguous_map_bf16_scalar(const Tensor *src, Tensor *dst,
                               const ReduceCanonicalForm *form,
                               novaStatus_t *status) {
  const bfloat16 *s = src->data.bf16 + (src->offset / src->item_size);
  bfloat16 *d = dst->data.bf16 + (dst->offset / dst->item_size);
  const size_t run = form->reduce_size;
  const size_t idle_ndims = form->ndims != 0 ? form->ndims - 1 : 0;
#ifdef NOVA_OPENMP
  auto threads = get_num_threads_from(ParallelComputeGroup, status);
  if (status->err != novaSuccess) {
    return;
  }
  const ReductionWork work =
      make_reduction_work(dst, form->reduce_size, form->idle_size);
  const ParallelDecision decision = decide_reduction(&work, threads);
#pragma omp parallel for num_threads(decision.num_threads)                     \
    schedule(static) if (decision.go)
#endif
  for (size_t idle = 0; idle < form->idle_size; ++idle) {
    size_t src_off = 0;
    size_t dst_off = 0;
    size_t *offsets[2] = {&src_off, &dst_off};
    compute_offsets(offsets, idle_ndims, idle, form);
    const bfloat16 *row = s + src_off;
    float32 total = 0.0f;
    for (size_t i = 0; i < run; ++i) {
      total += bf16_to_float(row[i]);
    }
    d[dst_off] = bf16_from_float(total);
  }
  status->err = novaSuccess;
  status->message = nova_get_error_msg(novaSuccess, nullptr);
}

/**
 * @brief Sum a contiguous fp8e4m3 tensor over reduced dims.
 *
 * @param[in]      src    Source operand, dense reduced run.
 * @param[in,out]  dst    Destination operand.
 * @param[in]      form   Canonical form of the problem.
 * @param[in,out]  status Receives the operation status.
 *
 * @pre @p status must not be @c nullptr.
 */
static inline void
sum_contiguous_map_fp8e4m3_scalar(const Tensor *src, Tensor *dst,
                                  const ReduceCanonicalForm *form,
                                  novaStatus_t *status) {
  const float8_e4m3fn *s = src->data.fp8e4m3fn + (src->offset / src->item_size);
  float8_e4m3fn *d = dst->data.fp8e4m3fn + (dst->offset / dst->item_size);
  const size_t run = form->reduce_size;
  const size_t idle_ndims = form->ndims != 0 ? form->ndims - 1 : 0;
#ifdef NOVA_OPENMP
  auto threads = get_num_threads_from(ParallelComputeGroup, status);
  if (status->err != novaSuccess) {
    return;
  }
  const ReductionWork work =
      make_reduction_work(dst, form->reduce_size, form->idle_size);
  const ParallelDecision decision = decide_reduction(&work, threads);
#pragma omp parallel for num_threads(decision.num_threads)                     \
    schedule(static) if (decision.go)
#endif
  for (size_t idle = 0; idle < form->idle_size; ++idle) {
    size_t src_off = 0;
    size_t dst_off = 0;
    size_t *offsets[2] = {&src_off, &dst_off};
    compute_offsets(offsets, idle_ndims, idle, form);
    const float8_e4m3fn *row = s + src_off;
    float32 total = 0.0f;
    for (size_t i = 0; i < run; ++i) {
      total += fp8e4m3fn_to_float(row[i]);
    }
    d[dst_off] = fp8e4m3fn_from_float(total);
  }
  status->err = novaSuccess;
  status->message = nova_get_error_msg(novaSuccess, nullptr);
}

/**
 * @brief Sum a contiguous fp8e5m2 tensor over reduced dims.
 *
 * @param[in]      src    Source operand, dense reduced run.
 * @param[in,out]  dst    Destination operand.
 * @param[in]      form   Canonical form of the problem.
 * @param[in,out]  status Receives the operation status.
 *
 * @pre @p status must not be @c nullptr.
 */
static inline void
sum_contiguous_map_fp8e5m2_scalar(const Tensor *src, Tensor *dst,
                                  const ReduceCanonicalForm *form,
                                  novaStatus_t *status) {
  const float8_e5m2 *s = src->data.fp8e5m2 + (src->offset / src->item_size);
  float8_e5m2 *d = dst->data.fp8e5m2 + (dst->offset / dst->item_size);
  const size_t run = form->reduce_size;
  const size_t idle_ndims = form->ndims != 0 ? form->ndims - 1 : 0;
#ifdef NOVA_OPENMP
  auto threads = get_num_threads_from(ParallelComputeGroup, status);
  if (status->err != novaSuccess) {
    return;
  }
  const ReductionWork work =
      make_reduction_work(dst, form->reduce_size, form->idle_size);
  const ParallelDecision decision = decide_reduction(&work, threads);
#pragma omp parallel for num_threads(decision.num_threads)                     \
    schedule(static) if (decision.go)
#endif
  for (size_t idle = 0; idle < form->idle_size; ++idle) {
    size_t src_off = 0;
    size_t dst_off = 0;
    size_t *offsets[2] = {&src_off, &dst_off};
    compute_offsets(offsets, idle_ndims, idle, form);
    const float8_e5m2 *row = s + src_off;
    float32 total = 0.0f;
    for (size_t i = 0; i < run; ++i) {
      total += fp8e5m2_to_float(row[i]);
    }
    d[dst_off] = fp8e5m2_from_float(total);
  }
  status->err = novaSuccess;
  status->message = nova_get_error_msg(novaSuccess, nullptr);
}

/**
 * @brief Sum a contiguous fp8e4m3 range over reduced dims.
 *
 * Requires: AVX512F
 *
 * @param[in]      src         Source operand, dense reduced runs.
 * @param[in,out]  dst         Destination operand.
 * @param[in]      form        Canonical form of the problem.
 * @param[in]      idle_begin  First idle row in the range.
 * @param[in]      idle_end    One past the last idle row in the range.
 */
[[gnu::target("avx512f")]] static void
sum_fp8e4m3_run_avx512(const Tensor *src, Tensor *dst,
                       const ReduceCanonicalForm *form, size_t idle_begin,
                       size_t idle_end) {
  const float8_e4m3fn *s = src->data.fp8e4m3fn + (src->offset / src->item_size);
  float8_e4m3fn *d = dst->data.fp8e4m3fn + (dst->offset / dst->item_size);
  const size_t run = form->reduce_size;
  const size_t idle_ndims = form->ndims != 0 ? form->ndims - 1 : 0;
  for (size_t idle = idle_begin; idle < idle_end; ++idle) {
    size_t src_off = 0;
    size_t dst_off = 0;
    size_t *offsets[2] = {&src_off, &dst_off};
    compute_offsets(offsets, idle_ndims, idle, form);
    const float8_e4m3fn *row = s + src_off;
    __m512 acc = _mm512_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= run; i += 16) {
      const __m128i bytes = _mm_loadu_si128((const __m128i_u *)&row[i]);
      const __m512i idx = _mm512_cvtepu8_epi32(bytes);
      const __m512i bits = _mm512_i32gather_epi32(idx, sum_fp8e4m3_table, 4);
      acc = _mm512_add_ps(acc, _mm512_castsi512_ps(bits));
    }
    float32 total = _mm512_reduce_add_ps(acc);
    for (; i < run; ++i) {
      total += fp8e4m3fn_to_float(row[i]);
    }
    d[dst_off] = fp8e4m3fn_from_float(total);
  }
}

/**
 * @brief Sum a contiguous fp8e4m3 tensor with AVX-512 table lookup.
 *
 * @param[in]      src    Source operand, dense reduced run.
 * @param[in,out]  dst    Destination operand.
 * @param[in]      form   Canonical form of the problem.
 * @param[in,out]  status Receives the operation status.
 *
 * @pre @p status must not be @c nullptr.
 */
static inline void
sum_contiguous_map_fp8e4m3_avx512(const Tensor *src, Tensor *dst,
                                  const ReduceCanonicalForm *form,
                                  novaStatus_t *status) {
  sum_dispatch_runs(sum_fp8e4m3_run_avx512, src, dst, form, status);
}

/**
 * @brief Sum a contiguous fp8e5m2 range over reduced dims.
 *
 * Requires: AVX512F
 *
 * @param[in]      src         Source operand, dense reduced runs.
 * @param[in,out]  dst         Destination operand.
 * @param[in]      form        Canonical form of the problem.
 * @param[in]      idle_begin  First idle row in the range.
 * @param[in]      idle_end    One past the last idle row in the range.
 */
[[gnu::target("avx512f")]] static void
sum_fp8e5m2_run_avx512(const Tensor *src, Tensor *dst,
                       const ReduceCanonicalForm *form, size_t idle_begin,
                       size_t idle_end) {
  const float8_e5m2 *s = src->data.fp8e5m2 + (src->offset / src->item_size);
  float8_e5m2 *d = dst->data.fp8e5m2 + (dst->offset / dst->item_size);
  const size_t run = form->reduce_size;
  const size_t idle_ndims = form->ndims != 0 ? form->ndims - 1 : 0;
  for (size_t idle = idle_begin; idle < idle_end; ++idle) {
    size_t src_off = 0;
    size_t dst_off = 0;
    size_t *offsets[2] = {&src_off, &dst_off};
    compute_offsets(offsets, idle_ndims, idle, form);
    const float8_e5m2 *row = s + src_off;
    __m512 acc = _mm512_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= run; i += 16) {
      const __m128i bytes = _mm_loadu_si128((const __m128i_u *)&row[i]);
      const __m512i idx = _mm512_cvtepu8_epi32(bytes);
      const __m512i bits = _mm512_i32gather_epi32(idx, sum_fp8e5m2_table, 4);
      acc = _mm512_add_ps(acc, _mm512_castsi512_ps(bits));
    }
    float32 total = _mm512_reduce_add_ps(acc);
    for (; i < run; ++i) {
      total += fp8e5m2_to_float(row[i]);
    }
    d[dst_off] = fp8e5m2_from_float(total);
  }
}

/**
 * @brief Sum a contiguous fp8e5m2 tensor with AVX-512 table lookup.
 *
 * @param[in]      src    Source operand, dense reduced run.
 * @param[in,out]  dst    Destination operand.
 * @param[in]      form   Canonical form of the problem.
 * @param[in,out]  status Receives the operation status.
 *
 * @pre @p status must not be @c nullptr.
 */
static inline void
sum_contiguous_map_fp8e5m2_avx512(const Tensor *src, Tensor *dst,
                                  const ReduceCanonicalForm *form,
                                  novaStatus_t *status) {
  sum_dispatch_runs(sum_fp8e5m2_run_avx512, src, dst, form, status);
}

/**
 * @brief Sum a contiguous s8 tensor over reduced dims.
 *
 * @param[in]      src    Source operand, dense reduced run.
 * @param[in,out]  dst    Destination operand.
 * @param[in]      form   Canonical form of the problem.
 * @param[in,out]  status Receives the operation status.
 *
 * @pre @p status must not be @c nullptr.
 */
static inline void sum_contiguous_map_s8_scalar(const Tensor *src, Tensor *dst,
                                                const ReduceCanonicalForm *form,
                                                novaStatus_t *status) {
  const int8 *s = src->data.s8 + (src->offset / src->item_size);
  int8 *d = dst->data.s8 + (dst->offset / dst->item_size);
  const size_t run = form->reduce_size;
  const size_t idle_ndims = form->ndims != 0 ? form->ndims - 1 : 0;
#ifdef NOVA_OPENMP
  auto threads = get_num_threads_from(ParallelComputeGroup, status);
  if (status->err != novaSuccess) {
    return;
  }
  const ReductionWork work =
      make_reduction_work(dst, form->reduce_size, form->idle_size);
  const ParallelDecision decision = decide_reduction(&work, threads);
#pragma omp parallel for num_threads(decision.num_threads)                     \
    schedule(static) if (decision.go)
#endif
  for (size_t idle = 0; idle < form->idle_size; ++idle) {
    size_t src_off = 0;
    size_t dst_off = 0;
    size_t *offsets[2] = {&src_off, &dst_off};
    compute_offsets(offsets, idle_ndims, idle, form);
    const int8 *row = s + src_off;
    int64 total = 0;
    for (size_t i = 0; i < run; ++i) {
      total = (int64)((uint64)total + (uint64)row[i]);
    }
    d[dst_off] = total > INT8_MAX   ? INT8_MAX
                 : total < INT8_MIN ? INT8_MIN
                                    : (int8)total;
  }
  status->err = novaSuccess;
  status->message = nova_get_error_msg(novaSuccess, nullptr);
}

/**
 * @brief Sum a contiguous u8 tensor over reduced dims.
 *
 * @param[in]      src    Source operand, dense reduced run.
 * @param[in,out]  dst    Destination operand.
 * @param[in]      form   Canonical form of the problem.
 * @param[in,out]  status Receives the operation status.
 *
 * @pre @p status must not be @c nullptr.
 */
static inline void sum_contiguous_map_u8_scalar(const Tensor *src, Tensor *dst,
                                                const ReduceCanonicalForm *form,
                                                novaStatus_t *status) {
  const uint8 *s = src->data.u8 + (src->offset / src->item_size);
  uint8 *d = dst->data.u8 + (dst->offset / dst->item_size);
  const size_t run = form->reduce_size;
  const size_t idle_ndims = form->ndims != 0 ? form->ndims - 1 : 0;
#ifdef NOVA_OPENMP
  auto threads = get_num_threads_from(ParallelComputeGroup, status);
  if (status->err != novaSuccess) {
    return;
  }
  const ReductionWork work =
      make_reduction_work(dst, form->reduce_size, form->idle_size);
  const ParallelDecision decision = decide_reduction(&work, threads);
#pragma omp parallel for num_threads(decision.num_threads)                     \
    schedule(static) if (decision.go)
#endif
  for (size_t idle = 0; idle < form->idle_size; ++idle) {
    size_t src_off = 0;
    size_t dst_off = 0;
    size_t *offsets[2] = {&src_off, &dst_off};
    compute_offsets(offsets, idle_ndims, idle, form);
    const uint8 *row = s + src_off;
    uint64 total = 0;
    for (size_t i = 0; i < run; ++i) {
      total += (uint64)row[i];
    }
    d[dst_off] = total > UINT8_MAX ? UINT8_MAX : (uint8)total;
  }
  status->err = novaSuccess;
  status->message = nova_get_error_msg(novaSuccess, nullptr);
}

/**
 * @brief Sum a contiguous s16 tensor over reduced dims.
 *
 * @param[in]      src    Source operand, dense reduced run.
 * @param[in,out]  dst    Destination operand.
 * @param[in]      form   Canonical form of the problem.
 * @param[in,out]  status Receives the operation status.
 *
 * @pre @p status must not be @c nullptr.
 */
static inline void
sum_contiguous_map_s16_scalar(const Tensor *src, Tensor *dst,
                              const ReduceCanonicalForm *form,
                              novaStatus_t *status) {
  const int16 *s = src->data.s16 + (src->offset / src->item_size);
  int16 *d = dst->data.s16 + (dst->offset / dst->item_size);
  const size_t run = form->reduce_size;
  const size_t idle_ndims = form->ndims != 0 ? form->ndims - 1 : 0;
#ifdef NOVA_OPENMP
  auto threads = get_num_threads_from(ParallelComputeGroup, status);
  if (status->err != novaSuccess) {
    return;
  }
  const ReductionWork work =
      make_reduction_work(dst, form->reduce_size, form->idle_size);
  const ParallelDecision decision = decide_reduction(&work, threads);
#pragma omp parallel for num_threads(decision.num_threads)                     \
    schedule(static) if (decision.go)
#endif
  for (size_t idle = 0; idle < form->idle_size; ++idle) {
    size_t src_off = 0;
    size_t dst_off = 0;
    size_t *offsets[2] = {&src_off, &dst_off};
    compute_offsets(offsets, idle_ndims, idle, form);
    const int16 *row = s + src_off;
    int64 total = 0;
    for (size_t i = 0; i < run; ++i) {
      total = (int64)((uint64)total + (uint64)row[i]);
    }
    d[dst_off] = (int16)total;
  }
  status->err = novaSuccess;
  status->message = nova_get_error_msg(novaSuccess, nullptr);
}

/**
 * @brief Sum a contiguous u16 tensor over reduced dims.
 *
 * @param[in]      src    Source operand, dense reduced run.
 * @param[in,out]  dst    Destination operand.
 * @param[in]      form   Canonical form of the problem.
 * @param[in,out]  status Receives the operation status.
 *
 * @pre @p status must not be @c nullptr.
 */
static inline void
sum_contiguous_map_u16_scalar(const Tensor *src, Tensor *dst,
                              const ReduceCanonicalForm *form,
                              novaStatus_t *status) {
  const uint16 *s = src->data.u16 + (src->offset / src->item_size);
  uint16 *d = dst->data.u16 + (dst->offset / dst->item_size);
  const size_t run = form->reduce_size;
  const size_t idle_ndims = form->ndims != 0 ? form->ndims - 1 : 0;
#ifdef NOVA_OPENMP
  auto threads = get_num_threads_from(ParallelComputeGroup, status);
  if (status->err != novaSuccess) {
    return;
  }
  const ReductionWork work =
      make_reduction_work(dst, form->reduce_size, form->idle_size);
  const ParallelDecision decision = decide_reduction(&work, threads);
#pragma omp parallel for num_threads(decision.num_threads)                     \
    schedule(static) if (decision.go)
#endif
  for (size_t idle = 0; idle < form->idle_size; ++idle) {
    size_t src_off = 0;
    size_t dst_off = 0;
    size_t *offsets[2] = {&src_off, &dst_off};
    compute_offsets(offsets, idle_ndims, idle, form);
    const uint16 *row = s + src_off;
    uint64 total = 0;
    for (size_t i = 0; i < run; ++i) {
      total += (uint64)row[i];
    }
    d[dst_off] = (uint16)total;
  }
  status->err = novaSuccess;
  status->message = nova_get_error_msg(novaSuccess, nullptr);
}

/**
 * @brief Sum a contiguous s32 tensor over reduced dims.
 *
 * @param[in]      src    Source operand, dense reduced run.
 * @param[in,out]  dst    Destination operand.
 * @param[in]      form   Canonical form of the problem.
 * @param[in,out]  status Receives the operation status.
 *
 * @pre @p status must not be @c nullptr.
 */
static inline void
sum_contiguous_map_s32_scalar(const Tensor *src, Tensor *dst,
                              const ReduceCanonicalForm *form,
                              novaStatus_t *status) {
  const int32 *s = src->data.s32 + (src->offset / src->item_size);
  int32 *d = dst->data.s32 + (dst->offset / dst->item_size);
  const size_t run = form->reduce_size;
  const size_t idle_ndims = form->ndims != 0 ? form->ndims - 1 : 0;
#ifdef NOVA_OPENMP
  auto threads = get_num_threads_from(ParallelComputeGroup, status);
  if (status->err != novaSuccess) {
    return;
  }
  const ReductionWork work =
      make_reduction_work(dst, form->reduce_size, form->idle_size);
  const ParallelDecision decision = decide_reduction(&work, threads);
#pragma omp parallel for num_threads(decision.num_threads)                     \
    schedule(static) if (decision.go)
#endif
  for (size_t idle = 0; idle < form->idle_size; ++idle) {
    size_t src_off = 0;
    size_t dst_off = 0;
    size_t *offsets[2] = {&src_off, &dst_off};
    compute_offsets(offsets, idle_ndims, idle, form);
    const int32 *row = s + src_off;
    int64 total = 0;
    for (size_t i = 0; i < run; ++i) {
      total = (int64)((uint64)total + (uint64)row[i]);
    }
    d[dst_off] = (int32)total;
  }
  status->err = novaSuccess;
  status->message = nova_get_error_msg(novaSuccess, nullptr);
}

/**
 * @brief Sum a contiguous u32 tensor over reduced dims.
 *
 * @param[in]      src    Source operand, dense reduced run.
 * @param[in,out]  dst    Destination operand.
 * @param[in]      form   Canonical form of the problem.
 * @param[in,out]  status Receives the operation status.
 *
 * @pre @p status must not be @c nullptr.
 */
static inline void
sum_contiguous_map_u32_scalar(const Tensor *src, Tensor *dst,
                              const ReduceCanonicalForm *form,
                              novaStatus_t *status) {
  const uint32 *s = src->data.u32 + (src->offset / src->item_size);
  uint32 *d = dst->data.u32 + (dst->offset / dst->item_size);
  const size_t run = form->reduce_size;
  const size_t idle_ndims = form->ndims != 0 ? form->ndims - 1 : 0;
#ifdef NOVA_OPENMP
  auto threads = get_num_threads_from(ParallelComputeGroup, status);
  if (status->err != novaSuccess) {
    return;
  }
  const ReductionWork work =
      make_reduction_work(dst, form->reduce_size, form->idle_size);
  const ParallelDecision decision = decide_reduction(&work, threads);
#pragma omp parallel for num_threads(decision.num_threads)                     \
    schedule(static) if (decision.go)
#endif
  for (size_t idle = 0; idle < form->idle_size; ++idle) {
    size_t src_off = 0;
    size_t dst_off = 0;
    size_t *offsets[2] = {&src_off, &dst_off};
    compute_offsets(offsets, idle_ndims, idle, form);
    const uint32 *row = s + src_off;
    uint64 total = 0;
    for (size_t i = 0; i < run; ++i) {
      total += (uint64)row[i];
    }
    d[dst_off] = (uint32)total;
  }
  status->err = novaSuccess;
  status->message = nova_get_error_msg(novaSuccess, nullptr);
}

/**
 * @brief Sum a contiguous s64 tensor over reduced dims.
 *
 * @param[in]      src    Source operand, dense reduced run.
 * @param[in,out]  dst    Destination operand.
 * @param[in]      form   Canonical form of the problem.
 * @param[in,out]  status Receives the operation status.
 *
 * @pre @p status must not be @c nullptr.
 */
static inline void
sum_contiguous_map_s64_scalar(const Tensor *src, Tensor *dst,
                              const ReduceCanonicalForm *form,
                              novaStatus_t *status) {
  const int64 *s = src->data.s64 + (src->offset / src->item_size);
  int64 *d = dst->data.s64 + (dst->offset / dst->item_size);
  const size_t run = form->reduce_size;
  const size_t idle_ndims = form->ndims != 0 ? form->ndims - 1 : 0;
#ifdef NOVA_OPENMP
  auto threads = get_num_threads_from(ParallelComputeGroup, status);
  if (status->err != novaSuccess) {
    return;
  }
  const ReductionWork work =
      make_reduction_work(dst, form->reduce_size, form->idle_size);
  const ParallelDecision decision = decide_reduction(&work, threads);
#pragma omp parallel for num_threads(decision.num_threads)                     \
    schedule(static) if (decision.go)
#endif
  for (size_t idle = 0; idle < form->idle_size; ++idle) {
    size_t src_off = 0;
    size_t dst_off = 0;
    size_t *offsets[2] = {&src_off, &dst_off};
    compute_offsets(offsets, idle_ndims, idle, form);
    const int64 *row = s + src_off;
    int64 total = 0;
    for (size_t i = 0; i < run; ++i) {
      total = (int64)((uint64)total + (uint64)row[i]);
    }
    d[dst_off] = total;
  }
  status->err = novaSuccess;
  status->message = nova_get_error_msg(novaSuccess, nullptr);
}

/**
 * @brief Sum a contiguous u64 tensor over reduced dims.
 *
 * @param[in]      src    Source operand, dense reduced run.
 * @param[in,out]  dst    Destination operand.
 * @param[in]      form   Canonical form of the problem.
 * @param[in,out]  status Receives the operation status.
 *
 * @pre @p status must not be @c nullptr.
 */
static inline void
sum_contiguous_map_u64_scalar(const Tensor *src, Tensor *dst,
                              const ReduceCanonicalForm *form,
                              novaStatus_t *status) {
  const uint64 *s = src->data.u64 + (src->offset / src->item_size);
  uint64 *d = dst->data.u64 + (dst->offset / dst->item_size);
  const size_t run = form->reduce_size;
  const size_t idle_ndims = form->ndims != 0 ? form->ndims - 1 : 0;
#ifdef NOVA_OPENMP
  auto threads = get_num_threads_from(ParallelComputeGroup, status);
  if (status->err != novaSuccess) {
    return;
  }
  const ReductionWork work =
      make_reduction_work(dst, form->reduce_size, form->idle_size);
  const ParallelDecision decision = decide_reduction(&work, threads);
#pragma omp parallel for num_threads(decision.num_threads)                     \
    schedule(static) if (decision.go)
#endif
  for (size_t idle = 0; idle < form->idle_size; ++idle) {
    size_t src_off = 0;
    size_t dst_off = 0;
    size_t *offsets[2] = {&src_off, &dst_off};
    compute_offsets(offsets, idle_ndims, idle, form);
    const uint64 *row = s + src_off;
    uint64 total = 0;
    for (size_t i = 0; i < run; ++i) {
      total += row[i];
    }
    d[dst_off] = total;
  }
  status->err = novaSuccess;
  status->message = nova_get_error_msg(novaSuccess, nullptr);
}

/* =========================================================================
 * Dispatch
 * ========================================================================= */

SUM_VARIANTS_WIDE(f64)
SUM_VARIANTS_WIDE(f32)
SUM_VARIANTS_AVX512DQ(fp16)
SUM_VARIANTS_BF16_AVX10()
SUM_VARIANTS_AVX512F(fp8e4m3)
SUM_VARIANTS_AVX512F(fp8e5m2)
SUM_VARIANTS_WIDE_BW(s8)
SUM_VARIANTS_WIDE_BW(u8)
SUM_VARIANTS_WIDE_BW(s16)
SUM_VARIANTS_WIDE_BW(u16)
SUM_VARIANTS_WIDE_AVX2(s32)
SUM_VARIANTS_WIDE_AVX2(u32)
SUM_VARIANTS_WIDE_AVX2(s64)
SUM_VARIANTS_WIDE_AVX2(u64)

SUM_VARIANT_TABLES()

/**
 * @brief Select the fastest contiguous variant the host can run for @p dtype.
 *
 * @details Every table ends with a portable scalar variant, so selection
 * cannot return null for a dtype the table covers.
 *
 * @param[in] dtype  Compute dtype tag to evaluate.
 *
 * @return The chosen variant, or null when @p dtype has no contiguous table.
 */
static inline const SumVariant *sum_pick_contiguous_variant(DTypeTag dtype) {
  if (dtype >= NUM_DTYPES) {
    return nullptr;
  }
  const SumVariantTable *table = &sum_contiguous_variant_tables[dtype];
  if (table->variants == nullptr) {
    return nullptr;
  }
  return (const SumVariant *)SIMD_SELECT(table->variants, table->count,
                                         get_simd_capabilities());
}

/**
 * @brief Select the native sum variant for a canonical form and dtype.
 *
 * @details Dense-suffix forms resolve through the ISA-tiered contiguous
 * table; inner dense reduced runs and dense idle suffixes resolve through
 * the chunked and column descriptors; every other form uses the strided
 * descriptor.
 *
 * @param[in] form   Canonical form of the problem.
 * @param[in] dtype  Compute dtype tag to evaluate.
 *
 * @return The chosen variant, or null when @p dtype has no native map.
 */
static inline const SumVariant *
sum_pick_variant(const ReduceCanonicalForm *form, DTypeTag dtype) {
  if (reduce_suffix_dense(form)) {
    const SumVariant *variant = sum_pick_contiguous_variant(dtype);
    if (variant != nullptr) {
      return variant;
    }
  }
  if (dtype >= NUM_DTYPES) {
    return nullptr;
  }
  const SumMapFamily *family = &sum_map_families[dtype];
  if (family->strided.fn == nullptr) {
    return nullptr;
  }
  if (reduce_chunked_ok(form)) {
    return &family->chunked;
  }
  if (reduce_column_ok(form)) {
    return &family->column;
  }
  return &family->strided;
}

/* =========================================================================
 * Implementation
 * ========================================================================= */

/**
 * @brief Try to split a contiguous full reduction across compute workers.
 *
 * @details
 * A full reduction has one idle element, so the per-dtype contiguous map
 * would execute its OpenMP loop on a single iteration and stay on one
 * thread. Split the dense reduced run into worker-sized chunks, let each
 * worker call the same ISA map into its own partial accumulator, then
 * combine the partials with one more call to the same map. Only f32 and
 * f64 outputs are split because their accumulator and output types match;
 * smaller float outputs would round every partial and change precision.
 *
 * @param[in]     variant Selected contiguous variant.
 * @param[in]     src     Cast source operand.
 * @param[in,out] dst     Destination operand.
 * @param[in]     form    Canonical form of the full reduction.
 * @param[out]    status  Receives the operation status.
 *
 * @return @c true when the parallel path handled the call, @c false when
 *         the caller must run the map directly.
 */
#ifdef NOVA_OPENMP
static bool sum_parallel_full_try(const SumVariant *variant, const Tensor *src,
                                  Tensor *dst, const ReduceCanonicalForm *form,
                                  novaStatus_t *status) {
  if (form->idle_size != 1U || form->ndims != 1U || !form->reduced[0] ||
      form->src_strides[0] != 1U ||
      (src->dtype.tag != Float32 && src->dtype.tag != Float64) ||
      form->reduce_size < (1U << 20)) {
    return false;
  }
  const uint32_t available = get_num_threads_from(ParallelComputeGroup, status);
  if (status->err != novaSuccess) {
    return true;
  }
  const size_t count = form->reduce_size;
  size_t workers = available;
  if (workers > count / 4096U) {
    workers = count / 4096U;
  }
  if (workers < 2U) {
    return false;
  }
  const size_t item = src->item_size;
  void *const partials = malloc(workers * item);
  if (partials == nullptr) {
    return false;
  }
  int failed = 0;
  novaStatus_t failure = {};
#pragma omp parallel for num_threads((int)workers) schedule(static)
  for (size_t w = 0; w < workers; ++w) {
    const size_t begin = (count * w) / workers;
    const size_t end = (count * (w + 1U)) / workers;
    Tensor src_chunk = *src;
    src_chunk.offset = src->offset + (begin * item);
    Tensor dst_chunk = *dst;
    dst_chunk.offset = 0;
    dst_chunk.data.v = (unsigned char *)partials + (w * item);
    ReduceCanonicalForm chunk = *form;
    chunk.ndims = 1;
    chunk.reduced[0] = true;
    chunk.src_dims[0] = end - begin;
    chunk.src_strides[0] = 1;
    chunk.dst_dims[0] = 1;
    chunk.dst_strides[0] = 1;
    chunk.idle_size = 1;
    chunk.reduce_size = end - begin;
    novaStatus_t local = {};
    variant->fn(&src_chunk, &dst_chunk, &chunk, &local);
    if (local.err != novaSuccess) {
#pragma omp critical(sum_parallel_full_error)
      {
        if (failed == 0) {
          failed = 1;
          failure = local;
        }
      }
    }
  }
  if (failed != 0) {
    free(partials);
    *status = failure;
    return true;
  }
  Tensor partial_src = *src;
  partial_src.offset = 0;
  partial_src.data.v = partials;
  ReduceCanonicalForm combine = *form;
  combine.ndims = 1;
  combine.reduced[0] = true;
  combine.src_dims[0] = workers;
  combine.src_strides[0] = 1;
  combine.dst_dims[0] = 1;
  combine.dst_strides[0] = 1;
  combine.idle_size = 1;
  combine.reduce_size = workers;
  variant->fn(&partial_src, dst, &combine, status);
  free(partials);
  return true;
}
#endif

/**
 * @brief Run the native CPU leaf of a sum.
 *
 * @details
 * Called only after dispatch selected this rung, with traversal
 * params whose config already passed validation. An empty output
 * succeeds untouched, and a zero-sized reduced dimension writes
 * the additive identity. The input is cast to the compute dtype
 * when the call asks for one, released on every path out; a
 * reduction of total size 1 then copies the cast operand
 * respecting strides instead of reducing. Everything else resolves
 * the map for its canonical profile and runs it before releasing
 * the cast view.
 *
 * @param[in] params  Traversal sum parameters.
 *
 * @return @ref novaDtypeNotSupported for an unsupported compute dtype,
 *         @ref novaInvalidMemoryLayout when the problem cannot be
 *         canonicalized, @ref novaSuccess when the call is served, or
 *         the fill, cast, copy, or map failure that stopped it.
 */
novaStatus_t sum_cpu_impl(const TraversalSumOpParams *params) {
  const Tensor *input = params->input;
  Tensor *output = params->output;
  const DType_ compute = params->has_dtype ? params->dtype : input->dtype;
  if (!sum_dtype_supported(compute.tag)) {
    return (novaStatus_t){
        .err = novaDtypeNotSupported,
        .message = "The CPU sum does not support this compute dtype.\n",
    };
  }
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
    static const data_ptr zero_bytes[8] = {};
    const FillParams fill = {.ten = output, .value = {.v = (void *)zero_bytes}};
    return fill_cpu_impl(&fill);
  }
  ReduceCastView acquired = {.view = {}, .owned = false};
  novaStatus_t status = reduce_cast_acquire(input, compute, &acquired);
  if (status.err != novaSuccess) {
    return status;
  }

  ReduceCanonicalForm form = {};
  if (!reduce_canonical_form(&acquired.view, output, reduced, params->keepdim,
                             &form)) {
    status = (novaStatus_t){
        .err = novaInvalidMemoryLayout,
        .message = "The CPU sum cannot canonicalize this problem.\n",
    };
    goto cleanup;
  }
  if (form.reduce_size == 1) {
    status = reduce_copy_canonical(&acquired.view, output, &form);
    goto cleanup;
  }

  const SumVariant *variant = sum_pick_variant(&form, acquired.view.dtype.tag);
  if (variant == nullptr) {
    status = (novaStatus_t){
        .err = novaDtypeNotSupported,
        .message = "No native CPU sum map serves this compute dtype.\n",
    };
    goto cleanup;
  }
#ifdef NOVA_OPENMP
  if (sum_parallel_full_try(variant, &acquired.view, output, &form, &status)) {
    goto cleanup;
  }
#endif
  variant->fn(&acquired.view, output, &form, &status);

cleanup:
  reduce_cast_release(&acquired);
  return status;
}

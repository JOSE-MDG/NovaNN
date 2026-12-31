/**
 * @file helpers.h
 * @brief Call-site builders from @ref Tensor metadata and raw demand.
 *
 * @details
 * Translates tensor fields into the plain facts the decision
 * functions read, folding the structural checks (allocated on
 * CPU with a valid dtype, non-scalar, non-empty) into the
 * @c valid flag. Raw-buffer stages with no Tensor in hand
 * (pinned staging, scratch draws) build their facts through
 * @ref make_rng_work(). Builders are header-inline so the
 * translation stays at the call site with no extra call overhead.
 *
 * @see pattern.h  Work structs produced here.
 * @see decide.h   Decisions consuming the produced facts.
 */

#pragma once

#include <stddef.h>
#include <stdint.h>

#include <ncore/core/device.h>
#include <ncore/core/dtype.h>
#include <ncore/headeronly/macros.h>
#include <ncore/tensor.h>
#include <ncore/threading/parallel/pattern.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Shared structural check for the tensor-based builders below.
 *
 * @param[in] ten  Tensor to inspect. May be @c nullptr.
 *
 * @return @c true when @p ten is allocated on CPU, has a valid
 *         dtype, and is non-scalar and non-empty.
 */
static inline bool work_tensor_ready(const Tensor *ten) {
  return ten != nullptr && is_allocated(ten) && ten->device.tag == DeviceCPU &&
         ten->dtype.tag < NUM_DTYPES && ten->ndims != 0 && ten->size != 0 &&
         ten->logical_size != 0;
}

/**
 * @brief Multiply two work counts, saturating at @c SIZE_MAX.
 *
 * @details
 * A wrapped product would report huge work as tiny and keep it
 * serial; saturation keeps the verdict correct.
 */
static inline size_t work_mul_sat(size_t a, size_t b) {
  return (b != 0 && a > SIZE_MAX / b) ? SIZE_MAX : a * b;
}

/**
 * @brief Build streaming-map facts from a tensor.
 *
 * @details
 * Counts unpacked elements (matters for packed pairs where
 * storage units hold several values) and reads backing bytes
 * for the one-byte-element rule.
 *
 * @param[in] ten  Source tensor. May be @c nullptr.
 *
 * @return Facts with @c valid false on any structural failure.
 */
static inline ElementwiseWork make_elementwise_work(const Tensor *ten) {
  ElementwiseWork work = {
      .logical_size = 0,
      .total_bytes = 0,
      .item_size = 0,
      .packing = 1,
      .heavy = false,
      .valid = false,
  };
  if (!work_tensor_ready(ten)) {
    return work;
  }
  work.logical_size = ten->logical_size;
  work.total_bytes = work_mul_sat(ten->size, ten->item_size);
  work.item_size = ten->item_size;
  work.packing = dtype_packing_factor(ten->dtype);
  work.heavy = ((is_quantizable_dtype(ten->dtype) || work.packing > 1) != 0);
  work.valid = true;
  return work;
}

/**
 * @brief Build layout facts from a tensor.
 *
 * @details
 * Same structural checks as the streaming builder.
 *
 * @param[in] ten  Source tensor. May be @c nullptr.
 *
 * @return Facts with @c valid false on any structural failure.
 */
static inline LayoutWork make_layout_work(const Tensor *ten) {
  LayoutWork work = {
      .num_elements = 0,
      .total_bytes = 0,
      .item_size = 0,
      .packing = 1,
      .heavy = false,
      .valid = false,
  };
  if (!work_tensor_ready(ten)) {
    return work;
  }
  work.num_elements = ten->size;
  work.total_bytes = work_mul_sat(ten->size, ten->item_size);
  work.item_size = ten->item_size;
  work.packing = dtype_packing_factor(ten->dtype);
  work.heavy = ((is_quantizable_dtype(ten->dtype) || work.packing > 1) != 0);
  work.valid = true;
  return work;
}

/**
 * @brief Build reduction facts from a tensor and its reduction split.
 *
 * @details
 * Same structural checks as the streaming builder. The split comes
 * from the caller (the canonical form), since the tensor alone does
 * not say which dims are reduced: @p extent is the elements folded
 * into each output and @p batch the number of outputs. Both count
 * in the units the leaf walks.
 *
 * @param[in] ten     Source tensor, not the destination. May be
 *                    @c nullptr.
 * @param[in] extent  Elements reduced per output.
 * @param[in] batch   Independent reductions.
 *
 * @return Facts with @c valid false on any structural failure or
 *         when @p extent or @p batch is zero.
 */
static inline ReductionWork make_reduction_work(const Tensor *ten,
                                                size_t extent, size_t batch) {
  ReductionWork work = {
      .total = 0,
      .extent = 0,
      .batch = 0,
      .item_size = 0,
      .packing = 1,
      .heavy = false,
      .valid = false,
  };
  if (!work_tensor_ready(ten) || extent == 0 || batch == 0) {
    return work;
  }
  work.total = work_mul_sat(extent, batch);
  work.extent = extent;
  work.batch = batch;
  work.item_size = ten->item_size;
  work.packing = dtype_packing_factor(ten->dtype);
  work.heavy = ((is_quantizable_dtype(ten->dtype) || work.packing > 1) != 0);
  work.valid = true;
  return work;
}

/**
 * @brief Build dense-product facts from the matrix dimensions.
 *
 * @details
 * @c outer is the number of independent row tiles the caller's
 * parallel loop actually walks. Pass 1 as @p tile_rows when the
 * loop runs row by row (@c outer is then @p m times @p batch).
 *
 * @param[in] m          Output rows per matrix.
 * @param[in] n          Output columns per matrix.
 * @param[in] k          Inner dimension.
 * @param[in] batch      Independent products, 1 when unbatched.
 * @param[in] tile_rows  Rows per parallel tile.
 *
 * @return Facts with @c valid false when any argument is zero.
 */
static inline GemmWork make_gemm_work(size_t m, size_t n, size_t k,
                                      size_t batch, size_t tile_rows) {
  GemmWork work = {
      .arith = 0,
      .outer = 0,
      .valid = false,
  };
  if (m == 0 || n == 0 || k == 0 || batch == 0 || tile_rows == 0) {
    return work;
  }
  const size_t tiles = (m / tile_rows) + (m % tile_rows != 0 ? 1 : 0);
  work.arith = work_mul_sat(work_mul_sat(m, n), work_mul_sat(k, batch));
  work.outer = work_mul_sat(tiles, batch);
  work.valid = true;
  return work;
}

/**
 * @brief Build neighborhood facts from the output tensor.
 *
 * @param[in] out  Destination tensor. May be @c nullptr.
 *
 * @return Facts with @c valid false on any structural failure.
 */
static inline StencilWork make_stencil_work(const Tensor *out) {
  StencilWork work = {
      .points = 0,
      .valid = false,
  };
  if (!work_tensor_ready(out)) {
    return work;
  }
  work.points = out->logical_size;
  work.valid = true;
  return work;
}

/**
 * @brief Build prefix-scan facts from a tensor and the scanned extent.
 *
 * @param[in] ten     Source tensor. May be @c nullptr.
 * @param[in] extent  Elements along the scanned axis.
 *
 * @return Facts with @c valid false on any structural failure, or
 *         when @p extent is zero or does not divide the tensor.
 */
static inline ScanWork make_scan_work(const Tensor *ten, size_t extent) {
  ScanWork work = {
      .total = 0,
      .extent = 0,
      .batch = 0,
      .valid = false,
  };
  if (!work_tensor_ready(ten) || extent == 0 ||
      ten->logical_size % extent != 0) {
    return work;
  }
  work.total = ten->logical_size;
  work.extent = extent;
  work.batch = ten->logical_size / extent;
  work.valid = true;
  return work;
}

/**
 * @brief Build indirect-access facts from the data tensor.
 *
 * @param[in] ten      Tensor holding the moved data. May be
 *                     @c nullptr.
 * @param[in] indices  Indices the parallel loop walks.
 * @param[in] run      Contiguous storage units moved per index.
 *
 * @return Facts with @c segment in bytes, and @c valid false on any
 *         structural failure or zero count.
 */
static inline GatherWork make_gather_work(const Tensor *ten, size_t indices,
                                          size_t run) {
  GatherWork work = {
      .indices = 0,
      .segment = 0,
      .valid = false,
  };
  if (!work_tensor_ready(ten) || indices == 0 || run == 0) {
    return work;
  }
  work.indices = indices;
  work.segment = work_mul_sat(run, ten->item_size);
  work.valid = true;
  return work;
}

/**
 * @brief Build sort or histogram facts from a tensor.
 *
 * @param[in] ten  Source tensor. May be @c nullptr.
 *
 * @return Facts with @c valid false on any structural failure.
 */
static inline SortWork make_sort_work(const Tensor *ten) {
  SortWork work = {
      .total = 0,
      .valid = false,
  };
  if (!work_tensor_ready(ten)) {
    return work;
  }
  work.total = ten->logical_size;
  work.valid = true;
  return work;
}

/**
 * @brief Build counter-based random-fill facts.
 *
 * @details
 * Feeds @c decide_rng. Takes raw counts, since random fills run
 * over caller-owned storage with no Tensor in hand.
 *
 * @param[in] lanes          Output lanes to emit.
 * @param[in] cost_per_elem  Relative draw cost per lane: 2 for
 *                           32-bit fills, 4 for 64-bit fills.
 *
 * @return Facts with @c valid false when @p cost_per_elem is zero.
 *         An empty demand stays valid and reads as serial.
 */
static inline RngWork make_rng_work(size_t lanes, size_t cost_per_elem) {
  RngWork work = {
      .lanes = 0,
      .cost_per_elem = 0,
      .valid = false,
  };
  if (cost_per_elem == 0) {
    return work;
  }
  work.lanes = lanes;
  work.cost_per_elem = cost_per_elem;
  work.valid = true;
  return work;
}

#ifdef __cplusplus
}
#endif

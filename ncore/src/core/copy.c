/**
 * @file copy.c
 * @brief Tensor deep-copy implementation.
 *
 * @details
 * A deep copy stays on one device: host tensors move through SIMD
 * unaligned load/store pairs selected by ISA and item size, device
 * tensors through @ref transfer_to(). Large host copies split into
 * aligned chunks that OpenMP threads can own without sharing cache lines.
 *
 * @see copy.h       Public API for deep-copy.
 * @see device.h     Device placement and transfer functions.
 * @see alloc.h      Storage allocation.
 */

#include <stdlib.h>
#include <string.h>

#include <immintrin.h>

#ifdef NOVA_OPENMP
#include <omp.h>
#endif

#include <ncore/core/alloc.h>
#include <ncore/core/broadcast.h>
#include <ncore/core/copy.h>
#include <ncore/core/device.h>
#include <ncore/core/status.h>
#include <ncore/core/storage.h>
#include <ncore/headeronly/macros.h>
#include <ncore/headeronly/tensor_utils.h>
#include <ncore/native/kernels/layout/strided_copy.h>
#include <ncore/simd/simd.h>
#include <ncore/tensor.h>

#include <ncore/threading/parallel.h>
#include <ncore/threading/threads.h>

/**
 * @def DEFINE_COPY_SPAN
 * @brief Emit a whole-storage-unit copy for one item width and ISA.
 *
 * @details
 * A single unaligned load and store move one vector per iteration. Baking in
 * the width keeps the switch out of the loop, so packed dtypes never split a
 * storage unit. The scalar tail moves the bytes left over. The target
 * attribute keeps each variant compilable when the global flags omit its ISA,
 * and noinline keeps the intrinsics from being inlined into a caller compiled
 * without it.
 */
#define DEFINE_COPY_SPAN(width, suffix, isa, vector_bytes, vec_t, vec_u,       \
                         loadu, storeu)                                        \
  [[gnu::target(isa), gnu::noinline]] static void                              \
  copy_span_##width##_##suffix(unsigned char *restrict dst,                    \
                               const unsigned char *restrict src,              \
                               size_t units) {                                 \
    const size_t lanes = (vector_bytes) / (width);                             \
    size_t i = 0;                                                              \
    for (; i + lanes <= units; i += lanes) {                                   \
      const vec_t v = loadu((const vec_u *)(src + (i * (width))));             \
      storeu((vec_u *)(dst + (i * (width))), v);                               \
    }                                                                          \
    if (i < units) {                                                           \
      memcpy(dst + (i * (width)), src + (i * (width)), (units - i) * (width)); \
    }                                                                          \
  }

#define COPY_SPAN_ISA(suffix, isa, vector_bytes, vec_t, vec_u, loadu, storeu)  \
  DEFINE_COPY_SPAN(1, suffix, isa, vector_bytes, vec_t, vec_u, loadu, storeu)  \
  DEFINE_COPY_SPAN(2, suffix, isa, vector_bytes, vec_t, vec_u, loadu, storeu)  \
  DEFINE_COPY_SPAN(4, suffix, isa, vector_bytes, vec_t, vec_u, loadu, storeu)  \
  DEFINE_COPY_SPAN(8, suffix, isa, vector_bytes, vec_t, vec_u, loadu, storeu)

COPY_SPAN_ISA(sse, "sse4.2", 16, __m128i, __m128i_u, _mm_loadu_si128,
              _mm_storeu_si128)
COPY_SPAN_ISA(avx2, "avx2", 32, __m256i, __m256i_u, _mm256_loadu_si256,
              _mm256_storeu_si256)
COPY_SPAN_ISA(avx512, "avx512f", 64, __m512i, __m512i_u, _mm512_loadu_si512,
              _mm512_storeu_si512)

#undef COPY_SPAN_ISA
#undef DEFINE_COPY_SPAN

/**
 * @brief Select the widest span variant for an item width.
 *
 * @param[in] item_size  Bytes per storage unit.
 * @param[in] caps       Runtime ISA capabilities.
 *
 * @return The variant, or @c nullptr for widths with no variant.
 */
static inline CopySpanFn select_copy_span(size_t item_size,
                                          const SIMDCapabilities *caps) {
  if (simd_isa_supported(SimdIsaAVX512F, caps)) {
    switch (item_size) {
    case 1:
      return copy_span_1_avx512;
    case 2:
      return copy_span_2_avx512;
    case 4:
      return copy_span_4_avx512;
    case 8:
      return copy_span_8_avx512;
    }
  }
  if (simd_isa_supported(SimdIsaAVX2, caps)) {
    switch (item_size) {
    case 1:
      return copy_span_1_avx2;
    case 2:
      return copy_span_2_avx2;
    case 4:
      return copy_span_4_avx2;
    case 8:
      return copy_span_8_avx2;
    }
  }
  switch (item_size) {
  case 1:
    return copy_span_1_sse;
  case 2:
    return copy_span_2_sse;
  case 4:
    return copy_span_4_sse;
  case 8:
    return copy_span_8_sse;
  }
  return nullptr;
}

/// @brief Copy a host span with the widest ISA the CPU supports.
static inline void copy_span(unsigned char *restrict dst,
                             const unsigned char *restrict src,
                             size_t item_size, size_t bytes) {
  CopySpanFn fn = select_copy_span(item_size, get_simd_capabilities());
  if (fn == nullptr) {
    memcpy(dst, src, bytes);
    return;
  }
  fn(dst, src, bytes / item_size);
}

/**
 * @brief Copy the raw payload of a host tensor.
 *
 * @details
 * Copies @c requested_bytes from the offset-adjusted source base into the
 * destination base. The copy runs as whole storage units of the item width,
 * with the widest supported vector load/store loop and a byte tail. Large copies are cut into
 * 64-byte chunks so each OpenMP thread writes whole cache lines; the threading
 * heuristic decides whether the fork pays off.
 *
 * @param[in]  src  Source tensor with allocated storage.
 * @param[out] dst  Destination tensor with pre-allocated storage.
 */
static inline void copy_host_buffer(const Tensor *restrict src,
                                    Tensor *restrict dst) {
  const size_t bytes = src->storage->handle.requested_bytes;
  const unsigned char *sbase = src->data.data + src->offset;
  unsigned char *dbase = dst->data.data + dst->offset;

#ifdef NOVA_OPENMP
  novaStatus_t st = {};
  const uint32 threads = get_num_threads_from(ParallelComputeGroup, &st);
  if (st.err == novaSuccess) {
    const LayoutWork work = make_layout_work(src);
    const ParallelDecision decision = decide_layout(&work, threads);
    if (decision.go) {
      const size_t nthreads = decision.num_threads;
      const size_t chunk_bytes =
          (((bytes + nthreads - 1U) / nthreads) + 63U) & ~63U;
      const size_t chunks = (bytes + chunk_bytes - 1U) / chunk_bytes;
#pragma omp parallel for num_threads(decision.num_threads) schedule(static)
      for (size_t chunk = 0; chunk < chunks; ++chunk) {
        const size_t offset = chunk * chunk_bytes;
        const size_t tail = bytes - offset;
        copy_span(dbase + offset, sbase + offset, src->item_size,
                  tail < chunk_bytes ? tail : chunk_bytes);
      }
      return;
    }
  }
#endif
  copy_span(dbase, sbase, src->item_size, bytes);
}

/**
 * @def COPY_STRIDED_ROW
 * @brief Emit a strided row copier for one storage-unit width.
 *
 * @details
 * Both streams prefetch ahead: transposed layouts put each unit on its
 * own cache line, so the loads dominate and both sides want the
 * lookahead. The strides advance both pointers, so neither side needs
 * to be dense.
 */
#define COPY_STRIDED_ROW(width)                                                \
  static inline void copy_strided_row_##width(                                 \
      unsigned char *restrict dst, const unsigned char *restrict src,          \
      size_t count, size_t src_stride, size_t dst_stride) {                    \
    for (size_t i = 0; i < count; ++i) {                                       \
      if (i + 16 < count) {                                                    \
        __builtin_prefetch(src + ((i + 16) * src_stride), 0, 3);               \
        __builtin_prefetch(dst + ((i + 16) * dst_stride), 1, 3);               \
      }                                                                        \
      memcpy(dst, src, (width));                                               \
      dst += dst_stride;                                                       \
      src += src_stride;                                                       \
    }                                                                          \
  }

COPY_STRIDED_ROW(1)
COPY_STRIDED_ROW(2)
COPY_STRIDED_ROW(4)
COPY_STRIDED_ROW(8)

#undef COPY_STRIDED_ROW

/**
 * @brief Copy one strided row of storage units.
 *
 * @param[out] dst        Destination row start.
 * @param[in]  src        Source row start.
 * @param[in]  count      Units per row.
 * @param[in]  src_stride Byte distance between consecutive source units.
 * @param[in]  dst_stride Byte distance between consecutive destination units.
 * @param[in]  item_size  Bytes per storage unit.
 */
static inline void copy_strided_row(unsigned char *restrict dst,
                                    const unsigned char *restrict src,
                                    size_t count, size_t src_stride,
                                    size_t dst_stride, size_t item_size) {
  switch (item_size) {
  case 1:
    copy_strided_row_1(dst, src, count, src_stride, dst_stride);
    break;
  case 2:
    copy_strided_row_2(dst, src, count, src_stride, dst_stride);
    break;
  case 4:
    copy_strided_row_4(dst, src, count, src_stride, dst_stride);
    break;
  case 8:
    copy_strided_row_8(dst, src, count, src_stride, dst_stride);
    break;
  default:
    for (size_t i = 0; i < count; ++i) {
      memcpy(dst, src, item_size);
      dst += dst_stride;
      src += src_stride;
    }
    break;
  }
}

/**
 * @brief Copy element data between device buffers via
 *        @ref transfer_to().
 *
 * @details
 * Guards the transfer with a device-availability check through
 * @ref get_detected_device_kind().  If no compute device has been
 * detected, sets @p status to @ref novaDeviceNotAvailable and
 * returns early.  Device-to-device copies stay enqueued in stream order;
 * @p non_blocking is forwarded for the host-involving directions.
 *
 * @param[in]  src          Source tensor residing on a GPU device.
 * @param[out] dst          Destination tensor on a GPU device.
 * @param[out] status       Receives the transfer result.
 * @param[in]  non_blocking Skip the host wait when a direction has one.
 */
static inline void copy_device_buffer(const Tensor *restrict src,
                                      Tensor *restrict dst,
                                      novaStatus_t *status, bool non_blocking) {
  if (get_detected_device_kind() == NULL_DEVICE) {
    status->err = novaDeviceNotAvailable;
    status->message = "Can not copy bytes in an invalid device. Please check "
                      "if any device was detected previously.\n";
    return;
  }

  *status = transfer_to(src->device, dst->device, src->data.data + src->offset,
                        dst->data.data, src->storage->handle.requested_bytes,
                        non_blocking);
}

/**
 * @brief Copy elements between two strided layouts of one shape.
 *
 * @details
 * Host path of @ref copy_strided_elements(): both tensors share
 * @p shape and the item size; the strides handed in are byte
 * strides of the layouts being copied (not necessarily the
 * tensors own). Fully dense layouts take one vector span per
 * chunk; layouts dense in the innermost dimension take one span
 * per row; layouts dense on one side gather or scatter per row.
 * Parallel execution follows the layout decision of @p src, and
 * is forced off when a destination stride lets rows write the
 * same storage.
 *
 * @param[in]  src          Source tensor.
 * @param[out] dst          Destination tensor.
 * @param[in]  shape        Element count per dimension.
 * @param[in]  src_strides  Source byte stride per dimension.
 * @param[in]  dst_strides  Destination byte stride per dimension.
 * @param[in]  ndims        Dimension count.
 */
static inline void
copy_strided_elements_host(const Tensor *restrict src, Tensor *restrict dst,
                           const shape_t shape, const strides_t src_strides,
                           const strides_t dst_strides, size_t ndims) {

  const size_t item_size = src->item_size;
  unsigned char *restrict dbase = dst->data.data + dst->offset;
  const unsigned char *restrict sbase = src->data.data + src->offset;
  if (ndims == 0) {
    copy_span(dbase, sbase, item_size, item_size);
    return;
  }
  const size_t total = compute_size(shape, ndims);
  if (total == 0) {
    return;
  }

  ParallelDecision decision = {.go = false, .num_threads = 1};
#ifdef NOVA_OPENMP
  {
    novaStatus_t st = {};
    const uint32 threads = get_num_threads_from(ParallelComputeGroup, &st);
    if (st.err == novaSuccess) {
      const LayoutWork work = make_layout_work(src);
      decision = decide_layout(&work, threads);
    }
  }
#endif
  for (size_t dim = 0; dim < ndims; ++dim) {
    if (shape[dim] > 1 && dst_strides[dim] < item_size) {
      decision.go = false;
      decision.num_threads = 1;
    }
  }

  bool src_dense = true;
  bool dst_dense = true;
  size_t expected = item_size;
  for (size_t dim = ndims; dim-- > 0;) {
    src_dense = src_dense && src_strides[dim] == expected;
    dst_dense = dst_dense && dst_strides[dim] == expected;
    expected *= shape[dim];
  }
  if (src_dense && dst_dense) {
    const size_t nthreads = decision.go ? decision.num_threads : 1;
    const size_t chunk = (total + nthreads - 1) / nthreads;
    const size_t chunks = (total + chunk - 1) / chunk;
#ifdef NOVA_OPENMP
#pragma omp parallel for num_threads(decision.num_threads)                     \
    schedule(static) if (decision.go)
#endif
    for (size_t c = 0; c < chunks; ++c) {
      const size_t begin = c * chunk;
      const size_t count = total - begin < chunk ? total - begin : chunk;
      copy_span(dbase + (begin * item_size), sbase + (begin * item_size),
                item_size, count * item_size);
    }
    return;
  }

  size_t inner_extent = 0;
  for (size_t dim = 1; dim < ndims; ++dim) {
    inner_extent += (shape[dim] - 1) * dst_strides[dim];
  }
  inner_extent += item_size;
  const bool rows_disjoint = ndims == 1 || dst_strides[0] >= inner_extent;
  const bool parallel_rows = decision.go && rows_disjoint;

  if (ndims == 1) {
    const size_t nthreads = decision.go ? decision.num_threads : 1;
    const size_t chunk = (total + nthreads - 1) / nthreads;
    const size_t chunks = (total + chunk - 1) / chunk;
#ifdef NOVA_OPENMP
#pragma omp parallel for num_threads(decision.num_threads)                     \
    schedule(static) if (decision.go)
#endif
    for (size_t c = 0; c < chunks; ++c) {
      const size_t begin = c * chunk;
      const size_t count = total - begin < chunk ? total - begin : chunk;
      copy_strided_row(dbase + (begin * dst_strides[0]),
                       sbase + (begin * src_strides[0]), count, src_strides[0],
                       dst_strides[0], item_size);
    }
    return;
  }

  if (ndims == 2 &&
      !(src_strides[1] == item_size && dst_strides[1] == item_size)) {
    const size_t d0 = shape[0];
    const size_t d1 = shape[1];
    const size_t tile = 64;
    const size_t n_tiles0 = (d0 + tile - 1) / tile;
    const size_t n_tiles1 = (d1 + tile - 1) / tile;
#ifdef NOVA_OPENMP
#pragma omp parallel for num_threads(decision.num_threads)                     \
    schedule(static) if (parallel_rows)
#endif
    for (size_t tr = 0; tr < n_tiles0; ++tr) {
      const size_t r0 = tr * tile;
      const size_t r_end = r0 + tile < d0 ? r0 + tile : d0;
      for (size_t tc = 0; tc < n_tiles1; ++tc) {
        const size_t c0 = tc * tile;
        const size_t c_end = c0 + tile < d1 ? c0 + tile : d1;
        for (size_t row = r0; row < r_end; ++row) {
          copy_strided_row(
              dbase + (row * dst_strides[0]) + (c0 * dst_strides[1]),
              sbase + (row * src_strides[0]) + (c0 * src_strides[1]),
              c_end - c0, src_strides[1], dst_strides[1], item_size);
        }
      }
    }
    return;
  }

  if (src_strides[ndims - 1] == item_size ||
      dst_strides[ndims - 1] == item_size) {
    const bool both_dense = src_strides[ndims - 1] == item_size &&
                            dst_strides[ndims - 1] == item_size;
    const size_t outer = shape[0];
    const size_t mid_count = total / (outer * shape[ndims - 1]);
    const size_t row_bytes = shape[ndims - 1] * item_size;
#ifdef NOVA_OPENMP
#pragma omp parallel for num_threads(decision.num_threads)                     \
    schedule(static) if (parallel_rows)
#endif
    for (size_t row = 0; row < outer; ++row) {
      const unsigned char *srow = sbase + (row * src_strides[0]);
      unsigned char *drow = dbase + (row * dst_strides[0]);
      coords_t mid = {};
      size_t s_mid = 0;
      size_t d_mid = 0;
      for (size_t m = 0; m < mid_count; ++m) {
        if (both_dense) {
          copy_span(drow + d_mid, srow + s_mid, item_size, row_bytes);
        } else {
          copy_strided_row(drow + d_mid, srow + s_mid, shape[ndims - 1],
                           src_strides[ndims - 1], dst_strides[ndims - 1],
                           item_size);
        }
        for (size_t dim = ndims - 2; dim >= 1; --dim) {
          mid[dim]++;
          s_mid += src_strides[dim];
          d_mid += dst_strides[dim];
          if (mid[dim] < shape[dim]) {
            break;
          }
          mid[dim] = 0;
          s_mid -= shape[dim] * src_strides[dim];
          d_mid -= shape[dim] * dst_strides[dim];
          if (dim == 1) {
            break;
          }
        }
      }
    }
    return;
  }

  coords_t coords = {};
  for (size_t item = 0; item < total; ++item) {
    size_t src_offset = 0;
    size_t dst_offset = 0;
    for (size_t dim = 0; dim < ndims; ++dim) {
      src_offset += coords[dim] * src_strides[dim];
      dst_offset += coords[dim] * dst_strides[dim];
    }
    memcpy(dbase + dst_offset, sbase + src_offset, item_size);
    odometer(coords, ndims, shape);
  }
}

/**
 * @brief Copy elements between two strided layouts of one shape.
 *
 * @details
 * Both tensors share @p shape and the item size; the strides handed
 * in are byte strides of the layouts being copied (not necessarily
 * the tensors own). Device tensors delegate to
 * @ref launchStridedCopyKernel() on the device engine stream;
 * host tensors take the local strided copy below. A failed device
 * launch is reported to the caller.
 *
 * @param[in]  src          Source tensor.
 * @param[out] dst          Destination tensor.
 * @param[in]  shape        Element count per dimension.
 * @param[in]  src_strides  Source byte stride per dimension.
 * @param[in]  dst_strides  Destination byte stride per dimension.
 * @param[in]  ndims        Dimension count.
 *
 * @return @ref novaSuccess on completion, or the device launch
 *         failure when a device tensor is involved.
 */
novaStatus_t copy_strided_elements(const Tensor *restrict src,
                                   Tensor *restrict dst, const shape_t shape,
                                   const strides_t src_strides,
                                   const strides_t dst_strides, size_t ndims) {
  if (in_device(src)) {
    return launchStridedCopyKernel(src, dst, shape, src_strides, dst_strides,
                                   ndims);
  }
  copy_strided_elements_host(src, dst, shape, src_strides, dst_strides, ndims);
  return (novaStatus_t){
      .err = novaSuccess,
      .message = nova_get_error_msg(novaSuccess, nullptr),
  };
}

/**
 * @brief Deep-copy a tensor, including metadata, data, and
 *        gradients.
 *
 * @details
 * Allocates new storage for @p dst via @ref safe_allocator(), copies
 * all metadata and element data from @p src, and recursively
 * deep-copies the gradient subtree. The destination mirrors the source
 * layout and offset, owns an independent version counter, and is a leaf
 * with no backward node attached.
 * Gradient copy errors propagate through @p status.
 *
 * @param[in]  src     Source tensor.  May be @c nullptr (no-op).
 * @param[out] dst     Destination tensor.  Must not be @c nullptr and
 *                     must have @c is_allocated_ == false.
 * @param[out] status  Receives the result of the deep-copy operation.
 *
 * @pre  If @p src has a non-nullptr @c storage, its @c requested_bytes
 *       must be > 0.
 * @post On success, @p dst is a complete independent copy of @p src,
 *       including gradient history.
 * @post On failure, @p status contains the error code. Metadata may be
 *       partially populated, and any version or storage already attached
 *       remains owned by @p dst for collection.
 */
void deepcopy(const Tensor *restrict src, Tensor *restrict dst,
              novaStatus_t *status) {
  if (src == nullptr) {
    return;
  }

  if (dst == nullptr) {
    status->err = novaInvalidTensor;
    status->message = "dst Tensor ptr is nullptr\n";
    return;
  }

  *status = (novaStatus_t){
      .err = novaSuccess,
      .message = nova_get_error_msg(novaSuccess, nullptr),
  };
  if (is_allocated(dst)) {
    status->err = novaInvalidTensor;
    status->message = "dst must be an unallocated, use "
                      "`create_unallocated_tensor()`.\n";
    return;
  }

  if (is_broadcast_view(src)) {
    // The storage of a broadcast view holds fewer elements than its shape
    // describes, so copying the buffer bytes would leave the copy reading
    // past its own storage.  Materializing the view first is the way out.
    status->err = novaInvalidMemoryLayout;
    status->message =
        "Cannot deep-copy a broadcast view; the storage holds fewer elements "
        "than the shape describes.\nCall contiguous() on it first to "
        "materialize the data.\n";
    return;
  }

  if (!device_equal(src->device, dst->device)) {
    status->err = !dtype_equal(src->dtype, dst->dtype) ? novaInvalidDtype
                                                       : novaInvalidDevice;
    status->message = nova_get_error_msg(status->err, nullptr);
    return;
  }

  memcpy(dst->shape, src->shape, src->ndims * sizeof(size_t));
  memcpy(dst->strides, src->strides, src->ndims * sizeof(size_t));
  dst->item_size = src->item_size;
  dst->size = src->size;
  dst->logical_size = src->logical_size;
  dst->ndims = src->ndims;
  dst->dtype = src->dtype;
  dst->device = src->device;
  dst->scale_ = src->scale_;
  dst->zero_point_ = src->zero_point_;
  dst->requires_grad_ = src->requires_grad_;
  dst->retain_grad_ = src->retain_grad_;
  dst->is_leaf_ = true;
  dst->is_view_ = false;
  dst->is_pinned_ = src->is_pinned_;
  dst->grad_fn_ = nullptr;
  dst->offset = src->offset;

  VersionHandle new_version = version_handle_create(status);
  if (status->err != novaSuccess) {
    return;
  }
  version_handle_release(&dst->version);
  dst->version = new_version;

  if (src->storage != nullptr) {
    *status = safe_allocator(src->storage->handle.requested_bytes, src->device,
                             src->is_pinned_, nullptr, dst, true);

    if (status->err != novaSuccess) {
      return;
    }

    if (device_tag_equal(src->device, kDeviceCPU)) {
      copy_host_buffer(src, dst);
    } else {
      copy_device_buffer(src, dst, status, false);
      if (status->err != novaSuccess) {
        return;
      }
    }
  }

  if (src->grad != nullptr) {
    // Gradient creation takes a logical shape, while tensor shapes
    // live in storage units: the packed last dim is scaled back.
    shape_t grad_shape = {};
    logical_shape_(grad_shape, src->grad->shape, src->grad->dtype,
                   src->grad->ndims);
    auto new_grad = (int)is_scalar(src->grad)
                        ? create_unallocated_scalar_grad_tensor(
                              src->grad->dtype, src->grad->device,
                              src->grad->is_pinned_, status)
                        : create_unallocated_grad_tensor(
                              grad_shape, src->grad->dtype, src->grad->device,
                              src->grad->is_pinned_, src->grad->ndims, status);

    if (status->err != novaSuccess) {
      // dst belongs to the caller: attached resources stay for the
      // caller's collect(). The grad shell failed before attachment,
      // so it is dropped here instead of leaking.
      free_grad_shell(new_grad);
      return;
    }

    dst->grad = new_grad;
    deepcopy(src->grad, dst->grad, status);
    if (status->err != novaSuccess) {
      return;
    }
  } else {
    dst->grad = nullptr;
  }
}

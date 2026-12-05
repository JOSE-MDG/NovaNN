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

typedef void (*CopySpanFn)(unsigned char *restrict,
                           const unsigned char *restrict, size_t);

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
  unsigned char *dbase = dst->data.data;

#ifdef NOVA_OPENMP
  novaStatus_t st = {};
  const uint32 threads = get_num_threads_from(ParallelComputeGroup, &st);
  if (st.err == novaSuccess) {
    const LayoutWork work = make_layout_work(src, true);
    const ParallelDecision decision = decide_layout(&work, threads);
    if (decision.go) {
      constexpr size_t kChunkBytes = 64U;
      const size_t chunks = (bytes + kChunkBytes - 1U) / kChunkBytes;
#pragma omp parallel for num_threads(decision.num_threads) schedule(static)
      for (size_t chunk = 0; chunk < chunks; ++chunk) {
        const size_t offset = chunk * kChunkBytes;
        const size_t tail = bytes - offset;
        copy_span(dbase + offset, sbase + offset, src->item_size,
                  tail < kChunkBytes ? tail : kChunkBytes);
      }
      return;
    }
  }
#endif
  copy_span(dbase, sbase, src->item_size, bytes);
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
    status->message = "Can not copy bytes in an invalid device.\n Please check "
                      "if any device was detected previously";
    return;
  }

  *status = transfer_to(src->device, dst->device, src->data.data + src->offset,
                        dst->data.data, src->storage->handle.requested_bytes,
                        non_blocking);
}

/**
 * @brief Deep-copy a tensor, including metadata, data, and
 *        gradients.
 *
 * @details
 * Allocates new storage for @p dst via @ref safe_allocator(), copies
 * all metadata and element data from @p src, and recursively
 * deep-copies the gradient subtree.  The destination mirrors the source
 * layout and offset; it is a leaf with no backward node attached.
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
 * @post On failure, @p status contains the error code and @p dst is
 *       left in a valid but unmodified state.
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
  dst->version_ = 0;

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
      free(new_grad);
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

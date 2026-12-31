/**
 * @file tensor.c
 * @brief Backend implementation of Tensor creation, views, and lifecycle.
 *
 * @details
 * Implements the full Tensor API: allocation through @ref safe_allocator(),
 * strided layout computation, view sharing with reference-counted storage,
 * META-tensor special cases, and cleanup of gradient chains.
 *
 * All creation and mutation functions receive an output
 * @ref novaStatus_t pointer.  On failure the returned tensor is zeroed
 * and the caller must not use it.
 *
 * Creation functions zero-initialize the @c Tensor struct before
 * populating fields.  @c safe_allocator() is the single allocation
 * entry point for CPU and GPU tensors; META tensors never invoke it.
 * Views bump the Rust reference count via @c retain() and drop it when
 * @c collect() runs on the view; a failed release leaves the storage
 * attached so cleanup can be retried.
 *
 * @see tensor.h   Public API declarations and struct documentation.
 * @see alloc.h    safe_allocator().
 * @see storage.h  retain() / release() reference-count operations.
 */

#include <stdio.h>
#include <string.h>

#include <ncore/core/alloc.h>
#include <ncore/core/broadcast.h>
#include <ncore/core/device.h>
#include <ncore/core/dtype.h>
#include <ncore/core/status.h>
#include <ncore/core/storage.h>
#include <ncore/headeronly/broadcast_utils.h>
#include <ncore/headeronly/macros.h>
#include <ncore/headeronly/tensor_utils.h>
#include <ncore/native/cpu/layout/contiguous.h>
#include <ncore/native/cpu/layout/fill.h>
#include <ncore/native/kernels/layout/contiguous.h>
#include <ncore/native/kernels/layout/fill.h>
#include <ncore/tensor.h>

/**
 * @brief Create a fully allocated n-dimensional tensor.
 *
 * @details
 * Copies the shape, computes row-major strides, and allocates backing
 * storage through @ref safe_allocator().  META tensors skip allocation
 * and keep @c nullptr storage.  With @c requires_grad an unallocated
 * gradient tensor is attached; if that fails everything the call
 * acquired is collected and the tensor zeroed.
 *
 * @param[in]  shape         Dimension sizes (only the first @c ndims
 *                           entries are read).
 * @param[in]  dtype         Element data type (@ref DType_).
 * @param[in]  device        Target device.
 * @param[in]  requires_grad If @c true, creates an unallocated
 *                           gradient tensor in @c grad.
 * @param[in]  pin_memory    If @c true, request page-locked host
 *                           memory (CPU only).
 * @param[in]  ndims         Number of dimensions, in
 *                           [1, @ref NOVA_MAX_DIMS].  Scalars
 *                           (@c ndims == 0) must be created via
 *                           @c create_scalar_tensor().
 * @param[out] status        Receives the operation result.
 *
 * @return Initialized @c Tensor with valid backing storage, or a
 *         META tensor with nullptr storage. A shape with a zero
 *         dimension yields an empty tensor: size 0 over a reserved
 *         backing buffer that no element ever touches.
 *
 * @see create_scalar_tensor()  Scalar (0-D) variant.
 * @see create_tensor_like()    Clone metadata from an existing tensor.
 */
Tensor create_tensor(const shape_t shape, DType_ dtype, Device_ device,
                     bool requires_grad, bool pin_memory, size_t ndims,
                     novaStatus_t *status) {

  Tensor tensor = {};
  shape_t storage_shape = {};
  Device_ normalized_device = device;
  const novaStatus_t normalized_status = normalize_device(&normalized_device);
  if (normalized_status.err != novaSuccess) {
    *status = normalized_status;
    return tensor;
  }
  device = normalized_device;
  storage_shape_(storage_shape, shape, dtype, ndims, status);
  if (status->err != novaSuccess) {
    return tensor;
  }
  memcpy(tensor.shape, storage_shape, ndims * sizeof(size_t));
  tensor.dtype = dtype;
  tensor.device = device;
  tensor.ndims = ndims;
  tensor.item_size = dtype_size(dtype);
  tensor.offset = 0;
  tensor.is_leaf_ = true;
  tensor.is_view_ = false;
  tensor.requires_grad_ = requires_grad;
  tensor.retain_grad_ = false;
  tensor.grad_fn_ = nullptr;
  tensor.scale_ = 1.0F;
  tensor.zero_point_ = 0;
  tensor.is_pinned_ = pin_memory;
  compute_tensor_size_(&tensor, storage_shape);
  compute_tensor_strides_(&tensor, ndims, storage_shape, tensor.item_size);
  tensor.version = version_handle_create(status);
  if (status->err != novaSuccess) {
    goto fail;
  }
  if (device_tag_equal(device, kDeviceMeta)) {
    tensor.storage = nullptr;
    tensor.data.data = nullptr;
    tensor.is_allocated_ = false;
    status->err = novaSuccess;
    status->message = nova_get_error_msg(novaSuccess, nullptr);
    if (requires_grad) {
      tensor.grad = create_unallocated_grad_tensor(shape, dtype, device,
                                                   pin_memory, ndims, status);
      if (status->err != novaSuccess) {
        goto fail_collect;
      }
    }
    return tensor;
  }

  *status = safe_allocator(tensor.size * tensor.item_size, device, pin_memory,
                           nullptr, &tensor, true);

  if (status->err != novaSuccess) {
    goto fail_collect;
  }
  if (requires_grad) {
    tensor.grad = create_unallocated_grad_tensor(shape, dtype, device,
                                                 pin_memory, ndims, status);
    if (status->err != novaSuccess) {
      goto fail_collect;
    }
  }

  return tensor;

fail_collect:
  (void)collect(&tensor);
fail:
  memset(&tensor, 0, sizeof(Tensor));
  return tensor;
}

/**
 * @brief Create a fully allocated 0-dimensional (scalar) tensor.
 *
 * @details
 * Allocates a single-element buffer.  Shape and strides are zeroed,
 * @c ndims is 0 and @c size is 1.  For META, storage stays @c nullptr.
 *
 * @param[in]  dtype         Element data type (@ref DType_).
 * @param[in]  device        Target device.
 * @param[in]  requires_grad If @c true, creates an unallocated
 *                           scalar gradient tensor.
 * @param[in]  pin_memory    If @c true, request page-locked host
 *                           memory (CPU only).
 * @param[out] status        Receives the operation result.
 *
 * @return Initialized scalar @c Tensor with backing storage.
 *
 * @see create_tensor()  N-dimensional variant.
 * @see is_scalar()      Query predicate.
 */
Tensor create_scalar_tensor(DType_ dtype, Device_ device, bool requires_grad,
                            bool pin_memory, novaStatus_t *status) {
  Tensor tensor = {};

  Device_ normalized_device = device;
  const novaStatus_t normalized_status = normalize_device(&normalized_device);
  if (normalized_status.err != novaSuccess) {
    *status = normalized_status;
    return tensor;
  }
  device = normalized_device;

  tensor.shape[0] = 0;
  tensor.strides[0] = 0;
  tensor.size = 1;
  tensor.logical_size = dtype_packing_factor(dtype);
  tensor.dtype = dtype;
  tensor.device = device;
  tensor.ndims = 0;
  tensor.item_size = dtype_size(dtype);
  tensor.offset = 0;
  tensor.is_leaf_ = true;
  tensor.is_view_ = false;
  tensor.requires_grad_ = requires_grad;
  tensor.retain_grad_ = false;
  tensor.grad_fn_ = nullptr;
  tensor.scale_ = 1.0F;
  tensor.zero_point_ = 0;
  tensor.is_pinned_ = pin_memory;
  tensor.version = version_handle_create(status);
  if (status->err != novaSuccess) {
    goto fail;
  }

  if (device_tag_equal(device, kDeviceMeta)) {
    tensor.storage = nullptr;
    tensor.data.data = nullptr;
    tensor.is_allocated_ = false;
    status->err = novaSuccess;
    status->message = nova_get_error_msg(novaSuccess, nullptr);
    if (requires_grad) {
      tensor.grad = create_unallocated_scalar_grad_tensor(dtype, device,
                                                          pin_memory, status);
      if (status->err != novaSuccess) {
        goto fail_collect;
      }
    }
    return tensor;
  }

  *status = safe_allocator(tensor.size * tensor.item_size, device, pin_memory,
                           nullptr, &tensor, true);

  if (status->err != novaSuccess) {
    goto fail_collect;
  }

  if (requires_grad) {
    tensor.grad = create_unallocated_scalar_grad_tensor(dtype, device,
                                                        pin_memory, status);
    if (status->err != novaSuccess) {
      goto fail_collect;
    }
  }

  return tensor;

fail_collect:
  (void)collect(&tensor);
fail:
  memset(&tensor, 0, sizeof(Tensor));
  return tensor;
}

/**
 * @brief Create a tensor with the same shape, dtype, and device as
 *        another.
 *
 * @details
 * Delegates to the scalar or n-dimensional constructor depending on
 * @c is_scalar(ten).  The new tensor is independent of the source:
 * it owns its own storage and does not share the source's buffer.
 *
 * @param[in]  ten    Source tensor to copy metadata from.  Must not
 *                    be @c nullptr.
 * @param[out] status Receives the operation result.
 *
 * @return New @c Tensor with matching metadata and allocation state.
 *
 * @see create_tensor()           Allocated variant.
 * @see create_unallocated_tensor() Unallocated variant.
 */
Tensor create_tensor_like(const Tensor *ten, novaStatus_t *status) {
  Tensor tensor = {};
  if (is_scalar(ten)) {
    tensor =
        ((int)is_allocated(ten))
            ? create_scalar_tensor(ten->dtype, ten->device, ten->requires_grad_,
                                   ten->is_pinned_, status)
            : create_unallocated_scalar_tensor(ten->dtype, ten->device,
                                               ten->requires_grad_,
                                               ten->is_pinned_, status);
  } else {
    /*
     * The source's shape is stored in storage units.  Creation
     * functions take logical shapes and normalize internally.
     */
    shape_t logical_shape = {};
    logical_shape_(logical_shape, ten->shape, ten->dtype, ten->ndims);
    tensor =
        ((int)is_allocated(ten))
            ? create_tensor(logical_shape, ten->dtype, ten->device,
                            ten->requires_grad_, ten->is_pinned_, ten->ndims,
                            status)
            : create_unallocated_tensor(logical_shape, ten->dtype, ten->device,
                                        ten->requires_grad_, ten->is_pinned_,
                                        ten->ndims, status);
  }
  return tensor;
}

/**
 * @brief Create a view of an existing tensor with a new shape.
 *
 * @details
 * Shallow-copies @p src, retains the shared version handle, bumps the
 * storage reference count via @c retain(), then rewrites shape and strides
 * for @p new_shape. The view shares the source's storage and mutation
 * counter, no data is copied and the source must outlive the view. If the
 * source carries a gradient, an unallocated gradient tensor is created for
 * the view; on failure the view's resources are collected and zeroed.
 *
 * A META source has no buffer, so there is nothing to retain: the view
 * shares the source's layout only.  Any other tensor without storage is
 * invalid (collected or never built) and fails with @ref novaInvalidTensor.
 *
 * @param[in]  src        Source tensor to view.  Must outlive the view.
 *                        Only a META tensor may carry @c nullptr storage.
 * @param[in]  new_shape  New dimension sizes.  Product must equal
 *                        @c src->size.  May alias @c src->shape:
 *                        it is only read.
 * @param[in]  new_ndims  Number of dimensions in @p new_shape.
 * @param[out] status     Receives the operation result.
 *
 * @return View @c Tensor sharing @p src's storage, or its layout for a
 *         META source.
 *
 * @pre  @c product(new_shape[0..new_ndims]) must equal @c src->size.
 *
 * @see retain()   Increments the storage reference count.
 * @see collect()  Decrements it (and may free storage).
 * @see is_view()  Query predicate.
 */
Tensor create_view(const Tensor *restrict src, const shape_t new_shape,
                   size_t new_ndims, novaStatus_t *status) {

  if (!is_contiguous(src)) {
    status->err = novaInvalidMemoryLayout;
    status->message =
        "Source tensor is not contiguous, please call contiguous() first.\n";
    goto fail;
  }

  Tensor dst = *src;

  if (dst.storage == nullptr && src->device.tag != DeviceMeta) {
    // A META tensor carries metadata only, so the view shares the
    // source's layout and there is no storage reference to retain.
    status->err = novaInvalidTensor;
    status->message = "A view shares the source's storage.\n"
                      "Only a META tensor may have no storage.\n";
    goto fail;
  }

  const novaStatus_t version_status = version_handle_retain(&dst.version);
  if (version_status.err != novaSuccess) {
    *status = version_status;
    goto fail;
  }

  if (dst.storage != nullptr) {
    const novaStatus_t retain_status = retain(&dst.storage->handle);
    if (retain_status.err != novaSuccess) {
      version_handle_release(&dst.version);
      *status = retain_status;
      goto fail;
    }
  }

  dst.ndims = new_ndims;
  if (!is_scalar(src)) {
    memcpy(dst.shape, new_shape, new_ndims * sizeof(size_t));
    compute_tensor_strides_(&dst, dst.ndims, dst.shape, dst.item_size);
  }

  dst.is_view_ = true;
  dst.is_leaf_ = false;

  if (src->grad != nullptr) {
    // Gradient creation takes a logical shape, while views carry
    // shapes in storage units: the packed last dim is scaled back.
    // The packing comes from the grad's dtype, mirroring deepcopy().
    shape_t grad_shape = {};
    logical_shape_(grad_shape, new_shape, src->grad->dtype, new_ndims);
    dst.grad = create_unallocated_grad_tensor(grad_shape, src->grad->dtype,
                                              src->device, src->is_pinned_,
                                              new_ndims, status);

    if (status->err != novaSuccess) {
      goto fail_collect;
    }
  }

  status->err = novaSuccess;
  status->message = nova_get_error_msg(status->err, nullptr);

  return dst;

fail_collect:
  (void)collect(&dst);
fail:
  memset(&dst, 0, sizeof(Tensor));
  return dst;
}

/**
 * @brief Check whether a tensor's data buffer is contiguous in
 *        memory.
 *
 * @details
 * Contiguous means row-major without gaps: every stride must match
 * the running product of the inner shapes.  Scalars are always
 * contiguous.
 *
 * @param[in] ten  Tensor to check.  Must not be @c nullptr.
 *
 * @return @c true if the tensor is contiguous, @c false otherwise.
 *
 * @see create_view()  Views may break contiguity.
 */
bool is_contiguous(const Tensor *ten) {
  if (is_scalar(ten)) {
    return true;
  }
  size_t expected, ndims;
  expected = ten->item_size, ndims = ten->ndims;
  for (size_t dim = 0; dim < ndims; ++dim) {
    if (ten->strides[ndims - 1 - dim] != expected) {
      return false;
    }
    expected *= ten->shape[ndims - 1 - dim];
  }
  return true;
}

/**
 * @brief Return a tensor whose data is stored contiguously.
 *
 * @details
 * If @p ten is already contiguous, a view sharing its storage is
 * returned via @ref create_view() and no data is copied.  Otherwise
 * a new tensor with the same metadata is allocated and the elements
 * are copied in.  Scalars go through @ref create_scalar_tensor() so
 * the result keeps @c ndims == 0.
 *
 * @param[in]  ten    Tensor to make contiguous.  Must not be
 *                    @c nullptr.
 * @param[out] status Receives the operation result.
 *
 * @return Contiguous @c Tensor with the same shape and metadata as
 *         @p ten, or a zeroed tensor on failure.
 *
 * @see is_contiguous()  Query predicate.
 * @see create_view()    Fast path for already-contiguous tensors.
 */
Tensor contiguous(const Tensor *restrict ten, novaStatus_t *status) {
  if (is_contiguous(ten)) {
    return create_view(ten, ten->shape, ten->ndims, status);
  }

  shape_t logical_shape = {};
  logical_shape_(logical_shape, ten->shape, ten->dtype, ten->ndims);

  Tensor dst =
      (int)is_scalar(ten)
          ? create_scalar_tensor(ten->dtype, ten->device, ten->requires_grad_,
                                 ten->is_pinned_, status)

          : create_tensor(logical_shape, ten->dtype, ten->device,
                          ten->requires_grad_, ten->is_pinned_, ten->ndims,
                          status);

  if (status->err != novaSuccess) {
    return dst;
  }

  if (in_device(ten)) {
    *status = launchContiguousKernel(ten, &dst);
    if (status->err != novaSuccess) {
      goto fail;
    }
  } else if (in_host(ten)) {
    *status = contiguous_cpu_impl(ten, &dst);
    if (status->err != novaSuccess) {
      goto fail;
    }
  }

  return dst;

fail:
  (void)collect(&dst);
  memset(&dst, 0, sizeof(Tensor));
  return dst;
}

/**
 * @brief Write one value into every storage unit of a tensor.
 *
 * @details
 * Treats META as a success no-op that still advances its version
 * counter, and dispatches by placement: GPU-resident tensors take
 * @ref launchFillKernel(), host tensors take @ref fill_cpu_impl().
 * The version counter advances once on every successful fill.
 *
 * @param[in,out] ten    Tensor to fill.
 * @param[in]     value  Value to write, read as @c ten->item_size bytes.
 *
 * @return @ref novaSuccess on success, @ref novaInvalidMemoryLayout for
 *         overlapping strides, @ref novaInvalidTensor when
 *         @p ten is not allocated on host or device, or the backend
 *         status.
 */
novaStatus_t fill(Tensor *ten, data_ptr value) {
  if (is_meta(ten)) {
    version_handle_bump(&ten->version);
    return (novaStatus_t){
        .err = novaSuccess,
        .message = nova_get_error_msg(novaSuccess, nullptr),
    };
  }
  if (in_device(ten)) {
    return launchFillKernel(ten, value);
  }
  if (in_host(ten)) {
    const FillParams params = {
        .ten = ten,
        .value = value,
    };
    return fill_cpu_impl(&params);
  }
  return (novaStatus_t){
      .err = novaInvalidTensor,
      .message = "Fill needs an allocated host or device "
                 "tensor.\n",
  };
}

/**
 * @var err_msg_buf
 * @brief Scratch space for formatted error messages.
 *
 * @details Thread-local so concurrent failures never clobber each
 * other, mirroring the Rust side (@c STATUS_MESSAGE in
 * @c status.rs). Valid until the next formatted error on the same
 * thread; callers consume it immediately through @c status.message.
 */
static thread_local char err_msg_buf[512];

/**
 * @brief Swap two dimensions of a tensor, returning a view.
 *
 * @details
 * Builds a view sharing @p ten's storage (no data is copied) with
 * the two dimensions exchanged. Both shape and strides come from the
 * source, so the result is a genuine transposed view: element
 * @c [i, j] of the result aliases @c [j, i] of the source, and the
 * result is generally not contiguous. Swapping a dimension with
 * itself is a no-op. Negative indices count from the last dimension
 * (@c -1 is the innermost), matching the usual convention. Packed
 * dtypes (packing factor above 1) may not move the last dimension:
 * swapping it with another fails with @ref novaInvalidMemoryLayout.
 *
 * @param[in]  ten   Source tensor. Must not be @c nullptr.
 * @param[out] st    Receives the operation result.
 * @param[in]  dim0  First dimension to swap. May be negative.
 * @param[in]  dim1  Second dimension to swap. May be negative.
 *
 * @return View @c Tensor sharing @p ten's storage.  On failure the
 *         result is zeroed and must not be used.
 *
 * @pre  @p ten must not be @c nullptr.
 * @pre  @p st must not be @c nullptr.
 * @post On success, the result has @c is_view_ == true and swapped
 *       shape and strides at @p dim0 and @p dim1.
 *
 * @see permute()      General dimension reordering.
 * @see create_view()  Storage sharing behind the result.
 */
Tensor transpose(const Tensor *ten, novaStatus_t *st, int dim0, int dim1) {

  auto dst = create_view(ten, ten->shape, ten->ndims, st);

  if (st->err != novaSuccess) {
    return dst;
  }

  const int ndims = (int)ten->ndims;
  const int d0 = dim0 < 0 ? ndims + dim0 : dim0;
  const int d1 = dim1 < 0 ? ndims + dim1 : dim1;

  if ((d0 < 0 || d0 >= ndims) || (d1 < 0 || d1 >= ndims)) {
    st->err = novaInvalidValue;
    snprintf(err_msg_buf, sizeof(err_msg_buf),
             "transpose(): dims (%d, %d) out of range for tensor with %d dims",
             dim0, dim1, ndims);
    st->message = err_msg_buf;
    goto fail;
  }

  if (ten->ndims > 0 && dtype_packing_factor(ten->dtype) > 1) {
    // Packed dtypes store several logical values per storage byte along the
    // last dimension, so moving it would split values across rows, which byte
    // strides cannot express. Swapping the dimension with itself is a no-op
    // and stays allowed.
    const size_t packing = dtype_packing_factor(ten->dtype);
    const int last = ndims - 1;
    if ((d0 == last) != (d1 == last)) {
      st->err = novaInvalidMemoryLayout;
      snprintf(err_msg_buf, sizeof(err_msg_buf),
               "transpose(): cannot move the packed last dim\n(packing "
               "factor %zu, several logical values share one storage "
               "byte):\nswapping dims (%d, %d) would split values across "
               "rows,\nwhich byte strides cannot express.\nTranspose dims "
               "that exclude the last one.\n",
               packing, dim0, dim1);
      st->message = err_msg_buf;
      goto fail;
    }
  }

  memcpy(dst.strides, ten->strides, (size_t)ndims * sizeof(size_t));

  dst.shape[d0] = ten->shape[d1];
  dst.shape[d1] = ten->shape[d0];
  dst.strides[d0] = ten->strides[d1];
  dst.strides[d1] = ten->strides[d0];

  /**
  * @brief Autograd configuration.
  * ...
  */

  st->err = novaSuccess;
  st->message = nova_get_error_msg(st->err, nullptr);
  return dst;

fail:
  (void)collect(&dst);
  memset(&dst, 0, sizeof(Tensor));
  return dst;
}

/**
 * @brief Reorder tensor dimensions following an explicit permutation.
 *
 * @details
 * Builds a view sharing @p ten's storage (no data is copied) whose
 * @c i-th dimension takes the shape and stride of source dimension
 * @c dims[i]. Negative entries count from the last dimension. Every
 * source dimension must appear exactly once: out-of-range indices
 * and duplicates are rejected before anything is written, so a
 * failed call leaves no half-permuted tensor behind. Packed dtypes
 * (packing factor above 1) must keep the last dimension innermost:
 * anything else fails with @ref novaInvalidMemoryLayout.
 *
 * Only the first @p ndims entries of @p dims are read; the rest of
 * the @c NOVA_MAX_DIMS array is ignored.
 *
 * @param[in]  ten   Source tensor. Must not be @c nullptr.
 * @param[out] st    Receives the operation result.
 * @param[in]  dims  Permutation of @c [0, ndims). Negative entries
 *                   count from the last dimension.
 *
 * @return View @c Tensor sharing @p ten's storage.  On failure the
 *         result is zeroed and must not be used.
 *
 * @pre  @p ten must not be @c nullptr.
 * @pre  @p st must not be @c nullptr.
 * @pre  @p dims holds each index in @c [0, ndims) exactly once
 *       (negatives allowed).
 * @post On success, the result has @c is_view_ == true with shape
 *       and strides permuted after @p dims.
 *
 * @see transpose()    Two-dimension swap.
 * @see create_view()  Storage sharing behind the result.
 */
Tensor permute(const Tensor *ten, novaStatus_t *st,
               const int dims[NOVA_MAX_DIMS]) {
  Tensor dst = create_view(ten, ten->shape, ten->ndims, st);

  if (st->err != novaSuccess) {
    return dst;
  }
  const int ndims = (int)ten->ndims;

  shape_t tmp_shape;
  strides_t tmp_strides;
  memcpy(tmp_shape, ten->shape, (size_t)ndims * sizeof(size_t));
  memcpy(tmp_strides, ten->strides, (size_t)ndims * sizeof(size_t));

  bool seen[NOVA_MAX_DIMS] = {false};
  for (int i = 0; i < ndims; ++i) {
    const int dim = dims[i] < 0 ? ndims + dims[i] : dims[i];
    if (dim < 0 || dim >= ndims) {
      st->err = novaInvalidValue;
      snprintf(err_msg_buf, sizeof(err_msg_buf),
               "permute(): dims[%d] = %d out of range for tensor with %d dims",
               i, dims[i], ndims);
      st->message = err_msg_buf;
      goto fail;
    }
    if (seen[dim]) {
      st->err = novaInvalidValue;
      snprintf(err_msg_buf, sizeof(err_msg_buf),
               "permute(): duplicate dimension %d in permutation", dim);
      st->message = err_msg_buf;
      goto fail;
    }
    seen[dim] = true;
    dst.shape[i] = tmp_shape[dim];
    dst.strides[i] = tmp_strides[dim];
  }

  if (ten->ndims > 0 && dtype_packing_factor(ten->dtype) > 1) {
    // Same constraint as transpose(): the packed last dimension must stay
    // innermost, otherwise values would split across rows. dims[] was
    // validated in range above, so normalizing the innermost entry is safe.
    const size_t packing = dtype_packing_factor(ten->dtype);
    const int last = ndims - 1;
    const int inner = dims[last] < 0 ? ndims + dims[last] : dims[last];
    if (inner != last) {
      st->err = novaInvalidMemoryLayout;
      snprintf(err_msg_buf, sizeof(err_msg_buf),
               "permute(): cannot move the packed last dim\n(packing factor "
               "%zu, several logical values share one storage byte):\nthe "
               "permutation takes it out of the innermost position,\nwhich "
               "byte strides cannot express.\nKeep the last dim "
               "innermost.\n",
               packing);
      st->message = err_msg_buf;
      goto fail;
    }
  }

  /**
  * @brief Autograd configuration.
  * ...
  */

  st->err = novaSuccess;
  st->message = nova_get_error_msg(st->err, nullptr);
  return dst;

fail:
  (void)collect(&dst);
  memset(&dst, 0, sizeof(Tensor));
  return dst;
}

/**
 * @brief Move ownership of tensor resources from src to dst.
 *
 * @details
 * Frees any resources currently held by @p dst via @c collect(),
 * bitwise-copies @c src over it, then hollows out @c src (pointers
 * nulled, allocation flag cleared) so a later @c collect() on
 * @c src is a no-op.  After the call only @c dst owns the resources.
 *
 * @param[in,out] dst  Destination tensor (previous resources are
 *                     freed via @c collect()).
 * @param[in,out] src  Source tensor (ownership transferred; @c src
 *                     becomes a hollow shell).
 *
 * @return Operation status.  On @c collect() failure @p src is left
 *         untouched.
 *
 * @pre  @p dst and @p src must not be the same object.
 *
 * @see collect()  Called on @c dst before the move.
 */
novaStatus_t move_tensor(Tensor *restrict dst, Tensor *restrict src) {
  if (dst == nullptr || src == nullptr) {
    return (novaStatus_t){
        .err = novaInvalidPointer,
        .message = nova_get_error_msg(novaInvalidPointer, nullptr),
    };
  }
  if (dst == src) {
    return (novaStatus_t){
        .err = novaSuccess,
        .message = nova_get_error_msg(novaSuccess, nullptr),
    };
  }
  novaStatus_t st = collect(dst);
  if (st.err != novaSuccess) {
    return st;
  }

  *dst = *src;
  src->storage = nullptr;
  src->data.data = nullptr;
  src->grad = nullptr;
  src->grad_fn_ = nullptr;
  src->is_allocated_ = false;
  src->version = (VersionHandle){.cell = nullptr};
  return (novaStatus_t){
      .err = novaSuccess,
      .message = nova_get_error_msg(novaSuccess, nullptr),
  };
}

/**
 * @brief Release tensor memory and gradients.
 *
 * @details
 * Releases the tensor's version reference, then @c ten->storage with
 * @c release() and, when the reference count reaches zero, frees the
 * @c TensorStorage. On release failure the storage stays attached for a
 * later cleanup attempt.
 * The @c grad chain is walked iteratively the same way; a node whose
 * release fails stays linked under @c ten->grad with the remainder
 * of the chain for retry.
 *
 * @param[in,out] ten  Tensor to collect.  May be @c nullptr.
 *
 * @return First release error encountered, or @c novaSuccess.
 *
 * @see release()       Decrements the Rust reference count.
 * @see is_collected()  Query predicate after collection.
 */
novaStatus_t collect(Tensor *ten) {
  novaStatus_t st = {
      .err = novaSuccess,
      .message = nova_get_error_msg(novaSuccess, nullptr),
  };
  if (ten == nullptr) {
    return st;
  }

  version_handle_release(&ten->version);

  if (ten->storage != nullptr) {
    novaStatus_t release_status = {};
    bool should_free = release(&ten->storage->handle, &release_status);
    if (release_status.err != novaSuccess) {
      st = release_status;
    } else if (should_free) {
      free(ten->storage);
      ten->storage = nullptr;
      ten->data.data = nullptr;
      ten->is_allocated_ = false;
    }
  }

  TensorGrad failed = nullptr;
  auto cur = ten->grad;
  ten->grad = nullptr;
  while (cur != nullptr) {
    auto nxt = cur->grad;
    cur->grad = nullptr;
    if (cur->storage != nullptr) {
      novaStatus_t release_status = {};
      bool should_free = release(&cur->storage->handle, &release_status);
      if (release_status.err != novaSuccess) {
        if (st.err == novaSuccess) {
          st = release_status;
        }
        cur->grad = nxt;
        failed = cur;
        break;
      }
      if (should_free) {
        free(cur->storage);
        cur->storage = nullptr;
        cur->data.data = nullptr;
        cur->is_allocated_ = false;
      }
    }
    version_handle_release(&cur->version);
    free_grad_shell(cur);
    cur = nxt;
  }
  if (failed != nullptr) {
    ten->grad = failed;
  }
  return st;
}

/**
 * @brief Check whether a tensor is 0-dimensional (scalar).
 *
 * @details
 * Matches the invariant established by @c create_scalar_tensor().
 *
 * @param[in] ten  Tensor to check.  Must not be @c nullptr.
 *
 * @return @c true if the tensor is a scalar, @c false otherwise.
 *
 * @see is_scalar_grad()        Gradient variant.
 * @see create_scalar_tensor()  Constructor for scalars.
 */
bool is_scalar(const Tensor *ten) {
  return (bool)(ten->shape[0] == 0 && ten->strides[0] == 0 && ten->size == 1 &&
                ten->ndims == 0);
}

/**
 * @brief Check whether a gradient tensor is 0-dimensional (scalar).
 *
 * @details
 * Same logic as @c is_scalar() on a @c TensorGrad.
 *
 * @param[in] grad  Gradient tensor to check.  Must not be @c nullptr.
 *
 * @return @c true if the gradient is a scalar, @c false otherwise.
 *
 * @see is_scalar()  Tensor variant.
 */
bool is_scalar_grad(TensorGrad grad) {
  return (bool)(grad->shape[0] == 0 && grad->strides[0] == 0 &&
                grad->size == 1 && grad->ndims == 0);
}

/**
 * @brief Check whether a tensor has been collected (freed).
 *
 * @details
 * True when the data pointer and storage are gone and the allocation
 * flag is cleared, the state after @c collect() has fully released
 * the tensor.
 *
 * @param[in] ten  Tensor to check.  Must not be @c nullptr.
 *
 * @return @c true if the tensor has been collected, @c false
 *         otherwise.
 *
 * @see collect()           Tensor collection.
 * @see is_grad_collected() Gradient variant.
 */
bool is_collected(const Tensor *ten) {
  return (bool)(ten->data.data == nullptr && ten->storage == nullptr &&
                !ten->is_allocated_);
}

/**
 * @brief Check whether a gradient tensor has been collected.
 *
 * @details
 * A @c nullptr gradient counts as collected.  Otherwise the same
 * three conditions as @c is_collected() apply.
 *
 * @param[in] grad  Gradient tensor to check.  May be @c nullptr.
 *
 * @return @c true if the gradient has been collected (or is
 *         @c nullptr), @c false otherwise.
 *
 * @see is_collected()  Tensor variant.
 */
bool is_grad_collected(TensorGrad grad) {
  if (grad != nullptr) {
    return (bool)(grad->data.data == nullptr && grad->storage == nullptr &&
                  !grad->is_allocated_);
  }
  return true;
}

/**
 * @brief Check whether a tensor's data buffer has been allocated.
 *
 * @details
 * Checks the allocation flag plus both pointers, so a tensor only
 * counts as allocated when it was marked as such and actually holds
 * a valid buffer.
 *
 * @param[in] ten  Tensor to check.  Must not be @c nullptr.
 *
 * @return @c true if the tensor is allocated, @c false otherwise.
 *
 * @see is_grad_allocated()  Gradient variant.
 * @see is_collected()       Inverse check.
 */
bool is_allocated(const Tensor *ten) {
  return (bool)(ten->is_allocated_ && ten->storage != nullptr &&
                ten->data.data != nullptr);
}

/**
 * @brief Check whether a gradient tensor has been allocated.
 *
 * @details
 * Same conditions as @ref is_allocated(); a @c nullptr gradient is
 * never allocated.
 *
 * @param[in] grad  Gradient tensor to check.  May be @c nullptr.
 *
 * @return @c true if the gradient has a valid backing buffer,
 *         @c false otherwise (including when @p grad is @c nullptr).
 *
 * @see is_allocated()  Tensor variant.
 */
bool is_grad_allocated(TensorGrad grad) {
  if (grad != nullptr) {
    return (bool)(grad->is_allocated_ && grad->storage != nullptr &&
                  grad->data.data != nullptr);
  }
  return false;
}

/**
 * @brief Check whether a tensor is a view (shares storage).
 *
 * @details
 * True for tensors created via @ref create_view().  Views share the
 * underlying storage with their source and have @c is_leaf_ == false.
 *
 * @param[in] ten  Tensor to check.  Must not be @c nullptr.
 *
 * @return @c true if the tensor is a view, @c false otherwise.
 *
 * @see create_view()   Constructor for views.
 * @see is_grad_view()  Gradient variant.
 */
bool is_view(const Tensor *ten) { return ten->is_view_; }

/**
 * @brief Check whether a gradient tensor is a view.
 *
 * @details
 * Same logic as @ref is_view() on a @c TensorGrad.
 *
 * @param[in] grad  Gradient tensor to check.  Must not be @c nullptr.
 *
 * @return @c true if the gradient is a view, @c false otherwise.
 *
 * @see is_view()  Tensor variant.
 */
bool is_grad_view(TensorGrad grad) { return grad->is_view_; }

/**
 * @brief Check whether a tensor's data resides in GPU device memory.
 *
 * @details
 * Requires an allocated tensor flagged GPU-resident whose storage
 * handle is device-managed.  This separates genuine VRAM-resident
 * tensors from CPU tensors, including pinned host tensors whose
 * handles are also device-managed but which are not in VRAM.
 *
 * @param[in] ten  Tensor to check.  Must not be @c nullptr.
 *
 * @return @c true if the tensor is allocated, GPU-resident, and
 *         device-backed, @c false otherwise.
 *
 * @see in_host()  Complementary check.
 */
bool in_device(const Tensor *ten) {
  return (bool)(is_allocated(ten) &&
                device_tag_equal(ten->device, kDeviceGPU) &&
                is_device_memory_handle(&ten->storage->handle));
}

/**
 * @brief Check whether a tensor's data resides in CPU host memory.
 *
 * @details
 * A tensor is considered to be "in host" when it is allocated and
 * host-resident. Pinned host memory counts: it is still CPU
 * memory, directly addressable by host kernels, additionally
 * reachable by DMA. Only the placement field decides, never the
 * handle kind.
 *
 * @param[in] ten  Tensor to check.  Must not be @c nullptr.
 *
 * @return @c true if the tensor is allocated and host-resident,
 *         @c false otherwise.
 *
 * @see in_device()                   Complementary check.
 * @see is_allocated()                Allocation precondition.
 * @see is_device_memory_handle()     DMA-reachability check, used
 *                                    by transfers and repr, not here.
 */
bool in_host(const Tensor *ten) {
  return (bool)(is_allocated(ten) && device_tag_equal(ten->device, kDeviceCPU));
}

/**
 * @brief Check whether a tensor lives on the meta device.
 *
 * @details
 * Meta tensors carry no storage by design, so the placement tag alone
 * decides the check. Unlike in_host() and in_device(), allocation is
 * not a precondition: an unallocated meta tensor is still meta.
 *
 * @param[in] ten  Tensor to check.  Must not be @c nullptr.
 *
 * @return @c true if the tensor's device is meta, @c false otherwise.
 *
 * @see in_host()   Host placement check.
 * @see in_device() Device placement check.
 */
bool is_meta(const Tensor *ten) {
  return device_tag_equal(ten->device, kDeviceMeta);
}

/**
 * @brief Common transfer logic for device-to-host and host-to-device
 *        moves.
 *
 * @details
 * @p condition carries the caller's direction/precondition check; on
 * failure the transfer is refused with
 * @ref novaInvalidTransfDirection.  Otherwise the work goes to
 * @ref transfer_to().
 *
 * @param[in]  src       Source tensor.
 * @param[in]  dst       Destination tensor.
 * @param[in]  condition    If @c true, the transfer direction is invalid
 *                          and @ref novaInvalidTransfDirection is returned.
 * @param[in]  non_blocking Skip the host wait on the transfer.
 *
 * @return @ref novaStatus_t describing the outcome.
 */
static inline novaStatus_t transf_tensor_common(const Tensor *restrict src,
                                                Tensor *restrict dst,
                                                bool condition,
                                                bool non_blocking) {
  if (condition) {
    return (novaStatus_t){
        .err = novaTransferError,
        .message = nova_get_error_msg(novaTransferError, nullptr),
    };
  }

  return transfer_to(src->device, dst->device, src->data.data + src->offset,
                     dst->data.data, src->storage->handle.requested_bytes,
                     non_blocking);
}

/**
 * @brief Transfer tensor data from GPU device memory to CPU host
 *        memory.
 *
 * @details
 * @p src must be GPU-resident with device-backed storage and @p dst
 * an allocated CPU tensor.
 *
 * @param[in]     src          Source tensor on GPU.
 * @param[in,out] dst          Destination tensor on CPU.
 * @param[in]     non_blocking Skip the host wait on the transfer.
 * @return @ref novaStatus_t with the result of the transfer.
 */
novaStatus_t transf_tensor_from_device(const Tensor *restrict src,
                                       Tensor *restrict dst,
                                       bool non_blocking) {

  if ((src->storage != nullptr && !is_valid_handle(&src->storage->handle)) ||
      (dst->storage != nullptr && !is_valid_handle(&dst->storage->handle))) {
    return (novaStatus_t){
        .err = novaInvalidHandle,
        .message = nova_get_error_msg(novaInvalidHandle, nullptr),
    };
  }

  bool condition = !in_device(src) || !in_host(dst);

  return transf_tensor_common(src, dst, condition, non_blocking);
}

/**
 * @brief Transfer tensor data from CPU host memory to GPU device
 *        memory.
 *
 * @details
 * @p src must be an allocated CPU tensor and @p dst GPU-resident
 * with device-backed storage.
 *
 * @param[in]     src          Source tensor on CPU.
 * @param[in,out] dst          Destination tensor on GPU.
 * @param[in]     non_blocking Skip the host wait on the transfer.
 * @return @ref novaStatus_t with the result of the transfer.
 */
novaStatus_t transf_tensor_from_host(const Tensor *restrict src,
                                     Tensor *restrict dst, bool non_blocking) {

  if ((src->storage != nullptr && !is_valid_handle(&src->storage->handle)) ||
      (dst->storage != nullptr && !is_valid_handle(&dst->storage->handle))) {
    return (novaStatus_t){
        .err = novaInvalidHandle,
        .message = nova_get_error_msg(novaInvalidHandle, nullptr),
    };
  }

  bool condition = !in_host(src) || !in_device(dst);

  return transf_tensor_common(src, dst, condition, non_blocking);
}

/**
 * @brief Broadcast a group of tensors to a single shape.
 *
 * @details
 * The dimensions are compared from the last one towards the first:  two
 * dimensions are compatible when they are equal or when one of them is
 * 1, the result dimension takes the size of the other, and a dimension
 * missing from one of the shapes counts as 1.
 *
 * Every output is a view of its input.  The view shares the storage and
 * the data pointer of the source, and the stretched and the missing
 * dimensions carry a stride of 0, so the same element is read more than
 * once without copying data.  The size of an output is the product of
 * the broadcast shape, which can exceed the capacity of the shared
 * storage.  A META input has no buffer:  the view shares its layout and
 * the output stays META.
 *
 * @param[in]  inputs  Group of tensors.  Must not be @c nullptr when
 *                     @c count > 0.
 * @param[out] outputs Receives one view per input.  Must not be
 *                     @c nullptr when @c count > 0, and must hold one
 *                     empty tensor per element, because overwriting a
 *                     tensor that owns storage or a gradient would
 *                     drop it without releasing it.  The arrays must
 *                     not overlap.
 * @param[in]  count   Number of tensors in the group.
 *
 * @return @ref novaStatus_t with @c err set to @ref novaSuccess on
 *         success, @ref novaInvalidPointer when an array is @c nullptr,
 *         @ref novaInvalidTensor when a destination already holds
 *         resources or when a non-META input has no storage, or the
 *         error propagated from @ref broadcast_shapes_from_tensors().
 *
 * @post On success, every output is a view holding the broadcast shape
 *       of the group and sharing the storage of its input, or its
 *       layout when the input is META.  On failure, the outputs before
 *       the failing index are released; an output whose release failed
 *       keeps its storage attached for a later attempt.
 *
 * @see broadcast_shapes_from_tensors()  Broadcast shape of the group.
 * @see is_broadcast_view()              Detection of a repeated element.
 */
novaStatus_t broadcast(const Tensor *const inputs[], Tensor *const outputs[],
                       size_t count) {
  if (count == 0) {
    return (novaStatus_t){
        .err = novaSuccess,
        .message = nova_get_error_msg(novaSuccess, nullptr),
    };
  }
  if (inputs == nullptr || outputs == nullptr) {
    return (novaStatus_t){
        .err = novaInvalidPointer,
        .message = nova_get_error_msg(novaInvalidPointer, nullptr),
    };
  }

  shape_t broadcast_shape = {};
  size_t broadcast_ndims = 0;

  novaStatus_t st = broadcast_shapes_from_tensors(
      inputs, count, broadcast_shape, &broadcast_ndims);
  if (st.err != novaSuccess) {
    return st;
  }

  size_t i = 0;
  for (; i < count; ++i) {
    if (outputs[i]->storage != nullptr || outputs[i]->grad != nullptr ||
        outputs[i]->grad_fn_ != nullptr ||
        outputs[i]->version.cell != nullptr) {
      // Overwriting a destination that owns resources would drop them
      // without releasing them.
      st = (novaStatus_t){
          .err = novaInvalidTensor,
          .message = "Broadcasting needs an empty destination per tensor.\n"
                     "The destination already holds storage, a gradient, "
                     "or a version handle.\n",
      };
      goto fail;
    }
    if (!device_tag_equal(inputs[i]->device, kDeviceMeta) &&
        !is_allocated(inputs[i])) {
      st = (novaStatus_t){
          .err = novaInvalidTensor,
          .message = "Broadcasting builds a view over the input's "
                     "storage.\nOnly a META tensor may have no "
                     "storage.\n",
      };
      goto fail;
    }

    *outputs[i] =
        create_view(inputs[i], inputs[i]->shape, inputs[i]->ndims, &st);
    if (st.err != novaSuccess) {
      goto fail;
    }

    expand_layout_(inputs[i]->shape, inputs[i]->strides, inputs[i]->ndims,
                   broadcast_shape, broadcast_ndims, outputs[i]->shape,
                   outputs[i]->strides);
    outputs[i]->ndims = broadcast_ndims;
    compute_tensor_size_(outputs[i], outputs[i]->shape);
  }

  st.err = novaSuccess;
  st.message = nova_get_error_msg(st.err, nullptr);
  return st;

fail:
  // The original error is the one reported.  Views created before the
  // failure are released.
  for (size_t j = 0; j < i; ++j) {
    (void)collect(outputs[j]);
  }
  return st;
}

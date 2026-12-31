/**
 * @file copy.h
 * @brief Tensor deep-copy interface.
 *
 * Host copies use @c memcpy; device copies use the transfer API. Dtype does
 * not change how the raw payload moves.
 */

#pragma once

#include <ncore/core/status.h>
#include <ncore/tensor.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @typedef CopySpanFn
 * @brief Copy a run of storage units between two packed buffers.
 *
 * @param[out] dst        Destination run start.
 * @param[in]  src        Source run start.
 * @param[in]  units      Storage units to copy.
 */
typedef void (*CopySpanFn)(unsigned char *restrict,
                           const unsigned char *restrict, size_t);

/**
 * @brief Deep-copy a tensor, including metadata, data, and
 *        gradients.
 *
 * Allocates new storage for @p dst via @ref safe_allocator(), copies
 * all metadata and element data from @p src, and recursively
 * deep-copies the gradient subtree (gradient copy errors propagate
 * through @p status). The destination becomes a leaf with no backward
 * node, mirrors the source layout and offset, and owns a new independent
 * version counter initialized to zero.
 *
 * @param[in]  src     Source tensor.  May be @c nullptr (no-op).
 * @param[out] dst     Destination tensor.  Must not be @c nullptr and
 *                     must have @c is_allocated_ == false (created
 *                     by @c create_unallocated_tensor()).
 * @param[out] status  Receives the result of the deep-copy
 *                     operation.
 *
 * @pre  If @p src has a non-nullptr @c storage, its @c requested_bytes
 *       must be > 0.
 * @post On success, @p dst is a complete independent copy of @p src,
 *       including gradient history and a fresh version counter.
 * @post On failure, @p status contains the error code. If a new version
 *       or storage was already attached, @p dst must be collected.
 */
void deepcopy(const Tensor *restrict src, Tensor *restrict dst,
              novaStatus_t *status);

/**
 * @brief Copy elements between two strided layouts of one shape.
 *
 * @details
 * Both tensors share @p shape and the item size of @p src; the
 * strides handed in are byte strides of the layouts being copied
 * (not necessarily the tensors own). Fully dense layouts take one
 * vector span per chunk; layouts dense in the innermost dimension
 * take one span per row; layouts dense on one side gather or
 * scatter per row. Device tensors delegate to
 * @ref launchStridedCopyKernel(); host tensors take the local
 * strided copy. A zero dimension copies nothing, and
 * @p ndims == 0 copies one element.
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
                                   const strides_t dst_strides, size_t ndims);

#ifdef __cplusplus
}
#endif

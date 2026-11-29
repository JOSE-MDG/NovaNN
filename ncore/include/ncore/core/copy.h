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
 * @brief Deep-copy a tensor, including metadata, data, and
 *        gradients.
 *
 * Allocates new storage for @p dst via @ref safe_allocator(), copies
 * all metadata and element data from @p src, and recursively
 * deep-copies the gradient subtree (gradient copy errors propagate
 * through @p status). The destination becomes a leaf with no backward
 * node and mirrors the source layout and offset.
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
 *       including gradient history.
 * @post On failure, @p status contains the error code and @p dst is
 *       left in a valid but unmodified state.
 */
void deepcopy(const Tensor *restrict src, Tensor *restrict dst,
              novaStatus_t *status);

#ifdef __cplusplus
}
#endif

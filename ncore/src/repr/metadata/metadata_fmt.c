/**
 * @file metadata_fmt.c
 * @brief Metadata suffix formatter implementation.
 *
 * @details
 * Generates the metadata footer that follows the tensor's data block.
 * Provides contextual information such as data type, shape, device
 * placement, and autograd status, depending on the display mode
 * (@c ReprModeNormal vs @c ReprModeDebug).
 *
 * Normal mode suppresses default information (e.g., @c Float32,
 * @c CPU) to reduce visual noise, though meta and GPU tensors always
 * show dtype and device.  Debug mode forces emission of all metadata
 * fields on a new line for diagnostic clarity.  Display strings come
 * from the tensor's @c dtype and @c device values through their
 * accessors, which supply canonical strings for zero-initialized
 * values.
 *
 * @see metadata_fmt.h    Footer interface.
 * @see repr_options.h    Mode definitions.
 * @see dtype.h           DType_ value and DTypeTag enumeration.
 * @see device.h          Device_ value and DeviceTag enumeration.
 */

#include <stdio.h>

#include <ncore/core/device.h>
#include <ncore/core/dtype.h>

#include "metadata_fmt.h"
#include "ncore/tensor.h"

/**
 * @brief Append the metadata suffix and close the outer tensor
 *        representation.
 *
 * @param[in]     ctx Representation context driving the footer output.
 * @param[in,out] sb  Output StringBuilder receiving the suffix.
 */
void metadata_fmt_append(const ReprContext *ctx, StringBuilder *sb) {
  const Tensor *ten = ctx->tensor;
  ReprMode mode = ctx->options.mode;

  /* Normal mode */
  if (mode == ReprModeNormal) {
    /* Meta tensors always show dtype + device. */
    if (ctx->is_meta) {
      sb_append(sb, ", ");
      sb_append(sb, "dtype=");
      sb_append(sb, dtype_repr(ten->dtype));
      sb_append(sb, ", device=");
      sb_append(sb, device_repr(ten->device));
      sb_append(sb, ")");
      return;
    }

    if (ctx->is_gpu) {
      sb_append(sb, ", ");
      sb_append(sb, "dtype=");
      sb_append(sb, dtype_repr(ten->dtype));
      sb_append(sb, ", device=");
      sb_append(sb, device_repr(ten->device));
      sb_append(sb, ")");
      return;
    }

    bool show_dtype = !dtype_equal(ten->dtype, kFloat32);
    bool show_grad = ten->requires_grad_;
    bool show_grad_fn = ten->grad_fn_ != nullptr;

    if (!show_dtype && !show_grad && !show_grad_fn) {
      sb_append(sb, ")");
      return;
    }

    sb_append(sb, ", ");
    sb_append(sb, "dtype=");
    sb_append(sb, dtype_repr(ten->dtype));

    if (show_grad_fn) {
      sb_append(sb, ", ");
      // TODO: pass grad_fn member as string of <BackwardNode> (via C++)
      sb_append(sb, "grad_fn=<BackwardNode>");
    } else if (show_grad) {
      sb_append(sb, ", ");
      sb_append(sb, "requires_grad=True");
    }

    sb_append(sb, ")");
    return;
  }

  /* Debug mode */
  sb_append(sb, ",\n       ");
  sb_append(sb, "dtype=");
  sb_append(sb, dtype_repr(ten->dtype));

  sb_append(sb, ", shape=(");
  if (is_scalar(ten)) {
    sb_append(sb, ")");
  } else {
    const size_t packing = dtype_packing_factor(ten->dtype);
    for (size_t dim = 0; dim < ten->ndims; ++dim) {
      if (dim > 0) {
        sb_append(sb, ", ");
      }
      char buf[32];
      const size_t dim_size = ten->shape[dim];
      const size_t logical_size =
          (dim == ten->ndims - 1) ? dim_size * packing : dim_size;
      snprintf(buf, sizeof(buf), "%zu", logical_size);
      sb_append(sb, buf);
    }
    sb_append(sb, ")");
  }

  sb_append(sb, ", device=");
  sb_append(sb, device_repr(ten->device));

  if (ten->grad_fn_ != nullptr) {
    // TODO: pass grad_fn member as string of <BackwardNode> (via C++)
    sb_append(sb, ", grad_fn=<BackwardNode>");
  } else {
    sb_append(sb, ", requires_grad=");
    sb_append(sb, (int)ten->requires_grad_ ? "True" : "False");
  }

  sb_append(sb, ")");
}

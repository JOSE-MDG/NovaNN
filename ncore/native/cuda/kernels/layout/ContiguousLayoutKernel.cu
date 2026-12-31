/**
 * @file ContiguousLayoutKernel.cu
 * @brief CUDA launcher materializing contiguous tensor layouts.
 *
 * @details
 * A contiguous copy is the strided copy whose destination layout
 * is dense: this launcher collapses the source, builds the dense
 * destination strides for the collapsed shape, and forwards to
 * @ref launchCudaStridedCopyKernel(). Routing, group kernels, the
 * shared tile, and launch geometry all live there.
 *
 * @see ContiguousLayoutKernel.h  Launcher declaration.
 * @see StridedCopyKernel.cu      Generalized kernels.
 */

#include <ncore/core/status.h>
#include <ncore/headeronly/tensor_utils.h>
#include <ncore/tensor.h>

#include "ContiguousLayoutKernel.h"
#include "StridedCopyKernel.h"

/**
 * @brief Materialize a contiguous copy of @p src into @p dst on CUDA.
 *
 * @details
 * Collapses the source view, computes the dense destination
 * strides of the collapsed shape, and forwards to the strided
 * copy launcher on @p stream.
 *
 * @param[in]  src     Source tensor in CUDA device memory.
 * @param[out] dst     Destination tensor in CUDA device memory.
 * @param[in]  stream  CUDA stream that receives the launch, normally
 *                     the device engine stream. Never synchronized
 *                     or destroyed here.
 *
 * @return @ref novaStatus_t with the launch outcome
 *         (@ref novaKernelLaunchError when @c cudaGetLastError reports
 *         a launch failure), or the property query error when the
 *         device caps cannot be read.
 */
novaStatus_t launchCudaContiguousKernel(const Tensor *src, Tensor *dst,
                                        cudaStream_t stream) {
  novaStatus_t st{};
  if (src->size == 0) {
    st.err = novaSuccess;
    st.message = nova_get_error_msg(st.err, nullptr);
    return st;
  }
  const CollapsedView cv = collapse(src);
  strides_t dense = {};
  size_t expected = src->item_size;
  for (size_t dim = cv.ndims; dim-- > 0;) {
    dense[dim] = expected;
    expected *= cv.shape[dim];
  }
  return launchCudaStridedCopyKernel(src, dst, cv.shape, cv.strides, dense,
                                     cv.ndims, stream);
}

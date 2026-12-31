/**
 * @file SumKernel.cpp
 * @brief cuDNN leaf of the sum reduction.
 *
 * @details
 * Runs the vendor implementation behind the dispatch ladder over the
 * canonical problem (see @c canonical.h). Empty outputs and zero-sized
 * reduced dimensions settle directly, a unit reduction copies its
 * operand through the strided copy path, and every other problem runs
 * through the shared per-device plan cache. A call cuDNN cannot serve
 * reports @ref novaStepDown, so the ladder descends.
 *
 * @see SumKernel.h  Leaf declaration.
 */

#include <array>

#include <ncore/core/status.h>
#include <ncore/core/traversal.h>
#include <ncore/headeronly/ops/reduction/canonical.h>
#include <ncore/headeronly/ops/reduction/cast.h>
#include <ncore/headeronly/stream_types.h>
#include <ncore/memory/ffi.hpp>
#include <ncore/tensor.h>

#include "../Errors.hh"
#include "CacheReduce.hh"
#include "SumKernel.h"

extern "C" novaStatus_t launchCudaFillKernel(Tensor *ten, data_ptr value,
                                             cudaStream_t stream);

namespace {

/// @brief Write the additive identity over the whole output tensor.
novaStatus_t fillZero(Tensor *output) {
  static const std::array<unsigned char, 8> kZero{};
  data_ptr value{};
  value.data = const_cast<unsigned char *>(kZero.data());
  void *streamRaw = nullptr;
  const novaStatus_t streamStatus =
      deviceEngineStream(output->device.id, &streamRaw);
  if (streamStatus.err != novaSuccess) {
    return streamStatus;
  }
  return launchCudaFillKernel(output, value,
                              static_cast<cudaStream_t>(streamRaw));
}

} // namespace

/**
 * @brief Run the cuDNN leaf of a sum.
 *
 * @details
 * Called only after dispatch selected this rung. An empty output and a
 * zero-sized reduced dimension settle directly, a reduction of total
 * size 1 copies its cast operand respecting strides, and the remaining
 * canonical problems execute through the shared per-device plan cache.
 *
 * @param[in] params  Traversal sum parameters.
 *
 * @return @ref novaStepDown when cuDNN cannot serve the call
 *         (the dispatch descends); the rung status otherwise.
 */
novaStatus_t launchCuDNNSumKernel(const TraversalSumOpParams *params) {
  const Tensor *input = params->input;
  Tensor *output = params->output;
  if (output->size == 0U) {
    return ncore::cudnn::okStatus();
  }
  bool reduced[NOVA_MAX_DIMS] = {};
  reduce_reduced_dims(params->axes, params->naxes, input->ndims, reduced);
  for (size_t dim = 0U; dim < input->ndims; ++dim) {
    if (reduced[dim] && input->shape[dim] == 0U) {
      return fillZero(output);
    }
  }
  const DType_ compute = params->has_dtype ? params->dtype : input->dtype;
  ReduceCastView acquired = {.view = {}, .owned = false};
  novaStatus_t status = reduce_cast_acquire(input, compute, &acquired);
  if (status.err != novaSuccess) {
    return status;
  }
  ReduceCanonicalForm form = {};
  if (!reduce_canonical_form(&acquired.view, output, reduced, params->keepdim,
                             &form)) {
    reduce_cast_release(&acquired);
    return ncore::cudnn::stepDownStatus();
  }
  if (form.reduce_size == 1U) {
    status = reduce_copy_canonical(&acquired.view, output, &form);
    reduce_cast_release(&acquired);
    return status;
  }

  ncore::cudnn::CudnnReduceKey key = {};
  ncore::cudnn::fillReduceKey(form, acquired.view.dtype.tag, output->dtype.tag,
                              ncore::cudnn::CudnnReduceKind::Sum, &key);
  status = ncore::cudnn::executeCudnnReduce(
      key, acquired.view.data.data + acquired.view.offset,
      output->data.data + output->offset, output->device.id);
  reduce_cast_release(&acquired);
  if (status.err == novaOutOfMemory) {
    return ncore::cudnn::stepDownStatus();
  }
  return status;
}

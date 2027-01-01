/**
 * @file LegacyPlan.cpp
 * @brief Cached cuDNN Legacy reduction descriptors and workspace.
 */

#include <climits>
#include <cstddef>
#include <cstdint>

#include <ncore/core/status.h>
#include <ncore/memory/ffi.hpp>

#include "../Dtypes.hh"
#include "../Errors.hh"
#include "LegacyPlan.hh"

namespace ncore::cudnn {

namespace {

/// @brief Map a reduction kind to the Legacy operator.
cudnnReduceTensorOp_t legacyOperator(CudnnReduceKind kind) noexcept {
  switch (kind) {
  case CudnnReduceKind::Sum:
    return CUDNN_REDUCE_TENSOR_ADD;
  case CudnnReduceKind::Mean:
    return CUDNN_REDUCE_TENSOR_AVG;
  case CudnnReduceKind::Max:
    return CUDNN_REDUCE_TENSOR_MAX;
  case CudnnReduceKind::Min:
    return CUDNN_REDUCE_TENSOR_MIN;
  case CudnnReduceKind::Mul:
    return CUDNN_REDUCE_TENSOR_MUL;
  }
  return CUDNN_REDUCE_TENSOR_ADD;
}

/// @brief Report whether a dimension or stride fits a cuDNN integer field.
bool fitsInt(size_t value) noexcept {
  return value <= static_cast<size_t>(INT_MAX);
}

/**
 * @brief Pad a canonical layout to rank three for the Legacy API.
 *
 * @details
 * Legacy requires at least three dimensions on this stack. The leading
 * dimensions are size one, so their positive stride is ignored by the
 * reduction and only needs to satisfy descriptor validation.
 */
bool buildLegacyLayout(const size_t *dims, const size_t *strides, size_t ndims,
                       int *outDims, int *outStrides, int *outRank) noexcept {
  for (size_t dim = 0U; dim < ndims; ++dim) {
    if (!fitsInt(dims[dim]) || !fitsInt(strides[dim])) {
      return false;
    }
  }
  const size_t rank = ndims < 3U ? 3U : ndims;
  const size_t pad = rank - ndims;
  size_t span = 1U;
  bool spanFits = true;
  for (size_t dim = 0U; dim < ndims; ++dim) {
    if (span > static_cast<size_t>(INT_MAX) / dims[dim]) {
      spanFits = false;
      break;
    }
    span *= dims[dim];
  }
  const int padStride = spanFits ? static_cast<int>(span) : INT_MAX;
  for (size_t dim = 0U; dim < pad; ++dim) {
    outDims[dim] = 1;
    outStrides[dim] = padStride;
  }
  for (size_t dim = 0U; dim < ndims; ++dim) {
    outDims[pad + dim] = static_cast<int>(dims[dim]);
    outStrides[pad + dim] = static_cast<int>(strides[dim]);
  }
  *outRank = static_cast<int>(rank);
  return true;
}

/// @brief Convert a descriptor status, stepping down on capability marks.
novaStatus_t descriptorStatus(cudnnStatus_t status) noexcept {
  if (status == CUDNN_STATUS_SUCCESS) {
    return ok();
  }
  if (capabilityError(status)) {
    return error(novaStepDown, nullptr);
  }
  return mapStatus(status);
}

} // namespace

LegacyPlan::~LegacyPlan() { reset(); }

void LegacyPlan::reset() noexcept {
#ifdef _GNUC_CLANG_
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
  if (reduceDesc_ != nullptr) {
    (void)cudnnDestroyReduceTensorDescriptor(reduceDesc_);
  }
#ifdef _GNUC_CLANG_
#pragma GCC diagnostic pop
#endif
  if (cDesc_ != nullptr) {
    (void)cudnnDestroyTensorDescriptor(cDesc_);
  }
  if (aDesc_ != nullptr) {
    (void)cudnnDestroyTensorDescriptor(aDesc_);
  }
  reduceDesc_ = nullptr;
  cDesc_ = nullptr;
  aDesc_ = nullptr;
  handle_ = nullptr;
  (void)workspace_.release();
}

novaStatus_t LegacyPlan::create(cudnnHandle_t handle, const CudnnReduceKey &key,
                                int32_t deviceId, void *stream) {
  reset();
  const cudnnDataType_t dtype = *mapDtype(key.src_dtype);
  int aDims[8] = {};
  int aStrides[8] = {};
  int cDims[8] = {};
  int cStrides[8] = {};
  int aRank = 0;
  int cRank = 0;
  if (!buildLegacyLayout(key.src_dims, key.src_strides, key.ndims, aDims,
                         aStrides, &aRank) ||
      !buildLegacyLayout(key.dst_dims, key.dst_strides, key.ndims, cDims,
                         cStrides, &cRank)) {
    return error(novaStepDown, nullptr);
  }

  novaStatus_t status = mapStatus(cudnnCreateTensorDescriptor(&aDesc_));
  if (status.err != novaSuccess) {
    reset();
    return status;
  }
  status = mapStatus(cudnnCreateTensorDescriptor(&cDesc_));
  if (status.err != novaSuccess) {
    reset();
    return status;
  }
#ifdef _GNUC_CLANG_
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
  status = mapStatus(cudnnCreateReduceTensorDescriptor(&reduceDesc_));
#ifdef _GNUC_CLANG_
#pragma GCC diagnostic pop
#endif
  if (status.err != novaSuccess) {
    reset();
    return status;
  }

  status = descriptorStatus(
      cudnnSetTensorNdDescriptor(aDesc_, dtype, aRank, aDims, aStrides));
  if (status.err != novaSuccess) {
    reset();
    return status;
  }
  status = descriptorStatus(
      cudnnSetTensorNdDescriptor(cDesc_, dtype, cRank, cDims, cStrides));
  if (status.err != novaSuccess) {
    reset();
    return status;
  }
#ifdef _GNUC_CLANG_
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
  status = descriptorStatus(cudnnSetReduceTensorDescriptor(
      reduceDesc_, legacyOperator(key.kind), dtype, CUDNN_PROPAGATE_NAN,
      CUDNN_REDUCE_TENSOR_NO_INDICES, CUDNN_32BIT_INDICES));
#ifdef _GNUC_CLANG_
#pragma GCC diagnostic pop
#endif
  if (status.err != novaSuccess) {
    reset();
    return status;
  }

  size_t workspaceBytes = 0U;
#ifdef _GNUC_CLANG_
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
  const cudnnStatus_t workspaceStatus = cudnnGetReductionWorkspaceSize(
      handle, reduceDesc_, aDesc_, cDesc_, &workspaceBytes);
#ifdef _GNUC_CLANG_
#pragma GCC diagnostic pop
#endif
  status = descriptorStatus(workspaceStatus);
  if (status.err != novaSuccess) {
    reset();
    return status;
  }
  status = workspace_.reserve(workspaceBytes, deviceKind_t::DeviceCUDA,
                              deviceId, stream);
  if (status.err != novaSuccess) {
    reset();
    return status;
  }
  handle_ = handle;
  computeType_ = dtype;
  return ok();
}

novaStatus_t LegacyPlan::execute(const void *src, void *dst) {
  float alphaFloat = 1.0F;
  float betaFloat = 0.0F;
  double alphaDouble = 1.0;
  double betaDouble = 0.0;
  const void *alpha = computeType_ == CUDNN_DATA_DOUBLE
                          ? static_cast<const void *>(&alphaDouble)
                          : static_cast<const void *>(&alphaFloat);
  const void *beta = computeType_ == CUDNN_DATA_DOUBLE
                         ? static_cast<const void *>(&betaDouble)
                         : static_cast<const void *>(&betaFloat);
#ifdef _GNUC_CLANG_
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
  const cudnnStatus_t status = cudnnReduceTensor(
      handle_, reduceDesc_, nullptr, 0U, workspace_.data(), workspace_.bytes(),
      alpha, aDesc_, src, beta, cDesc_, dst);
#ifdef _GNUC_CLANG_
#pragma GCC diagnostic pop
#endif
  return mapStatus(status);
}

} // namespace ncore::cudnn

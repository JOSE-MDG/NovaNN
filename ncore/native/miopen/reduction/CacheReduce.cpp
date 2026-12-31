/**
 * @file CacheReduce.cpp
 * @brief Shared per-device reduction cache for the MIOpen rung.
 */

#include <climits>
#include <cstddef>
#include <cstdint>

#include <ncore/core/status.h>

#include "../../device/DeviceObjectCache.hh"
#include "../../device/DeviceWorkspace.hh"
#include "../DeviceState.hh"
#include "../Dtypes.hh"
#include "../Errors.hh"
#include "CacheReduce.hh"

namespace ncore::miopen {

namespace {

/// @brief Map a reduction kind to the MIOpen operator.
miopenReduceTensorOp_t miopenOperator(MiopenReduceKind kind) noexcept {
  switch (kind) {
  case MiopenReduceKind::Sum:
    return MIOPEN_REDUCE_TENSOR_ADD;
  case MiopenReduceKind::Mean:
    return MIOPEN_REDUCE_TENSOR_AVG;
  case MiopenReduceKind::Max:
    return MIOPEN_REDUCE_TENSOR_MAX;
  case MiopenReduceKind::Min:
    return MIOPEN_REDUCE_TENSOR_MIN;
  case MiopenReduceKind::Mul:
    return MIOPEN_REDUCE_TENSOR_MUL;
  }
  return MIOPEN_REDUCE_TENSOR_ADD;
}

/// @brief Report whether a size fits a MIOpen tensor descriptor integer.
bool fitsInt(size_t value) noexcept {
  return value > 0U && value <= static_cast<size_t>(INT_MAX);
}

/// @brief Cached descriptors and workspaces of one MIOpen reduction plan.
struct MiopenReducePlan {
  miopenTensorDescriptor_t aDesc = nullptr;
  miopenTensorDescriptor_t cDesc = nullptr;
  miopenReduceTensorDescriptor_t reduceDesc = nullptr;
  device::DeviceWorkspace workspace{};
  device::DeviceWorkspace indices{};
  miopenDataType_t dataType = miopenFloat;

  MiopenReducePlan() = default;
  ~MiopenReducePlan() { reset(); }
  MiopenReducePlan(const MiopenReducePlan &) = delete;
  MiopenReducePlan &operator=(const MiopenReducePlan &) = delete;

  /// @brief Destroy descriptors and release cached workspaces.
  void reset() noexcept {
    if (reduceDesc != nullptr) {
      (void)miopenDestroyReduceTensorDescriptor(reduceDesc);
    }
    if (cDesc != nullptr) {
      (void)miopenDestroyTensorDescriptor(cDesc);
    }
    if (aDesc != nullptr) {
      (void)miopenDestroyTensorDescriptor(aDesc);
    }
    reduceDesc = nullptr;
    cDesc = nullptr;
    aDesc = nullptr;
    (void)workspace.release();
    (void)indices.release();
  }

  /// @brief Enqueue the reduction on the device handle stream.
  novaStatus_t execute(miopenHandle_t handle, const void *src, void *dst) {
    float alphaFloat = 1.0F;
    float betaFloat = 0.0F;
    double alphaDouble = 1.0;
    double betaDouble = 0.0;
    const void *alpha = dataType == miopenDouble
                            ? static_cast<const void *>(&alphaDouble)
                            : static_cast<const void *>(&alphaFloat);
    const void *beta = dataType == miopenDouble
                           ? static_cast<const void *>(&betaDouble)
                           : static_cast<const void *>(&betaFloat);
    return mapCapabilityStatus(miopenReduceTensor(
        handle, reduceDesc, indices.data(), indices.bytes(), workspace.data(),
        workspace.bytes(), alpha, aDesc, src, beta, cDesc, dst));
  }
};

/// @brief Cache capacity per device, matching the CPU caches.
constexpr size_t kCacheCapacity = 1024U;

using ReduceCache = device::DeviceObjectCache<MiopenDeviceState,
                                              MiopenReducePlan, kCacheCapacity>;

/// @brief Process-lifetime cache intentionally kept alive past static teardown.
ReduceCache *reduceCache() {
  static ReduceCache *cache = new ReduceCache();
  return cache;
}

/// @brief Convert one layout dimension array into descriptor integers.
novaStatus_t convertLayout(const size_t *dims, const size_t *strides,
                           size_t ndims, int *outDims, int *outStrides) {
  for (size_t dim = 0U; dim < ndims; ++dim) {
    if (!fitsInt(dims[dim]) || !fitsInt(strides[dim])) {
      return stepDownStatus();
    }
    outDims[dim] = static_cast<int>(dims[dim]);
    outStrides[dim] = static_cast<int>(strides[dim]);
  }
  return okStatus();
}

/// @brief Create descriptors, query workspaces, and reserve them.
novaStatus_t createPlan(MiopenDeviceState &state, const MiopenReduceKey &key,
                        MiopenReducePlan &plan) {
  const miopenDataType_t dataType = *mapDtype(key.src_dtype);
  int aDims[NOVA_MAX_DIMS] = {};
  int aStrides[NOVA_MAX_DIMS] = {};
  int cDims[NOVA_MAX_DIMS] = {};
  int cStrides[NOVA_MAX_DIMS] = {};
  novaStatus_t status =
      convertLayout(key.src_dims, key.src_strides, key.ndims, aDims, aStrides);
  if (status.err != novaSuccess) {
    return status;
  }
  status =
      convertLayout(key.dst_dims, key.dst_strides, key.ndims, cDims, cStrides);
  if (status.err != novaSuccess) {
    return status;
  }

  status = mapCapabilityStatus(miopenCreateTensorDescriptor(&plan.aDesc));
  if (status.err != novaSuccess) {
    return status;
  }
  status = mapCapabilityStatus(miopenCreateTensorDescriptor(&plan.cDesc));
  if (status.err != novaSuccess) {
    return status;
  }
  status =
      mapCapabilityStatus(miopenCreateReduceTensorDescriptor(&plan.reduceDesc));
  if (status.err != novaSuccess) {
    return status;
  }
  const int rank = static_cast<int>(key.ndims);
  // Accumulate FP16 in FP32, matching the CPU and native GPU rules.
  const miopenDataType_t computeType =
      dataType == miopenHalf ? miopenFloat : dataType;
  status = mapCapabilityStatus(
      miopenSetTensorDescriptor(plan.aDesc, dataType, rank, aDims, aStrides));
  if (status.err != novaSuccess) {
    return status;
  }
  status = mapCapabilityStatus(
      miopenSetTensorDescriptor(plan.cDesc, dataType, rank, cDims, cStrides));
  if (status.err != novaSuccess) {
    return status;
  }
  status = mapCapabilityStatus(miopenSetReduceTensorDescriptor(
      plan.reduceDesc, miopenOperator(key.kind), computeType,
      MIOPEN_PROPAGATE_NAN, MIOPEN_REDUCE_TENSOR_NO_INDICES,
      MIOPEN_32BIT_INDICES));
  if (status.err != novaSuccess) {
    return status;
  }
  size_t indicesBytes = 0U;
  size_t workspaceBytes = 0U;
  status = mapCapabilityStatus(miopenGetReductionIndicesSize(
      state.handle, plan.reduceDesc, plan.aDesc, plan.cDesc, &indicesBytes));
  if (status.err != novaSuccess) {
    return status;
  }
  status = mapCapabilityStatus(miopenGetReductionWorkspaceSize(
      state.handle, plan.reduceDesc, plan.aDesc, plan.cDesc, &workspaceBytes));
  if (status.err != novaSuccess) {
    return status;
  }
  status = plan.indices.reserve(indicesBytes, deviceKind_t::DeviceHIP,
                                state.deviceId, state.stream);
  if (status.err != novaSuccess) {
    return status;
  }
  status = plan.workspace.reserve(workspaceBytes, deviceKind_t::DeviceHIP,
                                  state.deviceId, state.stream);
  if (status.err != novaSuccess) {
    return status;
  }
  plan.dataType = dataType;
  return okStatus();
}

} // namespace

novaStatus_t executeMiopenReduce(const MiopenReduceKey &key, const void *src,
                                 void *dst, int32_t deviceId) {
  auto create = [&key](MiopenDeviceState &state,
                       MiopenReducePlan &plan) -> novaStatus_t {
    return createPlan(state, key, plan);
  };
  auto use = [src, dst](MiopenDeviceState &state,
                        MiopenReducePlan &plan) -> novaStatus_t {
    return plan.execute(state.handle, src, dst);
  };
  return reduceCache()->withEntry(deviceId, &key, sizeof(key), create, use);
}

novaStatus_t drainMiopenReduceCache(int32_t deviceId) {
  return reduceCache()->drain(deviceId);
}

} // namespace ncore::miopen

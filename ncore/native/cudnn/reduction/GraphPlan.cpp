/**
 * @file GraphPlan.cpp
 * @brief Cached cuDNN Graph reduction plan and variant pack.
 */

#include <cstddef>
#include <cstdint>
#include <vector>

#include <ncore/core/status.h>
#include <ncore/headeronly/macros.h>
#include <ncore/memory/ffi.hpp>

#include "../Dtypes.hh"
#include "../Errors.hh"
#include "GraphPlan.hh"

namespace ncore::cudnn {

namespace {

/// @brief Map a reduction kind to the Graph operator.
cudnnReduceTensorOp_t graphOperator(CudnnReduceKind kind) noexcept {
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

/// @brief Convert a backend call status into a Nova status.
novaStatus_t backendStatus(cudnnStatus_t status) noexcept {
  if (status == CUDNN_STATUS_SUCCESS) {
    return ok();
  }
  if (capabilityError(status)) {
    return error(novaStepDown, nullptr);
  }
  return mapStatus(status);
}

/// @brief Set one tensor descriptor attribute and finalize the descriptor.
novaStatus_t setTensorDescriptor(cudnnBackendDescriptor_t desc, int64_t uid,
                                 const CudnnReduceKey &key, bool source,
                                 cudnnDataType_t dtype) {
  novaStatus_t status = backendStatus(cudnnBackendSetAttribute(
      desc, CUDNN_ATTR_TENSOR_UNIQUE_ID, CUDNN_TYPE_INT64, 1, &uid));
  if (status.err != novaSuccess) {
    return status;
  }
  const novaStatus_t typeStatus = backendStatus(cudnnBackendSetAttribute(
      desc, CUDNN_ATTR_TENSOR_DATA_TYPE, CUDNN_TYPE_DATA_TYPE, 1, &dtype));
  if (typeStatus.err != novaSuccess) {
    return typeStatus;
  }
  int64_t dims[NOVA_MAX_DIMS] = {};
  int64_t strides[NOVA_MAX_DIMS] = {};
  const size_t *srcDims = source ? key.src_dims : key.dst_dims;
  const size_t *srcStrides = source ? key.src_strides : key.dst_strides;
  for (size_t dim = 0U; dim < key.ndims; ++dim) {
    dims[dim] = static_cast<int64_t>(srcDims[dim]);
    strides[dim] = static_cast<int64_t>(srcStrides[dim]);
  }
  const int64_t ndims = static_cast<int64_t>(key.ndims);
  status = backendStatus(cudnnBackendSetAttribute(
      desc, CUDNN_ATTR_TENSOR_DIMENSIONS, CUDNN_TYPE_INT64, ndims, dims));
  if (status.err != novaSuccess) {
    return status;
  }
  status = backendStatus(cudnnBackendSetAttribute(
      desc, CUDNN_ATTR_TENSOR_STRIDES, CUDNN_TYPE_INT64, ndims, strides));
  if (status.err != novaSuccess) {
    return status;
  }
  const int64_t alignment = static_cast<int64_t>(dtypeAlignment(dtype));
  status = backendStatus(cudnnBackendSetAttribute(
      desc, CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, CUDNN_TYPE_INT64, 1, &alignment));
  if (status.err != novaSuccess) {
    return status;
  }
  return backendStatus(cudnnBackendFinalize(desc));
}

/// @brief Build the tensor, reduction, operation, and graph descriptors.
novaStatus_t buildGraphBase(const CudnnReduceKey &key, cudnnHandle_t handle,
                            cudnnDataType_t dtype,
                            cudnnBackendDescriptor_t *xDesc,
                            cudnnBackendDescriptor_t *yDesc,
                            cudnnBackendDescriptor_t *reductionDesc,
                            cudnnBackendDescriptor_t *opDesc,
                            cudnnBackendDescriptor_t *graphDesc) {
  cudnnBackendDescriptor_t x = nullptr;
  cudnnBackendDescriptor_t y = nullptr;
  cudnnBackendDescriptor_t reduction = nullptr;
  cudnnBackendDescriptor_t op = nullptr;
  cudnnBackendDescriptor_t graph = nullptr;
  auto cleanup = [&]() {
    if (graph != nullptr) {
      (void)cudnnBackendDestroyDescriptor(graph);
    }
    if (op != nullptr) {
      (void)cudnnBackendDestroyDescriptor(op);
    }
    if (reduction != nullptr) {
      (void)cudnnBackendDestroyDescriptor(reduction);
    }
    if (y != nullptr) {
      (void)cudnnBackendDestroyDescriptor(y);
    }
    if (x != nullptr) {
      (void)cudnnBackendDestroyDescriptor(x);
    }
  };

  novaStatus_t status = backendStatus(
      cudnnBackendCreateDescriptor(CUDNN_BACKEND_TENSOR_DESCRIPTOR, &x));
  if (status.err == novaSuccess) {
    status = backendStatus(
        cudnnBackendCreateDescriptor(CUDNN_BACKEND_TENSOR_DESCRIPTOR, &y));
  }
  if (status.err == novaSuccess) {
    status = setTensorDescriptor(x, 1, key, true, dtype);
  }
  if (status.err == novaSuccess) {
    status = setTensorDescriptor(y, 2, key, false, dtype);
  }
  if (status.err == novaSuccess) {
    status = backendStatus(cudnnBackendCreateDescriptor(
        CUDNN_BACKEND_REDUCTION_DESCRIPTOR, &reduction));
  }
  if (status.err == novaSuccess) {
    const cudnnReduceTensorOp_t opKind = graphOperator(key.kind);
    status = backendStatus(cudnnBackendSetAttribute(
        reduction, CUDNN_ATTR_REDUCTION_OPERATOR,
        CUDNN_TYPE_REDUCTION_OPERATOR_TYPE, 1, &opKind));
    if (status.err == novaSuccess) {
      status = backendStatus(
          cudnnBackendSetAttribute(reduction, CUDNN_ATTR_REDUCTION_COMP_TYPE,
                                   CUDNN_TYPE_DATA_TYPE, 1, &dtype));
    }
    if (status.err == novaSuccess) {
      status = backendStatus(cudnnBackendFinalize(reduction));
    }
  }
  if (status.err == novaSuccess) {
    status = backendStatus(cudnnBackendCreateDescriptor(
        CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR, &op));
  }
  if (status.err == novaSuccess) {
    status = backendStatus(cudnnBackendSetAttribute(
        op, CUDNN_ATTR_OPERATION_REDUCTION_XDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR,
        1, static_cast<const void *>(&x)));
  }
  if (status.err == novaSuccess) {
    status = backendStatus(cudnnBackendSetAttribute(
        op, CUDNN_ATTR_OPERATION_REDUCTION_YDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR,
        1, static_cast<const void *>(&y)));
  }
  if (status.err == novaSuccess) {
    status = backendStatus(cudnnBackendSetAttribute(
        op, CUDNN_ATTR_OPERATION_REDUCTION_DESC, CUDNN_TYPE_BACKEND_DESCRIPTOR,
        1, static_cast<const void *>(&reduction)));
  }
  if (status.err == novaSuccess) {
    status = backendStatus(cudnnBackendFinalize(op));
  }
  if (status.err == novaSuccess) {
    status = backendStatus(cudnnBackendCreateDescriptor(
        CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR, &graph));
  }
  if (status.err == novaSuccess) {
    status = backendStatus(cudnnBackendSetAttribute(
        graph, CUDNN_ATTR_OPERATIONGRAPH_OPS, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1,
        static_cast<const void *>(&op)));
  }
  if (status.err == novaSuccess) {
#ifdef _GNUC_CLANG_
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
    status = backendStatus(cudnnBackendSetAttribute(
        graph, CUDNN_ATTR_OPERATIONGRAPH_HANDLE, CUDNN_TYPE_HANDLE, 1,
        static_cast<const void *>(&handle)));
#ifdef _GNUC_CLANG_
#pragma GCC diagnostic pop
#endif
  }
  if (status.err == novaSuccess) {
    status = backendStatus(cudnnBackendFinalize(graph));
  }
  if (status.err != novaSuccess) {
    cleanup();
    return status;
  }
  *xDesc = x;
  *yDesc = y;
  *reductionDesc = reduction;
  *opDesc = op;
  *graphDesc = graph;
  return ok();
}

/// @brief Build one Graph execution plan candidate for an engine index.
novaStatus_t buildEnginePlan(cudnnHandle_t handle,
                             cudnnBackendDescriptor_t graph,
                             int64_t engineIndex, int32_t deviceId,
                             void *stream, cudnnBackendDescriptor_t *engineOut,
                             cudnnBackendDescriptor_t *engineCfgOut,
                             cudnnBackendDescriptor_t *planOut,
                             device::DeviceWorkspace *workspace) {
  cudnnBackendDescriptor_t engine = nullptr;
  cudnnBackendDescriptor_t engineCfg = nullptr;
  cudnnBackendDescriptor_t plan = nullptr;
  auto cleanup = [&]() {
    if (plan != nullptr) {
      (void)cudnnBackendDestroyDescriptor(plan);
    }
    if (engineCfg != nullptr) {
      (void)cudnnBackendDestroyDescriptor(engineCfg);
    }
    if (engine != nullptr) {
      (void)cudnnBackendDestroyDescriptor(engine);
    }
  };

  novaStatus_t status = backendStatus(
      cudnnBackendCreateDescriptor(CUDNN_BACKEND_ENGINE_DESCRIPTOR, &engine));
  if (status.err == novaSuccess) {
    status = backendStatus(cudnnBackendSetAttribute(
        engine, CUDNN_ATTR_ENGINE_OPERATION_GRAPH,
        CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, static_cast<const void *>(&graph)));
  }
  if (status.err == novaSuccess) {
    status = backendStatus(
        cudnnBackendSetAttribute(engine, CUDNN_ATTR_ENGINE_GLOBAL_INDEX,
                                 CUDNN_TYPE_INT64, 1, &engineIndex));
  }
  if (status.err == novaSuccess) {
    status = backendStatus(cudnnBackendFinalize(engine));
  }
  if (status.err == novaSuccess) {
    status = backendStatus(cudnnBackendCreateDescriptor(
        CUDNN_BACKEND_ENGINECFG_DESCRIPTOR, &engineCfg));
  }
  if (status.err == novaSuccess) {
    status = backendStatus(cudnnBackendSetAttribute(
        engineCfg, CUDNN_ATTR_ENGINECFG_ENGINE, CUDNN_TYPE_BACKEND_DESCRIPTOR,
        1, static_cast<const void *>(&engine)));
  }
  if (status.err == novaSuccess) {
    status = backendStatus(cudnnBackendFinalize(engineCfg));
  }
  if (status.err == novaSuccess) {
    status = backendStatus(cudnnBackendCreateDescriptor(
        CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR, &plan));
  }
  if (status.err == novaSuccess) {
    status = backendStatus(
        cudnnBackendSetAttribute(plan, CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG,
                                 CUDNN_TYPE_BACKEND_DESCRIPTOR, 1,
                                 static_cast<const void *>(&engineCfg)));
  }
  if (status.err == novaSuccess) {
#ifdef _GNUC_CLANG_
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
    status = backendStatus(cudnnBackendSetAttribute(
        plan, CUDNN_ATTR_EXECUTION_PLAN_HANDLE, CUDNN_TYPE_HANDLE, 1,
        static_cast<const void *>(&handle)));
#ifdef _GNUC_CLANG_
#pragma GCC diagnostic pop
#endif
  }
  if (status.err == novaSuccess) {
    status = backendStatus(cudnnBackendFinalize(plan));
  }
  if (status.err != novaSuccess) {
    cleanup();
    return status;
  }

  int64_t workspaceSize = 0;
  int64_t retrieved = 0;
  status = backendStatus(cudnnBackendGetAttribute(
      plan, CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE, CUDNN_TYPE_INT64, 1,
      &retrieved, &workspaceSize));
  if (status.err != novaSuccess) {
    cleanup();
    return status;
  }
  status = workspace->reserve(static_cast<size_t>(workspaceSize),
                              deviceKind_t::DeviceCUDA, deviceId, stream);
  if (status.err != novaSuccess) {
    cleanup();
    return status;
  }
  *engineOut = engine;
  *engineCfgOut = engineCfg;
  *planOut = plan;
  return ok();
}

/// @brief Build candidate engines in policy order over all valid indices.
std::vector<int64_t> candidateEngines(int64_t engineCount,
                                      GraphEnginePolicy policy) {
  std::vector<int64_t> candidates;
  if (engineCount <= 0) {
    return candidates;
  }
  candidates.reserve(static_cast<size_t>(engineCount));
  auto add = [&](int64_t index) {
    if (index < 0 || index >= engineCount) {
      return;
    }
    for (const int64_t existing : candidates) {
      if (existing == index) {
        return;
      }
    }
    candidates.push_back(index);
  };
  if (policy == GraphEnginePolicy::EngineOneOnly) {
    if (engineCount > 1) {
      add(1);
    } else {
      add(0);
    }
    return candidates;
  }
  // Keep the preferred engines first, then cover every remaining valid
  // global index so an engine outside the usual set can still serve the
  // reduction.
  add(3);
  add(0);
  add(2);
  for (int64_t index = 0; index < engineCount; ++index) {
    add(index);
  }
  return candidates;
}

} // namespace

GraphPlan::~GraphPlan() { reset(); }

void GraphPlan::reset() noexcept {
  if (variantDesc_ != nullptr) {
    (void)cudnnBackendDestroyDescriptor(variantDesc_);
  }
  if (planDesc_ != nullptr) {
    (void)cudnnBackendDestroyDescriptor(planDesc_);
  }
  if (engineCfgDesc_ != nullptr) {
    (void)cudnnBackendDestroyDescriptor(engineCfgDesc_);
  }
  if (engineDesc_ != nullptr) {
    (void)cudnnBackendDestroyDescriptor(engineDesc_);
  }
  if (graphDesc_ != nullptr) {
    (void)cudnnBackendDestroyDescriptor(graphDesc_);
  }
  if (opDesc_ != nullptr) {
    (void)cudnnBackendDestroyDescriptor(opDesc_);
  }
  if (reductionDesc_ != nullptr) {
    (void)cudnnBackendDestroyDescriptor(reductionDesc_);
  }
  if (yDesc_ != nullptr) {
    (void)cudnnBackendDestroyDescriptor(yDesc_);
  }
  if (xDesc_ != nullptr) {
    (void)cudnnBackendDestroyDescriptor(xDesc_);
  }
  variantDesc_ = nullptr;
  planDesc_ = nullptr;
  engineCfgDesc_ = nullptr;
  engineDesc_ = nullptr;
  graphDesc_ = nullptr;
  opDesc_ = nullptr;
  reductionDesc_ = nullptr;
  yDesc_ = nullptr;
  xDesc_ = nullptr;
  variantSrc_ = nullptr;
  variantDst_ = nullptr;
  handle_ = nullptr;
  (void)workspace_.release();
}

novaStatus_t GraphPlan::create(cudnnHandle_t handle, const CudnnReduceKey &key,
                               int32_t deviceId, void *stream,
                               GraphEnginePolicy policy) {
  reset();
  const cudnnDataType_t dtype = *mapDtype(key.src_dtype);
  handle_ = handle;

  novaStatus_t status = buildGraphBase(key, handle, dtype, &xDesc_, &yDesc_,
                                       &reductionDesc_, &opDesc_, &graphDesc_);
  if (status.err != novaSuccess) {
    reset();
    return status;
  }

  int64_t engineCount = 0;
  int64_t retrieved = 0;
  status = backendStatus(cudnnBackendGetAttribute(
      graphDesc_, CUDNN_ATTR_OPERATIONGRAPH_ENGINE_GLOBAL_COUNT,
      CUDNN_TYPE_INT64, 1, &retrieved, &engineCount));
  if (status.err != novaSuccess) {
    reset();
    return status;
  }
  const std::vector<int64_t> candidates = candidateEngines(engineCount, policy);
  if (candidates.empty()) {
    reset();
    return error(novaStepDown, nullptr);
  }

  for (const int64_t candidate : candidates) {
    cudnnBackendDescriptor_t engine = nullptr;
    cudnnBackendDescriptor_t engineCfg = nullptr;
    cudnnBackendDescriptor_t plan = nullptr;
    status = buildEnginePlan(handle_, graphDesc_, candidate, deviceId, stream,
                             &engine, &engineCfg, &plan, &workspace_);
    if (status.err == novaSuccess) {
      engineDesc_ = engine;
      engineCfgDesc_ = engineCfg;
      planDesc_ = plan;
      return ok();
    }
    if (status.err != novaStepDown) {
      reset();
      return status;
    }
  }
  reset();
  return error(novaStepDown, nullptr);
}

novaStatus_t GraphPlan::execute(const void *src, void *dst) {
  if (variantDesc_ == nullptr || variantSrc_ != src || variantDst_ != dst) {
    if (variantDesc_ != nullptr) {
      (void)cudnnBackendDestroyDescriptor(variantDesc_);
      variantDesc_ = nullptr;
      variantSrc_ = nullptr;
      variantDst_ = nullptr;
    }
    cudnnBackendDescriptor_t variant = nullptr;
    novaStatus_t status = backendStatus(cudnnBackendCreateDescriptor(
        CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR, &variant));
    if (status.err != novaSuccess) {
      return status;
    }
    int64_t uids[2] = {1, 2};
    void *pointers[2] = {const_cast<void *>(src), dst};
    void *workspace = workspace_.data();
    status = mapStatus(
        cudnnBackendSetAttribute(variant, CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS,
                                 CUDNN_TYPE_INT64, 2, uids));
    if (status.err == novaSuccess) {
      status = mapStatus(cudnnBackendSetAttribute(
          variant, CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR,
          2, static_cast<const void *>(pointers)));
    }
    if (status.err == novaSuccess) {
      status = mapStatus(cudnnBackendSetAttribute(
          variant, CUDNN_ATTR_VARIANT_PACK_WORKSPACE, CUDNN_TYPE_VOID_PTR, 1,
          static_cast<const void *>(&workspace)));
    }
    if (status.err == novaSuccess) {
      status = backendStatus(cudnnBackendFinalize(variant));
    }
    if (status.err != novaSuccess) {
      (void)cudnnBackendDestroyDescriptor(variant);
      return status;
    }
    variantDesc_ = variant;
    variantSrc_ = src;
    variantDst_ = dst;
  }
  return mapStatus(cudnnBackendExecute(handle_, planDesc_, variantDesc_));
}

} // namespace ncore::cudnn

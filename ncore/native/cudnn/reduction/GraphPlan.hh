/**
 * @file GraphPlan.hh
 * @brief Cached cuDNN Graph reduction plan and variant pack.
 */

#pragma once

#include <cstdint>

#include <cudnn.h>

#include "../../device/DeviceWorkspace.hh"
#include <ncore/core/status.h>

#include "ReduceKey.hh"

namespace ncore::cudnn {

/// @brief Engine selection policy of one Graph plan.
enum class GraphEnginePolicy : uint8_t {
  PreferGeneric, ///< Prefer the generic fusion engine, falling back to others.
  EngineOneOnly, ///< Require engine one for non-dense full reductions.
};

/**
 * @class GraphPlan
 * @brief Owns the descriptors, engine, workspace, and variant pack of one plan.
 */
class GraphPlan {
public:
  GraphPlan() = default;
  ~GraphPlan();
  GraphPlan(const GraphPlan &) = delete;
  GraphPlan &operator=(const GraphPlan &) = delete;

  /**
   * @brief Finalize a Graph plan for one reduction key.
   *
   * @param[in] handle    Device cuDNN handle.
   * @param[in] key       Reduction geometry and dtypes.
   * @param[in] deviceId  Runtime device ordinal.
   * @param[in] stream    Device engine stream owning the workspace.
   * @param[in] policy    Engine selection policy.
   *
   * @return @ref novaSuccess, @ref novaStepDown when no selected engine
   *         serves the graph, or the mapped failure.
   */
  novaStatus_t create(cudnnHandle_t handle, const CudnnReduceKey &key,
                      int32_t deviceId, void *stream, GraphEnginePolicy policy);

  /**
   * @brief Enqueue one reduction through the cached plan.
   *
   * @param[in]  src  Source device pointer.
   * @param[out] dst  Destination device pointer.
   *
   * @return The mapped execution status.
   */
  novaStatus_t execute(const void *src, void *dst);

  /// @brief Destroy every owned descriptor and release the workspace.
  void reset() noexcept;

private:
  cudnnHandle_t handle_ = nullptr;
  cudnnBackendDescriptor_t xDesc_ = nullptr;
  cudnnBackendDescriptor_t yDesc_ = nullptr;
  cudnnBackendDescriptor_t reductionDesc_ = nullptr;
  cudnnBackendDescriptor_t opDesc_ = nullptr;
  cudnnBackendDescriptor_t graphDesc_ = nullptr;
  cudnnBackendDescriptor_t engineDesc_ = nullptr;
  cudnnBackendDescriptor_t engineCfgDesc_ = nullptr;
  cudnnBackendDescriptor_t planDesc_ = nullptr;
  cudnnBackendDescriptor_t variantDesc_ = nullptr;
  const void *variantSrc_ = nullptr;
  void *variantDst_ = nullptr;
  device::DeviceWorkspace workspace_{};
};

} // namespace ncore::cudnn

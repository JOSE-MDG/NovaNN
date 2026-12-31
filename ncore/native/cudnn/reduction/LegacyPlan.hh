/**
 * @file LegacyPlan.hh
 * @brief Cached cuDNN Legacy reduction descriptors and workspace.
 */

#pragma once

#include <ncore/headeronly/macros.h>

#ifdef _GNUC_CLANG_
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif

#include <cstdint>

#include <cudnn.h>

#include <ncore/core/status.h>

#include "../../device/DeviceWorkspace.hh"
#include "ReduceKey.hh"

namespace ncore::cudnn {

/**
 * @class LegacyPlan
 * @brief Owns the descriptors and workspace of one Legacy reduction.
 */
class LegacyPlan {
public:
  LegacyPlan() = default;
  ~LegacyPlan();
  LegacyPlan(const LegacyPlan &) = delete;
  LegacyPlan &operator=(const LegacyPlan &) = delete;

  /**
   * @brief Build the descriptors and reserve the workspace.
   *
   * @param[in] handle    Device cuDNN handle.
   * @param[in] key       Reduction geometry and dtypes.
   * @param[in] deviceId  Runtime device ordinal.
   * @param[in] stream    Device engine stream owning the workspace.
   *
   * @return @ref novaSuccess, @ref novaStepDown when Legacy cannot serve
   *         the problem, or the mapped failure.
   */
  novaStatus_t create(cudnnHandle_t handle, const CudnnReduceKey &key,
                      int32_t deviceId, void *stream);

  /**
   * @brief Enqueue one reduction through the cached descriptors.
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
  cudnnTensorDescriptor_t aDesc_ = nullptr;
  cudnnTensorDescriptor_t cDesc_ = nullptr;
  cudnnReduceTensorDescriptor_t reduceDesc_ = nullptr;
  cudnnDataType_t computeType_ = CUDNN_DATA_FLOAT;
  device::DeviceWorkspace workspace_{};
};

} // namespace ncore::cudnn

#if _GNUC_CLANG_
#pragma GCC diagnostic pop
#endif

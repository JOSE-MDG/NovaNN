/**
 * @file Dtypes.hh
 * @brief Translation of Nova dtypes into cuDNN dtypes.
 */

#pragma once

#include <cstddef>
#include <optional>

#include <cudnn.h>

#include <ncore/core/dtype.h>

namespace ncore::cudnn {

/// @brief Map a Nova dtype tag to the cuDNN data type.
inline std::optional<cudnnDataType_t> mapDtype(DTypeTag tag) noexcept {
  switch (tag) {
  case Float32:
    return CUDNN_DATA_FLOAT;
  case Float64:
    return CUDNN_DATA_DOUBLE;
  default:
    return std::nullopt;
  }
}

/// @brief Byte alignment guaranteed for a mapped cuDNN dtype.
inline size_t dtypeAlignment(cudnnDataType_t dtype) noexcept {
  return dtype == CUDNN_DATA_DOUBLE ? 8U : 4U;
}

} // namespace ncore::cudnn

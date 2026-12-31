/**
 * @file Dtypes.hh
 * @brief Translation of Nova dtypes into MIOpen dtypes.
 */

#pragma once

#include <optional>

#include <miopen/miopen.h>

#include <ncore/core/dtype.h>

namespace ncore::miopen {

/// @brief Map a Nova dtype tag to the MIOpen data type.
inline std::optional<miopenDataType_t> mapDtype(DTypeTag tag) noexcept {
  switch (tag) {
  case Float32:
    return miopenFloat;
  case Float64:
    return miopenDouble;
  case Float16:
    return miopenHalf;
  case Signed8:
    return miopenInt8;
  case Signed32:
    return miopenInt32;
  default:
    return std::nullopt;
  }
}

} // namespace ncore::miopen

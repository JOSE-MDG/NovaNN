/**
 * @file Policy.hh
 * @brief Structural target selection for cuDNN reductions.
 */

#pragma once

#include <cstdint>

#include "ReduceKey.hh"

namespace ncore::cudnn {

/// @brief Preferred cuDNN API for one reduction problem.
enum class CudnnTarget : uint8_t { StepDown, Legacy, Graph };

/// @brief Target plus the Graph engine restriction of a problem.
struct CudnnDecision {
  CudnnTarget target = CudnnTarget::StepDown;
  bool graphOnlyEngineOne = false;
};

/// @brief Apply the structural cuDNN reduction policy to one key.
inline CudnnDecision chooseTarget(const CudnnReduceKey &key) noexcept {
  if (!keyStridesPositive(key)) {
    return {};
  }
  const size_t outNumel = keyOutNumel(key);
  if (outNumel == 1U) {
    if (!keySourceDense(key)) {
      return {
          .target = CudnnTarget::Graph,
          .graphOnlyEngineOne = true,
      };
    }
    return {
        .target = CudnnTarget::Legacy,
        .graphOnlyEngineOne = false,
    };
  }
  return {
      .target = CudnnTarget::Graph,
      .graphOnlyEngineOne = false,
  };
}

} // namespace ncore::cudnn

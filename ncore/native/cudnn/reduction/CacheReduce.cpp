/**
 * @file CacheReduce.cpp
 * @brief Shared per-device reduction cache for the cuDNN rung.
 */

#include <cstdint>

#include <ncore/core/status.h>

#include "../../device/DeviceObjectCache.hh"
#include "../DeviceState.hh"
#include "../Errors.hh"
#include "CacheReduce.hh"
#include "GraphPlan.hh"
#include "LegacyPlan.hh"
#include "Policy.hh"

namespace ncore::cudnn {

namespace {

/// @brief Selected API of one cached reduction plan.
enum class CudnnApi : uint8_t { Unsupported, Legacy, Graph };

/// @brief Cached plan bundle stored in the device object cache.
struct CudnnReducePlan {
  CudnnApi api = CudnnApi::Unsupported;
  LegacyPlan legacy{};
  GraphPlan graph{};
};

/// @brief Cache capacity per device, matching the CPU caches.
constexpr size_t kCacheCapacity = 1024U;

using ReduceCache = device::DeviceObjectCache<CudnnDeviceState, CudnnReducePlan,
                                              kCacheCapacity>;

/// @brief Process-lifetime cache intentionally kept alive past static teardown.
ReduceCache *reduceCache() {
  static ReduceCache *cache = new ReduceCache();
  return cache;
}

/// @brief Try building the Legacy plan for one key.
novaStatus_t tryLegacy(CudnnDeviceState &state, const CudnnReduceKey &key,
                       CudnnReducePlan &plan) {
  const novaStatus_t status =
      plan.legacy.create(state.handle, key, state.deviceId, state.stream);
  if (status.err == novaSuccess) {
    plan.api = CudnnApi::Legacy;
  } else if (status.err != novaStepDown) {
    return status;
  }
  return okStatus();
}

/// @brief Try building the Graph plan for one key.
novaStatus_t tryGraph(CudnnDeviceState &state, const CudnnReduceKey &key,
                      GraphEnginePolicy policy, CudnnReducePlan &plan) {
  const novaStatus_t status = plan.graph.create(
      state.handle, key, state.deviceId, state.stream, policy);
  if (status.err == novaSuccess) {
    plan.api = CudnnApi::Graph;
  } else if (status.err != novaStepDown) {
    return status;
  }
  return okStatus();
}

/// @brief Apply the structural policy and build the selected vendor plan.
novaStatus_t buildPlan(CudnnDeviceState &state, const CudnnReduceKey &key,
                       CudnnReducePlan &plan) {
  const CudnnDecision decision = chooseTarget(key);
  if (decision.target == CudnnTarget::StepDown) {
    return okStatus();
  }
  if (decision.target == CudnnTarget::Legacy) {
    novaStatus_t status = tryLegacy(state, key, plan);
    if (status.err != novaSuccess || plan.api == CudnnApi::Legacy) {
      return status;
    }
    return tryGraph(state, key, GraphEnginePolicy::PreferGeneric, plan);
  }

  if (decision.graphOnlyEngineOne) {
    novaStatus_t status =
        tryGraph(state, key, GraphEnginePolicy::EngineOneOnly, plan);
    if (status.err != novaSuccess || plan.api == CudnnApi::Graph) {
      return status;
    }
    status = tryLegacy(state, key, plan);
    if (status.err != novaSuccess || plan.api == CudnnApi::Legacy) {
      return status;
    }
    return okStatus();
  }
  return tryGraph(state, key, GraphEnginePolicy::PreferGeneric, plan);
}

} // namespace

novaStatus_t executeCudnnReduce(const CudnnReduceKey &key, const void *src,
                                void *dst, int32_t deviceId) {
  auto create = [&key](CudnnDeviceState &state,
                       CudnnReducePlan &plan) -> novaStatus_t {
    return buildPlan(state, key, plan);
  };
  auto use = [src, dst](CudnnDeviceState &state,
                        CudnnReducePlan &plan) -> novaStatus_t {
    (void)state;
    if (plan.api == CudnnApi::Legacy) {
      return plan.legacy.execute(src, dst);
    }
    if (plan.api == CudnnApi::Graph) {
      return plan.graph.execute(src, dst);
    }
    return stepDownStatus();
  };
  return reduceCache()->withEntry(deviceId, &key, sizeof(key), create, use);
}

novaStatus_t drainCudnnReduceCache(int32_t deviceId) {
  return reduceCache()->drain(deviceId);
}

} // namespace ncore::cudnn

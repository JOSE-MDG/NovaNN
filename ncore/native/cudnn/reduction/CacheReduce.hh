/**
 * @file CacheReduce.hh
 * @brief Shared per-device reduction cache for the cuDNN rung.
 */

#pragma once

#include <cstdint>

#include <ncore/core/status.h>

#include "ReduceKey.hh"

namespace ncore::cudnn {

/**
 * @brief Execute one reduction through the cached cuDNN plan.
 *
 * @param[in]  key       Canonical geometry and effective dtypes.
 * @param[in]  src       Source device pointer, offset applied.
 * @param[out] dst       Destination device pointer, offset applied.
 * @param[in]  deviceId  Runtime device ordinal.
 *
 * @return @ref novaSuccess, @ref novaStepDown for unsupported problems,
 *         or the mapped vendor failure.
 */
novaStatus_t executeCudnnReduce(const CudnnReduceKey &key, const void *src,
                                void *dst, int32_t deviceId);

/**
 * @brief Quiesce the device stream and release all cached plans.
 *
 * @param[in] deviceId  Runtime device ordinal.
 *
 * @return The drain status.
 */
novaStatus_t drainCudnnReduceCache(int32_t deviceId);

} // namespace ncore::cudnn

/**
 * @file CacheReduce.hh
 * @brief Shared per-device reduction cache for the MIOpen rung.
 */

#pragma once

#include <cstdint>

#include <ncore/core/status.h>

#include "ReduceKey.hh"

namespace ncore::miopen {

/**
 * @brief Execute one reduction through the cached MIOpen plan.
 *
 * @param[in]  key       Canonical geometry and effective dtypes.
 * @param[in]  src       Source device pointer, offset applied.
 * @param[out] dst       Destination device pointer, offset applied.
 * @param[in]  deviceId  Runtime device ordinal.
 *
 * @return @ref novaSuccess, @ref novaStepDown for unsupported problems,
 *         or the mapped vendor failure.
 */
novaStatus_t executeMiopenReduce(const MiopenReduceKey &key, const void *src,
                                 void *dst, int32_t deviceId);

/**
 * @brief Quiesce the device stream and release all cached plans.
 *
 * @param[in] deviceId  Runtime device ordinal.
 *
 * @return The drain status.
 */
novaStatus_t drainMiopenReduceCache(int32_t deviceId);

} // namespace ncore::miopen

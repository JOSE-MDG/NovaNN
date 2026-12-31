/**
 * @file cache.h
 * @brief C bridge for the shared MIOpen reduction cache.
 */

#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Quiesce the device stream and release every MIOpen cache entry.
 *
 * @param[in] device_id  Runtime device ordinal.
 */
void miopen_cache_drain(int32_t device_id);

#ifdef __cplusplus
}
#endif

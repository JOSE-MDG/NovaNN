/**
 * @file Cache.cpp
 * @brief C bridge for the shared MIOpen reduction cache.
 */

#include <cstdint>

#include <ncore/native/miopen/cache.h>

#include "reduction/CacheReduce.hh"

extern "C" void miopen_cache_drain(int32_t device_id) {
  (void)ncore::miopen::drainMiopenReduceCache(device_id);
}

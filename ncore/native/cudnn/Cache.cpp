/**
 * @file Cache.cpp
 * @brief C bridge for the shared cuDNN reduction cache.
 */

#include <cstdint>

#include <ncore/native/cudnn/cache.h>

#include "reduction/CacheReduce.hh"

extern "C" void cudnn_cache_drain(int32_t device_id) {
  (void)ncore::cudnn::drainCudnnReduceCache(device_id);
}

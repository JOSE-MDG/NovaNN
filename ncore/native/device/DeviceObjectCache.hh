/**
 * @file DeviceObjectCache.hh
 * @brief Generic shared per-device object cache for GPU vendor leaves.
 *
 * @details
 * One table per device is protected by that device's mutex. Entries hold
 * opaque byte keys and RAII values; eviction and drain quiesce the device
 * engine stream before destroying entries. The creator and user callbacks
 * run under the device lock so a cached handle, plan, and workspace cannot
 * be evicted while a call is using them.
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>

#include <ncore/core/status.h>
#include <ncore/headeronly/macros.h>
#include <ncore/memory/ffi.hpp>

namespace ncore::device {

/// @brief Quiescer that drains the device engine stream.
struct DeviceStreamQuiescer {
  novaStatus_t operator()(int32_t deviceId) const {
    return deviceEngineStreamDrain(deviceId);
  }
};

/**
 * @class DeviceObjectCache
 * @brief Fixed-capacity LRU cache shared by all threads per device.
 *
 * @tparam DeviceState  Per-device state exposing @c init(int32_t) and
 *                      @c fini().
 * @tparam Value        Default-constructible RAII entry payload.
 * @tparam Capacity     Maximum entries per device.
 * @tparam Quiescer     Stream quiescer invoked before destruction.
 */
template <typename DeviceState, typename Value, size_t Capacity,
          typename Quiescer = DeviceStreamQuiescer>
class DeviceObjectCache {
public:
  DeviceObjectCache() {
    for (Slot &slot : slots_) {
      slot.buckets.fill(nullptr);
      slot.entries.fill(nullptr);
    }
  }

  DeviceObjectCache(const DeviceObjectCache &) = delete;
  DeviceObjectCache &operator=(const DeviceObjectCache &) = delete;

  ~DeviceObjectCache() {
    for (Slot &slot : slots_) {
      clearEntries(slot);
      if (slot.ready) {
        slot.device.fini();
        slot.ready = false;
      }
    }
  }

  /**
   * @brief Run @p use over the cached value, creating it on a miss.
   *
   * @tparam Create  Callable @c novaStatus_t(DeviceState&, Value&).
   * @tparam Use     Callable @c novaStatus_t(DeviceState&, Value&).
   */
  template <typename Create, typename Use>
  novaStatus_t withEntry(int32_t deviceId, const void *key, size_t keySize,
                         Create &&create, Use &&use) {
    if (deviceId < 0 || static_cast<size_t>(deviceId) >= slots_.size()) {
      return {
          .err = novaInvalidDeviceId,
          .message = nova_get_error_msg(novaInvalidDeviceId, nullptr),
      };
    }
    if (key == nullptr || keySize == 0U) {
      return {
          .err = novaInvalidValue,
          .message = nova_get_error_msg(novaInvalidValue, nullptr),
      };
    }
    Slot &slot = slots_[static_cast<size_t>(deviceId)];
    std::scoped_lock lock(slot.mutex);
    if (!slot.ready) {
      const novaStatus_t initialized = slot.device.init(deviceId);
      if (initialized.err != novaSuccess) {
        return initialized;
      }
      slot.ready = true;
    }

    Entry *entry = find(slot, key, keySize);
    if (entry != nullptr) {
      entry->lastUse = nextTick(slot);
      return use(slot.device, *entry->value);
    }

    if (slot.count == Capacity) {
      const novaStatus_t quiesced = Quiescer{}(deviceId);
      if (quiesced.err != novaSuccess) {
        return quiesced;
      }
      evictLru(slot);
    }

    auto value = std::unique_ptr<Value>(new (std::nothrow) Value());
    if (!value) {
      return outOfMemory();
    }
    const novaStatus_t created = create(slot.device, *value);
    if (created.err != novaSuccess) {
      return created;
    }

    Entry *createdEntry = allocateEntry(key, keySize, std::move(value));
    if (createdEntry == nullptr) {
      return outOfMemory();
    }
    insertEntry(slot, createdEntry);
    createdEntry->lastUse = nextTick(slot);
    return use(slot.device, *createdEntry->value);
  }

  /**
   * @brief Quiesce the device stream and destroy every cached entry.
   *
   * @return Quiesce status; failure leaves entries and state intact.
   */
  novaStatus_t drain(int32_t deviceId) {
    if (deviceId < 0 || static_cast<size_t>(deviceId) >= slots_.size()) {
      return {
          .err = novaInvalidDeviceId,
          .message = nova_get_error_msg(novaInvalidDeviceId, nullptr),
      };
    }
    Slot &slot = slots_[static_cast<size_t>(deviceId)];
    std::scoped_lock lock(slot.mutex);
    const novaStatus_t quiesced = Quiescer{}(deviceId);
    if (quiesced.err != novaSuccess) {
      return quiesced;
    }
    clearEntries(slot);
    if (slot.ready) {
      slot.device.fini();
      slot.ready = false;
    }
    return {
        .err = novaSuccess,
        .message = nova_get_error_msg(novaSuccess, nullptr),
    };
  }

private:
  struct Entry {
    unsigned char *key = nullptr;
    size_t keySize = 0U;
    std::unique_ptr<Value> value;
    Entry *bucketNext = nullptr;
    uint64_t lastUse = 0U;
  };

  struct Slot {
    std::mutex mutex;
    DeviceState device{};
    bool ready = false;
    std::array<Entry *, Capacity> entries{};
    std::array<Entry *, Capacity> buckets{};
    size_t count = 0U;
    uint64_t tick = 0U;
  };

  static novaStatus_t outOfMemory() {
    return {
        .err = novaOutOfMemory,
        .message = nova_get_error_msg(novaOutOfMemory, nullptr),
    };
  }

  static uint64_t hashKey(const unsigned char *bytes, size_t size) {
    uint64_t hash = 14695981039346656037ULL;
    for (size_t i = 0U; i < size; ++i) {
      hash ^= static_cast<uint64_t>(bytes[i]);
      hash *= 1099511628211ULL;
    }
    return hash;
  }

  static uint64_t nextTick(Slot &slot) {
    ++slot.tick;
    if (slot.tick == 0U) {
      // Keep zero as the unused stamp; wrap forward.
      slot.tick = 1U;
    }
    return slot.tick;
  }

  static Entry *allocateEntry(const void *key, size_t keySize,
                              std::unique_ptr<Value> value) {
    Entry *entry = new (std::nothrow) Entry();
    if (entry == nullptr) {
      return nullptr;
    }
    entry->key = static_cast<unsigned char *>(std::malloc(keySize));
    if (entry->key == nullptr) {
      delete entry;
      return nullptr;
    }
    std::memcpy(entry->key, key, keySize);
    entry->keySize = keySize;
    entry->value = std::move(value);
    return entry;
  }

  static void destroyEntry(Entry *entry) {
    if (entry == nullptr) {
      return;
    }
    entry->value.reset();
    std::free(entry->key);
    delete entry;
  }

  static Entry *find(Slot &slot, const void *key, size_t keySize) {
    const auto *bytes = static_cast<const unsigned char *>(key);
    const size_t bucket = hashKey(bytes, keySize) % Capacity;
    for (Entry *entry = slot.buckets[bucket]; entry != nullptr;
         entry = entry->bucketNext) {
      if (entry->keySize == keySize &&
          std::memcmp(entry->key, key, keySize) == 0) {
        return entry;
      }
    }
    return nullptr;
  }

  static void unlink(Slot &slot, Entry *entry) {
    const size_t bucket = hashKey(entry->key, entry->keySize) % Capacity;
    Entry **link = &slot.buckets[bucket];
    while (*link != nullptr && *link != entry) {
      link = &(*link)->bucketNext;
    }
    if (*link == entry) {
      *link = entry->bucketNext;
    }
  }

  static void insertEntry(Slot &slot, Entry *entry) {
    const size_t bucket = hashKey(entry->key, entry->keySize) % Capacity;
    entry->bucketNext = slot.buckets[bucket];
    slot.buckets[bucket] = entry;
    for (size_t i = 0U; i < Capacity; ++i) {
      if (slot.entries[i] == nullptr) {
        slot.entries[i] = entry;
        break;
      }
    }
    ++slot.count;
  }

  static void clearEntries(Slot &slot) {
    for (size_t i = 0U; i < Capacity; ++i) {
      if (slot.entries[i] != nullptr) {
        destroyEntry(slot.entries[i]);
        slot.entries[i] = nullptr;
      }
      slot.buckets[i] = nullptr;
    }
    slot.count = 0U;
  }

  static void evictLru(Slot &slot) {
    Entry *victim = nullptr;
    size_t victimIndex = 0U;
    uint64_t oldest = UINT64_MAX;
    for (size_t i = 0U; i < Capacity; ++i) {
      Entry *entry = slot.entries[i];
      if (entry != nullptr && entry->lastUse < oldest) {
        oldest = entry->lastUse;
        victim = entry;
        victimIndex = i;
      }
    }
    if (victim == nullptr) {
      return;
    }
    unlink(slot, victim);
    destroyEntry(victim);
    slot.entries[victimIndex] = nullptr;
    --slot.count;
  }

  std::array<Slot, NCORE_COMPILE_TIME_MAX_GPUS> slots_{};
};

} // namespace ncore::device

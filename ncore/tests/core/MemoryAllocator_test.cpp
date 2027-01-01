/**
 * @file MemoryAllocator_test.cpp
 * @brief Unit tests for the memory allocator (reserve/release/resize).
 *
 * Device and pinned-host tests require a GPU backend because both paths
 * allocate through the GPU backend.
 */

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <unordered_set>

#include <gtest/gtest.h>

#include <ncore/core/alloc.h>
#include <ncore/core/device.h>
#include <ncore/core/status.h>
#include <ncore/core/storage.h>

#include <tests/common/Gpu.hpp>
#include <tests/common/Pool.hpp>
#include <tests/common/Status.hpp>

namespace {

using tests::common::expectError;
using tests::common::expectOk;
using tests::common::messageOf;

/// @brief Tracks live handle IDs across threads.
class HandleTracker {
public:
  bool acquire(uint64_t id) {
    std::scoped_lock lock(mtx_);
    return live_ids_.insert(id).second;
  }

  void release(uint64_t id) {
    std::scoped_lock lock(mtx_);
    live_ids_.erase(id);
  }

private:
  std::mutex mtx_;
  std::unordered_set<uint64_t> live_ids_;
};

/// @brief Returns a pseudo-random buffer size in [@p from, @p to].
size_t getRandomBufferSize(size_t from = 2, size_t to = 2048) {
  static thread_local std::mt19937 gen(std::random_device{}());
  std::uniform_int_distribution<size_t> distrib(from, to);
  return distrib(gen);
}

/// @brief Runs the shared concurrent reserve/release stress loop.
void runAllocFreeStress(const char *device, size_t align, bool pinMemory,
                        bool expectDeviceMemory, bool expectPinnedMemory) {
  const unsigned int hardwareThreads = std::thread::hardware_concurrency();
  const unsigned int nthreads = hardwareThreads > 0 ? hardwareThreads : 1U;
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(15);

  HandleTracker tracker;
  std::atomic<size_t> failures{0};

  {
    tests::pool::ThreadPool pool(nthreads);
    for (unsigned int worker = 0; worker < nthreads; ++worker) {
      pool.enqueue([&tracker, &failures, device, deadline, align, pinMemory,
                    expectDeviceMemory, expectPinnedMemory] -> void {
        while (std::chrono::steady_clock::now() < deadline) {
          novaStatus_t st{};
          const size_t bytes = getRandomBufferSize();
          auto handle =
              reserve(bytes, bytes, device, -1, pinMemory, align, &st);
          if (st.err != novaSuccess) {
            ADD_FAILURE() << "reserve() failed: " << messageOf(st);
            failures.fetch_add(1);
            return;
          }
          if (!is_valid_handle(&handle)) {
            ADD_FAILURE() << "reserve() returned an invalid handle";
            failures.fetch_add(1);
            return;
          }
          if (is_device_memory_handle(&handle) != expectDeviceMemory ||
              is_pinned_handle(&handle) != expectPinnedMemory) {
            ADD_FAILURE() << "Handle memory flags do not match the request";
            failures.fetch_add(1);
          }
          if (!tracker.acquire(handle.id)) {
            ADD_FAILURE() << "Handle id " << handle.id
                          << " already live in another thread";
            failures.fetch_add(1);
            (void)release(&handle, &st);
            return;
          }

          std::this_thread::yield();

          const bool freed = release(&handle, &st);
          tracker.release(handle.id);
          if (!freed || st.err != novaSuccess) {
            ADD_FAILURE() << "release() failed: " << messageOf(st);
            failures.fetch_add(1);
            return;
          }
          if (is_valid_handle(&handle)) {
            ADD_FAILURE() << "Handle remained valid after release()";
            failures.fetch_add(1);
          }
        }
      });
    }
  }

  EXPECT_EQ(failures.load(), 0U);
}

} // namespace

/// @brief Allocates, fills, and releases a host buffer.
TEST(MemoryAllocator, HostAllocationAndDeallocation) {
  const size_t bytes = 512;
  const char *device = "cpu";
  const size_t align = 64;
  novaStatus_t st{};
  auto handle = reserve(bytes, bytes, device, -1, false, align, &st);

  expectOk(st, "host reserve");
  ASSERT_TRUE(is_valid_handle(&handle));

  float *ptr = static_cast<float *>(get_data_from(&handle));
  ASSERT_NE(ptr, nullptr);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(ptr) % align, size_t{0})
      << "pointer alignment differs from " << align;

  for (size_t idx = 0; idx < (bytes / sizeof(float)); ++idx) {
    ptr[idx] = 1.0e-3F;
  }

  EXPECT_TRUE(release(&handle, &st));
  expectOk(st, "host release");
  EXPECT_FALSE(is_valid_handle(&handle));
}

#if defined(NOVA_HAS_CUDA) || defined(NOVA_HAS_HIP)
/// @brief Allocates and releases a device buffer.
TEST(MemoryAllocator, DeviceAllocationAndDeallocation) {
  NOVA_TEST_REQUIRE_GPU();
  const size_t bytes = 512;
  const char *device = "device";
  const size_t align = 512;
  novaStatus_t st{};

  auto handle = reserve(bytes, bytes, device, -1, false, align, &st);

  expectOk(st, "device reserve");
  ASSERT_TRUE(is_valid_handle(&handle));
  EXPECT_TRUE(is_device_memory_handle(&handle));
  ASSERT_NE(get_data_from(&handle), nullptr);

  EXPECT_TRUE(release(&handle, &st));
  expectOk(st, "device release");
  EXPECT_FALSE(is_valid_handle(&handle));
}

/// @brief Allocates and releases pinned (page-locked) host memory.
TEST(MemoryAllocator, PinnedHostAllocationAndDeallocation) {
  NOVA_TEST_REQUIRE_GPU();

  const size_t bytes = 512;
  const char *device = "cpu";
  const size_t align = 4096;
  novaStatus_t st{};
  auto handle = reserve(bytes, bytes, device, -1, true, align, &st);

  expectOk(st, "pinned reserve");
  ASSERT_TRUE(is_valid_handle(&handle));
  EXPECT_TRUE(is_pinned_handle(&handle));

  float *ptr = reinterpret_cast<float *>(get_data_from(&handle));
  ASSERT_NE(ptr, nullptr);

  for (size_t idx = 0; idx < (bytes / sizeof(float)); ++idx) {
    ptr[idx] = 1.0e-3F;
  }

  EXPECT_TRUE(release(&handle, &st));
  expectOk(st, "pinned release");
  EXPECT_FALSE(is_valid_handle(&handle));
}
#endif // NOVA_HAS_CUDA || NOVA_HAS_HIP

/// @brief Rejects a zero-size reservation.
TEST(MemoryAllocator, InvalidReservedBytes) {
  const size_t bytes = 0;
  novaStatus_t st{};

  auto handle = reserve(bytes, bytes, "cpu", -1, false, 64, &st);

  expectError(st, novaInvalidValue, "zero reserve");
  EXPECT_FALSE(is_valid_handle(&handle));
}

/// @brief Rejects a zero-size resize and preserves the cached size.
TEST(MemoryAllocator, InvalidResizedBytes) {
  const size_t bytes = 256;
  const size_t newBytes = 0;
  novaStatus_t st{};

  auto handle = reserve(bytes, bytes, "cpu", -1, false, 64, &st);
  expectOk(st, "reserve");
  EXPECT_TRUE(is_valid_handle(&handle));

  st = resize(&handle, newBytes);
  expectError(st, novaInvalidValue, "zero resize");
  ASSERT_TRUE(is_valid_handle(&handle));
  EXPECT_EQ(handle.requested_bytes, bytes);

  EXPECT_TRUE(release(&handle, &st));
  expectOk(st, "release");
}

/// @brief Resizes a host buffer and updates the cached request.
TEST(MemoryAllocator, HostBufferResizing) {
  const size_t bytes = 512;
  const size_t newBytes = 1024;
  const char *device = "cpu";
  const size_t align = 64;
  novaStatus_t st{};

  auto handle = reserve(bytes, bytes, device, -1, false, align, &st);
  expectOk(st, "reserve");
  ASSERT_TRUE(is_valid_handle(&handle));
  EXPECT_EQ(handle.requested_bytes, bytes);

  st = resize(&handle, newBytes);
  expectOk(st, "resize");
  EXPECT_EQ(handle.requested_bytes, newBytes);

  EXPECT_TRUE(release(&handle, &st));
  expectOk(st, "release");
}

#if defined(NOVA_HAS_CUDA) || defined(NOVA_HAS_HIP)
/// @brief Resizes a device buffer and keeps its device-memory flag.
TEST(MemoryAllocator, DeviceBufferResizing) {
  NOVA_TEST_REQUIRE_GPU();
  const size_t bytes = 512;
  const size_t newBytes = 1024;
  const char *device = "device";
  const size_t align = 512;
  novaStatus_t st{};

  auto handle = reserve(bytes, bytes, device, -1, false, align, &st);
  expectOk(st, "reserve");
  ASSERT_TRUE(is_valid_handle(&handle));
  EXPECT_TRUE(is_device_memory_handle(&handle));
  EXPECT_EQ(handle.requested_bytes, bytes);

  st = resize(&handle, newBytes);
  expectOk(st, "resize");
  EXPECT_EQ(handle.requested_bytes, newBytes);

  EXPECT_TRUE(release(&handle, &st));
  expectOk(st, "release");
}
#endif // NOVA_HAS_CUDA || NOVA_HAS_HIP

/// @brief Rejects an allocation whose size overflows the layout limit.
TEST(MemoryAllocator, HostAllocationLimit) {
  const size_t bytes = SIZE_MAX;
  const char *device = "cpu";
  const size_t align = 64;
  novaStatus_t st{};

  auto handle = reserve(bytes, bytes, device, -1, false, align, &st);
  expectError(st, novaInvalidMemoryLayout, "oversized host reserve");
  EXPECT_FALSE(is_valid_handle(&handle));
}

#if defined(NOVA_HAS_CUDA) || defined(NOVA_HAS_HIP)
/// @brief Rejects an oversized device allocation without leaking a handle.
TEST(MemoryAllocator, DeviceAllocationLimit) {
  NOVA_TEST_REQUIRE_GPU();
  const size_t bytes = SIZE_MAX;
  const char *device = "device";
  const size_t align = 512;
  novaStatus_t st{};

  auto handle = reserve(bytes, bytes, device, -1, false, align, &st);
  expectError(st, novaOutOfMemory, "oversized device reserve");
  EXPECT_FALSE(is_valid_handle(&handle));
}
#endif // NOVA_HAS_CUDA || NOVA_HAS_HIP

/// @brief Tracks refcount through retain and rejects a third release.
TEST(MemoryAllocator, DoubleFree) {
  const size_t bytes = 512;
  const char *device = "cpu";
  const size_t align = 64;
  novaStatus_t st{};

  auto handle = reserve(bytes, bytes, device, -1, false, align, &st);
  expectOk(st, "reserve");
  ASSERT_TRUE(is_valid_handle(&handle));

  st = retain(&handle);
  expectOk(st, "retain");

  EXPECT_FALSE(release(&handle, &st));
  expectOk(st, "first release");
  EXPECT_TRUE(is_valid_handle(&handle));

  EXPECT_TRUE(release(&handle, &st));
  expectOk(st, "second release");
  EXPECT_FALSE(is_valid_handle(&handle));

  EXPECT_FALSE(release(&handle, &st));
  expectError(st, novaInvalidHandle, "third release");
}

/// @brief Earlier Rust error messages stay valid after later failures.
TEST(MemoryAllocator, ErrorMessagesRemainValidAcrossFailures) {
  novaStatus_t st{};
  RustHandle handle = reserve(256, 256, "cpu", -1, false, 64, &st);
  expectOk(st, "reserve");
  ASSERT_TRUE(is_valid_handle(&handle));
  EXPECT_TRUE(release(&handle, &st));
  expectOk(st, "release");

  novaStatus_t first{};
  EXPECT_FALSE(release(&handle, &first));
  expectError(first, novaInvalidHandle, "first failed release");
  ASSERT_NE(first.message, nullptr);
  const std::string saved(first.message);

  for (int i = 0; i < 8; ++i) {
    novaStatus_t later{};
    EXPECT_FALSE(release(&handle, &later));
    expectError(later, novaInvalidHandle, "later failed release");
  }
  EXPECT_STREQ(first.message, saved.c_str());
}

/// @brief Stress-tests concurrent host reservations and releases.
TEST(MemoryAllocator, ConcurrentRandomHostAllocFree) {
  runAllocFreeStress("cpu", 64, false, false, false);
}

#if defined(NOVA_HAS_CUDA) || defined(NOVA_HAS_HIP)
/// @brief Stress-tests concurrent device reservations and releases.
TEST(MemoryAllocator, ConcurrentRandomDeviceAllocFree) {
#if defined(NOVA_HAS_HIP) && defined(__clang__) && defined(__has_feature)
#if __has_feature(address_sanitizer)
  // HIP+ASan runtime teardown races libhsa after the stress storm.
  GTEST_SKIP() << "HIP+ASan: sanitizer runtime crashes racing libhsa "
                  "teardown on this stress pattern";
#endif
#endif

  NOVA_TEST_REQUIRE_GPU();
  runAllocFreeStress("device", 512, false, true, false);
}

/// @brief Stress-tests concurrent pinned-host reservations and releases.
TEST(MemoryAllocator, ConcurrentRandomPinnedHostAllocFree) {
  NOVA_TEST_REQUIRE_GPU();
  runAllocFreeStress("cpu", 4096, true, true, true);
}
#endif // NOVA_HAS_CUDA || NOVA_HAS_HIP

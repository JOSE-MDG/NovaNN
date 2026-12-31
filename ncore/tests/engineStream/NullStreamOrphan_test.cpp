/**
 * @file NullStreamOrphan_test.cpp
 * @brief Runtime null-stream orphan behavior under host delays.
 *
 * These gates call the runtime directly, not the pool layer. The two
 * backends differ: CUDA keeps the null-stream operation, rocclr orphans it.
 */

#include <gtest/gtest.h>

#include <array>
#include <chrono>
#include <print>
#include <thread>

#include <tests/common/Gpu.hpp>
#include <tests/gpu/HazardKernel.hpp>
#include <tests/gpu/Stream.hpp>

#if defined(NOVA_HAS_CUDA) || defined(NOVA_HAS_HIP)

namespace {

using tests::gpu::kRuntimeStreamNonBlocking;
using tests::gpu::kRuntimeSuccess;
using tests::gpu::runtimeDeviceSynchronize;
using tests::gpu::runtimeFree;
using tests::gpu::runtimeMalloc;
using tests::gpu::runtimeMemcpy;
using tests::gpu::RuntimeMemcpyKind;
using tests::gpu::RuntimeStream;
using tests::gpu::runtimeStreamCreateWithFlags;
using tests::gpu::runtimeStreamDestroy;
using tests::gpu::runtimeStreamSynchronize;

/// @brief Scoped device allocation for the null-stream probes.
class ScopedDevMem final {
public:
  ScopedDevMem() = default;
  ScopedDevMem(const ScopedDevMem &) = delete;
  ScopedDevMem &operator=(const ScopedDevMem &) = delete;

  ~ScopedDevMem() {
    if (ptr_ != nullptr) {
      (void)runtimeFree(ptr_);
    }
  }

  [[nodiscard]] void **out() { return &ptr_; }
  [[nodiscard]] void *get() const { return ptr_; }

private:
  void *ptr_ = nullptr;
};

} // namespace

TEST(NullStreamOrphan, DelayedOpLost) {
  NOVA_TEST_REQUIRE_GPU();

  ScopedDevMem dResult;
  ASSERT_EQ(runtimeMalloc(dResult.out(), sizeof(int)), kRuntimeSuccess);

  int zero = 0;
  ASSERT_EQ(runtimeMemcpy(dResult.get(), &zero, sizeof(int),
                          RuntimeMemcpyKind::HostToDevice),
            kRuntimeSuccess);
  ASSERT_EQ(runtimeDeviceSynchronize(), kRuntimeSuccess);

  // Enqueue on the null stream, wait on the host, then create a stream.
  novaTestNullWrite(static_cast<int *>(dResult.get()), 777, nullptr);
  std::this_thread::sleep_for(std::chrono::milliseconds(5));

  RuntimeStream s = nullptr;
  ASSERT_EQ(runtimeStreamCreateWithFlags(&s, kRuntimeStreamNonBlocking),
            kRuntimeSuccess);
  ASSERT_EQ(runtimeStreamSynchronize(nullptr), kRuntimeSuccess);

  int hResult = 0;
  ASSERT_EQ(runtimeMemcpy(&hResult, dResult.get(), sizeof(int),
                          RuntimeMemcpyKind::DeviceToHost),
            kRuntimeSuccess);

  (void)runtimeStreamDestroy(s);
  (void)runtimeDeviceSynchronize();

#ifdef NOVA_HAS_HIP
  // rocclr orphans the null-stream op after the stream creation.
  EXPECT_NE(hResult, 777) << "expected LOST on HIP, got KEPT";
#else
  EXPECT_EQ(hResult, 777) << "expected KEPT on CUDA, got LOST";
#endif
}

TEST(NullStreamOrphan, CreateSweepAllDelaysLost) {
  NOVA_TEST_REQUIRE_GPU();

  ScopedDevMem dResult;
  ASSERT_EQ(runtimeMalloc(dResult.out(), sizeof(int)), kRuntimeSuccess);

  static const std::array<double, 8> delays = {
      0.0, 0.05, 0.10, 0.20, 0.50, 1.0, 2.0, 5.0,
  };
#ifdef NOVA_HAS_HIP
  bool positiveDelaysAllLost = true;
#endif
  bool anyLost = false;
  for (const double delayMs : delays) {
    int lost = 0;
    constexpr int kTries = 8;
    for (int r = 0; r < kTries; ++r) {
      int zero = 0;
      ASSERT_EQ(runtimeMemcpy(dResult.get(), &zero, sizeof(int),
                              RuntimeMemcpyKind::HostToDevice),
                kRuntimeSuccess);
      ASSERT_EQ(runtimeDeviceSynchronize(), kRuntimeSuccess);

      novaTestNullWrite(static_cast<int *>(dResult.get()), 777, nullptr);
      std::this_thread::sleep_for(
          std::chrono::duration<double, std::milli>(delayMs));

      RuntimeStream s = nullptr;
      ASSERT_EQ(runtimeStreamCreateWithFlags(&s, kRuntimeStreamNonBlocking),
                kRuntimeSuccess);
      ASSERT_EQ(runtimeStreamSynchronize(nullptr), kRuntimeSuccess);

      int hResult = 0;
      ASSERT_EQ(runtimeMemcpy(&hResult, dResult.get(), sizeof(int),
                              RuntimeMemcpyKind::DeviceToHost),
                kRuntimeSuccess);

      if (hResult != 777) {
        ++lost;
      }
      ASSERT_EQ(runtimeStreamDestroy(s), kRuntimeSuccess);
      ASSERT_EQ(runtimeDeviceSynchronize(), kRuntimeSuccess);
    }
    std::println("  delay={:.2f} ms -> lost={}/{}", delayMs, lost, kTries);
    if (lost > 0) {
      anyLost = true;
    }
#ifdef NOVA_HAS_HIP
    // Without a host delay the op can complete before stream creation, so
    // only positive delays pin the defect.
    if (delayMs > 0.0 && lost != kTries) {
      positiveDelaysAllLost = false;
    }
#endif
  }

#ifdef NOVA_HAS_HIP
  EXPECT_TRUE(positiveDelaysAllLost)
      << "expected every positive delay LOST on HIP";
  EXPECT_TRUE(anyLost) << "expected at least one LOST on HIP";
#else
  EXPECT_FALSE(anyLost) << "expected zero LOST on CUDA";
#endif
}

#endif // NOVA_HAS_CUDA || NOVA_HAS_HIP

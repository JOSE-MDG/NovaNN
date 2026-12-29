/**
 * @file RngManualSeedSequencing_test.cpp
 * @brief Cross-device coherence of the process defaults under reseeding.
 */

#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <stop_token>
#include <thread>

#include <ncore/core/device.h>
#include <ncore/core/status.h>
#include <ncore/rand/generator.h>

#include <tests/common/Device.hpp>
#include <tests/common/Gpu.hpp>
#include <tests/common/Status.hpp>

namespace {

using tests::common::gpuAt;
using tests::common::messageOf;

/// Seed steps the reseeding thread walks through per repetition.
constexpr uint64_t kSeedSteps = 40000;

/// @brief Antenna thread: a later GPU sample must never lag the CPU sample.
void observeMismatches(std::stop_token stop,
                       std::atomic<uint64_t> *violations) {
  const Device_ gpu0 = gpuAt(0);
  while (!stop.stop_requested()) {
    Generator_ cpu{};
    if (default_generator(kDeviceCPU, &cpu).err != novaSuccess) {
      ADD_FAILURE() << "CPU default copy failed";
      return;
    }
    if (stop.stop_requested()) {
      return;
    }
    Generator_ gpu{};
    if (default_generator(gpu0, &gpu).err != novaSuccess) {
      ADD_FAILURE() << "GPU default copy failed";
      return;
    }
    if (gpu.seed < cpu.seed) {
      violations->fetch_add(1, std::memory_order_relaxed);
    }
  }
}

TEST(RngManualSeedSequencing, GpuDefaultNeverLagsAStaleCpuSample) {
  NOVA_TEST_REQUIRE_GPU();

  std::stop_source stop;
  std::atomic<uint64_t> violations{0};

  std::jthread antennaA(observeMismatches, stop.get_token(), &violations);
  std::jthread antennaB(observeMismatches, stop.get_token(), &violations);

  std::jthread seeder([&stop] {
    for (uint64_t step = 1; step <= kSeedSteps; ++step) {
      const novaStatus_t st = manual_seed(1000 + step);
      if (st.err != novaSuccess) {
        ADD_FAILURE() << "manual_seed failed: " << messageOf(st);
        stop.request_stop();
        return;
      }
    }
    stop.request_stop();
  });

  seeder.join();
  antennaA.join();
  antennaB.join();

  EXPECT_EQ(violations.load(), 0U)
      << "a GPU sample lagged a CPU sample read after it";
}

} // namespace

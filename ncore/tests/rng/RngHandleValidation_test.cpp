/**
 * @file RngHandleValidation_test.cpp
 * @brief Rejection guards for engine, device, and engine/device pairs.
 */

#include <gtest/gtest.h>

#include <array>
#include <cstdint>

#include <ncore/core/device.h>
#include <ncore/core/status.h>
#include <ncore/rand/generator.h>

#include <tests/common/Status.hpp>

namespace {

using tests::common::expectError;
using tests::common::messageOf;

constexpr uint64_t kSeed = 11;

/// @brief Stamps sentinel fields proving a failed call leaves the handle alone.
void stampSentinel(Generator_ *gen) {
  gen->seed = 0xA5A5A5A5A5A5A5A5ULL;
  gen->subsequence = 7;
  gen->offset = 9;
  gen->device = kDeviceCPU;
  gen->engine = RngEngine::Philox4x32;
}

void expectSentinel(const Generator_ &gen, const char *ctx) {
  EXPECT_EQ(gen.seed, 0xA5A5A5A5A5A5A5A5ULL) << ctx;
  EXPECT_EQ(gen.subsequence, 7U) << ctx;
  EXPECT_EQ(gen.offset, 9U) << ctx;
  EXPECT_EQ(gen.device, kDeviceCPU) << ctx;
  EXPECT_EQ(gen.engine, RngEngine::Philox4x32) << ctx;
}

TEST(RngHandleValidation, InitRejectsXoshiroOnGpuAndKeepsSentinel) {
  Generator_ gen{};
  stampSentinel(&gen);

  const novaStatus_t st =
      generator_init(&gen, RngEngine::Xoshiro256, kDeviceGPU, kSeed, 0);

  EXPECT_EQ(st.err, novaInvalidValue)
      << "Xoshiro owns no device fill path" << messageOf(st);
  expectSentinel(gen, "fields written before validation");
}

TEST(RngHandleValidation, InitRejectsUnknownEngine) {
  Generator_ gen{};
  stampSentinel(&gen);

  const novaStatus_t st =
      generator_init(&gen, static_cast<RngEngine>(77), kDeviceCPU, kSeed, 0);

  EXPECT_EQ(st.err, novaInvalidValue)
      << "unknown engine must not fall through to Philox" << messageOf(st);
  expectSentinel(gen, "fields written before validation");
}

TEST(RngHandleValidation, InitRejectsUnknownDevice) {
  Generator_ gen{};
  stampSentinel(&gen);

  const novaStatus_t st = generator_init(
      &gen, RngEngine::Philox4x32,
      Device_{static_cast<DeviceTag>(77), -1, nullptr}, kSeed, 0);

  EXPECT_EQ(st.err, novaInvalidDevice)
      << "unknown device must not fall through to the CPU path"
      << messageOf(st);
  expectSentinel(gen, "fields written before validation");
}

TEST(RngHandleValidation, FillRejectsUnknownDeviceInsteadOfCpuFallback) {
  Generator_ gen{};
  stampSentinel(&gen);
  gen.device = Device_{static_cast<DeviceTag>(77), -1, nullptr};

  std::array<uint32_t, 4> out{};
  const novaStatus_t st = generator_fill_u32(&gen, out.data(), out.size());

  EXPECT_EQ(st.err, novaInvalidDevice)
      << "fill on an unknown device must not run the CPU path" << messageOf(st);
  EXPECT_EQ(out[0], 0U) << "no value may land in the buffer";
}

TEST(RngHandleValidation, FillOnMetaIsRejected) {
  Generator_ gen{};
  stampSentinel(&gen);
  gen.device = kDeviceMeta;

  std::array<uint32_t, 4> out{};
  const novaStatus_t st = generator_fill_u32(&gen, out.data(), out.size());

  expectError(st, novaInvalidDevice, "meta fill");
  EXPECT_EQ(out[0], 0U) << "no value may land in the buffer";
}

TEST(RngHandleValidation, FillOnGpuWithXoshiroStaysRejected) {
  const Device_ gpu0{
      .tag = DeviceGPU,
      .id = 0,
      .repr = nullptr,
  };
  Generator_ gen{};
  ASSERT_EQ(generator_init(&gen, RngEngine::Philox4x32, gpu0, kSeed, 0).err,
            novaSuccess);
  gen.engine = RngEngine::Xoshiro256;

  std::array<uint32_t, 4> out{};
  const novaStatus_t st = generator_fill_u32(&gen, out.data(), out.size());

  expectError(st, novaInvalidValue, "xoshiro gpu fill");
}

} // namespace

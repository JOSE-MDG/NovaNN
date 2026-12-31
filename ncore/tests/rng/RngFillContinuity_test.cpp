/**
 * @file RngFillContinuity_test.cpp
 * @brief Same-width fill composability over engine and placement paths.
 */

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <vector>

#include <ncore/core/dtype.h>
#include <ncore/headeronly/wrappers/tensor.hh>
#include <ncore/rand/generator.h>

#include <tests/common/Gpu.hpp>
#include <tests/common/Status.hpp>
#include <tests/tensor/TensorUtils.hpp>

namespace {

using ncore::wrappers::TensorCXX;
using tests::common::expectOk;
using tests::common::messageOf;
using tests::tensor::expectBytesEqual;

constexpr uint64_t kSeed = 42;

TEST(RngFillContinuity, PhiloxU32SplitFillsMatchWholeFill) {
  Generator_ whole{};
  expectOk(generator_init(&whole, RngEngine::Philox4x32, kDeviceCPU, kSeed, 0),
           "whole init");
  std::array<uint32_t, 10> wholeOut{};
  expectOk(generator_fill_u32(&whole, wholeOut.data(), wholeOut.size()),
           "whole fill");

  Generator_ split{};
  expectOk(generator_init(&split, RngEngine::Philox4x32, kDeviceCPU, kSeed, 0),
           "split init");
  std::array<uint32_t, 10> splitOut{};
  expectOk(generator_fill_u32(&split, splitOut.data(), 5), "split fill a");
  expectOk(generator_fill_u32(&split, splitOut.data() + 5, 5), "split fill b");

  expectBytesEqual(wholeOut.data(), splitOut.data(), sizeof(splitOut),
                   "split Philox u32 fills changed the lane schedule");
}

TEST(RngFillContinuity, PhiloxU64SplitFillsMatchWholeFill) {
  Generator_ whole{};
  expectOk(generator_init(&whole, RngEngine::Philox4x32, kDeviceCPU, kSeed, 0),
           "whole init");
  std::array<uint64_t, 10> wholeOut{};
  expectOk(generator_fill_u64(&whole, wholeOut.data(), wholeOut.size()),
           "whole fill");

  Generator_ split{};
  expectOk(generator_init(&split, RngEngine::Philox4x32, kDeviceCPU, kSeed, 0),
           "split init");
  std::array<uint64_t, 10> splitOut{};
  expectOk(generator_fill_u64(&split, splitOut.data(), 5), "split fill a");
  expectOk(generator_fill_u64(&split, splitOut.data() + 5, 5), "split fill b");

  expectBytesEqual(wholeOut.data(), splitOut.data(), sizeof(splitOut),
                   "split Philox u64 fills changed the lane schedule");
}

TEST(RngFillContinuity, XoshiroU32OddSplitFillsMatchWholeFill) {
  Generator_ whole{};
  expectOk(generator_init(&whole, RngEngine::Xoshiro256, kDeviceCPU, kSeed, 0),
           "whole init");
  std::array<uint32_t, 9> wholeOut{};
  expectOk(generator_fill_u32(&whole, wholeOut.data(), wholeOut.size()),
           "whole fill");

  Generator_ split{};
  expectOk(generator_init(&split, RngEngine::Xoshiro256, kDeviceCPU, kSeed, 0),
           "split init");
  std::array<uint32_t, 9> splitOut{};
  expectOk(generator_fill_u32(&split, splitOut.data(), 5), "split fill a");
  expectOk(generator_fill_u32(&split, splitOut.data() + 5, 4), "split fill b");

  expectBytesEqual(wholeOut.data(), splitOut.data(), sizeof(splitOut),
                   "odd-split Xoshiro u32 fills lost a sample half");
}

TEST(RngFillContinuity, XoshiroU32WholeThenOddSplitMatchWholeFill) {
  Generator_ whole{};
  expectOk(generator_init(&whole, RngEngine::Xoshiro256, kDeviceCPU, kSeed, 0),
           "whole init");
  std::array<uint32_t, 11> wholeOut{};
  expectOk(generator_fill_u32(&whole, wholeOut.data(), wholeOut.size()),
           "whole fill");

  Generator_ split{};
  expectOk(generator_init(&split, RngEngine::Xoshiro256, kDeviceCPU, kSeed, 0),
           "split init");
  std::array<uint32_t, 11> splitOut{};
  expectOk(generator_fill_u32(&split, splitOut.data(), 5), "split odd fill");
  expectOk(generator_fill_u32(&split, splitOut.data() + 5, 6),
           "split even fill");

  expectBytesEqual(wholeOut.data(), splitOut.data(), sizeof(splitOut),
                   "an odd fill before an even one altered the schedule");
}

TEST(RngFillContinuity, PhiloxU64OddTailCarriesAcrossSplits) {
  Generator_ whole{};
  expectOk(generator_init(&whole, RngEngine::Philox4x32, kDeviceCPU, kSeed, 0),
           "whole init");
  std::array<uint64_t, 13> wholeOut{};
  expectOk(generator_fill_u64(&whole, wholeOut.data(), wholeOut.size()),
           "whole fill");

  Generator_ split{};
  expectOk(generator_init(&split, RngEngine::Philox4x32, kDeviceCPU, kSeed, 0),
           "split init");
  std::array<uint64_t, 13> splitOut{};
  expectOk(generator_fill_u64(&split, splitOut.data(), 5), "split fill a");
  expectOk(generator_fill_u64(&split, splitOut.data() + 5, 8), "split fill b");

  expectBytesEqual(wholeOut.data(), splitOut.data(), sizeof(splitOut),
                   "an odd u64 demand desynced the later schedule");
}

TEST(RngFillContinuity, PhiloxU32LargeSplitFillsMatchWholeFill) {
  constexpr size_t kWhole = 163841;
  constexpr size_t kSplitA = 98305;

  Generator_ whole{};
  expectOk(generator_init(&whole, RngEngine::Philox4x32, kDeviceCPU, kSeed, 0),
           "whole init");
  std::vector<uint32_t> wholeOut(kWhole);
  expectOk(generator_fill_u32(&whole, wholeOut.data(), kWhole), "whole fill");

  Generator_ split{};
  expectOk(generator_init(&split, RngEngine::Philox4x32, kDeviceCPU, kSeed, 0),
           "split init");
  std::vector<uint32_t> splitOut(kWhole);
  expectOk(generator_fill_u32(&split, splitOut.data(), kSplitA),
           "split fill a");
  expectOk(
      generator_fill_u32(&split, splitOut.data() + kSplitA, kWhole - kSplitA),
      "split fill b");

  expectBytesEqual(wholeOut.data(), splitOut.data(), kWhole * sizeof(uint32_t),
                   "large split Philox u32 fills changed the schedule");
}

TEST(RngFillContinuity, PhiloxU64LargeSplitFillsMatchWholeFill) {
  constexpr size_t kWhole = 98305;
  constexpr size_t kSplitA = 65536;

  Generator_ whole{};
  expectOk(generator_init(&whole, RngEngine::Philox4x32, kDeviceCPU, kSeed, 0),
           "whole init");
  std::vector<uint64_t> wholeOut(kWhole);
  expectOk(generator_fill_u64(&whole, wholeOut.data(), kWhole), "whole fill");

  Generator_ split{};
  expectOk(generator_init(&split, RngEngine::Philox4x32, kDeviceCPU, kSeed, 0),
           "split init");
  std::vector<uint64_t> splitOut(kWhole);
  expectOk(generator_fill_u64(&split, splitOut.data(), kSplitA),
           "split fill a");
  expectOk(
      generator_fill_u64(&split, splitOut.data() + kSplitA, kWhole - kSplitA),
      "split fill b");

  expectBytesEqual(wholeOut.data(), splitOut.data(), kWhole * sizeof(uint64_t),
                   "large split Philox u64 fills changed the schedule");
}

TEST(RngFillContinuity, GpuPhiloxU32SplitFillsMatchWholeFill) {
  NOVA_TEST_REQUIRE_GPU();
  constexpr size_t kN = 11;

  Generator_ whole{};
  expectOk(generator_init(&whole, RngEngine::Philox4x32, kDeviceCPU, kSeed, 4),
           "whole init");
  std::array<uint32_t, kN> wholeOut{};
  expectOk(generator_fill_u32(&whole, wholeOut.data(), kN), "whole fill");

  Generator_ split{};
  expectOk(generator_init(&split, RngEngine::Philox4x32, kDeviceGPU, kSeed, 4),
           "split init");

  const std::vector<size_t> shape{kN};
  novaStatus_t st{};
  TensorCXX dev(shape, kUnSigned32, kDeviceGPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  TensorCXX home(shape, kUnSigned32, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  uint32_t *devPtr = dev.mutableCTensor().data.u32;

  expectOk(generator_fill_u32(&split, devPtr, 6), "split first");
  expectOk(generator_fill_u32(&split, devPtr + 6, 5), "split second");

  Tensor devTen = dev.mutableCTensor();
  Tensor homeTen = home.mutableCTensor();
  expectOk(transf_tensor_from_device(&devTen, &homeTen, false), "fetch");
  expectBytesEqual(homeTen.data.u32, wholeOut.data(), kN * sizeof(uint32_t),
                   "GPU split fills must reproduce the whole fill");
}

TEST(RngFillContinuity, GpuPhiloxU64SplitFillsMatchWholeFill) {
  NOVA_TEST_REQUIRE_GPU();
  constexpr size_t kN = 5;

  Generator_ whole{};
  expectOk(generator_init(&whole, RngEngine::Philox4x32, kDeviceCPU, kSeed, 4),
           "whole init");
  std::array<uint64_t, kN> wholeOut{};
  expectOk(generator_fill_u64(&whole, wholeOut.data(), kN), "whole fill");

  Generator_ split{};
  expectOk(generator_init(&split, RngEngine::Philox4x32, kDeviceGPU, kSeed, 4),
           "split init");

  const std::vector<size_t> shape{kN};
  novaStatus_t st{};
  TensorCXX dev(shape, kUnSigned64, kDeviceGPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  TensorCXX home(shape, kUnSigned64, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  uint64_t *devPtr = dev.mutableCTensor().data.u64;

  expectOk(generator_fill_u64(&split, devPtr, 3), "split first");
  expectOk(generator_fill_u64(&split, devPtr + 3, 2), "split second");

  Tensor devTen = dev.mutableCTensor();
  Tensor homeTen = home.mutableCTensor();
  expectOk(transf_tensor_from_device(&devTen, &homeTen, false), "fetch");
  expectBytesEqual(homeTen.data.u64, wholeOut.data(), kN * sizeof(uint64_t),
                   "GPU split fills must reproduce the whole fill");
}

TEST(RngFillContinuity, XoshiroU64SplitFillsMatchWholeFill) {
  Generator_ whole{};
  expectOk(generator_init(&whole, RngEngine::Xoshiro256, kDeviceCPU, kSeed, 0),
           "whole init");
  std::array<uint64_t, 9> wholeOut{};
  expectOk(generator_fill_u64(&whole, wholeOut.data(), wholeOut.size()),
           "whole fill");

  Generator_ split{};
  expectOk(generator_init(&split, RngEngine::Xoshiro256, kDeviceCPU, kSeed, 0),
           "split init");
  std::array<uint64_t, 9> splitOut{};
  expectOk(generator_fill_u64(&split, splitOut.data(), 5), "split odd fill");
  expectOk(generator_fill_u64(&split, splitOut.data() + 5, 4),
           "split even fill");

  expectBytesEqual(wholeOut.data(), splitOut.data(), sizeof(splitOut),
                   "whole u64 samples pack continuously across splits");
}

} // namespace

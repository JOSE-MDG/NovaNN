/**
 * @file RngUniformGpuContinuity_test.cpp
 * @brief GPU uniform lane continuity and direct launcher checks.
 */

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <vector>

#include <ncore/core/device.h>
#include <ncore/core/dtype.h>
#include <ncore/core/status.h>
#include <ncore/headeronly/rand/uniform_math.h>
#include <ncore/headeronly/wrappers/tensor.hh>
#include <ncore/native/kernels/random/uniform.h>
#include <ncore/rand/generator.h>
#include <ncore/rand/uniform.h>
#include <ncore/tensor.h>

#include <tests/common/Gpu.hpp>
#include <tests/common/Status.hpp>
#include <tests/tensor/DeviceMirror.hpp>
#include <tests/tensor/TensorUtils.hpp>

#include <tests/rand/RngUniformTestUtils.hpp>

namespace {

using ncore::wrappers::TensorCXX;
using tests::common::expectError;
using tests::common::expectOk;
using tests::common::messageOf;
using tests::rand::expectGeneratorCoreEqual;
using tests::rand::expectGeneratorExactEqual;
using tests::rand::kUniformDtypes;
using tests::rand::makeGenerator;
using tests::rand::makePatternBytes;
using tests::rand::makeViewOver;
using tests::rand::ScopedTensor;
using tests::rand::uniformCaseFor;
using tests::rand::UniformDtypeCase;
using tests::tensor::DeviceMirror;
using tests::tensor::expectBytesEqual;

/// @brief Fill raw u32 draws on CPU and GPU and compare output and state.
void checkRawU32(Generator_ &cpuGen, Generator_ &gpuGen, size_t count,
                 std::string_view ctx) {
  std::vector<uint32_t> expected(count);
  expectOk(generator_fill_u32(&cpuGen, expected.data(), count), ctx);

  DeviceMirror mirror(count, kUnSigned32);
  ASSERT_EQ(mirror.st.err, novaSuccess) << messageOf(mirror.st);
  expectOk(generator_fill_u32(&gpuGen, mirror.devTen().data.u32, count), ctx);
  mirror.fetch();
  expectBytesEqual(expected.data(), mirror.homeTen().data.u32,
                   count * sizeof(uint32_t), ctx);
  expectGeneratorCoreEqual(gpuGen, cpuGen, ctx);
}

/// @brief Fill raw u64 draws on CPU and GPU and compare output and state.
void checkRawU64(Generator_ &cpuGen, Generator_ &gpuGen, size_t count,
                 std::string_view ctx) {
  std::vector<uint64_t> expected(count);
  expectOk(generator_fill_u64(&cpuGen, expected.data(), count), ctx);

  DeviceMirror mirror(count, kUnSigned64);
  ASSERT_EQ(mirror.st.err, novaSuccess) << messageOf(mirror.st);
  expectOk(generator_fill_u64(&gpuGen, mirror.devTen().data.u64, count), ctx);
  mirror.fetch();
  expectBytesEqual(expected.data(), mirror.homeTen().data.u64,
                   count * sizeof(uint64_t), ctx);
  expectGeneratorCoreEqual(gpuGen, cpuGen, ctx);
}

/// @brief Compare one uniform fill across CPU and GPU from shared handles.
void checkUniformParity(Generator_ &cpuGen, Generator_ &gpuGen, DType_ dtype,
                        float low, float high, size_t count,
                        std::string_view ctx) {
  novaStatus_t st{};
  TensorCXX cpu({count}, dtype, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  DeviceMirror mirror(count, dtype);
  ASSERT_EQ(mirror.st.err, novaSuccess) << messageOf(mirror.st);

  UniformParams cpuParams{
      .ten = &cpu.mutableCTensor(),
      .low = low,
      .high = high,
      .generator = &cpuGen,
  };
  expectOk(uniform(&cpuParams), ctx);
  UniformParams gpuParams{
      .ten = &mirror.devTen(),
      .low = low,
      .high = high,
      .generator = &gpuGen,
  };
  expectOk(uniform(&gpuParams), ctx);
  mirror.fetch();
  expectBytesEqual(cpu.mutableCTensor().data.data, mirror.homeTen().data.data,
                   count * dtype_size(dtype), ctx);
  expectGeneratorCoreEqual(gpuGen, cpuGen, ctx);
}

/// @brief Park equivalent Philox lanes in a CPU and a GPU handle.
void seedParkedHandles(size_t rawCount, uint32_t expectedLanes,
                       Generator_ &cpuGen, Generator_ &gpuGen,
                       std::string_view ctx) {
  std::vector<uint32_t> expected(rawCount);
  expectOk(generator_fill_u32(&cpuGen, expected.data(), rawCount), ctx);

  DeviceMirror scratch(rawCount, kUnSigned32);
  ASSERT_EQ(scratch.st.err, novaSuccess) << messageOf(scratch.st);
  expectOk(generator_fill_u32(&gpuGen, scratch.devTen().data.u32, rawCount),
           ctx);
  scratch.fetch();
  expectBytesEqual(expected.data(), scratch.homeTen().data.u32,
                   rawCount * sizeof(uint32_t), ctx);
  EXPECT_EQ(cpuGen.lane_count, expectedLanes) << ctx;
  EXPECT_EQ(gpuGen.lane_count, expectedLanes) << ctx;
  expectGeneratorExactEqual(gpuGen, cpuGen, ctx);
}

/// @brief Fill a guarded GPU view after seeding parked lanes on both sides.
void checkGpuParkedViewParity(const UniformDtypeCase &cs, size_t seedRawU32,
                              uint32_t seededLanes, size_t viewCount,
                              size_t backing, const std::vector<size_t> &shape,
                              const std::vector<size_t> &strides, size_t offset,
                              std::string_view ctx) {
  SCOPED_TRACE(ctx);
  const size_t item = dtype_size(cs.dtype);
  DeviceMirror seedMirror(seedRawU32, kUnSigned32);
  ASSERT_EQ(seedMirror.st.err, novaSuccess) << messageOf(seedMirror.st);
  Generator_ cpuGen = makeGenerator(RngEngine::Philox4x32, kDeviceCPU);
  Generator_ gpuGen =
      makeGenerator(RngEngine::Philox4x32, seedMirror.devTen().device);
  seedParkedHandles(seedRawU32, seededLanes, cpuGen, gpuGen, ctx);

  novaStatus_t st{};
  TensorCXX cpuBase({backing}, cs.dtype, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  TensorCXX gpuBase({backing}, cs.dtype, kDeviceGPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  TensorCXX gpuHome({backing}, cs.dtype, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);

  const auto pattern = makePatternBytes(backing * item);
  std::memcpy(cpuBase.mutableCTensor().data.data, pattern.data(),
              pattern.size());
  expectOk(transfer_to(kDeviceCPU, gpuBase.mutableCTensor().device,
                       pattern.data(), gpuBase.mutableCTensor().data.data,
                       pattern.size(), false),
           "parked base h2d");

  ScopedTensor cpuView =
      makeViewOver(&cpuBase.mutableCTensor(), shape, strides, offset, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  ScopedTensor gpuView =
      makeViewOver(&gpuBase.mutableCTensor(), shape, strides, offset, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  ASSERT_EQ(cpuView.get()->size, viewCount);

  UniformParams cpuParams{
      .ten = cpuView.get(),
      .low = cs.low,
      .high = cs.high,
      .generator = &cpuGen,
  };
  expectOk(uniform(&cpuParams), ctx);
  UniformParams gpuParams{
      .ten = gpuView.get(),
      .low = cs.low,
      .high = cs.high,
      .generator = &gpuGen,
  };
  expectOk(uniform(&gpuParams), ctx);
  expectOk(transf_tensor_from_device(&gpuBase.mutableCTensor(),
                                     &gpuHome.mutableCTensor(), false),
           "fetch parked base");
  expectBytesEqual(cpuBase.mutableCTensor().data.data,
                   gpuHome.mutableCTensor().data.data, pattern.size(), ctx);
  expectGeneratorCoreEqual(gpuGen, cpuGen, ctx);
}

/// @brief Split GPU fills consume the same stream as one whole fill.
TEST(RngUniformGpuContinuity, SplitFillsMatchWholeFill) {
  NOVA_TEST_REQUIRE_GPU();
  constexpr size_t kTotal = 11;
  constexpr std::array<size_t, 4> kCuts{1, 3, 5, 8};

  for (const UniformDtypeCase &cs : kUniformDtypes) {
    const size_t item = dtype_size(cs.dtype);
    for (const size_t cut : kCuts) {
      SCOPED_TRACE(::testing::Message() << "dtype=" << cs.label << " split="
                                        << cut << "+" << (kTotal - cut));
      DeviceMirror whole(kTotal, cs.dtype);
      ASSERT_EQ(whole.st.err, novaSuccess) << messageOf(whole.st);
      Generator_ wholeGen =
          makeGenerator(RngEngine::Philox4x32, whole.devTen().device);
      UniformParams wholeParams{
          .ten = &whole.devTen(),
          .low = cs.low,
          .high = cs.high,
          .generator = &wholeGen,
      };
      expectOk(uniform(&wholeParams), "whole gpu fill");
      whole.fetch();

      DeviceMirror split(kTotal, cs.dtype);
      ASSERT_EQ(split.st.err, novaSuccess) << messageOf(split.st);
      Generator_ splitGen =
          makeGenerator(RngEngine::Philox4x32, split.devTen().device);
      novaStatus_t st{};
      ScopedTensor firstView =
          makeViewOver(&split.devTen(), {cut}, {item}, 0, &st);
      ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
      ScopedTensor secondView = makeViewOver(&split.devTen(), {kTotal - cut},
                                             {item}, cut * item, &st);
      ASSERT_EQ(st.err, novaSuccess) << messageOf(st);

      UniformParams firstParams{
          .ten = firstView.get(),
          .low = cs.low,
          .high = cs.high,
          .generator = &splitGen,
      };
      expectOk(uniform(&firstParams), "split gpu first");
      UniformParams secondParams{
          .ten = secondView.get(),
          .low = cs.low,
          .high = cs.high,
          .generator = &splitGen,
      };
      expectOk(uniform(&secondParams), "split gpu second");
      split.fetch();

      expectBytesEqual(whole.homeTen().data.data, split.homeTen().data.data,
                       kTotal * item, "gpu split fills differ from whole fill");
      expectGeneratorCoreEqual(splitGen, wholeGen, "gpu split generator");
    }
  }
}

/// @brief In-kernel parked writes match CPU on strided views and only-parked fills.
TEST(RngUniformGpuContinuity, ParkedLanesWriteStridedGpuViewsLikeCpu) {
  NOVA_TEST_REQUIRE_GPU();
  const UniformDtypeCase &f32 = uniformCaseFor(kFloat32);
  const UniformDtypeCase &f64 = uniformCaseFor(kFloat64);
  const size_t item32 = dtype_size(f32.dtype);
  const size_t item64 = dtype_size(f64.dtype);

  checkGpuParkedViewParity(f32, 1U, 3U, 7U, 20U, {7U}, {2U * item32}, item32,
                           "u32 strided parked plus fresh");
  checkGpuParkedViewParity(f64, 6U, 2U, 5U, 18U, {5U}, {2U * item64}, item64,
                           "f64 strided parked plus fresh");
  for (const size_t count : {1U, 2U, 3U}) {
    SCOPED_TRACE(::testing::Message() << "u32 only-parked count=" << count);
    checkGpuParkedViewParity(f32, 1U, 3U, count, 10U, {count}, {2U * item32},
                             item32, "u32 only-parked");
  }
  checkGpuParkedViewParity(f64, 6U, 2U, 1U, 10U, {1U}, {2U * item64}, item64,
                           "f64 only-parked");
  const UniformDtypeCase &fp8e4m3 = uniformCaseFor(kFloat8E4M3fn);
  const UniformDtypeCase &fp8e5m2 = uniformCaseFor(kFloat8E5M2);
  const size_t item8 = dtype_size(fp8e4m3.dtype);
  for (const UniformDtypeCase *cs : {&fp8e4m3, &fp8e5m2}) {
    SCOPED_TRACE(::testing::Message() << cs->label << " parked fp8 view");
    checkGpuParkedViewParity(*cs, 1U, 3U, 7U, 20U, {7U}, {2U * item8}, item8,
                             "fp8 strided parked plus fresh");
    for (const size_t count : {1U, 2U, 3U}) {
      SCOPED_TRACE(::testing::Message()
                   << cs->label << " only-parked count=" << count);
      checkGpuParkedViewParity(*cs, 1U, 3U, count, 10U, {count}, {2U * item8},
                               item8, "fp8 only-parked");
    }
  }
}

/// @brief Mixed raw and uniform GPU sequences match the CPU Philox stream.
TEST(RngUniformGpuContinuity, MixedRawAndUniformSequenceMatchesCpu) {
  NOVA_TEST_REQUIRE_GPU();
  const UniformDtypeCase &f32 = uniformCaseFor(kFloat32);
  const UniformDtypeCase &f64 = uniformCaseFor(kFloat64);

  Generator_ cpuGen = makeGenerator(RngEngine::Philox4x32, kDeviceCPU);
  DeviceMirror seedMirror(1U, kUnSigned32);
  ASSERT_EQ(seedMirror.st.err, novaSuccess) << messageOf(seedMirror.st);
  Generator_ gpuGen =
      makeGenerator(RngEngine::Philox4x32, seedMirror.devTen().device);

  checkRawU32(cpuGen, gpuGen, 3U, "step1 raw u32");
  checkUniformParity(cpuGen, gpuGen, f64.dtype, f64.low, f64.high, 1U,
                     "step2 uniform f64 lone lane");
  checkRawU32(cpuGen, gpuGen, 3U, "step3 raw u32 after lone lane");
  checkRawU64(cpuGen, gpuGen, 1U, "step4 raw u64");
  checkUniformParity(cpuGen, gpuGen, f64.dtype, f64.low, f64.high, 2U,
                     "step5 uniform f64 from parked pair");
  checkUniformParity(cpuGen, gpuGen, f32.dtype, f32.low, f32.high, 5U,
                     "step6 uniform f32 tail");
  checkRawU32(cpuGen, gpuGen, 4U, "step7 final raw u32");
}

/// @brief Zero-demand direct launch succeeds without touching the destination.
TEST(RngUniformGpuContinuity, DirectLauncherZeroDemandLeavesPatternUntouched) {
  NOVA_TEST_REQUIRE_GPU();
  constexpr size_t kCount = 16;
  DeviceMirror mirror(kCount, kFloat32);
  ASSERT_EQ(mirror.st.err, novaSuccess) << messageOf(mirror.st);
  const auto pattern = makePatternBytes(kCount * sizeof(float));
  expectOk(transfer_to(kDeviceCPU, mirror.devTen().device, pattern.data(),
                       mirror.devTen().data.data, pattern.size(), false),
           "zero launcher pattern h2d");

  Generator_ gen = makeGenerator(RngEngine::Philox4x32, mirror.devTen().device);
  UniformKernelArgs args{};
  args.key[0] = gen.state.philox.key[0];
  args.key[1] = gen.state.philox.key[1];
  for (size_t i = 0; i < 4U; ++i) {
    args.base_ctr[i] = gen.state.philox.ctr[i];
  }
  args.dst = mirror.devTen().data.data;
  args.n = 0U;
  args.dtype = Float32;
  ASSERT_TRUE(uniform_range_f32(-2.0F, 2.0F, &args.range32));
  args.strided = false;
  expectOk(launchUniformKernel(&args, mirror.devTen().device.id),
           "zero-demand direct launch");

  mirror.fetch();
  expectBytesEqual(pattern.data(), mirror.homeTen().data.data, pattern.size(),
                   "zero-demand launch wrote buffer");
}

/// @brief Direct launcher rejects unsupported dtypes and parked-lane guard violations.
TEST(RngUniformGpuContinuity, DirectLauncherRejectsInvalidGuards) {
  NOVA_TEST_REQUIRE_GPU();
  constexpr size_t kCount = 8;
  DeviceMirror mirror(kCount, kFloat32);
  ASSERT_EQ(mirror.st.err, novaSuccess) << messageOf(mirror.st);
  const auto pattern = makePatternBytes(kCount * sizeof(float));
  expectOk(transfer_to(kDeviceCPU, mirror.devTen().device, pattern.data(),
                       mirror.devTen().data.data, pattern.size(), false),
           "guard pattern h2d");

  Generator_ gen = makeGenerator(RngEngine::Philox4x32, mirror.devTen().device);
  UniformRangeU32 range{};
  ASSERT_TRUE(uniform_range_f32(-2.0F, 2.0F, &range));
  const int32_t deviceId = mirror.devTen().device.id;
  auto makeArgs = [&]() {
    UniformKernelArgs args{};
    args.key[0] = gen.state.philox.key[0];
    args.key[1] = gen.state.philox.key[1];
    for (size_t i = 0; i < 4U; ++i) {
      args.base_ctr[i] = gen.state.philox.ctr[i];
    }
    args.dst = mirror.devTen().data.data;
    args.n = 1U;
    args.dtype = Float32;
    args.range32 = range;
    args.strided = false;
    return args;
  };

  const std::array<DTypeTag, 3> unsupported{
      Signed32,
      Float4E2M1fn,
      Float8E8M0fnu,
  };
  for (const DTypeTag dtype : unsupported) {
    SCOPED_TRACE(::testing::Message()
                 << "direct unsupported tag=" << static_cast<int>(dtype));
    UniformKernelArgs args = makeArgs();
    args.dtype = dtype;
    expectError(launchUniformKernel(&args, deviceId), novaDtypeNotSupported,
                "direct unsupported dtype");
  }
  {
    UniformKernelArgs args = makeArgs();
    args.n = 0U;
    args.parked_count = 4U;
    expectError(launchUniformKernel(&args, deviceId), novaInvalidValue,
                "direct oversized u32 parked_count");
  }
  {
    UniformKernelArgs args = makeArgs();
    args.dtype = Float64;
    args.n = 0U;
    args.parked_count = 2U;
    expectError(launchUniformKernel(&args, deviceId), novaInvalidValue,
                "direct oversized f64 parked_count");
  }

  mirror.fetch();
  expectBytesEqual(pattern.data(), mirror.homeTen().data.data, pattern.size(),
                   "rejected direct launches wrote buffer");
}

/// @brief Direct f32 launch matches the CPU uniform stream for explicit key and counter.
TEST(RngUniformGpuContinuity, DirectLauncherMatchesCpuForFloat32) {
  NOVA_TEST_REQUIRE_GPU();
  constexpr size_t kCount = 257;
  constexpr float kLow = -2.25F;
  constexpr float kHigh = 7.75F;

  Generator_ cpuGen = makeGenerator(RngEngine::Philox4x32, kDeviceCPU);
  const std::array<uint32_t, 2> key{
      cpuGen.state.philox.key[0],
      cpuGen.state.philox.key[1],
  };
  const std::array<uint32_t, 4> ctr{
      cpuGen.state.philox.ctr[0],
      cpuGen.state.philox.ctr[1],
      cpuGen.state.philox.ctr[2],
      cpuGen.state.philox.ctr[3],
  };
  novaStatus_t st{};
  TensorCXX cpu({kCount}, kFloat32, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  UniformParams cpuParams{
      .ten = &cpu.mutableCTensor(),
      .low = kLow,
      .high = kHigh,
      .generator = &cpuGen,
  };
  expectOk(uniform(&cpuParams), "cpu direct reference");

  DeviceMirror mirror(kCount, kFloat32);
  ASSERT_EQ(mirror.st.err, novaSuccess) << messageOf(mirror.st);
  UniformKernelArgs args{};
  args.key[0] = key[0];
  args.key[1] = key[1];
  for (size_t i = 0; i < 4U; ++i) {
    args.base_ctr[i] = ctr[i];
  }
  args.dst = mirror.devTen().data.data;
  args.n = kCount;
  args.dtype = Float32;
  ASSERT_TRUE(uniform_range_f32(kLow, kHigh, &args.range32));
  args.strided = false;
  expectOk(launchUniformKernel(&args, mirror.devTen().device.id),
           "direct launch parity");

  mirror.fetch();
  expectBytesEqual(cpu.mutableCTensor().data.data, mirror.homeTen().data.data,
                   kCount * sizeof(float),
                   "direct launcher differs from cpu uniform");
}

} // namespace

/**
 * @file RngUniformGpuParity_test.cpp
 * @brief GPU uniform fill parity, views, defaults, snapshots and ordering.
 */

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string_view>
#include <vector>

#include <ncore/core/device.h>
#include <ncore/core/dtype.h>
#include <ncore/core/status.h>
#include <ncore/headeronly/wrappers/tensor.hh>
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
using tests::rand::cloneGenerator;
using tests::rand::expectGeneratorCoreEqual;
using tests::rand::expectGeneratorExactEqual;
using tests::rand::expectUniformValueInRange;
using tests::rand::kExtremeFloatRanges;
using tests::rand::kExtremeReducedRanges;
using tests::rand::kUniformDtypes;
using tests::rand::kUniformSeed;
using tests::rand::kUniformSizes;
using tests::rand::makeGenerator;
using tests::rand::makePatternBytes;
using tests::rand::makeViewOver;
using tests::rand::ScopedTensor;
using tests::rand::uniformCaseFor;
using tests::rand::UniformDtypeCase;
using tests::tensor::DeviceMirror;
using tests::tensor::expectBytesDiffer;
using tests::tensor::expectBytesEqual;
using tests::tensor::tensorVersion;

/// @brief Assert a GPU fill matches CPU bytes, state and sampled range.
void expectGpuUniformMatchesCpu(const UniformDtypeCase &cs, size_t count,
                                std::string_view ctx) {
  SCOPED_TRACE(::testing::Message()
               << ctx << " dtype=" << cs.label << " count=" << count);
  const size_t item = dtype_size(cs.dtype);
  novaStatus_t st{};
  TensorCXX cpu({count}, cs.dtype, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  const uint32_t cpuVersionBefore = tensorVersion(cpu.mutableCTensor());

  DeviceMirror mirror(count, cs.dtype);
  ASSERT_EQ(mirror.st.err, novaSuccess) << messageOf(mirror.st);
  const uint32_t gpuVersionBefore = tensorVersion(mirror.devTen());

  Generator_ cpuGen = makeGenerator(RngEngine::Philox4x32, kDeviceCPU);
  Generator_ gpuGen =
      makeGenerator(RngEngine::Philox4x32, mirror.devTen().device);

  UniformParams cpuParams{
      .ten = &cpu.mutableCTensor(),
      .low = cs.low,
      .high = cs.high,
      .generator = &cpuGen,
  };
  expectOk(uniform(&cpuParams), "cpu parity fill");
  UniformParams gpuParams{
      .ten = &mirror.devTen(),
      .low = cs.low,
      .high = cs.high,
      .generator = &gpuGen,
  };
  expectOk(uniform(&gpuParams), "gpu parity fill");
  EXPECT_EQ(tensorVersion(cpu.mutableCTensor()),
            cpuVersionBefore + uint32_t{1});
  EXPECT_EQ(tensorVersion(mirror.devTen()), gpuVersionBefore + uint32_t{1});

  mirror.fetch();
  expectBytesEqual(cpu.mutableCTensor().data.data, mirror.homeTen().data.data,
                   count * item, "cpu/gpu bytes differ");
  expectGeneratorExactEqual(gpuGen, cpuGen, "cpu/gpu generator fields");

  const unsigned char *cpuBytes = cpu.mutableCTensor().data.data;
  for (size_t i = 0; i < count; ++i) {
    expectUniformValueInRange(cs.dtype, cs.low, cs.high, cpuBytes + (i * item),
                              "sample range");
  }
}

/// @brief Compare a GPU view fill with the identical CPU view fill.
void checkGpuViewCase(const UniformDtypeCase &cs, size_t backing,
                      const std::vector<size_t> &shape,
                      const std::vector<size_t> &strides, size_t offset,
                      std::string_view ctx) {
  SCOPED_TRACE(ctx);
  const size_t item = dtype_size(cs.dtype);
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
           "view base h2d");

  ScopedTensor cpuView =
      makeViewOver(&cpuBase.mutableCTensor(), shape, strides, offset, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  ScopedTensor gpuView =
      makeViewOver(&gpuBase.mutableCTensor(), shape, strides, offset, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);

  Generator_ cpuGen = makeGenerator(RngEngine::Philox4x32, kDeviceCPU);
  Generator_ gpuGen =
      makeGenerator(RngEngine::Philox4x32, gpuBase.mutableCTensor().device);
  UniformParams cpuParams{
      .ten = cpuView.get(),
      .low = cs.low,
      .high = cs.high,
      .generator = &cpuGen,
  };
  expectOk(uniform(&cpuParams), "cpu view fill");
  UniformParams gpuParams{
      .ten = gpuView.get(),
      .low = cs.low,
      .high = cs.high,
      .generator = &gpuGen,
  };
  expectOk(uniform(&gpuParams), "gpu view fill");

  expectOk(transf_tensor_from_device(&gpuBase.mutableCTensor(),
                                     &gpuHome.mutableCTensor(), false),
           "fetch gpu view base");
  expectBytesEqual(cpuBase.mutableCTensor().data.data,
                   gpuHome.mutableCTensor().data.data, pattern.size(),
                   "gpu view differs from cpu view");
  expectGeneratorExactEqual(gpuGen, cpuGen, "gpu view generator state");
}

/// @brief Assert one rejected GPU uniform leaves buffers and state intact.
void checkGpuUniformRejection(DType_ dtype, float low, float high,
                              novaError_t expected, std::string_view ctx) {
  SCOPED_TRACE(ctx);
  novaStatus_t st{};
  TensorCXX ten({4U}, dtype, kDeviceGPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  TensorCXX home({4U}, dtype, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  const auto pattern = makePatternBytes(ten.mutableCTensor().size *
                                        ten.mutableCTensor().item_size);
  expectOk(transfer_to(kDeviceCPU, ten.mutableCTensor().device, pattern.data(),
                       ten.mutableCTensor().data.data, pattern.size(), false),
           "rejection pattern h2d");
  Generator_ gen =
      makeGenerator(RngEngine::Philox4x32, ten.mutableCTensor().device);
  Generator_ before = cloneGenerator(gen);
  const uint32_t versionBefore = tensorVersion(ten.mutableCTensor());
  UniformParams params{
      .ten = &ten.mutableCTensor(),
      .low = low,
      .high = high,
      .generator = &gen,
  };
  expectError(uniform(&params), expected, ctx);
  EXPECT_EQ(tensorVersion(ten.mutableCTensor()), versionBefore);
  expectGeneratorExactEqual(gen, before, ctx);
  expectOk(transf_tensor_from_device(&ten.mutableCTensor(),
                                     &home.mutableCTensor(), false),
           "fetch rejected pattern");
  expectBytesEqual(home.mutableCTensor().data.data, pattern.data(),
                   pattern.size(), "rejected gpu uniform wrote buffer");
}

/// @brief GPU fills match CPU bytes and generator fields for all dtypes and tails.
TEST(RngUniformGpuParity, MatchesCpuBitwiseForAllDtypesAndSizes) {
  NOVA_TEST_REQUIRE_GPU();
  for (const UniformDtypeCase &cs : kUniformDtypes) {
    for (const size_t count : kUniformSizes) {
      expectGpuUniformMatchesCpu(cs, count, "canonical");
    }
  }
}

/// @brief Extreme grid-clamped ranges match CPU bytes and state at block sizes.
TEST(RngUniformGpuParity, ExtremeGridBoundsMatchCpu) {
  NOVA_TEST_REQUIRE_GPU();
  constexpr std::array<size_t, 6> kExtremeSizes{
      1U, 5U, 17U, 33U, 257U, 4100U,
  };
  for (const UniformDtypeCase &cs : kExtremeReducedRanges) {
    for (const size_t count : kExtremeSizes) {
      expectGpuUniformMatchesCpu(cs, count, "extreme reduced");
    }
  }
  for (const UniformDtypeCase &cs : kExtremeFloatRanges) {
    for (const size_t count : kExtremeSizes) {
      expectGpuUniformMatchesCpu(cs, count, "extreme float");
    }
  }
}

/// @brief GPU strided and byte-offset views match the CPU layout result.
TEST(RngUniformGpuParity, StridedAndOffsetViewsMatchCpu) {
  NOVA_TEST_REQUIRE_GPU();
  const UniformDtypeCase &f32 = uniformCaseFor(kFloat32);
  const UniformDtypeCase &f64 = uniformCaseFor(kFloat64);
  const size_t item32 = dtype_size(f32.dtype);
  const size_t item64 = dtype_size(f64.dtype);

  for (const UniformDtypeCase &cs : kUniformDtypes) {
    const size_t item = dtype_size(cs.dtype);
    checkGpuViewCase(cs, 16U, {5U}, {item}, 3U * item, "offset view");
  }

  const UniformDtypeCase &f16 = uniformCaseFor(kFloat16);
  const UniformDtypeCase &bf16 = uniformCaseFor(kBFloat16);
  const size_t item16 = dtype_size(f16.dtype);
  checkGpuViewCase(f16, 33U, {17U}, {item16}, 1U, "f16 unaligned offset view");
  checkGpuViewCase(bf16, 33U, {17U}, {item16}, 1U,
                   "bf16 unaligned offset view");
  for (size_t offset = 1U; offset <= 3U; ++offset) {
    SCOPED_TRACE(::testing::Message() << "f32 unaligned offset=" << offset);
    checkGpuViewCase(f32, 40U, {19U}, {item32}, offset,
                     "f32 unaligned offset view");
  }
  for (size_t offset = 1U; offset <= 7U; ++offset) {
    SCOPED_TRACE(::testing::Message() << "f64 unaligned offset=" << offset);
    checkGpuViewCase(f64, 28U, {11U}, {item64}, offset,
                     "f64 unaligned offset view");
  }
  const UniformDtypeCase &fp8e4m3 = uniformCaseFor(kFloat8E4M3fn);
  const UniformDtypeCase &fp8e5m2 = uniformCaseFor(kFloat8E5M2);
  const size_t item8 = dtype_size(fp8e4m3.dtype);
  for (size_t offset = 1U; offset <= 15U; ++offset) {
    SCOPED_TRACE(::testing::Message() << "fp8 unaligned offset=" << offset);
    checkGpuViewCase(fp8e4m3, 64U, {33U}, {item8}, offset,
                     "fp8e4m3 unaligned offset view");
    checkGpuViewCase(fp8e5m2, 64U, {33U}, {item8}, offset,
                     "fp8e5m2 unaligned offset view");
  }

  checkGpuViewCase(f32, 20U, {5U, 4U}, {item32, 5U * item32}, 0U,
                   "transpose view");
  checkGpuViewCase(f32, 24U, {4U, 2U, 3U}, {item32, 12U * item32, 4U * item32},
                   0U, "permute view");
  checkGpuViewCase(f32, 24U, {2U, 4U}, {6U * item32, item32}, 7U * item32,
                   "sliced rows");
  checkGpuViewCase(f64, 24U, {2U, 4U}, {6U * item64, item64}, 7U * item64,
                   "f64 sliced rows");
  checkGpuViewCase(f32, 20U, {5U, 2U}, {4U * item32, 2U * item32}, 0U,
                   "sliced columns");
  checkGpuViewCase(f32, 60U, {2U, 3U, 2U},
                   {20U * item32, 5U * item32, 2U * item32}, 21U * item32,
                   "3D strided view");
}

/// @brief GPU expanded and overlapping views fail before touching storage.
TEST(RngUniformGpuParity, RejectsExpandedAndOverlappingGpuViews) {
  NOVA_TEST_REQUIRE_GPU();
  const UniformDtypeCase &cs = uniformCaseFor(kFloat32);
  const size_t item = dtype_size(cs.dtype);
  constexpr size_t kBacking = 16;
  struct LayoutCase {
    std::vector<size_t> shape;   ///< View extents.
    std::vector<size_t> strides; ///< Byte strides.
    size_t offset;               ///< Byte offset into the backing storage.
    const char *label;           ///< Trace label.
  };
  const std::array<LayoutCase, 2> cases{
      {
          LayoutCase{
              .shape = {2U, 4U},
              .strides = {0U, item},
              .offset = 0U,
              .label = "gpu expanded stride zero",
          },
          LayoutCase{
              .shape = {3U, 4U},
              .strides = {2U * item, item},
              .offset = 0U,
              .label = "gpu overlapping stride",
          },
      },
  };

  for (const LayoutCase &lc : cases) {
    SCOPED_TRACE(lc.label);
    novaStatus_t st{};
    TensorCXX base({kBacking}, cs.dtype, kDeviceGPU, false, false, &st);
    ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
    TensorCXX home({kBacking}, cs.dtype, kDeviceCPU, false, false, &st);
    ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
    const auto pattern = makePatternBytes(kBacking * item);
    expectOk(transfer_to(kDeviceCPU, base.mutableCTensor().device,
                         pattern.data(), base.mutableCTensor().data.data,
                         pattern.size(), false),
             "reject pattern h2d");
    ScopedTensor view = makeViewOver(&base.mutableCTensor(), lc.shape,
                                     lc.strides, lc.offset, &st);
    ASSERT_EQ(st.err, novaSuccess) << messageOf(st);

    Generator_ gen =
        makeGenerator(RngEngine::Philox4x32, base.mutableCTensor().device);
    Generator_ untouched =
        makeGenerator(RngEngine::Philox4x32, base.mutableCTensor().device);
    const uint32_t versionBefore = tensorVersion(*view.get());
    UniformParams params{
        .ten = view.get(),
        .low = cs.low,
        .high = cs.high,
        .generator = &gen,
    };
    expectError(uniform(&params), novaInvalidMemoryLayout, "gpu layout");
    EXPECT_EQ(tensorVersion(*view.get()), versionBefore);
    expectGeneratorExactEqual(gen, untouched,
                              "gpu rejected layout touched gen");
    expectOk(transf_tensor_from_device(&base.mutableCTensor(),
                                       &home.mutableCTensor(), false),
             "fetch rejected pattern");
    expectBytesEqual(home.mutableCTensor().data.data, pattern.data(),
                     pattern.size(), "gpu rejected layout wrote buffer");
  }
}

/// @brief GPU invalid dtypes and bounds fail without changing buffer or state.
TEST(RngUniformGpuParity, RejectsInvalidDtypesAndBounds) {
  NOVA_TEST_REQUIRE_GPU();
  checkGpuUniformRejection(kFloat4E2M1fn, 0.0F, 1.0F, novaNotImplemented,
                           "gpu fp4 storage-only");
  checkGpuUniformRejection(kFloat8E8M0fnu, 0.0F, 1.0F, novaNotImplemented,
                           "gpu e8m0 storage-only");
  checkGpuUniformRejection(kSigned32, 0.0F, 1.0F, novaInvalidDtype,
                           "gpu signed32");
  checkGpuUniformRejection(kQSigned8, 0.0F, 1.0F, novaInvalidDtype,
                           "gpu qint8");

  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  checkGpuUniformRejection(kFloat32, 2.0F, 1.0F, novaInvalidValue,
                           "gpu reversed bounds");
  checkGpuUniformRejection(kFloat32, nan, 1.0F, novaInvalidValue,
                           "gpu nan low");
  checkGpuUniformRejection(kFloat32, 0.0F, nan, novaInvalidValue,
                           "gpu nan high");
  checkGpuUniformRejection(kFloat32, -inf, 0.0F, novaInvalidValue,
                           "gpu unrepresentable f32 range");
  checkGpuUniformRejection(kFloat8E4M3fn, 500.0F, 600.0F, novaInvalidValue,
                           "gpu unrepresentable fp8 range");
}

/// @brief GPU zero-size invalid ranges fail before the empty success path.
TEST(RngUniformGpuParity, ZeroSizeInvalidRangeRejectedBeforeEmptyReturn) {
  NOVA_TEST_REQUIRE_GPU();
  struct RangeCase {
    DType_ dtype;      ///< Destination dtype of the range check.
    float low;         ///< Lower bound under test.
    float high;        ///< Upper bound under test.
    const char *label; ///< Trace label.
  };
  const float inf = std::numeric_limits<float>::infinity();
  const std::array<RangeCase, 2> cases{
      {
          {
              .dtype = kFloat32,
              .low = -inf,
              .high = 0.0F,
              .label = "gpu f32 -inf..0",
          },
          {
              .dtype = kFloat8E4M3fn,
              .low = 500.0F,
              .high = 600.0F,
              .label = "gpu fp8 out of range",
          },
      },
  };
  for (const RangeCase &rc : cases) {
    SCOPED_TRACE(rc.label);
    novaStatus_t st{};
    TensorCXX ten({0U}, rc.dtype, kDeviceGPU, false, false, &st);
    ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
    Generator_ gen =
        makeGenerator(RngEngine::Philox4x32, ten.mutableCTensor().device);
    Generator_ before = cloneGenerator(gen);
    const uint32_t versionBefore = tensorVersion(ten.mutableCTensor());
    UniformParams params{
        .ten = &ten.mutableCTensor(),
        .low = rc.low,
        .high = rc.high,
        .generator = &gen,
    };
    expectError(uniform(&params), novaInvalidValue,
                "gpu zero-size invalid range");
    EXPECT_EQ(tensorVersion(ten.mutableCTensor()), versionBefore);
    expectGeneratorExactEqual(gen, before,
                              "gpu zero-size invalid range touched generator");
  }
}

/// @brief A GPU handle carrying Xoshiro is rejected before planning.
TEST(RngUniformGpuParity, RejectsXoshiroEngineOnGpuUniform) {
  NOVA_TEST_REQUIRE_GPU();
  const UniformDtypeCase &cs = uniformCaseFor(kFloat32);
  const size_t item = dtype_size(cs.dtype);
  novaStatus_t st{};
  TensorCXX ten({4U}, cs.dtype, kDeviceGPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  TensorCXX home({4U}, cs.dtype, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  const auto pattern = makePatternBytes(4U * item);
  expectOk(transfer_to(kDeviceCPU, ten.mutableCTensor().device, pattern.data(),
                       ten.mutableCTensor().data.data, pattern.size(), false),
           "xoshiro pattern h2d");

  Generator_ gen =
      makeGenerator(RngEngine::Philox4x32, ten.mutableCTensor().device);
  gen.engine = RngEngine::Xoshiro256;
  const Generator_ before = gen;
  const uint32_t versionBefore = tensorVersion(ten.mutableCTensor());
  UniformParams params{
      .ten = &ten.mutableCTensor(),
      .low = cs.low,
      .high = cs.high,
      .generator = &gen,
  };
  expectError(uniform(&params), novaInvalidValue,
              "xoshiro engine on gpu uniform");
  EXPECT_EQ(tensorVersion(ten.mutableCTensor()), versionBefore);
  expectGeneratorExactEqual(gen, before, "xoshiro rejection touched gen");
  expectOk(transf_tensor_from_device(&ten.mutableCTensor(),
                                     &home.mutableCTensor(), false),
           "fetch xoshiro pattern");
  expectBytesEqual(home.mutableCTensor().data.data, pattern.data(),
                   pattern.size(), "xoshiro rejection wrote buffer");
}

/// @brief Single-grid and adjacent ranges match CPU bit for bit.
TEST(RngUniformGpuParity, DegenerateRangesMatchCpu) {
  NOVA_TEST_REQUIRE_GPU();
  struct RangeCase {
    DType_ dtype;      ///< Destination dtype of the range check.
    float low;         ///< Lower bound under test.
    float high;        ///< Upper bound under test.
    const char *label; ///< Trace label.
  };
  const float nextOne = std::nextafter(1.0F, 2.0F);
  const std::array<RangeCase, 6> cases{
      {
          {
              .dtype = kFloat32,
              .low = 1.0F,
              .high = nextOne,
              .label = "f32 adjacent",
          },
          {
              .dtype = kFloat64,
              .low = 1.0F,
              .high = nextOne,
              .label = "f64 adjacent float bounds",
          },
          {
              .dtype = kFloat16,
              .low = 1.0F,
              .high = 1.0001F,
              .label = "f16 single grid",
          },
          {
              .dtype = kBFloat16,
              .low = 1.0F,
              .high = 1.001F,
              .label = "bf16 single grid",
          },
          {
              .dtype = kFloat8E4M3fn,
              .low = 1.0F,
              .high = 1.01F,
              .label = "fp8e4m3 single grid",
          },
          {
              .dtype = kFloat8E5M2,
              .low = 1.0F,
              .high = 1.01F,
              .label = "fp8e5m2 single grid",
          },
      },
  };
  constexpr size_t kCount = 9;
  for (const RangeCase &rc : cases) {
    SCOPED_TRACE(rc.label);
    const size_t item = dtype_size(rc.dtype);
    novaStatus_t st{};
    TensorCXX cpu({kCount}, rc.dtype, kDeviceCPU, false, false, &st);
    ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
    DeviceMirror mirror(kCount, rc.dtype);
    ASSERT_EQ(mirror.st.err, novaSuccess) << messageOf(mirror.st);
    Generator_ cpuGen = makeGenerator(RngEngine::Philox4x32, kDeviceCPU);
    Generator_ gpuGen =
        makeGenerator(RngEngine::Philox4x32, mirror.devTen().device);
    UniformParams cpuParams{
        .ten = &cpu.mutableCTensor(),
        .low = rc.low,
        .high = rc.high,
        .generator = &cpuGen,
    };
    expectOk(uniform(&cpuParams), "cpu degenerate uniform");
    UniformParams gpuParams{
        .ten = &mirror.devTen(),
        .low = rc.low,
        .high = rc.high,
        .generator = &gpuGen,
    };
    expectOk(uniform(&gpuParams), "gpu degenerate uniform");
    mirror.fetch();
    expectBytesEqual(cpu.mutableCTensor().data.data, mirror.homeTen().data.data,
                     kCount * item, "degenerate cpu/gpu bytes differ");
    expectGeneratorExactEqual(gpuGen, cpuGen, "degenerate generator state");
    const unsigned char *bytes = cpu.mutableCTensor().data.data;
    for (size_t i = 0; i < kCount; ++i) {
      expectUniformValueInRange(rc.dtype, rc.low, rc.high, bytes + (i * item),
                                "degenerate range");
    }
  }
}

/// @brief The GPU default generator matches an explicit stream reference.
TEST(RngUniformGpuParity, DefaultGeneratorMatchesExplicitReference) {
  NOVA_TEST_REQUIRE_GPU();
  constexpr size_t kCount = 11;
  const UniformDtypeCase &cs = uniformCaseFor(kFloat32);
  const size_t item = dtype_size(cs.dtype);
  expectOk(manual_seed(kUniformSeed), "seed defaults");

  novaStatus_t st{};
  DeviceMirror first(kCount, cs.dtype);
  ASSERT_EQ(first.st.err, novaSuccess) << messageOf(first.st);
  Generator_ before{};
  expectOk(default_generator(first.devTen().device, &before), "default before");
  EXPECT_EQ(before.seed, kUniformSeed);
  EXPECT_EQ(before.subsequence, uint64_t{0});
  EXPECT_EQ(before.offset, uint64_t{0});

  Generator_ refGen = makeGenerator(RngEngine::Philox4x32, kDeviceCPU,
                                    kUniformSeed, uint64_t{0});
  TensorCXX refFirst({kCount}, cs.dtype, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  UniformParams refFirstParams{
      .ten = &refFirst.mutableCTensor(),
      .low = cs.low,
      .high = cs.high,
      .generator = &refGen,
  };
  expectOk(uniform(&refFirstParams), "reference first");
  UniformParams firstParams{
      .ten = &first.devTen(),
      .low = cs.low,
      .high = cs.high,
      .generator = nullptr,
  };
  expectOk(uniform(&firstParams), "gpu default first");
  first.fetch();
  expectBytesEqual(refFirst.mutableCTensor().data.data,
                   first.homeTen().data.data, kCount * item,
                   "gpu default first fill bytes");
  Generator_ afterFirst{};
  expectOk(default_generator(first.devTen().device, &afterFirst),
           "default after first");
  EXPECT_EQ(afterFirst.offset, static_cast<uint64_t>(kCount));
  expectGeneratorExactEqual(afterFirst, refGen, "gpu default first state");

  DeviceMirror second(kCount, cs.dtype);
  ASSERT_EQ(second.st.err, novaSuccess) << messageOf(second.st);
  TensorCXX refSecond({kCount}, cs.dtype, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  UniformParams refSecondParams{
      .ten = &refSecond.mutableCTensor(),
      .low = cs.low,
      .high = cs.high,
      .generator = &refGen,
  };
  expectOk(uniform(&refSecondParams), "reference second");
  UniformParams secondParams{
      .ten = &second.devTen(),
      .low = cs.low,
      .high = cs.high,
      .generator = nullptr,
  };
  expectOk(uniform(&secondParams), "gpu default second");
  second.fetch();
  expectBytesEqual(refSecond.mutableCTensor().data.data,
                   second.homeTen().data.data, kCount * item,
                   "gpu default second fill bytes");
  expectBytesDiffer(first.homeTen().data.data, second.homeTen().data.data,
                    kCount * item, "successive default fills repeated values");
  Generator_ afterSecond{};
  expectOk(default_generator(second.devTen().device, &afterSecond),
           "default after second");
  EXPECT_EQ(afterSecond.offset, kCount * 2U);
  expectGeneratorExactEqual(afterSecond, refGen, "gpu default second state");
}

/// @brief Snapshot restore at a block boundary reproduces the next uniform fill.
TEST(RngUniformGpuParity, SnapshotAtBlockBoundaryReproducesNextFill) {
  NOVA_TEST_REQUIRE_GPU();
  const std::array<DType_, 2> dtypes{kFloat32, kFloat64};
  const std::array<size_t, 2> units{4U, 2U};
  for (size_t index = 0; index < dtypes.size(); ++index) {
    const UniformDtypeCase &cs = uniformCaseFor(dtypes[index]);
    const size_t count = units[index];
    const size_t item = dtype_size(cs.dtype);
    SCOPED_TRACE(::testing::Message()
                 << "dtype=" << cs.label << " count=" << count);
    DeviceMirror boundary(count, cs.dtype);
    ASSERT_EQ(boundary.st.err, novaSuccess) << messageOf(boundary.st);
    Generator_ gen =
        makeGenerator(RngEngine::Philox4x32, boundary.devTen().device);
    UniformParams boundaryParams{
        .ten = &boundary.devTen(),
        .low = cs.low,
        .high = cs.high,
        .generator = &gen,
    };
    expectOk(uniform(&boundaryParams), "block boundary fill");
    EXPECT_EQ(gen.lane_count, 0U);

    std::array<uint64_t, 16> snap{};
    size_t capacity = snap.size();
    expectOk(generator_get_state(&gen, snap.data(), &capacity), "snapshot");
    ASSERT_EQ(capacity, size_t{7});

    DeviceMirror next(count, cs.dtype);
    ASSERT_EQ(next.st.err, novaSuccess) << messageOf(next.st);
    UniformParams nextParams{
        .ten = &next.devTen(),
        .low = cs.low,
        .high = cs.high,
        .generator = &gen,
    };
    expectOk(uniform(&nextParams), "next fill");
    next.fetch();
    const std::vector<unsigned char> expected(
        next.homeTen().data.data, next.homeTen().data.data + (count * item));

    Generator_ restored{};
    expectOk(generator_init(&restored, RngEngine::Philox4x32, gen.device,
                            gen.seed, gen.subsequence),
             "restored init");
    expectOk(generator_set_state(&restored, snap.data(), capacity), "restore");
    EXPECT_EQ(restored.lane_count, 0U);

    DeviceMirror restoredMirror(count, cs.dtype);
    ASSERT_EQ(restoredMirror.st.err, novaSuccess)
        << messageOf(restoredMirror.st);
    UniformParams restoredParams{
        .ten = &restoredMirror.devTen(),
        .low = cs.low,
        .high = cs.high,
        .generator = &restored,
    };
    expectOk(uniform(&restoredParams), "restored fill");
    restoredMirror.fetch();
    expectBytesEqual(expected.data(), restoredMirror.homeTen().data.data,
                     expected.size(), "restored fill bytes differ");
    expectGeneratorExactEqual(restored, gen, "restored state after fill");
  }
}

/// @brief An engine-stream read observes the queued uniform fill without host sync.
TEST(RngUniformGpuParity, EngineStreamOrdersFillBeforeFetch) {
  NOVA_TEST_REQUIRE_GPU();
  const UniformDtypeCase &cs = uniformCaseFor(kFloat32);
  const size_t item = dtype_size(cs.dtype);
  constexpr size_t kFirst = 5;
  constexpr size_t kSecond = 7;
  novaStatus_t st{};
  DeviceMirror first(kFirst, cs.dtype);
  DeviceMirror second(kSecond, cs.dtype);
  ASSERT_EQ(first.st.err, novaSuccess) << messageOf(first.st);
  ASSERT_EQ(second.st.err, novaSuccess) << messageOf(second.st);
  TensorCXX cpuFirst({kFirst}, cs.dtype, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  TensorCXX cpuSecond({kSecond}, cs.dtype, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);

  Generator_ cpuGen = makeGenerator(RngEngine::Philox4x32, kDeviceCPU);
  Generator_ gpuGen =
      makeGenerator(RngEngine::Philox4x32, first.devTen().device);
  UniformParams cpuFirstParams{
      .ten = &cpuFirst.mutableCTensor(),
      .low = cs.low,
      .high = cs.high,
      .generator = &cpuGen,
  };
  expectOk(uniform(&cpuFirstParams), "cpu first");
  UniformParams gpuFirstParams{
      .ten = &first.devTen(),
      .low = cs.low,
      .high = cs.high,
      .generator = &gpuGen,
  };
  expectOk(uniform(&gpuFirstParams), "gpu first");
  UniformParams cpuSecondParams{
      .ten = &cpuSecond.mutableCTensor(),
      .low = cs.low,
      .high = cs.high,
      .generator = &cpuGen,
  };
  expectOk(uniform(&cpuSecondParams), "cpu second");
  UniformParams gpuSecondParams{
      .ten = &second.devTen(),
      .low = cs.low,
      .high = cs.high,
      .generator = &gpuGen,
  };
  expectOk(uniform(&gpuSecondParams), "gpu second");

  // Fetching immediately through the engine-stream transfer path must observe
  // the queued fills without any runtime synchronize call here.
  first.fetch();
  second.fetch();
  expectBytesEqual(cpuFirst.mutableCTensor().data.data,
                   first.homeTen().data.data, kFirst * item,
                   "first ordered fill bytes");
  expectBytesEqual(cpuSecond.mutableCTensor().data.data,
                   second.homeTen().data.data, kSecond * item,
                   "second ordered fill bytes");
  expectGeneratorCoreEqual(gpuGen, cpuGen, "ordered fills generator state");
}

/// @brief GPU zero-size fills bump version without touching bytes or state.
TEST(RngUniformGpuParity, ZeroSizeFillLeavesPatternAndStateUntouched) {
  NOVA_TEST_REQUIRE_GPU();
  const UniformDtypeCase &cs = uniformCaseFor(kFloat32);
  const size_t item = dtype_size(cs.dtype);
  constexpr size_t kBacking = 8;
  novaStatus_t st{};
  TensorCXX base({kBacking}, cs.dtype, kDeviceGPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  TensorCXX home({kBacking}, cs.dtype, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  const auto pattern = makePatternBytes(kBacking * item);
  expectOk(transfer_to(kDeviceCPU, base.mutableCTensor().device, pattern.data(),
                       base.mutableCTensor().data.data, pattern.size(), false),
           "zero pattern h2d");

  ScopedTensor zeroView =
      makeViewOver(&base.mutableCTensor(), {0U}, {item}, 0U, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  ASSERT_EQ(zeroView.get()->size, size_t{0});

  Generator_ gen =
      makeGenerator(RngEngine::Philox4x32, base.mutableCTensor().device);
  Generator_ before = cloneGenerator(gen);
  const uint32_t viewVersionBefore = tensorVersion(*zeroView.get());
  UniformParams params{
      .ten = zeroView.get(),
      .low = cs.low,
      .high = cs.high,
      .generator = &gen,
  };
  expectOk(uniform(&params), "gpu zero-size view fill");
  EXPECT_EQ(tensorVersion(*zeroView.get()), viewVersionBefore + uint32_t{1});
  expectGeneratorExactEqual(gen, before, "gpu zero-size view advanced gen");
  expectOk(transf_tensor_from_device(&base.mutableCTensor(),
                                     &home.mutableCTensor(), false),
           "fetch gpu zero pattern");
  expectBytesEqual(home.mutableCTensor().data.data, pattern.data(),
                   pattern.size(), "gpu zero-size view wrote buffer");
  EXPECT_EQ(tensorVersion(base.mutableCTensor()),
            viewVersionBefore + uint32_t{1});

  TensorCXX empty({0U}, cs.dtype, kDeviceGPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  Generator_ defaultBefore{};
  expectOk(default_generator(empty.mutableCTensor().device, &defaultBefore),
           "gpu default before");
  UniformParams emptyParams{
      .ten = &empty.mutableCTensor(),
      .low = cs.low,
      .high = cs.high,
      .generator = nullptr,
  };
  expectOk(uniform(&emptyParams), "gpu empty default fill");
  EXPECT_EQ(tensorVersion(empty.mutableCTensor()), uint32_t{1});
  Generator_ defaultAfter{};
  expectOk(default_generator(empty.mutableCTensor().device, &defaultAfter),
           "gpu default after");
  expectGeneratorExactEqual(defaultAfter, defaultBefore,
                            "gpu zero-size advanced default generator");
}

} // namespace

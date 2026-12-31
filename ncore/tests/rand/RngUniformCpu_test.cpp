/**
 * @file RngUniformCpu_test.cpp
 * @brief CPU public uniform fills: dtypes, tails, splits, offsets and layouts.
 */

#include <gtest/gtest.h>

#include <array>
#include <cmath>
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
#include <ncore/rand/generator.h>
#include <ncore/rand/uniform.h>
#include <ncore/tensor.h>
#include <ncore/threading/parallel.h>
#include <ncore/threading/threads.h>

#include <tests/common/Status.hpp>
#include <tests/tensor/TensorUtils.hpp>

#include <tests/rand/RngUniformTestUtils.hpp>

namespace {

using ncore::wrappers::TensorCXX;
using tests::common::expectError;
using tests::common::expectOk;
using tests::common::messageOf;
using tests::rand::cloneGenerator;
using tests::rand::expectGeneratorExactEqual;
using tests::rand::expectUniformValueInRange;
using tests::rand::kExtremeReducedRanges;
using tests::rand::kUniformDtypes;
using tests::rand::kUniformSeed;
using tests::rand::kUniformSizes;
using tests::rand::logicalByteOffset;
using tests::rand::makeGenerator;
using tests::rand::makePatternBytes;
using tests::rand::makeViewOver;
using tests::rand::ScopedTensor;
using tests::rand::uniformCaseFor;
using tests::rand::UniformDtypeCase;
using tests::tensor::expectBytesDiffer;
using tests::tensor::expectBytesEqual;
using tests::tensor::tensorVersion;

/// @brief Build the oracle bytes from the raw engine stream and shared math.
std::vector<unsigned char> makeCpuOracleBytes(const UniformDtypeCase &cs,
                                              RngEngine engine, size_t count,
                                              Generator_ *refGen) {
  *refGen = makeGenerator(engine, kDeviceCPU);
  const size_t item = dtype_size(cs.dtype);
  std::vector<unsigned char> out(count * item);
  switch (cs.dtype.tag) {
  case Float32: {
    UniformRangeU32 range{};
    if (!uniform_range_f32(cs.low, cs.high, &range)) {
      ADD_FAILURE() << "f32 range did not resolve";
      return out;
    }
    std::vector<uint32_t> raw(count);
    expectOk(generator_fill_u32(refGen, raw.data(), count), "oracle u32");
    for (size_t i = 0; i < count; ++i) {
      const float value = uniform_sample_f32(raw[i], &range);
      std::memcpy(out.data() + (i * item), &value, item);
    }
    return out;
  }
  case Float64: {
    double base = 0.0;
    double span = 0.0;
    if (!uniform_range_f64(cs.low, cs.high, &base, &span)) {
      ADD_FAILURE() << "f64 range did not resolve";
      return out;
    }
    std::vector<uint64_t> raw(count);
    expectOk(generator_fill_u64(refGen, raw.data(), count), "oracle u64");
    for (size_t i = 0; i < count; ++i) {
      const double value = uniform_sample_f64(raw[i], base, span);
      std::memcpy(out.data() + (i * item), &value, item);
    }
    return out;
  }
  case Float16: {
    UniformRangeU32 range{};
    if (!uniform_range_narrow(cs.low, cs.high, uniform_fp16_value,
                              uniform_fp16_pattern, UNIFORM_GRID_MASK_16,
                              UNIFORM_FP16_MAX_FINITE, &range)) {
      ADD_FAILURE() << "f16 range did not resolve";
      return out;
    }
    std::vector<uint32_t> raw(count);
    expectOk(generator_fill_u32(refGen, raw.data(), count), "oracle f16");
    for (size_t i = 0; i < count; ++i) {
      const float16 value = uniform_sample_fp16(raw[i], &range);
      std::memcpy(out.data() + (i * item), &value, item);
    }
    return out;
  }
  case BFloat16: {
    UniformRangeU32 range{};
    if (!uniform_range_narrow(cs.low, cs.high, uniform_bf16_value,
                              uniform_bf16_pattern, UNIFORM_GRID_MASK_16,
                              UNIFORM_BF16_MAX_FINITE, &range)) {
      ADD_FAILURE() << "bf16 range did not resolve";
      return out;
    }
    std::vector<uint32_t> raw(count);
    expectOk(generator_fill_u32(refGen, raw.data(), count), "oracle bf16");
    for (size_t i = 0; i < count; ++i) {
      const uint16_t bits =
          uniform_bf16_pattern(uniform_clamped_sample_f32(raw[i], &range));
      std::memcpy(out.data() + (i * item), &bits, item);
    }
    return out;
  }
  case Float8E4M3fn: {
    UniformRangeU32 range{};
    if (!uniform_range_narrow(cs.low, cs.high, uniform_fp8e4m3_value,
                              uniform_fp8e4m3_pattern, UNIFORM_GRID_MASK_8,
                              UNIFORM_FP8E4M3_MAX_FINITE, &range)) {
      ADD_FAILURE() << "fp8e4m3 range did not resolve";
      return out;
    }
    std::vector<uint32_t> raw(count);
    expectOk(generator_fill_u32(refGen, raw.data(), count), "oracle fp8e4m3");
    for (size_t i = 0; i < count; ++i) {
      const float8_e4m3fn value = uniform_sample_fp8e4m3(raw[i], &range);
      std::memcpy(out.data() + (i * item), &value, item);
    }
    return out;
  }
  case Float8E5M2: {
    UniformRangeU32 range{};
    if (!uniform_range_narrow(cs.low, cs.high, uniform_fp8e5m2_value,
                              uniform_fp8e5m2_pattern, UNIFORM_GRID_MASK_8,
                              UNIFORM_FP8E5M2_MAX_FINITE, &range)) {
      ADD_FAILURE() << "fp8e5m2 range did not resolve";
      return out;
    }
    std::vector<uint32_t> raw(count);
    expectOk(generator_fill_u32(refGen, raw.data(), count), "oracle fp8e5m2");
    for (size_t i = 0; i < count; ++i) {
      const float8_e5m2 value = uniform_sample_fp8e5m2(raw[i], &range);
      std::memcpy(out.data() + (i * item), &value, item);
    }
    return out;
  }
  default:
    ADD_FAILURE() << "oracle asked for unsupported dtype";
    return out;
  }
}

/// @brief Assert a CPU fill matches the raw-stream oracle and generator state.
void expectCpuUniformMatchesOracle(const UniformDtypeCase &cs, RngEngine engine,
                                   size_t count, std::string_view ctx) {
  SCOPED_TRACE(::testing::Message()
               << ctx << " dtype=" << cs.label
               << " engine=" << static_cast<int>(engine) << " count=" << count);
  const size_t item = dtype_size(cs.dtype);
  novaStatus_t st{};
  TensorCXX ten({count}, cs.dtype, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  Generator_ gen = makeGenerator(engine, kDeviceCPU);
  Generator_ refGen{};
  const std::vector<unsigned char> expected =
      makeCpuOracleBytes(cs, engine, count, &refGen);
  ASSERT_EQ(expected.size(), count * item);

  const uint32_t versionBefore = tensorVersion(ten.mutableCTensor());
  UniformParams params{
      .ten = &ten.mutableCTensor(),
      .low = cs.low,
      .high = cs.high,
      .generator = &gen,
  };
  const novaStatus_t result = uniform(&params);
  expectOk(result, "cpu uniform");
  if (result.err != novaSuccess) {
    return;
  }
  EXPECT_EQ(tensorVersion(ten.mutableCTensor()), versionBefore + uint32_t{1});

  const unsigned char *actual = ten.mutableCTensor().data.data;
  expectBytesEqual(actual, expected.data(), expected.size(),
                   "public uniform differs from raw-stream oracle");
  for (size_t i = 0; i < count; ++i) {
    expectUniformValueInRange(cs.dtype, cs.low, cs.high, actual + (i * item),
                              "sample range");
  }
  expectGeneratorExactEqual(gen, refGen, "post-fill generator state");
}

/// @brief Fill a host tensor's backing bytes with @p pattern.
void stampPattern(TensorCXX &ten, const std::vector<unsigned char> &pattern) {
  Tensor &ct = ten.mutableCTensor();
  ASSERT_EQ(pattern.size(), ct.size * ct.item_size);
  std::memcpy(ct.data.data, pattern.data(), pattern.size());
}

/// @brief Build @p count encoded 1.0 samples, or a failure for odd dtypes.
std::vector<unsigned char> constantOneBytes(DType_ dtype, size_t count) {
  const size_t item = dtype_size(dtype);
  std::array<unsigned char, 8> raw{};
  switch (dtype.tag) {
  case Float32: {
    const float value = 1.0F;
    std::memcpy(raw.data(), &value, item);
    break;
  }
  case Float16: {
    const uint16_t bits = uniform_fp16_pattern(1.0F);
    std::memcpy(raw.data(), &bits, item);
    break;
  }
  case BFloat16: {
    const uint16_t bits = uniform_bf16_pattern(1.0F);
    std::memcpy(raw.data(), &bits, item);
    break;
  }
  case Float8E4M3fn: {
    const unsigned int bits = uniform_fp8e4m3_pattern(1.0F);
    raw[0] = static_cast<unsigned char>(bits & 0xFFU);
    break;
  }
  case Float8E5M2: {
    const unsigned int bits = uniform_fp8e5m2_pattern(1.0F);
    raw[0] = static_cast<unsigned char>(bits & 0xFFU);
    break;
  }
  default:
    ADD_FAILURE() << "constant bytes requested for unsupported dtype";
    break;
  }
  std::vector<unsigned char> out(count * item);
  for (size_t i = 0; i < count; ++i) {
    std::memcpy(out.data() + (i * item), raw.data(), item);
  }
  return out;
}

/**
 * @brief Verify a CPU view equals a contiguous reference and guards survive.
 */
void expectCpuViewMatchesContiguous(const UniformDtypeCase &cs,
                                    RngEngine engine, TensorCXX &base,
                                    ScopedTensor &view,
                                    const std::vector<unsigned char> &pattern,
                                    std::string_view ctx) {
  Tensor &viewTen = *view.get();
  Tensor &baseTen = base.mutableCTensor();
  const size_t item = dtype_size(cs.dtype);
  ASSERT_EQ(viewTen.item_size, item) << ctx;
  ASSERT_EQ(viewTen.data.data, baseTen.data.data) << ctx;
  const size_t baseBytes = baseTen.size * baseTen.item_size;
  ASSERT_EQ(pattern.size(), baseBytes) << ctx;

  std::vector<bool> touched(baseBytes, false);
  for (size_t i = 0; i < viewTen.size; ++i) {
    const size_t abs = viewTen.offset + logicalByteOffset(viewTen, i);
    ASSERT_LE(abs + item, baseBytes) << ctx;
    for (size_t b = 0; b < item; ++b) {
      ASSERT_FALSE(touched[abs + b])
          << ctx << " test view overlaps its own elements";
      touched[abs + b] = true;
    }
  }

  std::vector<size_t> shapeVector(viewTen.ndims);
  for (size_t dim = 0; dim < viewTen.ndims; ++dim) {
    shapeVector[dim] = viewTen.shape[dim];
  }
  novaStatus_t st{};
  TensorCXX reference(shapeVector, cs.dtype, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);

  Generator_ viewGen = makeGenerator(engine, kDeviceCPU);
  Generator_ refGen = makeGenerator(engine, kDeviceCPU);
  const uint32_t viewVersionBefore = tensorVersion(viewTen);
  const uint32_t baseVersionBefore = tensorVersion(baseTen);
  UniformParams viewParams{
      .ten = &viewTen,
      .low = cs.low,
      .high = cs.high,
      .generator = &viewGen,
  };
  expectOk(uniform(&viewParams), "view fill");
  EXPECT_EQ(tensorVersion(viewTen), viewVersionBefore + uint32_t{1}) << ctx;
  EXPECT_EQ(tensorVersion(baseTen), baseVersionBefore + uint32_t{1})
      << ctx << " filling a view must bump the shared version";

  UniformParams refParams{
      .ten = &reference.mutableCTensor(),
      .low = cs.low,
      .high = cs.high,
      .generator = &refGen,
  };
  expectOk(uniform(&refParams), "reference fill");
  expectGeneratorExactEqual(viewGen, refGen, ctx);

  const unsigned char *refBytes = reference.mutableCTensor().data.data;
  ASSERT_EQ(reference.mutableCTensor().size, viewTen.size) << ctx;
  for (size_t i = 0; i < viewTen.size; ++i) {
    const size_t abs = viewTen.offset + logicalByteOffset(viewTen, i);
    expectBytesEqual(baseTen.data.data + abs, refBytes + (i * item), item, ctx);
    expectUniformValueInRange(cs.dtype, cs.low, cs.high, refBytes + (i * item),
                              ctx);
  }

  for (size_t b = 0; b < baseBytes; ++b) {
    if (!touched[b]) {
      EXPECT_EQ(baseTen.data.data[b], pattern[b])
          << ctx << " untouched guard byte " << b;
    }
  }
}

/// @brief Temporarily raises the compute thread count and restores it.
struct ScopedComputeThreads {
  uint32_t previous = 1U; ///< Thread count restored by the destructor.

  ScopedComputeThreads() {
    novaStatus_t st{};
    const uint32_t current = get_num_threads_from(ParallelComputeGroup, &st);
    if (st.err == novaSuccess && current >= 1U) {
      previous = current;
    }
  }

  ~ScopedComputeThreads() {
    (void)set_num_threads_to(ParallelComputeGroup, previous);
  }

  /// @brief Set the compute pool thread count and require success.
  static void set(uint32_t threads) {
    expectOk(set_num_threads_to(ParallelComputeGroup, threads),
             "set compute threads");
  }
};

/// @brief Advance a Philox handle until @p laneCount lanes stay parked.
void seedPhiloxLaneState(Generator_ *gen, uint32_t laneCount) {
  size_t rawCount = 0;
  switch (laneCount) {
  case 0U:
    rawCount = 0U;
    break;
  case 1U:
    rawCount = 3U;
    break;
  case 2U:
    rawCount = 6U;
    break;
  case 3U:
    rawCount = 1U;
    break;
  default:
    ADD_FAILURE() << "unsupported seeded lane count " << laneCount;
    return;
  }
  if (rawCount > 0U) {
    std::array<uint32_t, 8> scratch{};
    expectOk(generator_fill_u32(gen, scratch.data(), rawCount),
             "seed parked lanes");
  }
  EXPECT_EQ(gen->lane_count, laneCount);
}

/// @brief Build a guarded view and compare it with a contiguous fill.
void runManualCpuViewCase(const UniformDtypeCase &cs, RngEngine engine,
                          size_t backing, const std::vector<size_t> &shape,
                          const std::vector<size_t> &strides, size_t offset,
                          std::string_view ctx) {
  SCOPED_TRACE(ctx);
  const size_t item = dtype_size(cs.dtype);
  novaStatus_t st{};
  TensorCXX base({backing}, cs.dtype, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  const auto pattern = makePatternBytes(
      backing * item,
      static_cast<unsigned char>(((static_cast<unsigned>(cs.dtype.tag) * 19U) +
                                  static_cast<unsigned>(ctx.size())) &
                                 0xFFU));
  stampPattern(base, pattern);
  ScopedTensor view =
      makeViewOver(&base.mutableCTensor(), shape, strides, offset, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  expectCpuViewMatchesContiguous(cs, engine, base, view, pattern, ctx);
}

/// @brief Matches the raw-stream oracle across supported dtypes and tail sizes.
TEST(RngUniformCpu, MatchesStreamOracleForAllDtypesAndSizes) {
  for (const UniformDtypeCase &cs : kUniformDtypes) {
    for (const RngEngine engine :
         {RngEngine::Philox4x32, RngEngine::Xoshiro256}) {
      for (const size_t count : kUniformSizes) {
        expectCpuUniformMatchesOracle(cs, engine, count, "canonical");
      }
    }
  }
}

/// @brief Extreme grid-clamped ranges match the scalar oracle at SIMD sizes.
TEST(RngUniformCpu, ExtremeGridBoundsMatchStreamOracle) {
  constexpr std::array<size_t, 7> kExtremeSizes{
      1U, 3U, 15U, 16U, 17U, 33U, 257U,
  };
  for (const UniformDtypeCase &cs : kExtremeReducedRanges) {
    for (const RngEngine engine :
         {RngEngine::Philox4x32, RngEngine::Xoshiro256}) {
      for (const size_t count : kExtremeSizes) {
        expectCpuUniformMatchesOracle(cs, engine, count, "extreme");
      }
    }
  }
}

/// @brief Split fills compose to the same bytes and state as one fill.
TEST(RngUniformCpu, SplitFillsJoinWholeFill) {
  constexpr size_t kTotal = 17;
  constexpr std::array<size_t, 4> kCuts{1, 3, 5, 8};

  for (const UniformDtypeCase &cs : kUniformDtypes) {
    const size_t item = dtype_size(cs.dtype);
    for (const RngEngine engine :
         {RngEngine::Philox4x32, RngEngine::Xoshiro256}) {
      for (const size_t first : kCuts) {
        SCOPED_TRACE(::testing::Message()
                     << "dtype=" << cs.label
                     << " engine=" << static_cast<int>(engine)
                     << " split=" << first << "+" << (kTotal - first));
        novaStatus_t st{};
        TensorCXX whole({kTotal}, cs.dtype, kDeviceCPU, false, false, &st);
        ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
        TensorCXX split({kTotal}, cs.dtype, kDeviceCPU, false, false, &st);
        ASSERT_EQ(st.err, novaSuccess) << messageOf(st);

        Generator_ wholeGen = makeGenerator(engine, kDeviceCPU);
        Generator_ splitGen = makeGenerator(engine, kDeviceCPU);
        UniformParams wholeParams{
            .ten = &whole.mutableCTensor(),
            .low = cs.low,
            .high = cs.high,
            .generator = &wholeGen,
        };
        expectOk(uniform(&wholeParams), "whole fill");

        ScopedTensor firstView =
            makeViewOver(&split.mutableCTensor(), {first}, {item}, 0, &st);
        ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
        ScopedTensor secondView =
            makeViewOver(&split.mutableCTensor(), {kTotal - first}, {item},
                         first * item, &st);
        ASSERT_EQ(st.err, novaSuccess) << messageOf(st);

        const uint32_t firstVersion = tensorVersion(*firstView.get());
        UniformParams firstParams{
            .ten = firstView.get(),
            .low = cs.low,
            .high = cs.high,
            .generator = &splitGen,
        };
        expectOk(uniform(&firstParams), "split first");
        EXPECT_EQ(tensorVersion(*firstView.get()), firstVersion + uint32_t{1});
        const uint32_t secondVersion = tensorVersion(*secondView.get());
        EXPECT_EQ(secondVersion, firstVersion + uint32_t{1});
        UniformParams secondParams{
            .ten = secondView.get(),
            .low = cs.low,
            .high = cs.high,
            .generator = &splitGen,
        };
        expectOk(uniform(&secondParams), "split second");
        EXPECT_EQ(tensorVersion(*secondView.get()),
                  secondVersion + uint32_t{1});

        expectBytesEqual(split.mutableCTensor().data.data,
                         whole.mutableCTensor().data.data, kTotal * item,
                         "split fills differ from whole fill");
        expectGeneratorExactEqual(splitGen, wholeGen, "split generator state");
      }
    }
  }
}

/// @brief Chunk-boundary splits match a single chunked fill.
TEST(RngUniformCpu, ChunkBoundarySplitMatchesWholeFill) {
  for (const UniformDtypeCase &cs : kUniformDtypes) {
    const size_t item = dtype_size(cs.dtype);
    const size_t chunk = cs.dtype.tag == Float64 ? 32768U : 65536U;
    const size_t total = chunk + 1U;
    for (const RngEngine engine :
         {RngEngine::Philox4x32, RngEngine::Xoshiro256}) {
      SCOPED_TRACE(::testing::Message() << "dtype=" << cs.label << " engine="
                                        << static_cast<int>(engine));
      novaStatus_t st{};
      TensorCXX whole({total}, cs.dtype, kDeviceCPU, false, false, &st);
      ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
      TensorCXX split({total}, cs.dtype, kDeviceCPU, false, false, &st);
      ASSERT_EQ(st.err, novaSuccess) << messageOf(st);

      Generator_ wholeGen = makeGenerator(engine, kDeviceCPU);
      Generator_ splitGen = makeGenerator(engine, kDeviceCPU);
      UniformParams wholeParams{
          .ten = &whole.mutableCTensor(),
          .low = cs.low,
          .high = cs.high,
          .generator = &wholeGen,
      };
      expectOk(uniform(&wholeParams), "chunk whole fill");

      ScopedTensor headView =
          makeViewOver(&split.mutableCTensor(), {chunk}, {item}, 0, &st);
      ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
      ScopedTensor tailView =
          makeViewOver(&split.mutableCTensor(), {1}, {item}, chunk * item, &st);
      ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
      UniformParams headParams{
          .ten = headView.get(),
          .low = cs.low,
          .high = cs.high,
          .generator = &splitGen,
      };
      expectOk(uniform(&headParams), "chunk head");
      UniformParams tailParams{
          .ten = tailView.get(),
          .low = cs.low,
          .high = cs.high,
          .generator = &splitGen,
      };
      expectOk(uniform(&tailParams), "chunk tail");

      expectBytesEqual(split.mutableCTensor().data.data,
                       whole.mutableCTensor().data.data, total * item,
                       "chunk-boundary split differs from whole fill");
      expectGeneratorExactEqual(splitGen, wholeGen, "chunk split generator");
    }
  }
}

/// @brief Nonzero byte-offset views match a contiguous reference.
TEST(RngUniformCpu, OffsetViewsMatchContiguousForAllDtypes) {
  for (const UniformDtypeCase &cs : kUniformDtypes) {
    const size_t item = dtype_size(cs.dtype);
    for (const RngEngine engine :
         {RngEngine::Philox4x32, RngEngine::Xoshiro256}) {
      runManualCpuViewCase(cs, engine, 16U, {5U}, {item}, 3U * item,
                           "nonzero byte offset");
    }
  }
}

/// @brief Byte offsets outside element alignment route through scalar stores.
TEST(RngUniformCpu, UnalignedByteOffsetViewsMatchContiguous) {
  const UniformDtypeCase &f16 = uniformCaseFor(kFloat16);
  const UniformDtypeCase &bf16 = uniformCaseFor(kBFloat16);
  const UniformDtypeCase &f32 = uniformCaseFor(kFloat32);
  const UniformDtypeCase &f64 = uniformCaseFor(kFloat64);
  const size_t item16 = dtype_size(f16.dtype);
  const size_t item32 = dtype_size(f32.dtype);
  const size_t item64 = dtype_size(f64.dtype);

  runManualCpuViewCase(f16, RngEngine::Philox4x32, 33U, {17U}, {item16}, 1U,
                       "f16 unaligned offset");
  runManualCpuViewCase(bf16, RngEngine::Philox4x32, 33U, {17U}, {item16}, 1U,
                       "bf16 unaligned offset");
  for (size_t offset = 1U; offset <= 3U; ++offset) {
    SCOPED_TRACE(::testing::Message() << "f32 offset=" << offset);
    runManualCpuViewCase(f32, RngEngine::Philox4x32, 40U, {19U}, {item32},
                         offset, "f32 unaligned offset");
  }
  for (size_t offset = 1U; offset <= 7U; ++offset) {
    SCOPED_TRACE(::testing::Message() << "f64 offset=" << offset);
    runManualCpuViewCase(f64, RngEngine::Philox4x32, 28U, {11U}, {item64},
                         offset, "f64 unaligned offset");
  }
}

/// @brief Unaligned FP8 views cover scalar heads, SIMD bodies and scalar tails.
TEST(RngUniformCpu, Fp8UnalignedViewsCoverHeadBodyTail) {
  constexpr size_t kCount = 35;
  constexpr size_t kBacking = 64;
  for (const DType_ dtype : {kFloat8E4M3fn, kFloat8E5M2}) {
    const UniformDtypeCase &cs = uniformCaseFor(dtype);
    const size_t item = dtype_size(dtype);
    for (size_t offset = 1U; offset <= 15U; ++offset) {
      SCOPED_TRACE(::testing::Message() << cs.label << " offset=" << offset);
      runManualCpuViewCase(cs, RngEngine::Philox4x32, kBacking, {kCount},
                           {item}, offset, "fp8 unaligned head body tail");
    }
  }
}

/// @brief Parallel fills at the floor honor parked Philox lanes and match serial fills.
TEST(RngUniformCpu, ParallelPathsHonorPhiloxParkedLanesAtFloors) {
  ScopedComputeThreads threads;
  constexpr uint32_t kThreads = 2U;
  struct ParallelCase {
    DType_ dtype;      ///< Destination dtype under test.
    size_t count;      ///< Element count at or above the parallel floor.
    uint32_t cost;     ///< Expected RNG work cost per element.
    const char *label; ///< Trace label.
  };
  const std::array<ParallelCase, 4> cases{
      {
          {
              .dtype = kFloat32,
              .count = size_t{1} << 20,
              .cost = 2U,
              .label = "f32 1<<20 floor",
          },
          {
              .dtype = kFloat64,
              .count = size_t{1} << 19,
              .cost = 4U,
              .label = "f64 1<<19 floor",
          },
          {
              .dtype = kFloat8E4M3fn,
              .count = size_t{1} << 17,
              .cost = 2U,
              .label = "fp8e4m3 1<<17 floor",
          },
          {
              .dtype = kFloat8E5M2,
              .count = size_t{1} << 17,
              .cost = 2U,
              .label = "fp8e5m2 1<<17 floor",
          },
      },
  };

  for (const ParallelCase &pc : cases) {
    const UniformDtypeCase &cs = uniformCaseFor(pc.dtype);
    const size_t item = dtype_size(pc.dtype);
    for (const bool strided : {false, true}) {
      for (const uint32_t parked : {0U, 1U, 2U, 3U}) {
        SCOPED_TRACE(::testing::Message() << pc.label << " strided=" << strided
                                          << " parked=" << parked);
        const RngWork work{
            .lanes = pc.count,
            .cost_per_elem = pc.cost,
            .valid = true,
        };
        ASSERT_TRUE(decide_rng(&work, kThreads).go)
            << "parallel decision must clear the grain floor";

        const size_t backing =
            strided ? ((size_t{2} * pc.count) - 1U) : pc.count;
        novaStatus_t st{};
        TensorCXX refBase({backing}, pc.dtype, kDeviceCPU, false, false, &st);
        ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
        TensorCXX parBase({backing}, pc.dtype, kDeviceCPU, false, false, &st);
        ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
        const size_t bytes = backing * item;
        std::memset(refBase.mutableCTensor().data.data, 0xA5, bytes);
        std::memset(parBase.mutableCTensor().data.data, 0xA5, bytes);

        const size_t stride = strided ? (item * 2U) : item;
        ScopedTensor refView = makeViewOver(&refBase.mutableCTensor(),
                                            {pc.count}, {stride}, 0U, &st);
        ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
        ScopedTensor parView = makeViewOver(&parBase.mutableCTensor(),
                                            {pc.count}, {stride}, 0U, &st);
        ASSERT_EQ(st.err, novaSuccess) << messageOf(st);

        Generator_ refGen = makeGenerator(RngEngine::Philox4x32, kDeviceCPU);
        Generator_ parGen = makeGenerator(RngEngine::Philox4x32, kDeviceCPU);
        seedPhiloxLaneState(&refGen, parked);
        seedPhiloxLaneState(&parGen, parked);
        expectGeneratorExactEqual(parGen, refGen, "seeded handles");

        ScopedComputeThreads::set(1U);
        UniformParams refParams{
            .ten = refView.get(),
            .low = cs.low,
            .high = cs.high,
            .generator = &refGen,
        };
        expectOk(uniform(&refParams), "serial reference fill");
        ScopedComputeThreads::set(kThreads);
        UniformParams parParams{
            .ten = parView.get(),
            .low = cs.low,
            .high = cs.high,
            .generator = &parGen,
        };
        expectOk(uniform(&parParams), "parallel fill");

        expectBytesEqual(refBase.mutableCTensor().data.data,
                         parBase.mutableCTensor().data.data, bytes,
                         "parallel fill bytes differ from serial reference");
        expectGeneratorExactEqual(
            parGen, refGen, "parallel generator state differs from serial");
      }
    }
  }
}

/// @brief Strided layouts follow logical row-major stream order.
TEST(RngUniformCpu, StridedViewsMatchLogicalRowMajorOrder) {
  const UniformDtypeCase &f32 = uniformCaseFor(kFloat32);
  const UniformDtypeCase &f64 = uniformCaseFor(kFloat64);
  const size_t item32 = dtype_size(f32.dtype);
  const size_t item64 = dtype_size(f64.dtype);

  for (const RngEngine engine :
       {RngEngine::Philox4x32, RngEngine::Xoshiro256}) {
    runManualCpuViewCase(f32, engine, 24U, {2U, 4U}, {6U * item32, item32},
                         7U * item32, "sliced rows");
    runManualCpuViewCase(f32, engine, 20U, {5U, 2U}, {4U * item32, 2U * item32},
                         0U, "sliced columns");
    runManualCpuViewCase(f32, engine, 60U, {2U, 3U, 2U},
                         {20U * item32, 5U * item32, 2U * item32}, 21U * item32,
                         "3D strided");
  }
  runManualCpuViewCase(f64, RngEngine::Philox4x32, 24U, {2U, 4U},
                       {6U * item64, item64}, 7U * item64, "f64 sliced rows");
  runManualCpuViewCase(f32, RngEngine::Philox4x32, 8U, {1U, 5U}, {0U, item32},
                       0U, "shape-one zero stride");
}

/// @brief Public transpose and permute views match a contiguous fill.
TEST(RngUniformCpu, PublicTransposeAndPermuteMatchContiguous) {
  const UniformDtypeCase &cs = uniformCaseFor(kFloat32);
  const size_t item = dtype_size(cs.dtype);
  novaStatus_t st{};

  TensorCXX base({4U, 5U}, cs.dtype, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  const auto pattern = makePatternBytes(20U * item, 0x31U);
  stampPattern(base, pattern);
  Tensor transposed = transpose(&base.mutableCTensor(), &st, 0, 1);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  ScopedTensor transposeView(transposed);
  expectCpuViewMatchesContiguous(cs, RngEngine::Philox4x32, base, transposeView,
                                 pattern, "public transpose");

  TensorCXX cube({2U, 3U, 4U}, cs.dtype, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  const auto cubePattern = makePatternBytes(24U * item, 0x53U);
  stampPattern(cube, cubePattern);
  std::array<int, NOVA_MAX_DIMS> dims{};
  dims[0] = 2;
  dims[1] = 0;
  dims[2] = 1;
  Tensor permuted = permute(&cube.mutableCTensor(), &st, dims.data());
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  ScopedTensor permuteView(permuted);
  expectCpuViewMatchesContiguous(cs, RngEngine::Xoshiro256, cube, permuteView,
                                 cubePattern, "public permute");
}

/// @brief Expanded and overlapping strides fail before writing.
TEST(RngUniformCpu, RejectsExpandedAndOverlappingLayouts) {
  const UniformDtypeCase &cs = uniformCaseFor(kFloat32);
  const size_t item = dtype_size(cs.dtype);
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
              .label = "expanded stride zero",
          },
          LayoutCase{
              .shape = {3U, 4U},
              .strides = {2U * item, item},
              .offset = 0U,
              .label = "overlapping stride",
          },
      },
  };

  for (const LayoutCase &lc : cases) {
    SCOPED_TRACE(lc.label);
    novaStatus_t st{};
    constexpr size_t kBacking = 16;
    TensorCXX base({kBacking}, cs.dtype, kDeviceCPU, false, false, &st);
    ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
    const auto pattern = makePatternBytes(kBacking * item);
    stampPattern(base, pattern);
    ScopedTensor view = makeViewOver(&base.mutableCTensor(), lc.shape,
                                     lc.strides, lc.offset, &st);
    ASSERT_EQ(st.err, novaSuccess) << messageOf(st);

    Generator_ gen = makeGenerator(RngEngine::Philox4x32, kDeviceCPU);
    Generator_ untouched = makeGenerator(RngEngine::Philox4x32, kDeviceCPU);
    const uint32_t versionBefore = tensorVersion(*view.get());
    UniformParams params{
        .ten = view.get(),
        .low = cs.low,
        .high = cs.high,
        .generator = &gen,
    };
    expectError(uniform(&params), novaInvalidMemoryLayout, "layout rejection");
    EXPECT_EQ(tensorVersion(*view.get()), versionBefore);
    expectGeneratorExactEqual(gen, untouched,
                              "rejected layout touched generator");
    expectBytesEqual(base.mutableCTensor().data.data, pattern.data(),
                     pattern.size(), "rejected layout wrote the buffer");
  }
}

/// @brief A single-grid range produces the clamped endpoint.
TEST(RngUniformCpu, SingleGridRangesProduceTheRepresentableEndpoint) {
  struct RangeCase {
    DType_ dtype;      ///< Destination dtype of the range check.
    float low;         ///< Lower bound under test.
    float high;        ///< Upper bound under test.
    const char *label; ///< Trace label.
  };
  const float nextOne = std::nextafter(1.0F, 2.0F);
  const std::array<RangeCase, 5> cases{
      {
          {
              .dtype = kFloat32,
              .low = 1.0F,
              .high = nextOne,
              .label = "f32 adjacent",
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
    novaStatus_t st{};
    TensorCXX ten({kCount}, rc.dtype, kDeviceCPU, false, false, &st);
    ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
    Generator_ gen = makeGenerator(RngEngine::Philox4x32, kDeviceCPU);
    UniformParams params{
        .ten = &ten.mutableCTensor(),
        .low = rc.low,
        .high = rc.high,
        .generator = &gen,
    };
    expectOk(uniform(&params), "single-grid uniform");
    const std::vector<unsigned char> expected =
        constantOneBytes(rc.dtype, kCount);
    expectBytesEqual(ten.mutableCTensor().data.data, expected.data(),
                     expected.size(), "single-grid endpoint bytes");
    Generator_ ref = makeGenerator(RngEngine::Philox4x32, kDeviceCPU);
    std::vector<uint32_t> raw(kCount);
    expectOk(generator_fill_u32(&ref, raw.data(), kCount), "raw reference");
    expectGeneratorExactEqual(gen, ref, "single-grid generator state");
    EXPECT_EQ(tensorVersion(ten.mutableCTensor()), uint32_t{1});
  }
}

/// @brief Adjacent float bounds resolve to the float64 sampling span.
TEST(RngUniformCpu, F64AdjacentFloatBoundsMatchOracle) {
  const float low = 1.0F;
  const float high = std::nextafter(1.0F, 2.0F);
  const UniformDtypeCase cs{
      .dtype = kFloat64,
      .label = "f64 adjacent float bounds",
      .low = low,
      .high = high,
  };
  constexpr size_t kCount = 13;
  novaStatus_t st{};
  TensorCXX ten({kCount}, cs.dtype, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  Generator_ gen = makeGenerator(RngEngine::Philox4x32, kDeviceCPU);
  Generator_ refGen{};
  const std::vector<unsigned char> expected =
      makeCpuOracleBytes(cs, RngEngine::Philox4x32, kCount, &refGen);
  UniformParams params{
      .ten = &ten.mutableCTensor(),
      .low = cs.low,
      .high = cs.high,
      .generator = &gen,
  };
  expectOk(uniform(&params), "f64 adjacent bounds");
  expectBytesEqual(ten.mutableCTensor().data.data, expected.data(),
                   expected.size(), "f64 adjacent bounds oracle bytes");
  expectGeneratorExactEqual(gen, refGen, "f64 adjacent bounds state");
  const unsigned char *bytes = ten.mutableCTensor().data.data;
  for (size_t i = 0; i < kCount; ++i) {
    expectUniformValueInRange(cs.dtype, cs.low, cs.high,
                              bytes + (i * dtype_size(cs.dtype)),
                              "f64 adjacent range");
  }
}

/// @brief A null generator consumes the CPU default stream.
TEST(RngUniformCpu, DefaultGeneratorMatchesExplicitReference) {
  constexpr size_t kFirst = 13;
  constexpr size_t kSecond = 7;
  const UniformDtypeCase &cs = uniformCaseFor(kFloat32);
  const size_t item = dtype_size(cs.dtype);
  expectOk(manual_seed(kUniformSeed), "seed defaults");

  Generator_ before{};
  expectOk(default_generator(kDeviceCPU, &before), "default before");
  EXPECT_EQ(before.seed, kUniformSeed);
  EXPECT_EQ(before.subsequence, uint64_t{0});
  EXPECT_EQ(before.offset, uint64_t{0});

  Generator_ refGen = makeGenerator(RngEngine::Xoshiro256, kDeviceCPU,
                                    kUniformSeed, uint64_t{0});
  novaStatus_t st{};
  TensorCXX first({kFirst}, cs.dtype, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  TensorCXX refFirst({kFirst}, cs.dtype, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  UniformParams firstParams{
      .ten = &first.mutableCTensor(),
      .low = cs.low,
      .high = cs.high,
      .generator = nullptr,
  };
  expectOk(uniform(&firstParams), "default first fill");
  UniformParams refFirstParams{
      .ten = &refFirst.mutableCTensor(),
      .low = cs.low,
      .high = cs.high,
      .generator = &refGen,
  };
  expectOk(uniform(&refFirstParams), "reference first fill");
  expectBytesEqual(first.mutableCTensor().data.data,
                   refFirst.mutableCTensor().data.data, kFirst * item,
                   "default first bytes differ from explicit reference");
  Generator_ afterFirst{};
  expectOk(default_generator(kDeviceCPU, &afterFirst), "default after first");
  EXPECT_EQ(afterFirst.offset, kFirst);
  expectGeneratorExactEqual(afterFirst, refGen, "default first state");

  TensorCXX second({kSecond}, cs.dtype, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  TensorCXX refSecond({kSecond}, cs.dtype, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  UniformParams secondParams{
      .ten = &second.mutableCTensor(),
      .low = cs.low,
      .high = cs.high,
      .generator = nullptr,
  };
  expectOk(uniform(&secondParams), "default second fill");
  UniformParams refSecondParams{
      .ten = &refSecond.mutableCTensor(),
      .low = cs.low,
      .high = cs.high,
      .generator = &refGen,
  };
  expectOk(uniform(&refSecondParams), "reference second fill");
  expectBytesEqual(second.mutableCTensor().data.data,
                   refSecond.mutableCTensor().data.data, kSecond * item,
                   "default second bytes differ from explicit reference");
  expectBytesDiffer(first.mutableCTensor().data.data,
                    second.mutableCTensor().data.data, kSecond * item,
                    "successive default fills repeated values");
  Generator_ afterSecond{};
  expectOk(default_generator(kDeviceCPU, &afterSecond), "default after second");
  EXPECT_EQ(afterSecond.offset, kFirst + kSecond);
  expectGeneratorExactEqual(afterSecond, refGen, "default second state");
}

/// @brief Zero-size fills bump version without touching bytes or state.
TEST(RngUniformCpu, ZeroSizeFillLeavesPatternAndStateUntouched) {
  const UniformDtypeCase &cs = uniformCaseFor(kFloat32);
  const size_t item = dtype_size(cs.dtype);
  constexpr size_t kBacking = 8;
  novaStatus_t st{};
  TensorCXX base({kBacking}, cs.dtype, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  const auto pattern = makePatternBytes(kBacking * item);
  stampPattern(base, pattern);

  ScopedTensor zeroView =
      makeViewOver(&base.mutableCTensor(), {0U}, {item}, 0U, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  ASSERT_EQ(zeroView.get()->size, size_t{0});

  Generator_ gen = makeGenerator(RngEngine::Philox4x32, kDeviceCPU);
  Generator_ before = cloneGenerator(gen);
  const uint32_t viewVersionBefore = tensorVersion(*zeroView.get());
  UniformParams viewParams{
      .ten = zeroView.get(),
      .low = cs.low,
      .high = cs.high,
      .generator = &gen,
  };
  expectOk(uniform(&viewParams), "zero-size view fill");
  EXPECT_EQ(tensorVersion(*zeroView.get()), viewVersionBefore + uint32_t{1});
  expectGeneratorExactEqual(gen, before, "zero-size view advanced generator");
  expectBytesEqual(base.mutableCTensor().data.data, pattern.data(),
                   pattern.size(), "zero-size view wrote the buffer");
  EXPECT_EQ(tensorVersion(base.mutableCTensor()),
            viewVersionBefore + uint32_t{1});

  TensorCXX empty({0U}, cs.dtype, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  const uint32_t emptyBefore = tensorVersion(empty.mutableCTensor());
  UniformParams emptyParams{
      .ten = &empty.mutableCTensor(),
      .low = cs.low,
      .high = cs.high,
      .generator = &gen,
  };
  expectOk(uniform(&emptyParams), "empty tensor fill");
  EXPECT_EQ(tensorVersion(empty.mutableCTensor()), emptyBefore + uint32_t{1});
  expectGeneratorExactEqual(gen, before, "empty tensor advanced generator");

  Generator_ defaultBefore{};
  expectOk(default_generator(kDeviceCPU, &defaultBefore), "default before");
  UniformParams defaultParams{
      .ten = &empty.mutableCTensor(),
      .low = cs.low,
      .high = cs.high,
      .generator = nullptr,
  };
  expectOk(uniform(&defaultParams), "zero-size default fill");
  EXPECT_EQ(tensorVersion(empty.mutableCTensor()), emptyBefore + uint32_t{2});
  Generator_ defaultAfter{};
  expectOk(default_generator(kDeviceCPU, &defaultAfter), "default after");
  expectGeneratorExactEqual(defaultAfter, defaultBefore,
                            "zero-size default fill advanced default");
}

} // namespace

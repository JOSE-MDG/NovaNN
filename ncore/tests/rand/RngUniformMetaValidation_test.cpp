/**
 * @file RngUniformMetaValidation_test.cpp
 * @brief Validation, meta no-op, and meta fill version regression tests.
 */

#include <gtest/gtest.h>

#include <array>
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

#include <tests/common/Device.hpp>
#include <tests/common/Gpu.hpp>
#include <tests/common/Status.hpp>
#include <tests/tensor/TensorUtils.hpp>

#include <tests/rand/RngUniformTestUtils.hpp>

namespace {

using ncore::wrappers::TensorCXX;
using tests::common::expectError;
using tests::common::expectOk;
using tests::common::gpuAt;
using tests::common::messageOf;
using tests::rand::cloneGenerator;
using tests::rand::expectGeneratorExactEqual;
using tests::rand::kUniformSeed;
using tests::rand::kUniformSubsequence;
using tests::rand::makeGenerator;
using tests::rand::makePatternBytes;
using tests::rand::makeViewOver;
using tests::rand::ScopedTensor;
using tests::rand::uniformCaseFor;
using tests::rand::UniformDtypeCase;
using tests::tensor::expectBytesEqual;
using tests::tensor::tensorVersion;

/// @brief Copy @p pattern into a host tensor's backing bytes.
void stampHostBytes(TensorCXX &ten, const std::vector<unsigned char> &pattern) {
  Tensor &ct = ten.mutableCTensor();
  ASSERT_EQ(pattern.size(), ct.size * ct.item_size);
  std::memcpy(ct.data.data, pattern.data(), pattern.size());
}

/// @brief Storage-only and non-floating dtypes fail before writing.
TEST(RngUniformValidation, RejectsStorageOnlyAndNonFloatingDtypes) {
  const std::array<DType_, 2> storageOnly{kFloat4E2M1fn, kFloat8E8M0fnu};
  for (const DType_ dtype : storageOnly) {
    SCOPED_TRACE(::testing::Message()
                 << "storage-only tag=" << static_cast<int>(dtype.tag));
    novaStatus_t st{};
    TensorCXX ten({4U}, dtype, kDeviceCPU, false, false, &st);
    ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
    const auto pattern = makePatternBytes(ten.mutableCTensor().size *
                                          ten.mutableCTensor().item_size);
    stampHostBytes(ten, pattern);
    UniformParams params{
        .ten = &ten.mutableCTensor(),
        .low = 0.0F,
        .high = 1.0F,
        .generator = nullptr,
    };
    expectError(uniform(&params), novaNotImplemented, "storage-only dtype");
    EXPECT_EQ(tensorVersion(ten.mutableCTensor()), uint32_t{0});
    expectBytesEqual(ten.mutableCTensor().data.data, pattern.data(),
                     pattern.size(), "rejected dtype wrote buffer");
  }

  const std::array<DType_, 3> nonFloating{kSigned32, kUnSigned8, kQSigned8};
  for (const DType_ dtype : nonFloating) {
    SCOPED_TRACE(::testing::Message()
                 << "non-floating tag=" << static_cast<int>(dtype.tag));
    novaStatus_t st{};
    TensorCXX ten({4U}, dtype, kDeviceCPU, false, false, &st);
    ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
    const auto pattern = makePatternBytes(ten.mutableCTensor().size *
                                          ten.mutableCTensor().item_size);
    stampHostBytes(ten, pattern);
    UniformParams params{
        .ten = &ten.mutableCTensor(),
        .low = 0.0F,
        .high = 1.0F,
        .generator = nullptr,
    };
    expectError(uniform(&params), novaInvalidDtype, "non-floating dtype");
    EXPECT_EQ(tensorVersion(ten.mutableCTensor()), uint32_t{0});
    expectBytesEqual(ten.mutableCTensor().data.data, pattern.data(),
                     pattern.size(), "rejected non-float wrote buffer");
  }
}

/// @brief Invalid and unrepresentable ranges leave bytes, version and generator untouched.
TEST(RngUniformValidation, RejectsInvalidAndUnrepresentableBounds) {
  struct BoundsCase {
    float low;         ///< Lower bound under test.
    float high;        ///< Upper bound under test.
    const char *label; ///< Trace label.
  };
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const std::array<BoundsCase, 5> cases{
      {
          {
              .low = 1.0F,
              .high = 1.0F,
              .label = "equal bounds",
          },
          {
              .low = 2.0F,
              .high = 1.0F,
              .label = "reversed bounds",
          },
          {
              .low = nan,
              .high = 1.0F,
              .label = "nan low",
          },
          {
              .low = 0.0F,
              .high = nan,
              .label = "nan high",
          },
          {
              .low = nan,
              .high = nan,
              .label = "nan both",
          },
      },
  };

  const UniformDtypeCase &cs = uniformCaseFor(kFloat32);
  const size_t item = dtype_size(cs.dtype);
  for (const BoundsCase &bc : cases) {
    SCOPED_TRACE(bc.label);
    novaStatus_t st{};
    TensorCXX ten({4U}, cs.dtype, kDeviceCPU, false, false, &st);
    ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
    const auto pattern = makePatternBytes(4U * item);
    stampHostBytes(ten, pattern);
    Generator_ gen = makeGenerator(RngEngine::Philox4x32, kDeviceCPU);
    Generator_ before = cloneGenerator(gen);
    UniformParams params{
        .ten = &ten.mutableCTensor(),
        .low = bc.low,
        .high = bc.high,
        .generator = &gen,
    };
    expectError(uniform(&params), novaInvalidValue, "invalid bounds");
    EXPECT_EQ(tensorVersion(ten.mutableCTensor()), uint32_t{0});
    expectGeneratorExactEqual(gen, before, "invalid bounds touched generator");
    expectBytesEqual(ten.mutableCTensor().data.data, pattern.data(),
                     pattern.size(), "invalid bounds wrote buffer");
  }

  // Ordered bounds that resolve to a non-finite float32 width.
  novaStatus_t st{};
  TensorCXX ten({4U}, cs.dtype, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  const auto pattern = makePatternBytes(4U * item);
  stampHostBytes(ten, pattern);
  Generator_ gen = makeGenerator(RngEngine::Philox4x32, kDeviceCPU);
  Generator_ before = cloneGenerator(gen);
  UniformParams params{
      .ten = &ten.mutableCTensor(),
      .low = -std::numeric_limits<float>::infinity(),
      .high = 0.0F,
      .generator = &gen,
  };
  expectError(uniform(&params), novaInvalidValue,
              "unrepresentable float32 range");
  EXPECT_EQ(tensorVersion(ten.mutableCTensor()), uint32_t{0});
  expectGeneratorExactEqual(gen, before, "unrepresentable range touched gen");
  expectBytesEqual(ten.mutableCTensor().data.data, pattern.data(),
                   pattern.size(), "unrepresentable range wrote buffer");
}

/// @brief Unrepresentable ranges fail even for zero-size CPU and meta tensors.
TEST(RngUniformValidation, ZeroSizeInvalidRangeRejectedOnCpuAndMeta) {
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
              .label = "f32 -inf..0",
          },
          {
              .dtype = kFloat8E4M3fn,
              .low = 500.0F,
              .high = 600.0F,
              .label = "fp8 out of range",
          },
      },
  };
  for (const Device_ device : {kDeviceCPU, kDeviceMeta}) {
    for (const RangeCase &rc : cases) {
      SCOPED_TRACE(::testing::Message() << rc.label << " device tag="
                                        << static_cast<int>(device.tag));
      novaStatus_t st{};
      TensorCXX ten({0U}, rc.dtype, device, false, false, &st);
      ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
      Generator_ gen = makeGenerator(RngEngine::Philox4x32, kDeviceCPU);
      Generator_ before = cloneGenerator(gen);
      const uint32_t versionBefore = tensorVersion(ten.mutableCTensor());
      UniformParams params{
          .ten = &ten.mutableCTensor(),
          .low = rc.low,
          .high = rc.high,
          .generator = &gen,
      };
      expectError(uniform(&params), novaInvalidValue,
                  "zero-size invalid range");
      EXPECT_EQ(tensorVersion(ten.mutableCTensor()), versionBefore);
      expectGeneratorExactEqual(gen, before,
                                "zero-size invalid range touched generator");
    }
  }
}

/// @brief A GPU generator on a CPU tensor is rejected without side effects.
TEST(RngUniformValidation, RejectsGpuGeneratorOnCpuTensor) {
  const UniformDtypeCase &cs = uniformCaseFor(kFloat32);
  const size_t item = dtype_size(cs.dtype);
  novaStatus_t st{};
  TensorCXX ten({4U}, cs.dtype, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  const auto pattern = makePatternBytes(4U * item);
  stampHostBytes(ten, pattern);

  Generator_ gpuGen{};
  expectOk(generator_init(&gpuGen, RngEngine::Philox4x32, gpuAt(0),
                          kUniformSeed, kUniformSubsequence),
           "explicit gpu handle");
  Generator_ before = cloneGenerator(gpuGen);
  UniformParams params{
      .ten = &ten.mutableCTensor(),
      .low = cs.low,
      .high = cs.high,
      .generator = &gpuGen,
  };
  expectError(uniform(&params), novaInvalidDevice,
              "gpu generator on cpu tensor");
  EXPECT_EQ(tensorVersion(ten.mutableCTensor()), uint32_t{0});
  expectGeneratorExactEqual(gpuGen, before,
                            "device mismatch touched generator");
  expectBytesEqual(ten.mutableCTensor().data.data, pattern.data(),
                   pattern.size(), "device mismatch wrote buffer");
}

/// @brief A CPU generator on a GPU tensor is rejected without side effects.
TEST(RngUniformValidation, RejectsCpuGeneratorOnGpuTensor) {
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
           "pattern h2d");

  Generator_ cpuGen = makeGenerator(RngEngine::Philox4x32, kDeviceCPU);
  Generator_ before = cloneGenerator(cpuGen);
  UniformParams params{
      .ten = &ten.mutableCTensor(),
      .low = cs.low,
      .high = cs.high,
      .generator = &cpuGen,
  };
  expectError(uniform(&params), novaInvalidDevice,
              "cpu generator on gpu tensor");
  EXPECT_EQ(tensorVersion(ten.mutableCTensor()), uint32_t{0});
  expectGeneratorExactEqual(cpuGen, before,
                            "device mismatch touched generator");
  expectOk(transf_tensor_from_device(&ten.mutableCTensor(),
                                     &home.mutableCTensor(), false),
           "fetch pattern");
  expectBytesEqual(home.mutableCTensor().data.data, pattern.data(),
                   pattern.size(), "device mismatch wrote buffer");
}

/// @brief A valid meta uniform succeeds and advances only its version counter.
TEST(RngUniformMeta, ValidUniformIsNoOpAndBumpsVersionOnce) {
  novaStatus_t st{};
  TensorCXX meta({2U, 3U}, kFloat32, kDeviceMeta, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  Tensor &mten = meta.mutableCTensor();
  EXPECT_TRUE(is_meta(&mten));
  EXPECT_EQ(mten.storage, nullptr);
  EXPECT_EQ(tensorVersion(mten), uint32_t{0});
  const UniformDtypeCase &cs = uniformCaseFor(kFloat32);

  Generator_ gen = makeGenerator(RngEngine::Philox4x32, kDeviceCPU);
  Generator_ before = cloneGenerator(gen);
  UniformParams params{
      .ten = &mten,
      .low = cs.low,
      .high = cs.high,
      .generator = &gen,
  };
  expectOk(uniform(&params), "meta uniform first");
  EXPECT_EQ(tensorVersion(mten), uint32_t{1});
  expectOk(uniform(&params), "meta uniform second");
  EXPECT_EQ(tensorVersion(mten), uint32_t{2});
  expectGeneratorExactEqual(gen, before, "meta uniform advanced generator");

  Generator_ defaultBefore{};
  expectOk(default_generator(kDeviceCPU, &defaultBefore), "default before");
  UniformParams defaultParams{
      .ten = &mten,
      .low = cs.low,
      .high = cs.high,
      .generator = nullptr,
  };
  expectOk(uniform(&defaultParams), "meta uniform default");
  EXPECT_EQ(tensorVersion(mten), uint32_t{3});
  Generator_ defaultAfter{};
  expectOk(default_generator(kDeviceCPU, &defaultAfter), "default after");
  expectGeneratorExactEqual(defaultAfter, defaultBefore,
                            "meta uniform advanced default generator");
}

/// @brief Meta expanded and overlapping layouts fail without bumping version.
TEST(RngUniformMeta, InvalidLayoutsRejectedWithoutVersionBump) {
  const UniformDtypeCase &cs = uniformCaseFor(kFloat32);
  const size_t item = dtype_size(cs.dtype);
  struct LayoutCase {
    std::vector<size_t> shape;   ///< View extents.
    std::vector<size_t> strides; ///< Byte strides.
    const char *label;           ///< Trace label.
  };
  const std::array<LayoutCase, 2> cases{
      {
          LayoutCase{
              .shape = {2U, 2U},
              .strides = {0U, item},
              .label = "meta expanded stride zero",
          },
          LayoutCase{
              .shape = {2U, 2U},
              .strides = {item, item},
              .label = "meta overlapping stride",
          },
      },
  };
  for (const LayoutCase &lc : cases) {
    SCOPED_TRACE(lc.label);
    novaStatus_t st{};
    TensorCXX base({4U}, cs.dtype, kDeviceMeta, false, false, &st);
    ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
    ScopedTensor view =
        makeViewOver(&base.mutableCTensor(), lc.shape, lc.strides, 0U, &st);
    ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
    ASSERT_TRUE(is_meta(view.get()));

    Generator_ gen = makeGenerator(RngEngine::Philox4x32, kDeviceCPU);
    Generator_ before = cloneGenerator(gen);
    const uint32_t versionBefore = tensorVersion(*view.get());
    UniformParams params{
        .ten = view.get(),
        .low = cs.low,
        .high = cs.high,
        .generator = &gen,
    };
    expectError(uniform(&params), novaInvalidMemoryLayout,
                "meta invalid layout");
    EXPECT_EQ(tensorVersion(*view.get()), versionBefore);
    expectGeneratorExactEqual(gen, before,
                              "meta layout rejection touched generator");
  }
}

/// @brief Meta ordered but unrepresentable ranges fail without bumping version.
TEST(RngUniformMeta, UnrepresentableRangeRejectedWithoutVersionBump) {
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
              .label = "meta f32 -inf..0",
          },
          {
              .dtype = kFloat8E4M3fn,
              .low = 500.0F,
              .high = 600.0F,
              .label = "meta fp8 out of range",
          },
      },
  };
  for (const RangeCase &rc : cases) {
    SCOPED_TRACE(rc.label);
    novaStatus_t st{};
    TensorCXX meta({2U}, rc.dtype, kDeviceMeta, false, false, &st);
    ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
    Generator_ gen = makeGenerator(RngEngine::Philox4x32, kDeviceCPU);
    Generator_ before = cloneGenerator(gen);
    const uint32_t versionBefore = tensorVersion(meta.mutableCTensor());
    UniformParams params{
        .ten = &meta.mutableCTensor(),
        .low = rc.low,
        .high = rc.high,
        .generator = &gen,
    };
    expectError(uniform(&params), novaInvalidValue,
                "meta unrepresentable range");
    EXPECT_EQ(tensorVersion(meta.mutableCTensor()), versionBefore);
    expectGeneratorExactEqual(gen, before,
                              "meta range rejection touched generator");
  }
}

/// @brief Meta dtype and range validation failures leave version unchanged.
TEST(RngUniformMeta, InvalidDtypeAndRangeLeaveVersionUnchanged) {
  novaStatus_t st{};
  TensorCXX metaInt({2U, 2U}, kSigned32, kDeviceMeta, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  UniformParams intParams{
      .ten = &metaInt.mutableCTensor(),
      .low = 0.0F,
      .high = 1.0F,
      .generator = nullptr,
  };
  expectError(uniform(&intParams), novaInvalidDtype, "meta invalid dtype");
  EXPECT_EQ(tensorVersion(metaInt.mutableCTensor()), uint32_t{0});

  TensorCXX metaStorage({2U, 2U}, kFloat8E8M0fnu, kDeviceMeta, false, false,
                        &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  UniformParams storageParams{
      .ten = &metaStorage.mutableCTensor(),
      .low = 0.0F,
      .high = 1.0F,
      .generator = nullptr,
  };
  expectError(uniform(&storageParams), novaNotImplemented,
              "meta storage-only dtype");
  EXPECT_EQ(tensorVersion(metaStorage.mutableCTensor()), uint32_t{0});

  TensorCXX metaRange({2U, 2U}, kFloat32, kDeviceMeta, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  UniformParams rangeParams{
      .ten = &metaRange.mutableCTensor(),
      .low = 2.0F,
      .high = 1.0F,
      .generator = nullptr,
  };
  expectError(uniform(&rangeParams), novaInvalidValue, "meta invalid order");
  EXPECT_EQ(tensorVersion(metaRange.mutableCTensor()), uint32_t{0});
  rangeParams.low = std::numeric_limits<float>::quiet_NaN();
  rangeParams.high = 1.0F;
  expectError(uniform(&rangeParams), novaInvalidValue, "meta nan bound");
  EXPECT_EQ(tensorVersion(metaRange.mutableCTensor()), uint32_t{0});
}

/// @brief Meta fill succeeds as a no-op and bumps version once per call.
TEST(RngUniformMeta, FillAdvancesVersionOncePerCall) {
  novaStatus_t st{};
  TensorCXX meta({2U, 3U}, kFloat32, kDeviceMeta, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  Tensor &mten = meta.mutableCTensor();
  EXPECT_TRUE(is_meta(&mten));
  EXPECT_FALSE(is_allocated(&mten));
  float fillValue = 3.25F;
  data_ptr value{};
  value.f32 = &fillValue;
  expectOk(fill(&mten, value), "meta fill first");
  EXPECT_EQ(tensorVersion(mten), uint32_t{1});
  expectOk(fill(&mten, value), "meta fill second");
  EXPECT_EQ(tensorVersion(mten), uint32_t{2});
  EXPECT_EQ(mten.storage, nullptr);
  EXPECT_FALSE(is_allocated(&mten));
}

} // namespace

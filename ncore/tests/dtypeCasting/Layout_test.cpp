/**
 * @file Layout_test.cpp
 * @brief CPU cast layout coverage: offsets, strides, broadcast, packed FP4.
 */

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include <ncore/core/device.h>
#include <ncore/core/dtype.h>
#include <ncore/core/status.h>
#include <ncore/core/version.h>
#include <ncore/headeronly/wrappers/tensor.hh>
#include <ncore/tensor.h>

#include <tests/common/Status.hpp>
#include <tests/oracle/CastingOracle.hpp>

namespace {

using ncore::wrappers::TensorCXX;
using tests::casting::kFp4E2M1;
using tests::casting::makePair;
using tests::casting::readRaw;
using tests::casting::referenceDecode;
using tests::casting::referenceEncode;
using tests::casting::writeRaw;
using tests::common::expectError;
using tests::common::expectOk;

/// @brief Allocates an owned CPU tensor with @p shape and @p dtype.
TensorCXX makeTensor(std::initializer_list<size_t> shape, DType_ dtype) {
  novaStatus_t st{};
  TensorCXX out(std::vector<size_t>(shape), dtype, kDeviceCPU, false, false,
                &st);
  EXPECT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
  return out;
}

/// @brief Writes sequential float values into a contiguous float tensor.
void fillSequence(Tensor &t) {
  for (size_t i = 0; i < t.size; ++i) {
    t.data.f32[i] = static_cast<float>(i);
  }
}

} // namespace

/// @brief Source byte offsets are honored when casting contiguous views.
TEST(CastLayout, SourceByteOffsetIsHonored) {
  auto base = makeTensor({8}, kFloat32);
  fillSequence(base.mutableCTensor());
  auto dst = makeTensor({4}, kFloat16);

  Tensor view = base.getCTensor();
  view.shape[0] = 4;
  view.size = 4;
  view.logical_size = 4;
  view.offset = 2U * sizeof(float);

  expectOk(cast(&view, &dst.mutableCTensor(), kFloat16), "offset cast");
  const Tensor d = dst.getCTensor();
  const auto *bits = reinterpret_cast<const uint16_t *>(d.data.data);
  // 2.0, 3.0, 4.0, 5.0 in IEEE half.
  EXPECT_EQ(bits[0], 0x4000U);
  EXPECT_EQ(bits[1], 0x4200U);
  EXPECT_EQ(bits[2], 0x4400U);
  EXPECT_EQ(bits[3], 0x4500U);
}

/// @brief Unaligned source byte offsets are read without alignment faults.
TEST(CastLayout, UnalignedSourceByteOffsetIsByteSafe) {
  auto base = makeTensor({8}, kSigned16);
  auto *bytes = base.mutableCTensor().data.data;
  for (size_t i = 0; i < 16; ++i) {
    bytes[i] = static_cast<unsigned char>(i);
  }
  auto dst = makeTensor({4}, kSigned32);

  Tensor view = base.getCTensor();
  view.shape[0] = 4;
  view.size = 4;
  view.logical_size = 4;
  view.offset = 1U;

  expectOk(cast(&view, &dst.mutableCTensor(), kSigned32),
           "unaligned offset cast");
  const Tensor d = dst.getCTensor();
  ASSERT_EQ(d.data.s32[0], 0x0201);
  EXPECT_EQ(d.data.s32[1], 0x0403);
  EXPECT_EQ(d.data.s32[2], 0x0605);
  EXPECT_EQ(d.data.s32[3], 0x0807);
}

/// @brief Transposed source views cast elements in logical row-major order.
TEST(CastLayout, TransposedSourceCastsInLogicalOrder) {
  auto base = makeTensor({4, 3}, kFloat32);
  fillSequence(base.mutableCTensor());
  Tensor baseView = base.getCTensor();
  novaStatus_t st{};
  Tensor view = transpose(&baseView, &st, 0, 1);
  ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);

  auto dst = makeTensor({3, 4}, kFloat64);
  expectOk(cast(&view, &dst.mutableCTensor(), kFloat64), "transpose cast");
  const Tensor d = dst.getCTensor();
  for (size_t r = 0; r < 3; ++r) {
    for (size_t c = 0; c < 4; ++c) {
      EXPECT_DOUBLE_EQ(d.data.f64[(r * 4) + c],
                       static_cast<double>((c * 3) + r))
          << "r=" << r << " c=" << c;
    }
  }
  expectOk(collect(&view), "collect transposed view");
}

/// @brief Broadcast source views repeat their shared element for each lane.
TEST(CastLayout, BroadcastSourceReadsRepeatedElement) {
  auto value = makeTensor({1, 1}, kFloat32);
  value.mutableCTensor().data.f32[0] = 7.25F;
  auto guide = makeTensor({3, 4}, kFloat32);
  Tensor valueView = value.getCTensor();
  Tensor guideView = guide.getCTensor();
  Tensor out = {};
  Tensor guideOut = {};
  const std::array<const Tensor *, 2> inputs{&valueView, &guideView};
  std::array<Tensor *, 2> outputs{&out, &guideOut};
  ASSERT_EQ(broadcast(inputs.data(), outputs.data(), 2).err, novaSuccess);
  ASSERT_FALSE(is_contiguous(&out));

  auto dst = makeTensor({3, 4}, kFloat64);
  expectOk(cast(&out, &dst.mutableCTensor(), kFloat64), "broadcast cast");
  const Tensor d = dst.getCTensor();
  for (size_t i = 0; i < 12; ++i) {
    EXPECT_DOUBLE_EQ(d.data.f64[i], 7.25) << "i=" << i;
  }
  expectOk(collect(&out), "collect broadcast view");
  expectOk(collect(&guideOut), "collect guide view");
}

/// @brief Strided packed FP4 sources decode lanes in logical order.
TEST(CastLayout, PackedFp4StridedSourceCastsInLogicalOrder) {
  // Logical shape {2, 3, 8}; stored shape is {2, 3, 4} bytes.
  auto base = makeTensor({2, 3, 8}, kFloat4E2M1fn);
  ASSERT_EQ(base.getCTensor().size, size_t{24});
  for (size_t i = 0; i < 48; ++i) {
    writeRaw(base.mutableCTensor(), i, i % 16U);
  }
  Tensor baseView = base.getCTensor();
  novaStatus_t st{};
  Tensor view = transpose(&baseView, &st, 0, 1);
  ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);

  auto dst = makeTensor({3, 2, 8}, kFloat32);
  expectOk(cast(&view, &dst.mutableCTensor(), kFloat32), "fp4 transpose cast");
  const Tensor d = dst.getCTensor();
  for (size_t r = 0; r < 3; ++r) {
    for (size_t c = 0; c < 2; ++c) {
      for (size_t k = 0; k < 8; ++k) {
        const size_t srcLinear = (c * 3 * 8) + (r * 8) + k;
        const uint64_t nibble = srcLinear % 16U;
        const float want =
            static_cast<float>(referenceDecode(kFp4E2M1, nibble));
        const size_t dstLinear = (((r * 2) + c) * 8) + k;
        EXPECT_FLOAT_EQ(d.data.f32[dstLinear], want)
            << "r=" << r << " c=" << c << " k=" << k;
      }
    }
  }
  expectOk(collect(&view), "collect fp4 transpose view");
}

/// @brief Strided scalar sources pack into a dense FP4 destination.
TEST(CastLayout, StridedSourcePacksIntoFp4Destination) {
  auto base = makeTensor({2, 3, 8}, kFloat32);
  const std::array<float, 8> kValues{
      0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F,
  };
  for (size_t i = 0; i < 48; ++i) {
    base.mutableCTensor().data.f32[i] = kValues[i % 8U];
  }
  Tensor baseView = base.getCTensor();
  novaStatus_t st{};
  Tensor view = transpose(&baseView, &st, 0, 1);
  ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);

  auto dst = makeTensor({3, 2, 8}, kFloat4E2M1fn);
  expectOk(cast(&view, &dst.mutableCTensor(), kFloat4E2M1fn),
           "strided fp4 pack");
  const Tensor d = dst.getCTensor();
  for (size_t r = 0; r < 3; ++r) {
    for (size_t c = 0; c < 2; ++c) {
      for (size_t k = 0; k < 8; ++k) {
        const size_t srcLinear = (c * 3 * 8) + (r * 8) + k;
        const float value = kValues[srcLinear % 8U];
        const uint64_t want =
            referenceEncode(kFp4E2M1, static_cast<double>(value));
        const size_t dstLinear = (((r * 2) + c) * 8) + k;
        EXPECT_EQ(readRaw(d, dstLinear), want)
            << "r=" << r << " c=" << c << " k=" << k;
      }
    }
  }
  expectOk(collect(&view), "collect strided pack view");
}

/// @brief Cast rejects mismatched shapes, destination dtype and layouts.
TEST(CastLayout, MetadataAndValidationErrors) {
  auto src = makeTensor({4}, kFloat32);
  Tensor srcView = src.getCTensor();
  auto small = makeTensor({3}, kFloat16);
  expectError(cast(&srcView, &small.mutableCTensor(), kFloat16),
              novaShapeMismatch, "shape mismatch");

  auto wrongDtype = makeTensor({4}, kFloat64);
  expectError(cast(&srcView, &wrongDtype.mutableCTensor(), kFloat16),
              novaInvalidDtype, "dst dtype mismatch");

  auto dst = makeTensor({4}, kFloat16);
  Tensor offsetDst = dst.getCTensor();
  offsetDst.offset = 2U;
  expectError(cast(&srcView, &offsetDst, kFloat16), novaInvalidMemoryLayout,
              "dst offset");

  auto noncontigBase = makeTensor({2, 2}, kFloat16);
  Tensor noncontigBaseView = noncontigBase.getCTensor();
  novaStatus_t st{};
  Tensor noncontig = transpose(&noncontigBaseView, &st, 0, 1);
  ASSERT_EQ(st.err, novaSuccess);
  auto square = makeTensor({2, 2}, kFloat32);
  Tensor squareView = square.getCTensor();
  expectError(cast(&squareView, &noncontig, kFloat16), novaInvalidMemoryLayout,
              "non-contiguous dst");
  expectOk(collect(&noncontig), "collect non-contiguous view");
}

/// @brief Packed scalar pairs and overflowing shape products are rejected.
TEST(CastLayout, PackedScalarAndShapeOverflowAreRejected) {
  novaStatus_t st{};
  TensorCXX packedScalar(kFloat4E2M1fn, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
  TensorCXX f32Scalar(kFloat32, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
  Tensor packed = packedScalar.mutableCTensor();
  Tensor unpacked = f32Scalar.mutableCTensor();
  expectError(cast(&packed, &unpacked, kFloat32), novaShapeMismatch,
              "packed scalar unpack");
  expectError(cast(&unpacked, &packed, kFloat4E2M1fn), novaShapeMismatch,
              "scalar packed pack");

  TensorCXX srcMeta(std::vector<size_t>{2}, kFloat4E2M1fn, kDeviceMeta, false,
                    false, &st);
  ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
  TensorCXX dstMeta(std::vector<size_t>{2}, kFloat32, kDeviceMeta, false, false,
                    &st);
  ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
  Tensor badSrc = srcMeta.mutableCTensor();
  Tensor badDst = dstMeta.mutableCTensor();
  badSrc.shape[0] = (std::numeric_limits<size_t>::max() / 2U) + 1U;
  badDst.shape[0] = 0U;
  expectError(cast(&badSrc, &badDst, kFloat32), novaShapeMismatch,
              "packed shape multiplication overflow");
}

/// @brief Meta and empty casts succeed and preserve destination version.
TEST(CastLayout, MetaAndEmptyAndVersionBehavior) {
  novaStatus_t st{};
  TensorCXX metaSrc(std::vector<size_t>{4}, kFloat32, kDeviceMeta, false, false,
                    &st);
  ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
  TensorCXX metaDst(std::vector<size_t>{4}, kFloat16, kDeviceMeta, false, false,
                    &st);
  ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
  expectOk(cast(&metaSrc.mutableCTensor(), &metaDst.mutableCTensor(), kFloat16),
           "meta cast");

  auto emptySrc = makeTensor({0}, kFloat32);
  Tensor emptySrcView = emptySrc.getCTensor();
  auto emptyDst = makeTensor({0}, kFloat16);
  expectOk(cast(&emptySrcView, &emptyDst.mutableCTensor(), kFloat16),
           "empty cast");

  auto pair = makePair(kFloat32, kFloat16, 8, 1U);
  ASSERT_TRUE(pair.ok);
  const uint32_t before =
      version_handle_load(&pair.dst.mutableCTensor().version);
  expectOk(
      cast(&pair.src.mutableCTensor(), &pair.dst.mutableCTensor(), kFloat16),
      "out-of-place cast");
  EXPECT_EQ(version_handle_load(&pair.dst.mutableCTensor().version), before);
}

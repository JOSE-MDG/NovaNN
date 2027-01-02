/**
 * @file GpuLayout_test.cpp
 * @brief Device cast layout coverage: offsets, strides, broadcast, packed FP4.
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
#include <ncore/core/version.h>
#include <ncore/headeronly/wrappers/tensor.hh>
#include <ncore/tensor.h>

#include <tests/common/Gpu.hpp>
#include <tests/common/Status.hpp>
#include <tests/gpu/Casting.hpp>
#include <tests/oracle/CastingOracle.hpp>

namespace {

using ncore::wrappers::TensorCXX;
using tests::casting::writeRaw;
using tests::common::expectError;
using tests::common::expectOk;
using tests::common::messageOf;

/// @brief Owns a retained view and releases it on scope exit.
class ViewGuard {
public:
  /// @brief Takes ownership of @p view (must be a retained view).
  explicit ViewGuard(Tensor view) : ten(view) {}

  ViewGuard(const ViewGuard &) = delete;
  ViewGuard &operator=(const ViewGuard &) = delete;

  /// @brief Releases the retained storage and version handles.
  ~ViewGuard() {
    if (ten.version.cell != nullptr) {
      (void)collect(&ten);
    }
  }

  /// @brief Returns the owned view.
  [[nodiscard]] Tensor &get() { return ten; }
  /// @brief Returns the owned view.
  [[nodiscard]] const Tensor &get() const { return ten; }

private:
  Tensor ten; ///< Retained view owned by this guard.
};

/// @brief Allocates an owned tensor on @p device with @p shape and @p dtype.
TensorCXX makeTensor(const std::vector<size_t> &shape, DType_ dtype,
                     Device_ device) {
  novaStatus_t st{};
  TensorCXX out(shape, dtype, device, false, false, &st);
  EXPECT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
  return out;
}

/// @brief Fills a contiguous float32 tensor with the sequence 0, 1, 2, ...
void fillSequence(Tensor &ten) {
  for (size_t i = 0; i < ten.size; ++i) {
    ten.data.f32[i] = static_cast<float>(i);
  }
}

/// @brief Stages a contiguous host tensor into a device tensor.
void stage(const Tensor &host, Tensor &device) {
  const novaStatus_t st = transf_tensor_from_host(&host, &device, false);
  EXPECT_EQ(st.err, novaSuccess) << messageOf(st);
}

/// @brief Casts the same logical view on CPU and device and compares bytes.
void expectDeviceCastMatchesHost(const Tensor &hostSrc, const Tensor &devSrc,
                                 const std::vector<size_t> &dstShape,
                                 DType_ target, std::string_view label) {
  TensorCXX hostDst = makeTensor(dstShape, target, kDeviceCPU);
  TensorCXX devDst = makeTensor(dstShape, target, kDeviceGPU);
  TensorCXX home = makeTensor(dstShape, target, kDeviceCPU);

  expectOk(cast(&hostSrc, &hostDst.mutableCTensor(), target),
           "host reference cast");
  expectOk(cast(&devSrc, &devDst.mutableCTensor(), target), "device cast");
  const novaStatus_t fetch = transf_tensor_from_device(
      &devDst.mutableCTensor(), &home.mutableCTensor(), false);
  ASSERT_EQ(fetch.err, novaSuccess) << messageOf(fetch);
  const size_t bytes = home.getSize() * home.itemSize();
  ASSERT_EQ(bytes, hostDst.getSize() * hostDst.itemSize());
  EXPECT_EQ(std::memcmp(home.getCTensor().data.data,
                        hostDst.getCTensor().data.data, bytes),
            0)
      << label;
}

} // namespace

/// @brief Device casts honor source byte offsets.
TEST(GpuCastLayout, SourceByteOffsetIsHonored) {
  NOVA_TEST_REQUIRE_GPU();
  auto hostBase = makeTensor({8}, kFloat32, kDeviceCPU);
  fillSequence(hostBase.mutableCTensor());
  auto devBase = makeTensor({8}, kFloat32, kDeviceGPU);
  stage(hostBase.getCTensor(), devBase.mutableCTensor());

  Tensor hostView = hostBase.getCTensor();
  hostView.shape[0] = 4;
  hostView.size = 4;
  hostView.logical_size = 4;
  hostView.offset = 2U * sizeof(float);
  Tensor devView = devBase.getCTensor();
  devView.shape[0] = 4;
  devView.size = 4;
  devView.logical_size = 4;
  devView.offset = 2U * sizeof(float);
  expectDeviceCastMatchesHost(hostView, devView, {4}, kFloat64,
                              "device offset cast");
}

/// @brief Device casts read unaligned source offsets safely.
TEST(GpuCastLayout, UnalignedSourceByteOffsetIsByteSafe) {
  NOVA_TEST_REQUIRE_GPU();
  auto hostBase = makeTensor({8}, kSigned16, kDeviceCPU);
  auto *bytes = hostBase.mutableCTensor().data.data;
  for (size_t i = 0; i < 16; ++i) {
    bytes[i] = static_cast<unsigned char>(i);
  }
  auto devBase = makeTensor({8}, kSigned16, kDeviceGPU);
  stage(hostBase.getCTensor(), devBase.mutableCTensor());

  Tensor hostView = hostBase.getCTensor();
  hostView.shape[0] = 4;
  hostView.size = 4;
  hostView.logical_size = 4;
  hostView.offset = 1U;
  Tensor devView = devBase.getCTensor();
  devView.shape[0] = 4;
  devView.size = 4;
  devView.logical_size = 4;
  devView.offset = 1U;
  expectDeviceCastMatchesHost(hostView, devView, {4}, kSigned32,
                              "device unaligned offset cast");
}

/// @brief Device casts traverse transposed sources in logical order.
TEST(GpuCastLayout, TransposedSourceCastsInLogicalOrder) {
  NOVA_TEST_REQUIRE_GPU();
  auto hostBase = makeTensor({4, 3}, kFloat32, kDeviceCPU);
  fillSequence(hostBase.mutableCTensor());
  auto devBase = makeTensor({4, 3}, kFloat32, kDeviceGPU);
  stage(hostBase.getCTensor(), devBase.mutableCTensor());

  Tensor hostBaseView = hostBase.getCTensor();
  Tensor devBaseView = devBase.getCTensor();
  novaStatus_t st{};
  ViewGuard hostView(transpose(&hostBaseView, &st, 0, 1));
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  st = {};
  ViewGuard devView(transpose(&devBaseView, &st, 0, 1));
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  expectDeviceCastMatchesHost(hostView.get(), devView.get(), {3, 4}, kFloat64,
                              "device transpose cast");
}

/// @brief Device casts expand broadcast sources in logical order.
TEST(GpuCastLayout, BroadcastSourceReadsRepeatedElement) {
  NOVA_TEST_REQUIRE_GPU();
  auto hostValue = makeTensor({1, 1}, kFloat32, kDeviceCPU);
  hostValue.mutableCTensor().data.f32[0] = 7.25F;
  auto devValue = makeTensor({1, 1}, kFloat32, kDeviceGPU);
  stage(hostValue.getCTensor(), devValue.mutableCTensor());
  auto hostGuide = makeTensor({3, 4}, kFloat32, kDeviceCPU);
  auto devGuide = makeTensor({3, 4}, kFloat32, kDeviceGPU);
  stage(hostGuide.getCTensor(), devGuide.mutableCTensor());

  Tensor hostValueView = hostValue.getCTensor();
  Tensor hostGuideView = hostGuide.getCTensor();
  Tensor hostOut{};
  Tensor hostOutGuide{};
  const std::array<const Tensor *, 2> hostInputs{
      &hostValueView,
      &hostGuideView,
  };
  std::array<Tensor *, 2> hostOutputs{&hostOut, &hostOutGuide};
  ASSERT_EQ(broadcast(hostInputs.data(), hostOutputs.data(), 2).err,
            novaSuccess);
  ViewGuard hostValueOut(hostOut);
  ViewGuard hostGuideOut(hostOutGuide);

  Tensor devValueView = devValue.getCTensor();
  Tensor devGuideView = devGuide.getCTensor();
  Tensor devOut{};
  Tensor devOutGuide{};
  const std::array<const Tensor *, 2> devInputs{&devValueView, &devGuideView};
  std::array<Tensor *, 2> devOutputs{&devOut, &devOutGuide};
  ASSERT_EQ(broadcast(devInputs.data(), devOutputs.data(), 2).err, novaSuccess);
  ViewGuard devValueOut(devOut);
  ViewGuard devGuideOut(devOutGuide);

  expectDeviceCastMatchesHost(hostValueOut.get(), devValueOut.get(), {3, 4},
                              kFloat64, "device broadcast cast");
}

/// @brief Device casts decode strided packed FP4 sources in logical order.
TEST(GpuCastLayout, PackedFp4StridedSourceCastsInLogicalOrder) {
  NOVA_TEST_REQUIRE_GPU();
  auto hostBase = makeTensor({2, 3, 8}, kFloat4E2M1fn, kDeviceCPU);
  for (size_t i = 0; i < hostBase.getSize() * 2U; ++i) {
    writeRaw(hostBase.mutableCTensor(), i, i % 16U);
  }
  auto devBase = makeTensor({2, 3, 8}, kFloat4E2M1fn, kDeviceGPU);
  stage(hostBase.getCTensor(), devBase.mutableCTensor());

  Tensor hostBaseView = hostBase.getCTensor();
  Tensor devBaseView = devBase.getCTensor();
  novaStatus_t st{};
  ViewGuard hostView(transpose(&hostBaseView, &st, 0, 1));
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  st = {};
  ViewGuard devView(transpose(&devBaseView, &st, 0, 1));
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  expectDeviceCastMatchesHost(hostView.get(), devView.get(), {3, 2, 8},
                              kFloat32, "device fp4 strided unpack");
}

/// @brief Device casts pack strided sources into dense FP4 bytes.
TEST(GpuCastLayout, StridedSourcePacksIntoFp4Destination) {
  NOVA_TEST_REQUIRE_GPU();
  auto hostBase = makeTensor({2, 3, 8}, kFloat32, kDeviceCPU);
  fillSequence(hostBase.mutableCTensor());
  auto devBase = makeTensor({2, 3, 8}, kFloat32, kDeviceGPU);
  stage(hostBase.getCTensor(), devBase.mutableCTensor());

  Tensor hostBaseView = hostBase.getCTensor();
  Tensor devBaseView = devBase.getCTensor();
  novaStatus_t st{};
  ViewGuard hostView(transpose(&hostBaseView, &st, 0, 1));
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  st = {};
  ViewGuard devView(transpose(&devBaseView, &st, 0, 1));
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  expectDeviceCastMatchesHost(hostView.get(), devView.get(), {3, 2, 8},
                              kFloat4E2M1fn, "device fp4 strided pack");
}

/// @brief High-rank strided device sources use the generic size_t fallback.
TEST(GpuCastLayout, HighRankStridedUsesGenericFallback) {
  NOVA_TEST_REQUIRE_GPU();
  auto hostBase = makeTensor({2, 2, 2, 2, 2, 4}, kFloat32, kDeviceCPU);
  fillSequence(hostBase.mutableCTensor());
  auto devBase = makeTensor({2, 2, 2, 2, 2, 4}, kFloat32, kDeviceGPU);
  stage(hostBase.getCTensor(), devBase.mutableCTensor());

  std::array<int, 6> dims{};
  for (size_t i = 0; i < dims.size(); ++i) {
    dims[i] = static_cast<int>(dims.size() - 1U - i);
  }
  Tensor hostBaseView = hostBase.getCTensor();
  Tensor devBaseView = devBase.getCTensor();
  novaStatus_t st{};
  ViewGuard hostView(permute(&hostBaseView, &st, dims.data()));
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  st = {};
  ViewGuard devView(permute(&devBaseView, &st, dims.data()));
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  expectDeviceCastMatchesHost(hostView.get(), devView.get(), {4, 2, 2, 2, 2, 2},
                              kFloat64, "device generic strided cast");
}

/// @brief High-rank packed FP4 device casts work in both directions.
TEST(GpuCastLayout, HighRankPackedFp4BothDirections) {
  NOVA_TEST_REQUIRE_GPU();
  // Unpack: packed source keeps its innermost dim last.
  {
    auto hostBase = makeTensor({2, 2, 2, 2, 2, 4}, kFloat4E2M1fn, kDeviceCPU);
    for (size_t i = 0; i < hostBase.getSize() * 2U; ++i) {
      writeRaw(hostBase.mutableCTensor(), i, i % 16U);
    }
    auto devBase = makeTensor({2, 2, 2, 2, 2, 4}, kFloat4E2M1fn, kDeviceGPU);
    stage(hostBase.getCTensor(), devBase.mutableCTensor());

    std::array<int, 6> dims{4, 3, 2, 1, 0, 5};
    Tensor hostBaseView = hostBase.getCTensor();
    Tensor devBaseView = devBase.getCTensor();
    novaStatus_t st{};
    ViewGuard hostView(permute(&hostBaseView, &st, dims.data()));
    ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
    st = {};
    ViewGuard devView(permute(&devBaseView, &st, dims.data()));
    ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
    expectDeviceCastMatchesHost(hostView.get(), devView.get(),
                                {2, 2, 2, 2, 2, 4}, kFloat32,
                                "device generic fp4 unpack");
  }
  // Pack: plain strided source into a packed destination.
  {
    auto hostBase = makeTensor({2, 2, 2, 2, 2, 4}, kFloat32, kDeviceCPU);
    fillSequence(hostBase.mutableCTensor());
    auto devBase = makeTensor({2, 2, 2, 2, 2, 4}, kFloat32, kDeviceGPU);
    stage(hostBase.getCTensor(), devBase.mutableCTensor());

    std::array<int, 6> dims{4, 3, 2, 1, 0, 5};
    Tensor hostBaseView = hostBase.getCTensor();
    Tensor devBaseView = devBase.getCTensor();
    novaStatus_t st{};
    ViewGuard hostView(permute(&hostBaseView, &st, dims.data()));
    ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
    st = {};
    ViewGuard devView(permute(&devBaseView, &st, dims.data()));
    ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
    expectDeviceCastMatchesHost(hostView.get(), devView.get(),
                                {2, 2, 2, 2, 2, 4}, kFloat4E2M1fn,
                                "device generic fp4 pack");
  }
}

/// @brief Device casts enforce validation and preserve meta, empty and version behavior.
TEST(GpuCastLayout, ValidationMetaEmptyAndVersionBehavior) {
  NOVA_TEST_REQUIRE_GPU();
  auto src = makeTensor({4}, kFloat32, kDeviceGPU);
  Tensor srcView = src.getCTensor();
  auto small = makeTensor({3}, kFloat16, kDeviceGPU);
  expectError(cast(&srcView, &small.mutableCTensor(), kFloat16),
              novaShapeMismatch, "device shape mismatch");

  auto wrongDtype = makeTensor({4}, kFloat64, kDeviceGPU);
  expectError(cast(&srcView, &wrongDtype.mutableCTensor(), kFloat16),
              novaInvalidDtype, "device dst dtype mismatch");

  auto dst = makeTensor({4}, kFloat16, kDeviceGPU);
  Tensor offsetDst = dst.getCTensor();
  offsetDst.offset = 2U;
  expectError(cast(&srcView, &offsetDst, kFloat16), novaInvalidMemoryLayout,
              "device dst offset");

  auto noncontigBase = makeTensor({2, 2}, kFloat16, kDeviceGPU);
  Tensor noncontigBaseView = noncontigBase.getCTensor();
  novaStatus_t st{};
  ViewGuard noncontig(transpose(&noncontigBaseView, &st, 0, 1));
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  auto square = makeTensor({2, 2}, kFloat32, kDeviceGPU);
  Tensor squareView = square.getCTensor();
  expectError(cast(&squareView, &noncontig.get(), kFloat16),
              novaInvalidMemoryLayout, "device non-contiguous dst");

  novaStatus_t metaSt{};
  TensorCXX metaSrc(std::vector<size_t>{4}, kFloat32, kDeviceMeta, false, false,
                    &metaSt);
  ASSERT_EQ(metaSt.err, novaSuccess) << messageOf(metaSt);
  TensorCXX metaDst(std::vector<size_t>{4}, kFloat16, kDeviceMeta, false, false,
                    &metaSt);
  ASSERT_EQ(metaSt.err, novaSuccess) << messageOf(metaSt);
  expectOk(cast(&metaSrc.mutableCTensor(), &metaDst.mutableCTensor(), kFloat16),
           "device meta cast");

  auto emptySrc = makeTensor({0}, kFloat32, kDeviceGPU);
  auto emptyDst = makeTensor({0}, kFloat16, kDeviceGPU);
  expectOk(
      cast(&emptySrc.mutableCTensor(), &emptyDst.mutableCTensor(), kFloat16),
      "device empty cast");

  auto pairSrc = makeTensor({8}, kFloat32, kDeviceGPU);
  auto pairDst = makeTensor({8}, kFloat16, kDeviceGPU);
  auto home = makeTensor({8}, kFloat16, kDeviceCPU);
  const uint32_t before =
      version_handle_load(&pairDst.mutableCTensor().version);
  expectOk(cast(&pairSrc.mutableCTensor(), &pairDst.mutableCTensor(), kFloat16),
           "device out-of-place cast");
  expectOk(transf_tensor_from_device(&pairDst.mutableCTensor(),
                                     &home.mutableCTensor(), false),
           "device result fetch");
  EXPECT_EQ(version_handle_load(&pairDst.mutableCTensor().version), before);
}

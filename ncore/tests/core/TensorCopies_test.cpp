/**
 * @file TensorCopies_test.cpp
 * @brief Unit tests for tensor deep-copying.
 *
 * Exercises `deepcopy()` (ncore/src/core/copy.c): payload and metadata
 * equality across shapes, recursive gradient copying, META tensors, error
 * reporting for invalid destinations and device/dtype pairs, and
 * device-to-device copies on GPU builds.
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include <ncore/core/alloc.h>
#include <ncore/core/copy.h>
#include <ncore/core/device.h>
#include <ncore/core/dtype.h>
#include <ncore/core/status.h>
#include <ncore/headeronly/macros.h>
#include <ncore/headeronly/wrappers/tensor.hh>
#include <ncore/tensor.h>
#include <ncore/threading/parallel.h>
#include <ncore/threading/threads.h>

#include <tests/common/Gpu.hpp>
#include <tests/rng/Fill.hpp>
#include <tests/tensor/TensorUtils.hpp>

namespace {

using ncore::wrappers::TensorCXX;
using ncore::wrappers::unallocated;
using tests::rng::fillBytes;
using tests::rng::fillTensor;
using tests::tensor::expectBytesEqual;
using tests::tensor::expectMetadataEqual;

TEST(TensorCopies, MetadataAndDataEquality) {
  novaStatus_t st{};
  TensorCXX src({3, 4, 5}, kFloat32, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess);
  Tensor srcView = src.getCTensor();
  EXPECT_EQ(fillTensor(srcView).err, novaSuccess);

  TensorCXX dst(unallocated, {3, 4, 5}, kFloat32, kDeviceCPU, false, false,
                &st);
  ASSERT_EQ(st.err, novaSuccess);

  deepcopy(&srcView, &dst.mutableCTensor(), &st);
  ASSERT_EQ(st.err, novaSuccess);

  const Tensor dcv = dst.getCTensor();
  EXPECT_TRUE(is_allocated(&dcv));
  expectMetadataEqual(srcView, dcv);
  expectBytesEqual(srcView.data.data, dcv.data.data,
                   srcView.size * srcView.item_size, "deep-copied payload");
}

TEST(TensorCopies, ShapeVariantsAreCopied) {
  novaStatus_t st{};
  const std::vector<std::vector<size_t>> shapes = {
      {7}, {2, 3, 4}, std::vector<size_t>(NOVA_MAX_DIMS, 1), {1}};

  for (const auto &shape : shapes) {
    SCOPED_TRACE(::testing::Message() << "rank=" << shape.size());
    TensorCXX src(shape, kFloat32, kDeviceCPU, false, false, &st);
    ASSERT_EQ(st.err, novaSuccess);
    Tensor sv = src.getCTensor();
    EXPECT_EQ(fillTensor(sv).err, novaSuccess);

    TensorCXX dst(unallocated, shape, kFloat32, kDeviceCPU, false, false, &st);
    ASSERT_EQ(st.err, novaSuccess);

    deepcopy(&sv, &dst.mutableCTensor(), &st);
    ASSERT_EQ(st.err, novaSuccess);

    const Tensor dcv = dst.getCTensor();
    expectMetadataEqual(sv, dcv);
    expectBytesEqual(sv.data.data, dcv.data.data, sv.size * sv.item_size,
                     "deep-copied payload");
  }

  /* Scalar variant: created through the scalar constructors. */
  TensorCXX ssrc(kFloat32, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess);
  Tensor ssv = ssrc.getCTensor();
  EXPECT_EQ(fillTensor(ssv).err, novaSuccess);

  TensorCXX sdst(unallocated, kFloat32, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess);

  deepcopy(&ssv, &sdst.mutableCTensor(), &st);
  ASSERT_EQ(st.err, novaSuccess);

  const Tensor sdcv = sdst.getCTensor();
  expectBytesEqual(ssv.data.data, sdcv.data.data, ssv.size * ssv.item_size,
                   "scalar deep-copied payload");
}

TEST(TensorCopies, GradientSubtreeDeepCopied) {
  novaStatus_t st{};
  TensorCXX src({2, 3}, kFloat32, kDeviceCPU, true, false, &st);
  ASSERT_EQ(st.err, novaSuccess);
  Tensor sv = src.getCTensor();
  EXPECT_EQ(fillTensor(sv).err, novaSuccess);
  ASSERT_TRUE(sv.grad != nullptr);

  st = tests::tensor::allocateGrad(sv);
  ASSERT_EQ(st.err, novaSuccess);
  EXPECT_EQ(fillBytes(sv.grad->data.data, sv.grad->size * sv.grad->item_size,
                      0xDEADBEEFu)
                .err,
            novaSuccess);

  /* Destination without a pre-existing grad: deepcopy attaches the copy. */
  TensorCXX dst(unallocated, {2, 3}, kFloat32, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess);

  deepcopy(&sv, &dst.mutableCTensor(), &st);
  ASSERT_EQ(st.err, novaSuccess);

  const Tensor dcv = dst.getCTensor();
  ASSERT_TRUE(dcv.grad != nullptr);
  EXPECT_TRUE(is_allocated(dcv.grad));
  EXPECT_TRUE(dcv.grad->is_leaf_);
  expectBytesEqual(sv.grad->data.data, dcv.grad->data.data,
                   sv.grad->size * sv.grad->item_size, "gradient payload");

  /* Independence of the grad buffers. */
  sv.grad->data.u8[0] = static_cast<uint8>(sv.grad->data.u8[0] ^ 0xFFu);
  EXPECT_NE(0, std::memcmp(sv.grad->data.data, dcv.grad->data.data,
                           sv.grad->size * sv.grad->item_size));
}

/* FP4 gradient shells live in storage units: deepcopy converts the
   shell shape to logical units before recreating it, so an odd last
   storage dim no longer fails shell creation. */
TEST(TensorCopies, PackedGradientSubtreeKeepsStorageShape) {
  novaStatus_t st{};
  TensorCXX src({2, 6}, kFloat4E2M1fn, kDeviceCPU, true, false, &st);
  ASSERT_EQ(st.err, novaSuccess);
  Tensor sv = src.getCTensor();
  ASSERT_TRUE(sv.grad != nullptr);
  ASSERT_EQ(sv.grad->shape[0], size_t{2});
  ASSERT_EQ(sv.grad->shape[1], size_t{3});
  EXPECT_EQ(fillBytes(sv.data.data, sv.size * sv.item_size, 0xDEADBEEFu).err,
            novaSuccess);
  ASSERT_EQ(tests::tensor::allocateGrad(sv).err, novaSuccess);
  EXPECT_EQ(fillBytes(sv.grad->data.data, sv.grad->size * sv.grad->item_size,
                      0x13572468U)
                .err,
            novaSuccess);

  TensorCXX dst(unallocated, {2, 6}, kFloat4E2M1fn, kDeviceCPU, false, false,
                &st);
  ASSERT_EQ(st.err, novaSuccess);

  deepcopy(&sv, &dst.mutableCTensor(), &st);
  ASSERT_EQ(st.err, novaSuccess);

  const Tensor dcv = dst.getCTensor();
  expectMetadataEqual(sv, dcv);
  expectBytesEqual(sv.data.data, dcv.data.data, sv.size * sv.item_size,
                   "packed payload");

  ASSERT_TRUE(dcv.grad != nullptr);
  EXPECT_NE(dcv.grad, sv.grad);
  EXPECT_TRUE(dcv.grad->dtype == kFloat4E2M1fn);
  EXPECT_EQ(dcv.grad->ndims, size_t{2});
  EXPECT_EQ(dcv.grad->shape[0], size_t{2});
  EXPECT_EQ(dcv.grad->shape[1], size_t{3});
  EXPECT_EQ(dcv.grad->size, size_t{6});
  EXPECT_EQ(dcv.grad->logical_size, size_t{12});
  ASSERT_TRUE(is_grad_allocated(dcv.grad));
  expectBytesEqual(sv.grad->data.data, dcv.grad->data.data,
                   sv.grad->size * sv.grad->item_size, "packed gradient");
}

TEST(TensorCopies, ScalarGradientBranch) {
  novaStatus_t st{};
  TensorCXX src(kFloat32, kDeviceCPU, true, false, &st);
  ASSERT_EQ(st.err, novaSuccess);
  Tensor sv = src.getCTensor();
  ASSERT_TRUE(is_scalar(&sv));
  ASSERT_TRUE(sv.grad != nullptr);

  st = tests::tensor::allocateGrad(sv);
  ASSERT_EQ(st.err, novaSuccess);
  EXPECT_EQ(
      fillBytes(sv.grad->data.data, sv.grad->size * sv.grad->item_size).err,
      novaSuccess);

  TensorCXX dst(unallocated, kFloat32, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess);

  deepcopy(&sv, &dst.mutableCTensor(), &st);
  ASSERT_EQ(st.err, novaSuccess);

  const Tensor dcv = dst.getCTensor();
  ASSERT_TRUE(dcv.grad != nullptr);
  EXPECT_TRUE(is_allocated(dcv.grad));
  expectBytesEqual(sv.grad->data.data, dcv.grad->data.data,
                   sv.grad->size * sv.grad->item_size,
                   "scalar gradient payload");
}

TEST(TensorCopies, LargeHostPayloadCopiesAllBytes) {
  novaStatus_t st{};
  // Deliberately not a multiple of the 64-byte parallel chunk.
  constexpr size_t kCount = 65537;
  constexpr uint32 kThreads = 4;

  ASSERT_EQ(set_num_threads_to(ParallelComputeGroup, kThreads).err,
            novaSuccess);
  struct RestoreThreads {
    ~RestoreThreads() { (void)set_num_threads_to(ParallelComputeGroup, 1); }
  } restore;

  TensorCXX src({kCount}, kUnSigned8, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess);
  Tensor sv = src.getCTensor();
  const LayoutWork work = make_layout_work(&sv, true);
  EXPECT_TRUE(decide_layout(&work, kThreads).go)
      << "the parallel copy branch must be taken";
  EXPECT_EQ(fillTensor(sv).err, novaSuccess);

  TensorCXX dst(unallocated, {kCount}, kUnSigned8, kDeviceCPU, false, false,
                &st);
  ASSERT_EQ(st.err, novaSuccess);
  deepcopy(&sv, &dst.mutableCTensor(), &st);
  ASSERT_EQ(st.err, novaSuccess);

  const Tensor dcv = dst.getCTensor();
  expectBytesEqual(sv.data.data, dcv.data.data, sv.size * sv.item_size,
                   "large host payload");
}

TEST(TensorCopies, SimdCopyDispatchesByDtypeWidth) {
  struct Case {
    DType_ dtype;
    size_t count;
    const char *label;
  };
  // Payloads leave several remainders modulo 16, including packed FP4.
  for (const Case c :
       {Case{.dtype = kFloat4E2M1fn, .count = 65538U, .label = "fp4"},
        Case{.dtype = kUnSigned8, .count = 65537U, .label = "u8"},
        Case{.dtype = kFloat16, .count = 32769U, .label = "f16"},
        Case{.dtype = kFloat32, .count = 16385U, .label = "f32"},
        Case{.dtype = kFloat64, .count = 8193U, .label = "f64"}}) {
    SCOPED_TRACE(c.label);
    novaStatus_t st{};
    TensorCXX src({c.count}, c.dtype, kDeviceCPU, false, false, &st);
    ASSERT_EQ(st.err, novaSuccess);
    Tensor sv = src.getCTensor();
    EXPECT_EQ(fillTensor(sv).err, novaSuccess);

    TensorCXX dst(unallocated, {c.count}, c.dtype, kDeviceCPU, false, false,
                  &st);
    ASSERT_EQ(st.err, novaSuccess);
    deepcopy(&sv, &dst.mutableCTensor(), &st);
    ASSERT_EQ(st.err, novaSuccess);

    const Tensor dcv = dst.getCTensor();
    expectBytesEqual(sv.data.data, dcv.data.data, sv.size * sv.item_size,
                     c.label);
  }
}

TEST(TensorCopies, CopyIsIndependentFromSource) {
  novaStatus_t st{};
  TensorCXX src({8}, kFloat32, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess);
  Tensor sv = src.getCTensor();
  EXPECT_EQ(fillTensor(sv).err, novaSuccess);

  TensorCXX dst(unallocated, {8}, kFloat32, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess);

  deepcopy(&sv, &dst.mutableCTensor(), &st);
  ASSERT_EQ(st.err, novaSuccess);

  const size_t bytes = sv.size * sv.item_size;
  std::vector<uint8_t> snapshot(bytes);
  std::memcpy(snapshot.data(), dst.getCTensor().data.data, bytes);

  EXPECT_EQ(fillBytes(sv.data.data, bytes, 0xBADFACE5u).err, novaSuccess);
  expectBytesEqual(snapshot.data(), dst.getCTensor().data.data, bytes,
                   "destination snapshot after source mutation");
}

/* META tensors have no backing storage: only metadata is copied. */
TEST(TensorCopies, MetaTensorMetadataOnlyCopy) {
  novaStatus_t st{};
  TensorCXX src({2, 3}, kFloat32, kDeviceMeta, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess);

  TensorCXX dst(unallocated, {2, 3}, kFloat32, kDeviceMeta, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess);

  deepcopy(&src.mutableCTensor(), &dst.mutableCTensor(), &st);
  ASSERT_EQ(st.err, novaSuccess);

  const Tensor scv = src.getCTensor();
  const Tensor dcv = dst.getCTensor();
  EXPECT_FALSE(is_allocated(&scv));
  EXPECT_FALSE(is_allocated(&dcv));
  EXPECT_EQ(scv.storage, nullptr);
  EXPECT_EQ(dcv.storage, nullptr);
  expectMetadataEqual(scv, dcv);
}

TEST(TensorCopies, NullDestinationReportsInvalidTensor) {
  novaStatus_t st{};
  TensorCXX src({2}, kFloat32, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess);
  Tensor sv = src.getCTensor();

  deepcopy(&sv, nullptr, &st);
  EXPECT_EQ(st.err, novaInvalidTensor);
  EXPECT_NE(st.message, nullptr);
}

TEST(TensorCopies, AllocatedDestinationRejected) {
  novaStatus_t st{};
  TensorCXX src({2}, kFloat32, kDeviceCPU, false, false, &st);
  TensorCXX dst({2}, kFloat32, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess);
  Tensor sv = src.getCTensor();
  Tensor dv = dst.getCTensor();

  deepcopy(&sv, &dv, &st);
  EXPECT_EQ(st.err, novaInvalidTensor);
  ASSERT_NE(st.message, nullptr);
  EXPECT_NE(std::strstr(st.message, "create_unallocated_tensor"), nullptr);
}

TEST(TensorCopies, DeviceMismatchReportsInvalidDevice) {
  NOVA_TEST_REQUIRE_GPU();
  novaStatus_t st{};
  TensorCXX src({2, 2}, kFloat32, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess);
  Tensor sv = src.getCTensor();

  TensorCXX dst(unallocated, {2, 2}, kFloat32, kDeviceGPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess);

  deepcopy(&sv, &dst.mutableCTensor(), &st);
  EXPECT_EQ(st.err, novaInvalidDevice);
}

/* A dtype mismatch takes precedence over the device mismatch. */
TEST(TensorCopies, DeviceAndDtypeMismatchReportsInvalidDtype) {
  NOVA_TEST_REQUIRE_GPU();
  novaStatus_t st{};
  TensorCXX src({2, 2}, kFloat32, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess);
  Tensor sv = src.getCTensor();

  TensorCXX dst(unallocated, {2, 2}, kBFloat16, kDeviceGPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess);

  deepcopy(&sv, &dst.mutableCTensor(), &st);
  EXPECT_EQ(st.err, novaInvalidDtype);
}

#if defined(NOVA_HAS_CUDA) or defined(NOVA_HAS_HIP)

namespace {

/**
 * @brief Fills a device tensor by transferring a host pattern into it.
 *
 * Setup utility for GPU cases; uses the tensor-level transfer API.
 */
void fillDeviceTensor(Tensor &dev, const std::vector<size_t> &logical_shape,
                      uint64_t seed) {
  novaStatus_t st{};
  TensorCXX host(logical_shape, dev.dtype, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess);
  Tensor hv = host.getCTensor();
  EXPECT_EQ(fillTensor(hv, seed).err, novaSuccess);
  st = transf_tensor_from_host(&hv, &dev, false);
  ASSERT_EQ(st.err, novaSuccess);
}

/// Short label for parameterized dtype names.
std::string_view dtypeLabel(DType_ dtype) {
  switch (dtype.tag) {
  case Float32:
    return "f32";
  case Signed32:
    return "i32";
  case Float16:
    return "f16";
  default:
    return "dt";
  }
}

} // namespace

/* Parameterized device-to-device deep copy round trip per dtype. */
class TensorCopiesDevice : public ::testing::TestWithParam<DType_> {};

TEST_P(TensorCopiesDevice, DeviceDeepCopyRoundTrip) {
  NOVA_TEST_REQUIRE_GPU();
  const DType_ dtype = GetParam();
  const std::vector<size_t> shape = {4, 8};
  SCOPED_TRACE(dtypeLabel(dtype));

  novaStatus_t st{};
  TensorCXX src(shape, dtype, kDeviceGPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess);
  Tensor sv = src.getCTensor();
  fillDeviceTensor(sv, shape, tests::rng::kDefaultSeed);

  TensorCXX dst(unallocated, shape, dtype, kDeviceGPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess);

  deepcopy(&sv, &dst.mutableCTensor(), &st);
  ASSERT_EQ(st.err, novaSuccess);

  TensorCXX backSrc(shape, dtype, kDeviceCPU, false, false, &st);
  TensorCXX backDst(shape, dtype, kDeviceCPU, false, false, &st);
  Tensor bs = backSrc.getCTensor();
  Tensor bd = backDst.getCTensor();
  const Tensor dv = dst.getCTensor();

  st = transf_tensor_from_device(&sv, &bs, false);
  ASSERT_EQ(st.err, novaSuccess);
  st = transf_tensor_from_device(&dv, &bd, false);
  ASSERT_EQ(st.err, novaSuccess);

  const size_t bytes = sv.size * sv.item_size;
  expectBytesEqual(bs.data.data, bd.data.data, bytes,
                   "device deep-copied payload");

  /* Independence on device: rewrite src, destination keeps old bytes. */
  std::vector<uint8_t> snapshot(bytes);
  std::memcpy(snapshot.data(), bd.data.data, bytes);
  fillDeviceTensor(sv, shape, 0x13579BDFu);
  st = transf_tensor_from_device(&dv, &bd, false);
  ASSERT_EQ(st.err, novaSuccess);
  expectBytesEqual(snapshot.data(), bd.data.data, bytes,
                   "device destination after source rewrite");
}

INSTANTIATE_TEST_SUITE_P(DeviceDtypes, TensorCopiesDevice,
                         ::testing::Values(kFloat32, kSigned32, kFloat16),
                         [](const ::testing::TestParamInfo<DType_> &paramInfo) {
                           switch (paramInfo.param.tag) {
                           case Float32:
                             return std::string("f32");
                           case Signed32:
                             return std::string("i32");
                           case Float16:
                             return std::string("f16");
                           default:
                             return std::string("dt");
                           }
                         });

TEST(TensorCopies, DeviceGradientSubtree) {
  NOVA_TEST_REQUIRE_GPU();
  const std::vector<size_t> shape = {2, 3};
  novaStatus_t st{};

  TensorCXX src(shape, kFloat32, kDeviceGPU, true, false, &st);
  ASSERT_EQ(st.err, novaSuccess);
  Tensor sv = src.getCTensor();
  fillDeviceTensor(sv, shape, tests::rng::kDefaultSeed);
  ASSERT_TRUE(sv.grad != nullptr);

  st = tests::tensor::allocateGrad(sv);
  ASSERT_EQ(st.err, novaSuccess);
  TensorCXX gsrc(shape, kFloat32, kDeviceCPU, false, false, &st);
  Tensor gv = gsrc.getCTensor();
  EXPECT_EQ(fillTensor(gv).err, novaSuccess);
  st = transf_tensor_from_host(&gv, sv.grad, false);
  ASSERT_EQ(st.err, novaSuccess);

  TensorCXX dst(unallocated, shape, kFloat32, kDeviceGPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess);

  deepcopy(&sv, &dst.mutableCTensor(), &st);
  ASSERT_EQ(st.err, novaSuccess);

  const Tensor dcv = dst.getCTensor();
  ASSERT_TRUE(dcv.grad != nullptr);
  EXPECT_TRUE(is_allocated(dcv.grad));

  TensorCXX gback(shape, kFloat32, kDeviceCPU, false, false, &st);
  Tensor gb = gback.getCTensor();
  st = transf_tensor_from_device(dcv.grad, &gb, false);
  ASSERT_EQ(st.err, novaSuccess);
  expectBytesEqual(gv.data.data, gb.data.data, gv.size * gv.item_size,
                   "device gradient payload");
}

TEST(TensorCopies, PinnedHostDeepCopy) {
  NOVA_TEST_REQUIRE_GPU();
  novaStatus_t st{};

  TensorCXX src({64}, kFloat32, kDeviceCPU, false, true, &st);
  ASSERT_EQ(st.err, novaSuccess);
  Tensor sv = src.getCTensor();
  EXPECT_EQ(fillTensor(sv).err, novaSuccess);

  TensorCXX dst(unallocated, {64}, kFloat32, kDeviceCPU, false, true, &st);
  ASSERT_EQ(st.err, novaSuccess);

  deepcopy(&sv, &dst.mutableCTensor(), &st);
  ASSERT_EQ(st.err, novaSuccess);

  const Tensor dcv = dst.getCTensor();
  EXPECT_TRUE(dcv.is_pinned_);
  expectBytesEqual(sv.data.data, dcv.data.data, sv.size * sv.item_size,
                   "pinned deep-copied payload");
}

#endif // defined(NOVA_HAS_CUDA) or defined(NOVA_HAS_HIP)

} // namespace

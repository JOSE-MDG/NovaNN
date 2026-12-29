/**
 * @file StorageRounding_test.cpp
 * @brief Unit tests for storage allocation size-class rounding.
 *
 * Golden rule: payload operations measure the theoretical size, never the
 * rounded reservation. Without an active device backend the dispatcher
 * returns the request unchanged, so pure rounding tests stay deterministic
 * and device-backed cases gate on GPU availability.
 */

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include <ncore/core/alloc.h>
#include <ncore/core/copy.h>
#include <ncore/core/device.h>
#include <ncore/core/dtype.h>
#include <ncore/core/status.h>
#include <ncore/core/storage.h>
#include <ncore/headeronly/wrappers/tensor.hh>
#include <ncore/repr/tensor_repr.h>
#include <ncore/tensor.h>
#include <ncore/threading/parallel/helpers.h>

#include <tests/common/Gpu.hpp>
#include <tests/common/Status.hpp>
#include <tests/rng/Fill.hpp>
#include <tests/tensor/TensorUtils.hpp>

namespace {

using ncore::wrappers::TensorCXX;
using ncore::wrappers::unallocated;

constexpr size_t kDeviceLargeThreshold = size_t{10485760};
constexpr size_t kPinnedLinearLimit = size_t{16384};

/// @brief Theoretical payload of a tensor: element count times item size.
size_t theoretical(const Tensor &ten) { return ten.size * ten.item_size; }

/// @brief One pinned storage rounding input and expected result.
struct TierCase {
  size_t input;
  size_t want;
};

/// @brief Device tiers up to 10 MiB use the 512 B step.
class TierTableDeviceSmall : public ::testing::TestWithParam<TierCase> {};

/// @brief Pinned tiers up to 16 KiB use the 4096 B step.
class TierTablePinnedSmall : public ::testing::TestWithParam<TierCase> {};

/// @brief Device tiers above 10 MiB use the 2 MiB step.
class TierTableDeviceLarge : public ::testing::TestWithParam<TierCase> {};

/// @brief Pinned tiers above 16 KiB use geometric classes within 25% waste.
class TierTablePinnedGeometric : public ::testing::TestWithParam<TierCase> {};

/// @brief Rounding is byte-based and independent of the dtype.
class RoundingDtypeSweep : public ::testing::TestWithParam<DType_> {};
} // namespace

TEST_P(TierTableDeviceSmall, Dispatch) {
  const TierCase param = GetParam();
  SCOPED_TRACE(::testing::Message() << "input=" << param.input);

  novaStatus_t st{};
  const size_t got = round_up_device_small(param.input, &st);
  ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
  EXPECT_EQ(got, param.want);
}

INSTANTIATE_TEST_SUITE_P(
    DeviceSmallSteps, TierTableDeviceSmall,
    ::testing::Values(TierCase{.input = 1, .want = 512},
                      TierCase{.input = 63, .want = 512},
                      TierCase{.input = 100, .want = 512},
                      TierCase{.input = 128, .want = 512},
                      TierCase{.input = 511, .want = 512},
                      TierCase{.input = 512, .want = 512},
                      TierCase{.input = 513, .want = 1024},
                      TierCase{.input = 600, .want = 1024},
                      TierCase{.input = 4096, .want = 4096},
                      TierCase{.input = 4097, .want = 4608},
                      TierCase{.input = 1048575, .want = 1048576},
                      TierCase{.input = 1048576, .want = 1048576},
                      TierCase{.input = 3145828, .want = 3146240},
                      TierCase{.input = 10485760, .want = 10485760}));

TEST_P(TierTablePinnedSmall, Dispatch) {
  const TierCase param = GetParam();
  SCOPED_TRACE(::testing::Message() << "input=" << param.input);

  novaStatus_t st{};
  const size_t got = round_up_pinned_small(param.input, &st);
  ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
  EXPECT_EQ(got, param.want);
}

INSTANTIATE_TEST_SUITE_P(
    PinnedSmallSteps, TierTablePinnedSmall,
    ::testing::Values(TierCase{.input = 1, .want = 4096},
                      TierCase{.input = 63, .want = 4096},
                      TierCase{.input = 100, .want = 4096},
                      TierCase{.input = 511, .want = 4096},
                      TierCase{.input = 513, .want = 4096},
                      TierCase{.input = 4096, .want = 4096},
                      TierCase{.input = 4097, .want = 8192},
                      TierCase{.input = 5000, .want = 8192},
                      TierCase{.input = 8192, .want = 8192},
                      TierCase{.input = 8193, .want = 12288},
                      TierCase{.input = 16384, .want = 16384}));

TEST_P(TierTableDeviceLarge, Dispatch) {
  const TierCase param = GetParam();
  SCOPED_TRACE(::testing::Message() << "input=" << param.input);

  novaStatus_t st{};
  const size_t got = round_up_device_large(param.input, &st);
  ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
  EXPECT_EQ(got, param.want);
}

INSTANTIATE_TEST_SUITE_P(
    DeviceLargeSteps, TierTableDeviceLarge,
    ::testing::Values(TierCase{.input = 10485761, .want = 12582912},
                      TierCase{.input = 20971520, .want = 20971520},
                      TierCase{.input = 20971521, .want = 23068672},
                      TierCase{.input = 30000000, .want = 31457280},
                      TierCase{.input = 52428801, .want = 54525952}));

TEST_P(TierTablePinnedGeometric, Dispatch) {
  const TierCase param = GetParam();
  SCOPED_TRACE(::testing::Message() << "input=" << param.input);

  novaStatus_t st{};
  const size_t got = round_up_pinned_large(param.input, &st);
  ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
  EXPECT_EQ(got, param.want);
}

INSTANTIATE_TEST_SUITE_P(
    PinnedGeometricSteps, TierTablePinnedGeometric,
    ::testing::Values(TierCase{.input = 16385, .want = 20480},
                      TierCase{.input = 17408, .want = 20480},
                      TierCase{.input = 20000, .want = 20480},
                      TierCase{.input = 24577, .want = 28672},
                      TierCase{.input = 524288, .want = 524288},
                      TierCase{.input = 524289, .want = 655360},
                      TierCase{.input = 1153434, .want = 1310720},
                      TierCase{.input = 3145728, .want = 3145728}));

/// @brief Class frontiers switch steps at exactly 10 MiB and 16 KiB.
TEST(StorageRounding, FrontierMinusOnePlusOne) {
  novaStatus_t st{};
  EXPECT_EQ(round_up_device_small(kDeviceLargeThreshold - 1, &st),
            kDeviceLargeThreshold);
  ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
  EXPECT_EQ(round_up_device_small(kDeviceLargeThreshold, &st),
            kDeviceLargeThreshold);
  ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
  EXPECT_EQ(round_up_device_large(kDeviceLargeThreshold + 1, &st),
            size_t{12582912});
  ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);

  EXPECT_EQ(round_up_pinned_small(kPinnedLinearLimit - 1, &st),
            kPinnedLinearLimit);
  ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
  EXPECT_EQ(round_up_pinned_small(kPinnedLinearLimit, &st), kPinnedLinearLimit);
  ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
  EXPECT_EQ(round_up_pinned_large(kPinnedLinearLimit + 1, &st), size_t{20480});
  ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);

  if (tests::common::gpuAvailable()) {
    EXPECT_EQ(resolve_rounded_bytes(kDeviceLargeThreshold, true, false, &st),
              kDeviceLargeThreshold);
    ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
    EXPECT_EQ(
        resolve_rounded_bytes(kDeviceLargeThreshold + 1, true, false, &st),
        size_t{12582912});
    ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
    EXPECT_EQ(resolve_rounded_bytes(kPinnedLinearLimit, false, true, &st),
              kPinnedLinearLimit);
    ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
    EXPECT_EQ(resolve_rounded_bytes(kPinnedLinearLimit + 1, false, true, &st),
              size_t{20480});
    ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
  } else {
    // Without an active backend the dispatcher is identity by design.
    EXPECT_EQ(resolve_rounded_bytes(kDeviceLargeThreshold, true, false, &st),
              kDeviceLargeThreshold);
    ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
  }
}

/// @brief Plain host reservations keep the requested size.
TEST(StorageRounding, HostIdentityKeepsRequested) {
  for (const size_t input : {
           size_t{1},
           size_t{63},
           size_t{512},
           size_t{4096},
           size_t{16385},
           size_t{3000000},
           kDeviceLargeThreshold,
           kDeviceLargeThreshold + 1,
       }) {
    SCOPED_TRACE(::testing::Message() << "input=" << input);
    novaStatus_t st{};
    EXPECT_EQ(resolve_rounded_bytes(input, false, false, &st), input);
    EXPECT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
  }
}

/// @brief The dispatcher routes each placement-flag combination.
TEST(StorageRounding, DispatcherRoutesPlacementFlags) {
  novaStatus_t st{};
  EXPECT_EQ(resolve_rounded_bytes(100, false, false, &st), size_t{100});
  EXPECT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);

  const bool active = tests::common::gpuAvailable();
  const size_t dev = resolve_rounded_bytes(100, true, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
  EXPECT_EQ(dev, active ? size_t{512} : size_t{100});

  const size_t pinned = resolve_rounded_bytes(100, false, true, &st);
  ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
  EXPECT_EQ(pinned, active ? size_t{4096} : size_t{100});

  const size_t pinnedGeo = resolve_rounded_bytes(5000, false, true, &st);
  ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
  EXPECT_EQ(pinnedGeo, active ? size_t{8192} : size_t{5000});
}

/// @brief A host tensor carries requested == order and bytes == rounding.
TEST(StorageRounding, DualSizesMatchRequestAndRounding) {
  novaStatus_t st{};
  TensorCXX ten({4, 8}, kFloat32, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
  const Tensor view = ten.getCTensor();
  ASSERT_TRUE(is_allocated(&view));

  const size_t need = theoretical(view);
  ASSERT_EQ(need, size_t{128});
  EXPECT_EQ(view.storage->handle.requested_bytes, need);
  EXPECT_EQ(view.storage->handle.bytes, need);
  EXPECT_GE(view.storage->handle.bytes, view.storage->handle.requested_bytes);

  const size_t real = gt_bytes(&view, &st);
  ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
  EXPECT_EQ(real, need);
}

/// @brief The validated accessor returns the real reservation.
TEST(StorageRounding, GtBytesReturnsRealSize) {
  novaStatus_t st{};
  TensorCXX ten({16}, kFloat64, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
  const Tensor view = ten.getCTensor();
  ASSERT_TRUE(is_allocated(&view));

  const size_t real = gt_bytes(&view, &st);
  ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
  EXPECT_EQ(real, view.storage->handle.bytes);
  EXPECT_EQ(real, theoretical(view));
}

/// @brief Null and unallocated inputs fail through the status path.
TEST(StorageRounding, GtBytesRejectsNulls) {
  novaStatus_t st{};

  // Null tensor with a live status slot.
  EXPECT_EQ(gt_bytes(nullptr, &st), size_t{0});
  EXPECT_EQ(st.err, novaInvalidPointer);
  EXPECT_NE(st.message, nullptr);

  // Null status slot with a live tensor: no status to report through.
  {
    novaStatus_t alloc{};
    TensorCXX ten({4}, kFloat32, kDeviceCPU, false, false, &alloc);
    ASSERT_EQ(alloc.err, novaSuccess) << tests::common::messageOf(alloc);
    const Tensor view = ten.getCTensor();
    EXPECT_EQ(gt_bytes(&view, nullptr), size_t{0});
  }

  // Unallocated tensor: no backing storage.
  {
    novaStatus_t alloc{};
    TensorCXX ten(unallocated, {4}, kFloat32, kDeviceCPU, false, false, &alloc);
    ASSERT_EQ(alloc.err, novaSuccess) << tests::common::messageOf(alloc);
    const Tensor view = ten.getCTensor();
    EXPECT_EQ(view.storage, nullptr);
    EXPECT_EQ(gt_bytes(&view, &st), size_t{0});
    EXPECT_EQ(st.err, novaInvalidTensor);
    EXPECT_NE(st.message, nullptr);
  }

  // Live storage slot with a dead handle id.
  {
    Tensor ten{};
    TensorStorage storage{};
    ten.storage = &storage;
    EXPECT_EQ(gt_bytes(&ten, &st), size_t{0});
    EXPECT_EQ(st.err, novaInvalidTensor);
    EXPECT_NE(st.message, nullptr);
  }
}

/// @brief Zero and overflowing round-ups report instead of wrapping.
TEST(StorageRounding, RoundUpRejectsZeroAndOverflow) {
  for (const size_t bad : {size_t{0}, SIZE_MAX, SIZE_MAX - 100}) {
    SCOPED_TRACE(::testing::Message() << "input=" << bad);
    novaStatus_t st{};
    EXPECT_EQ(round_up_device_small(bad, &st), size_t{0});
    EXPECT_EQ(st.err, novaInvalidValue);
    EXPECT_EQ(round_up_device_large(bad, &st), size_t{0});
    EXPECT_EQ(st.err, novaInvalidValue);
    EXPECT_EQ(round_up_pinned_small(bad, &st), size_t{0});
    EXPECT_EQ(st.err, novaInvalidValue);
    EXPECT_EQ(round_up_pinned_large(bad, &st), size_t{0});
    EXPECT_EQ(st.err, novaInvalidValue);
  }

  novaStatus_t st{};
  EXPECT_EQ(resolve_rounded_bytes(0, true, false, &st), size_t{0});
  EXPECT_EQ(st.err, novaInvalidValue);
  EXPECT_EQ(resolve_rounded_bytes(0, false, false, &st), size_t{0});
  EXPECT_EQ(st.err, novaInvalidValue);

  if (tests::common::gpuAvailable()) {
    EXPECT_EQ(resolve_rounded_bytes(SIZE_MAX, true, false, &st), size_t{0});
    EXPECT_EQ(st.err, novaInvalidValue);
  }
}

/// @brief A null status slot never crashes the rounding entry points.
TEST(StorageRounding, ResolveRejectsNullStatus) {
  EXPECT_EQ(resolve_rounded_bytes(128, false, false, nullptr), size_t{0});
  EXPECT_EQ(resolve_rounded_bytes(128, true, false, nullptr), size_t{0});
  EXPECT_EQ(round_up_device_small(128, nullptr), size_t{0});
  EXPECT_EQ(round_up_device_large(kDeviceLargeThreshold, nullptr), size_t{0});
  EXPECT_EQ(round_up_pinned_small(128, nullptr), size_t{0});
  EXPECT_EQ(round_up_pinned_large(kPinnedLinearLimit + 1, nullptr), size_t{0});
}

/// @brief Resize stores the request as theoretical and re-rounds.
TEST(StorageRounding, ResizeIsTheoreticalAndRounded) {
  novaStatus_t st{};
  auto handle = reserve(512, 512, "cpu", -1, false, 64, &st);
  ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
  ASSERT_TRUE(is_valid_handle(&handle));

  st = resize(&handle, 1024);
  ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
  EXPECT_EQ(handle.requested_bytes, size_t{1024});
  EXPECT_EQ(handle.bytes, size_t{1024});

  st = resize(&handle, 0);
  EXPECT_EQ(st.err, novaInvalidValue);
  EXPECT_EQ(handle.requested_bytes, size_t{1024});
  EXPECT_EQ(handle.bytes, size_t{1024});

  st = novaStatus_t{};
  EXPECT_TRUE(release(&handle, &st));
  EXPECT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
}

#if defined(NOVA_HAS_CUDA) || defined(NOVA_HAS_HIP)
/// @brief Device resize re-rounds small and large requests.
TEST(StorageRounding, DeviceResizeIsTheoreticalAndRounded) {
  NOVA_TEST_REQUIRE_GPU();
  novaStatus_t st{};
  const size_t rounded = round_up_device_small(100, &st);
  ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
  auto handle = reserve(rounded, 100, "device", -1, false, 0, &st);
  ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
  ASSERT_TRUE(is_valid_handle(&handle));
  EXPECT_EQ(handle.requested_bytes, size_t{100});
  EXPECT_EQ(handle.bytes, rounded);

  st = resize(&handle, 200);
  ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
  EXPECT_EQ(handle.requested_bytes, size_t{200});
  EXPECT_EQ(handle.bytes, size_t{512});

  st = resize(&handle, kDeviceLargeThreshold + 1);
  ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
  EXPECT_EQ(handle.requested_bytes, kDeviceLargeThreshold + 1);
  EXPECT_EQ(handle.bytes, size_t{12582912});

  st = novaStatus_t{};
  EXPECT_TRUE(release(&handle, &st));
  EXPECT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
}

/// @brief Live device and pinned reservations show both sizes.
TEST(StorageRounding, DeviceAndPinnedTiersNeedGpu) {
  NOVA_TEST_REQUIRE_GPU();
  novaStatus_t st{};

  TensorCXX dev({4, 8}, kFloat32, kDeviceGPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
  const Tensor dv = dev.getCTensor();
  ASSERT_TRUE(is_allocated(&dv));
  EXPECT_EQ(dv.storage->handle.requested_bytes, size_t{128});
  EXPECT_EQ(dv.storage->handle.bytes, size_t{512});
  const size_t realDev = gt_bytes(&dv, &st);
  ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
  EXPECT_EQ(realDev, size_t{512});

  TensorCXX pinned({63}, kUnSigned8, kDeviceCPU, false, true, &st);
  ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
  const Tensor pv = pinned.getCTensor();
  ASSERT_TRUE(is_allocated(&pv));
  EXPECT_EQ(pv.storage->handle.requested_bytes, size_t{63});
  EXPECT_EQ(pv.storage->handle.bytes, size_t{4096});
  const size_t realPinned = gt_bytes(&pv, &st);
  ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
  EXPECT_EQ(realPinned, size_t{4096});
}

/// @brief A sub-tier pinned round trip moves exactly 63 bytes.
TEST(StorageRounding, PinnedSmallTierRoundTrip) {
  NOVA_TEST_REQUIRE_GPU();
  novaStatus_t st{};
  TensorCXX host({63}, kUnSigned8, kDeviceCPU, false, true, &st);
  ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
  Tensor hv = host.getCTensor();
  EXPECT_EQ(tests::rng::fillTensor(hv).err, novaSuccess);

  TensorCXX dev({63}, kUnSigned8, kDeviceGPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
  Tensor dv = dev.getCTensor();

  st = transf_tensor_from_host(&hv, &dv, false);
  ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);

  TensorCXX back({63}, kUnSigned8, kDeviceCPU, false, true, &st);
  ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
  Tensor bv = back.getCTensor();

  st = transf_tensor_from_device(&dv, &bv, false);
  ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);

  tests::tensor::expectBytesEqual(hv.data.data, bv.data.data,
                                  hv.size * hv.item_size,
                                  "pinned small-tier round trip");
}

/// @brief Rendering a padded device tensor never overruns the shadow.
TEST(StorageRounding, ReprShadowUsesTheoretical) {
  NOVA_TEST_REQUIRE_GPU();
  novaStatus_t st{};
  TensorCXX host({4, 8}, kFloat32, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
  Tensor hv = host.getCTensor();
  EXPECT_EQ(tests::rng::fillTensor(hv).err, novaSuccess);

  TensorCXX dev({4, 8}, kFloat32, kDeviceGPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
  Tensor dv = dev.getCTensor();
  EXPECT_EQ(dv.storage->handle.requested_bytes, size_t{128});
  EXPECT_EQ(dv.storage->handle.bytes, size_t{512});

  st = transf_tensor_from_host(&hv, &dv, false);
  ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);

  char *raw = nullptr;
  const novaStatus_t rst = tensor_repr_debug(&dv, &raw);
  ASSERT_EQ(rst.err, novaSuccess) << tests::common::messageOf(rst);
  std::unique_ptr<char, decltype(&std::free)> out(raw, &std::free);
  ASSERT_NE(out, nullptr);
  EXPECT_NE(std::strstr(out.get(), "tensor("), nullptr) << out.get();
  EXPECT_NE(std::strstr(out.get(), "device="), nullptr) << out.get();
}
#endif // NOVA_HAS_CUDA || NOVA_HAS_HIP

TEST_P(RoundingDtypeSweep, SameBytesSameRounding) {
  const DType_ dtype = GetParam();
  novaStatus_t st{};
  ASSERT_GT(dtype_size(dtype), size_t{0});

  const size_t probe = size_t{100};
  const size_t dev = round_up_device_small(probe, &st);
  ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
  EXPECT_EQ(dev, size_t{512}) << "dtype=" << static_cast<int>(dtype.tag);
  const size_t pinned = round_up_pinned_small(probe, &st);
  ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
  EXPECT_EQ(pinned, size_t{4096}) << "dtype=" << static_cast<int>(dtype.tag);
}

INSTANTIATE_TEST_SUITE_P(DtypeAgnostic, RoundingDtypeSweep,
                         ::testing::Values(kFloat32, kFloat64, kFloat16,
                                           kBFloat16, kFloat8E4M3fn,
                                           kFloat8E5M2, kFloat8E8M0fnu,
                                           kFloat4E2M1fn, kSigned8, kUnSigned8,
                                           kSigned32, kSigned64));

/// @brief Each dtype's host tensor reports requested == theoretical.
TEST(StorageRounding, HostTensorsReportTheoreticalPerDtype) {
  struct Case {
    DType_ dtype;
    std::vector<size_t> shape;
  };
  for (const Case &param : {
           Case{.dtype = kFloat32, .shape = {4, 8}},
           Case{.dtype = kFloat64, .shape = {4}},
           Case{.dtype = kFloat16, .shape = {8}},
           Case{.dtype = kUnSigned8, .shape = {63}},
           Case{.dtype = kSigned32, .shape = {16}},
           Case{.dtype = kSigned64, .shape = {4}},
       }) {
    SCOPED_TRACE(::testing::Message()
                 << "dtype=" << static_cast<int>(param.dtype.tag));
    novaStatus_t st{};
    TensorCXX ten(param.shape, param.dtype, kDeviceCPU, false, false, &st);
    ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
    const Tensor view = ten.getCTensor();
    ASSERT_TRUE(is_allocated(&view));
    EXPECT_EQ(view.storage->handle.requested_bytes, theoretical(view));
    EXPECT_EQ(view.storage->handle.bytes, theoretical(view));
    const size_t real = gt_bytes(&view, &st);
    ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
    EXPECT_EQ(real, theoretical(view));
  }
}

/// @brief Packed FP4 tensors use storage units as the theoretical size.
TEST(StorageRounding, PackedTheoreticalUsesStorageUnits) {
  novaStatus_t st{};
  TensorCXX ten({8}, kFloat4E2M1fn, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
  Tensor view = ten.mutableCTensor();
  ASSERT_TRUE(is_allocated(&view));

  const size_t needed = view.size * view.item_size;
  EXPECT_EQ(view.size, size_t{4});
  EXPECT_EQ(needed, size_t{4});
  EXPECT_EQ(view.storage->handle.requested_bytes, needed);
  EXPECT_GE(view.storage->handle.bytes, needed);

  const size_t real = gt_bytes(&view, &st);
  ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
  EXPECT_EQ(real, view.storage->handle.bytes);
}

/// @brief Parallelism helpers account the theoretical size.
TEST(StorageRounding, ParallelHelpersAccountTheoretical) {
  tests::tensor::FakeTensor fake(kFloat32, kDeviceCPU, 1, 32, 32, 4, 128, 512);

  const ElementwiseWork ew = make_elementwise_work(&fake.ten);
  ASSERT_TRUE(ew.valid);
  EXPECT_EQ(ew.total_bytes, size_t{128});

  const LayoutWork lw = make_layout_work(&fake.ten);
  ASSERT_TRUE(lw.valid);
  EXPECT_EQ(lw.total_bytes, size_t{128});
}

/// @brief Deep copies preserve both sizes and move the theoretical payload.
TEST(StorageRounding, DeepcopyPreservesDualSizes) {
  novaStatus_t st{};
  TensorCXX src({4, 8}, kFloat32, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
  Tensor sv = src.getCTensor();
  EXPECT_EQ(tests::rng::fillTensor(sv).err, novaSuccess);
  ASSERT_EQ(sv.storage->handle.requested_bytes, size_t{128});

  TensorCXX dst(unallocated, {4, 8}, kFloat32, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);

  deepcopy(&sv, &dst.mutableCTensor(), &st);
  ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);

  const Tensor dcv = dst.getCTensor();
  ASSERT_TRUE(is_allocated(&dcv));
  EXPECT_EQ(dcv.storage->handle.requested_bytes, size_t{128});
  EXPECT_EQ(dcv.storage->handle.bytes, sv.storage->handle.bytes);
  tests::tensor::expectBytesEqual(sv.data.data, dcv.data.data,
                                  sv.size * sv.item_size,
                                  "dual-size deep copy payload");
}

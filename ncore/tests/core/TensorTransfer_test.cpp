/**
 * @file TensorTransfer_test.cpp
 * @brief Unit tests for tensor-level host/device transfers.
 */

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#include <ncore/core/device.h>
#include <ncore/core/dtype.h>
#include <ncore/core/status.h>
#include <ncore/headeronly/wrappers/tensor.hh>
#include <ncore/memory/ffi.hpp>
#include <ncore/tensor.h>

#include <tests/common/Gpu.hpp>
#include <tests/common/Status.hpp>
#include <tests/rng/Fill.hpp>
#include <tests/tensor/TensorUtils.hpp>

namespace {

using ncore::wrappers::TensorCXX;
using ncore::wrappers::unallocated;
using tests::common::expectError;
using tests::common::expectOk;
using tests::common::messageOf;
using tests::rng::fillTensor;
using tests::tensor::expectBytesEqual;

#if defined(NOVA_HAS_CUDA) || defined(NOVA_HAS_HIP)

/// @brief Runs a host/device/host round trip and checks payload equality.
void expectRoundTrip(const std::vector<size_t> &shape, DType_ dtype,
                     bool pinned = false, bool async = false) {
  novaStatus_t st{};
  TensorCXX host(shape, dtype, kDeviceCPU, false, pinned, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  Tensor hv = host.getCTensor();
  expectOk(fillTensor(hv), "fill host");

  TensorCXX dev(shape, dtype, kDeviceGPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  Tensor dv = dev.getCTensor();

  st = transf_tensor_from_host(&hv, &dv, async);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);

  TensorCXX back(shape, dtype, kDeviceCPU, false, pinned, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  Tensor bv = back.getCTensor();

  st = transf_tensor_from_device(&dv, &bv, false);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);

  expectBytesEqual(hv.data.data, bv.data.data, hv.size * hv.item_size,
                   "round-trip payload");
}

#endif // NOVA_HAS_CUDA || NOVA_HAS_HIP

} // namespace

TEST(TensorTransfer, FromHostRejectsCpuDestination) {
  novaStatus_t st{};
  TensorCXX src({4}, kFloat32, kDeviceCPU, false, false, &st);
  expectOk(st, "source allocation");
  TensorCXX dst({4}, kFloat32, kDeviceCPU, false, false, &st);
  expectOk(st, "destination allocation");
  Tensor sv = src.getCTensor();
  Tensor dv = dst.getCTensor();

  st = transf_tensor_from_host(&sv, &dv, false);
  expectError(st, novaTransferError, "cpu destination");
}

TEST(TensorTransfer, FromDeviceRejectsCpuPair) {
  novaStatus_t st{};
  TensorCXX src({4}, kFloat32, kDeviceCPU, false, false, &st);
  expectOk(st, "source allocation");
  TensorCXX dst({4}, kFloat32, kDeviceCPU, false, false, &st);
  expectOk(st, "destination allocation");
  Tensor sv = src.getCTensor();
  Tensor dv = dst.getCTensor();

  st = transf_tensor_from_device(&sv, &dv, false);
  expectError(st, novaTransferError, "cpu pair");
}

TEST(TensorTransfer, FromHostRejectsUnallocatedSource) {
  NOVA_TEST_REQUIRE_GPU();
  novaStatus_t st{};
  TensorCXX src(unallocated, {4}, kFloat32, kDeviceCPU, false, false, &st);
  expectOk(st, "source allocation");
  Tensor sv = src.getCTensor();

  TensorCXX dst(unallocated, {4}, kFloat32, kDeviceGPU, false, false, &st);
  expectOk(st, "destination allocation");
  Tensor dv = dst.getCTensor();

  st = transf_tensor_from_host(&sv, &dv, false);
  expectError(st, novaTransferError, "unallocated source");
}

TEST(TensorTransfer, ValidatorsRejectMetaTensors) {
  novaStatus_t st{};
  TensorCXX meta({2, 2}, kFloat32, kDeviceMeta, false, false, &st);
  expectOk(st, "meta allocation");
  Tensor mv = meta.getCTensor();

  TensorCXX cpu({2, 2}, kFloat32, kDeviceCPU, false, false, &st);
  expectOk(st, "cpu allocation");
  Tensor cv = cpu.getCTensor();

  st = transf_tensor_from_host(&mv, &cv, false);
  expectError(st, novaTransferError, "meta host source");
  st = transf_tensor_from_device(&cv, &mv, false);
  expectError(st, novaTransferError, "meta device destination");
}

TEST(TensorTransfer, DeviceTransferRejectsUnknownKind) {
  for (const bool non_blocking : {false, true}) {
    SCOPED_TRACE(::testing::Message() << "non_blocking=" << non_blocking);
    const novaStatus_t st =
        deviceTransfer(nullptr, nullptr, static_cast<TransferKind>(0), 0,
                       nullptr, non_blocking);

    expectError(st, novaInvalidTransfDirection, "unknown transfer kind");
  }
}

TEST(TensorTransfer, FromDeviceRejectsGpuTaggedUnallocatedSource) {
  NOVA_TEST_REQUIRE_GPU();
  novaStatus_t st{};
  TensorCXX src(unallocated, {4}, kFloat32, kDeviceGPU, false, false, &st);
  expectOk(st, "source allocation");
  Tensor sv = src.getCTensor();

  TensorCXX dst({4}, kFloat32, kDeviceCPU, false, false, &st);
  expectOk(st, "destination allocation");
  Tensor dv = dst.getCTensor();

  st = transf_tensor_from_device(&sv, &dv, false);
  expectError(st, novaTransferError, "unallocated gpu source");
}

TEST(TensorTransfer, FromHostRejectsGpuTaggedUnallocatedDestination) {
  NOVA_TEST_REQUIRE_GPU();
  novaStatus_t st{};
  TensorCXX src({4}, kFloat32, kDeviceCPU, false, false, &st);
  expectOk(st, "source allocation");
  Tensor sv = src.getCTensor();

  TensorCXX dst(unallocated, {4}, kFloat32, kDeviceGPU, false, false, &st);
  expectOk(st, "destination allocation");
  Tensor dv = dst.getCTensor();

  st = transf_tensor_from_host(&sv, &dv, false);
  expectError(st, novaTransferError, "unallocated gpu destination");
}

#if defined(NOVA_HAS_CUDA) || defined(NOVA_HAS_HIP)

TEST(TensorTransfer, HostDeviceRoundTrip) {
  NOVA_TEST_REQUIRE_GPU();
  expectRoundTrip({4, 8}, kFloat32);
}

TEST(TensorTransfer, AsyncHostToDeviceObservedByBlockingReadBack) {
  NOVA_TEST_REQUIRE_GPU();
  expectRoundTrip({4096}, kFloat32, false, true);
}

TEST(TensorTransfer, ByteSizeVarietyRoundTrip) {
  NOVA_TEST_REQUIRE_GPU();
  for (const size_t count :
       {size_t{1}, size_t{63}, size_t{512}, size_t{4096}}) {
    SCOPED_TRACE(::testing::Message() << "count=" << count);
    expectRoundTrip({count}, kUnSigned8);
  }
}

TEST(TensorTransfer, DtypeSubsetRoundTrip) {
  NOVA_TEST_REQUIRE_GPU();
  for (const DType_ dtype : {kFloat32, kUnSigned8, kFloat16}) {
    SCOPED_TRACE(::testing::Message()
                 << "dtype=" << static_cast<int>(dtype.tag));
    expectRoundTrip({16}, dtype);
  }
}

TEST(TensorTransfer, PinnedStagingBuffer) {
  NOVA_TEST_REQUIRE_GPU();
  expectRoundTrip({256}, kFloat32, true);
}

TEST(TensorTransfer, FromDeviceRejectsUnallocatedDestination) {
  NOVA_TEST_REQUIRE_GPU();
  novaStatus_t st{};

  TensorCXX src({4}, kFloat32, kDeviceGPU, false, false, &st);
  expectOk(st, "source allocation");
  Tensor sv = src.getCTensor();

  TensorCXX dst(unallocated, {4}, kFloat32, kDeviceCPU, false, false, &st);
  expectOk(st, "destination allocation");
  Tensor dv = dst.getCTensor();

  st = transf_tensor_from_device(&sv, &dv, false);
  expectError(st, novaTransferError, "unallocated destination");
}

TEST(TensorTransfer, ValidatorsEnforceOnLiveBackend) {
  NOVA_TEST_REQUIRE_GPU();
  novaStatus_t st{};
  TensorCXX a({4}, kFloat32, kDeviceCPU, false, false, &st);
  expectOk(st, "first allocation");
  TensorCXX b({4}, kFloat32, kDeviceCPU, false, false, &st);
  expectOk(st, "second allocation");
  Tensor av = a.getCTensor();
  Tensor bv = b.getCTensor();

  st = transf_tensor_from_host(&av, &bv, false);
  expectError(st, novaTransferError, "host cpu pair");
  st = transf_tensor_from_device(&av, &bv, false);
  expectError(st, novaTransferError, "device cpu pair");
}

#endif // NOVA_HAS_CUDA || NOVA_HAS_HIP

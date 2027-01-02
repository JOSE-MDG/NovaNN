/**
 * @file GpuDispatch_test.cpp
 * @brief Device dispatch coverage for the GPU dtype casting path.
 */

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>

#include <ncore/core/device.h>
#include <ncore/core/dtype.h>
#include <ncore/core/status.h>
#include <ncore/headeronly/wrappers/tensor.hh>
#include <ncore/tensor.h>

#include <tests/common/Gpu.hpp>
#include <tests/common/Status.hpp>
#include <tests/gpu/Casting.hpp>
#include <tests/oracle/CastingOracle.hpp>
#include <tests/rng/Fill.hpp>

namespace {

using ncore::wrappers::TensorCXX;
using tests::casting::allPairs;
using tests::casting::findPairFor;
using tests::casting::kExpectedCastPairCount;
using tests::casting::kFamilySamples;
using tests::casting::readRaw;
using tests::casting::writeRaw;
using tests::common::expectError;
using tests::common::expectOk;
using tests::gpu::callBackendLauncher;
using tests::gpu::castOnDevice;
using tests::gpu::expectHomeEqualRef;
using tests::gpu::fetchHome;
using tests::gpu::makeDevicePair;
using tests::gpu::scalarRef;
using tests::gpu::stageToDevice;
using tests::rng::kDefaultSeed;

} // namespace

/// @brief Every supported pair resolves on the active GPU backend.
TEST(GpuDispatch, AllSupportedPairsResolve) {
  const auto &pairs = allPairs();
  ASSERT_EQ(pairs.size(), kExpectedCastPairCount);
  for (const auto &p : pairs) {
    EXPECT_TRUE(cast_supported(p.src, p.dst)) << p.label;
  }
}

/// @brief Converts one absolute value per family on the device.
TEST(GpuDispatch, FamilySmokeValuesMatchBitwise) {
  NOVA_TEST_REQUIRE_GPU();
  for (const auto &sample : kFamilySamples) {
    SCOPED_TRACE(sample.label);
    auto gp = makeDevicePair(sample.src, sample.dst, 4, kDefaultSeed);
    ASSERT_TRUE(gp.ok);
    writeRaw(gp.host.src.mutableCTensor(), 0, sample.srcPattern);
    expectOk(stageToDevice(gp), "stage smoke value");
    expectOk(castOnDevice(gp, sample.dst), "device cast");
    scalarRef(gp, findPairFor(sample.src, sample.dst));
    expectOk(fetchHome(gp), "fetch home");
    expectHomeEqualRef(gp, sample.label);
    EXPECT_EQ(readRaw(gp.home.getCTensor(), 0), sample.dstPattern)
        << sample.label;
  }
}

/// @brief Converts a single-element tensor on the device.
TEST(GpuDispatch, SizeOneMatchesBitwise) {
  NOVA_TEST_REQUIRE_GPU();
  auto gp = makeDevicePair(kSigned32, kFloat32, 1, kDefaultSeed);
  ASSERT_TRUE(gp.ok);
  ASSERT_EQ(castOnDevice(gp, kFloat32).err, novaSuccess);
  scalarRef(gp, findPairFor(kSigned32, kFloat32));
  ASSERT_EQ(fetchHome(gp).err, novaSuccess);
  expectHomeEqualRef(gp, "s32->f32 size 1");
}

/// @brief Converts a multi-block tensor on the device.
TEST(GpuDispatch, LargeTensorMatchesBitwise) {
  NOVA_TEST_REQUIRE_GPU();
  constexpr size_t kElems = size_t{1} << 20;
  auto gp = makeDevicePair(kFloat32, kFloat64, kElems, kDefaultSeed);
  ASSERT_TRUE(gp.ok);
  ASSERT_EQ(castOnDevice(gp, kFloat64).err, novaSuccess);
  scalarRef(gp, findPairFor(kFloat32, kFloat64));
  ASSERT_EQ(fetchHome(gp).err, novaSuccess);
  expectHomeEqualRef(gp, "f32->f64 1M");
}

/// @brief Converts sizes that exercise masked coarsened-loop tails.
TEST(GpuDispatch, TailSizesMatchBitwise) {
  NOVA_TEST_REQUIRE_GPU();
  constexpr std::array<size_t, 4> kTailSizes{{3, 5, 65, 257}};
  for (const size_t elems : kTailSizes) {
    SCOPED_TRACE(elems);
    auto gp = makeDevicePair(kFloat32, kFloat64, elems, kDefaultSeed);
    ASSERT_TRUE(gp.ok);
    ASSERT_EQ(castOnDevice(gp, kFloat64).err, novaSuccess);
    scalarRef(gp, findPairFor(kFloat32, kFloat64));
    ASSERT_EQ(fetchHome(gp).err, novaSuccess);
    expectHomeEqualRef(gp, "f32->f64 tail");
  }
}

/// @brief Packed FP4 device tensors expose the expected logical width ratio.
TEST(GpuDispatch, Fp4DevicePairWidthsMatch) {
  NOVA_TEST_REQUIRE_GPU();
  auto up = makeDevicePair(kFloat4E2M1fn, kFloat32, 10, kDefaultSeed);
  ASSERT_TRUE(up.ok);
  EXPECT_EQ(up.devDst.getSize(), up.devSrc.getSize() * 2U);
  auto pk = makeDevicePair(kFloat32, kFloat4E2M1fn, 10, kDefaultSeed);
  ASSERT_TRUE(pk.ok);
  EXPECT_EQ(pk.devSrc.getSize(), pk.devDst.getSize() * 2U);
  ASSERT_EQ(castOnDevice(up, kFloat32).err, novaSuccess);
  scalarRef(up, findPairFor(kFloat4E2M1fn, kFloat32));
  ASSERT_EQ(fetchHome(up).err, novaSuccess);
  expectHomeEqualRef(up, "fp4 unpack");
  ASSERT_EQ(castOnDevice(pk, kFloat4E2M1fn).err, novaSuccess);
  scalarRef(pk, findPairFor(kFloat32, kFloat4E2M1fn));
  ASSERT_EQ(fetchHome(pk).err, novaSuccess);
  expectHomeEqualRef(pk, "fp4 pack");
}

/// @brief Mismatched device shapes report @ref novaShapeMismatch.
TEST(GpuDispatch, ShapeMismatchReportsStatus) {
#if !defined(NOVA_HAS_CUDA) && !defined(NOVA_HAS_HIP)
  GTEST_SKIP() << "no GPU backend compiled in";
#else
  Tensor src{};
  src.size = 8;
  src.dtype = kFloat32;
  Tensor dst{};
  dst.size = 4;
  dst.dtype = kFloat16;
  EXPECT_EQ(callBackendLauncher(&src, &dst).err, novaShapeMismatch);
#endif
}

/// @brief Empty device tensors succeed without launching work.
TEST(GpuDispatch, EmptyTensorsSucceed) {
#if !defined(NOVA_HAS_CUDA) && !defined(NOVA_HAS_HIP)
  GTEST_SKIP() << "no GPU backend compiled in";
#else
  Tensor src{};
  src.size = 0;
  src.dtype = kFloat32;
  Tensor dst{};
  dst.size = 0;
  dst.dtype = kFloat16;
  expectOk(callBackendLauncher(&src, &dst), "empty tensors");
#endif
}

/// @brief Identity and quantized device pairs report @ref novaCastNotSupported.
TEST(GpuDispatch, UnsupportedPairsReportStatus) {
  novaStatus_t st{};
  TensorCXX src({4}, kFloat32, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess);
  TensorCXX dst({4}, kFloat32, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess);
  Tensor sv = src.mutableCTensor();
  Tensor dv = dst.mutableCTensor();
  expectError(cast(&sv, &dv, kFloat32), novaCastNotSupported, "identity cast");

  TensorCXX qsrc({4}, kQSigned8, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess);
  TensorCXX qdst({4}, kFloat32, kDeviceCPU, false, false, &st);
  ASSERT_EQ(st.err, novaSuccess);
  Tensor qsv = qsrc.mutableCTensor();
  Tensor qdv = qdst.mutableCTensor();
  expectError(cast(&qsv, &qdv, kFloat32), novaCastNotSupported,
              "quantized cast");
}

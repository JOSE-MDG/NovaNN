/**
 * @file GpuOracleEquivalence_test.cpp
 * @brief Full-matrix bitwise equivalence of device casts and the CPU scalar.
 */

#include <gtest/gtest.h>

#include <cstddef>

#include <ncore/core/dtype.h>
#include <ncore/core/status.h>

#include <tests/common/Gpu.hpp>
#include <tests/common/Naming.hpp>
#include <tests/common/Status.hpp>
#include <tests/gpu/Casting.hpp>
#include <tests/oracle/CastingOracle.hpp>
#include <tests/rng/Fill.hpp>

namespace {

using tests::casting::allPairs;
using tests::casting::PairInfo;
using tests::common::messageOf;
using tests::common::sanitize;
using tests::gpu::castOnDevice;
using tests::gpu::expectHomeEqualRef;
using tests::gpu::fetchHome;
using tests::gpu::makeDevicePair;
using tests::gpu::scalarRef;
using tests::rng::kDefaultSeed;

/// Parameterized fixture over every supported cast pair.
class GpuOracleEquivalence : public ::testing::TestWithParam<PairInfo> {};

} // namespace

/// @brief Every supported pair matches the CPU scalar reference bitwise.
TEST_P(GpuOracleEquivalence, DeviceMatchesCpuBitwise) {
  NOVA_TEST_REQUIRE_GPU();
  const PairInfo &prm = GetParam();
  constexpr size_t kElems = 64;
  auto gp = makeDevicePair(prm.src, prm.dst, kElems, kDefaultSeed);
  ASSERT_TRUE(gp.ok);
  const novaStatus_t castSt = castOnDevice(gp, prm.dst);
  ASSERT_EQ(castSt.err, novaSuccess) << prm.label << messageOf(castSt);
  scalarRef(gp, &prm);
  const novaStatus_t fetchSt = fetchHome(gp);
  ASSERT_EQ(fetchSt.err, novaSuccess) << prm.label << messageOf(fetchSt);
  expectHomeEqualRef(gp, prm.label);
}

INSTANTIATE_TEST_SUITE_P(
    AllPairs, GpuOracleEquivalence, ::testing::ValuesIn(allPairs()),
    [](const ::testing::TestParamInfo<PairInfo> &paramInfo) {
      return sanitize(paramInfo.param.label);
    });

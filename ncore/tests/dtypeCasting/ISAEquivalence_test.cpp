/**
 * @file ISAEquivalence_test.cpp
 * @brief SIMD-variant equivalence and dispatch-ladder tests.
 *
 * Runtime capabilities are a cached singleton, so equivalence is checked
 * through the live wrapper and by invoking every host-supported table
 * variant directly on hosts that advertise its ISA requirements.
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <string_view>

#include <ncore/core/device.h>
#include <ncore/core/dtype.h>
#include <ncore/core/status.h>
#include <ncore/native/cpu/dtype/cast.h>
#include <ncore/simd/simd.h>

#include <tests/common/Naming.hpp>
#include <tests/oracle/CastingOracle.hpp>
#include <tests/rng/Fill.hpp>

namespace {

using tests::casting::allPairs;
using tests::casting::expectEqualSkippingSrcNan;
using tests::casting::kFamilySamples;
using tests::casting::makePair;
using tests::casting::PairInfo;
using tests::common::sanitize;
using tests::rng::kDefaultSeed;

/// @brief Live capability snapshot accessor.
inline const SIMDCapabilities &hostCaps() { return *get_simd_capabilities(); }

/// @brief Runs one direct table map on a contiguous pair.
void runVariant(const CastVariant &variant, tests::casting::CastPair &pair,
                std::string_view label) {
  novaStatus_t st = {};
  variant.fn(&pair.src.mutableCTensor(), &pair.dst.mutableCTensor(), &st);
  EXPECT_EQ(st.err, novaSuccess) << label;
}

/// @brief Compares a direct variant against the pair's scalar anchor.
void expectVariantMatchesScalar(const PairInfo &p, const CastVariant &variant,
                                size_t count, uint64_t seed) {
  const CastCpuVariants *table = cast_cpu_variants(p.src.tag, p.dst.tag);
  ASSERT_NE(table, nullptr) << p.label;
  const CastVariant &anchor = table->contiguous[table->count - 1];
  ASSERT_EQ(anchor.base.isa, SimdIsaNone) << p.label;

  auto variantPair = makePair(p.src, p.dst, count, seed);
  auto scalarPair = makePair(p.src, p.dst, count, seed);
  ASSERT_TRUE(variantPair.ok) << p.label;
  ASSERT_TRUE(scalarPair.ok) << p.label;

  runVariant(variant, variantPair, p.label);
  runVariant(anchor, scalarPair, p.label);
  expectEqualSkippingSrcNan(variantPair.src.getCTensor(),
                            variantPair.dst.getCTensor(),
                            scalarPair.dst.getCTensor(), count, p.label);
}

/// @brief Parameterized fixture over every supported cast pair.
class ISAEquivalence : public ::testing::TestWithParam<PairInfo> {};

} // namespace

/// @brief Public dispatch matches the scalar anchor on deterministic inputs.
TEST_P(ISAEquivalence, ContiguousDispatchMatchesScalarOnDeterministicInputs) {
  const PairInfo &p = GetParam();
  const CastCpuVariants *table = cast_cpu_variants(p.src.tag, p.dst.tag);
  ASSERT_NE(table, nullptr) << p.label;
  const CastVariant &anchor = table->contiguous[table->count - 1];

  auto castPair = makePair(p.src, p.dst, 33, kDefaultSeed);
  auto scalarPair = makePair(p.src, p.dst, 33, kDefaultSeed);
  ASSERT_TRUE(castPair.ok) << p.label;
  ASSERT_TRUE(scalarPair.ok) << p.label;

  const novaStatus_t st = cast(&castPair.src.mutableCTensor(),
                               &castPair.dst.mutableCTensor(), p.dst);
  ASSERT_EQ(st.err, novaSuccess) << p.label;
  runVariant(anchor, scalarPair, p.label);
  expectEqualSkippingSrcNan(castPair.src.getCTensor(),
                            castPair.dst.getCTensor(),
                            scalarPair.dst.getCTensor(), 33, p.label);
}

/// @brief Every cast family handles tail counts across vector boundaries.
TEST(ISAEquivalence, TailRemainderHandledByAllVariants) {
  for (const auto &sample : kFamilySamples) {
    SCOPED_TRACE(sample.label);
    const CastCpuVariants *table =
        cast_cpu_variants(sample.src.tag, sample.dst.tag);
    ASSERT_NE(table, nullptr) << sample.label;
    for (const size_t count : {
             size_t{1},
             size_t{3},
             size_t{7},
             size_t{15},
             size_t{16},
             size_t{17},
             size_t{31},
             size_t{33},
         }) {
      const CastVariant &anchor = table->contiguous[table->count - 1];
      auto castPair = makePair(sample.src, sample.dst, count, kDefaultSeed);
      auto scalarPair = makePair(sample.src, sample.dst, count, kDefaultSeed);
      ASSERT_TRUE(castPair.ok) << sample.label;
      ASSERT_TRUE(scalarPair.ok) << sample.label;

      const novaStatus_t st = cast(&castPair.src.mutableCTensor(),
                                   &castPair.dst.mutableCTensor(), sample.dst);
      ASSERT_EQ(st.err, novaSuccess) << sample.label;
      runVariant(anchor, scalarPair, sample.label);
      expectEqualSkippingSrcNan(
          castPair.src.getCTensor(), castPair.dst.getCTensor(),
          scalarPair.dst.getCTensor(), count, sample.label);
    }
  }
}

/// @brief Every host-supported variant matches the scalar anchor bitwise.
TEST(ISAEquivalence, EverySupportedVariantMatchesScalar) {
  size_t executed = 0;
  size_t skipped = 0;
  const SIMDCapabilities &caps = hostCaps();
  for (const PairInfo &p : allPairs()) {
    SCOPED_TRACE(p.label);
    const CastCpuVariants *table = cast_cpu_variants(p.src.tag, p.dst.tag);
    ASSERT_NE(table, nullptr) << p.label;
    for (size_t v = 0; v < table->count; ++v) {
      const CastVariant &variant = table->contiguous[v];
      if (!simd_isa_supported(variant.base.isa, &caps)) {
        ++skipped;
        continue;
      }
      ++executed;
      SCOPED_TRACE(::testing::Message() << p.label << " variant=" << v
                                        << " isa=" << variant.base.isa);
      expectVariantMatchesScalar(p, variant, 130, kDefaultSeed);
    }
  }
  EXPECT_GT(executed, 0U);
  RecordProperty("executed_variants", executed);
  RecordProperty("skipped_variants", skipped);
}

/// @brief Scalar-only pairs still expose a scalar table entry.
TEST(ISAEquivalence, SingleEntryPairsStillExposeScalar) {
  for (const auto &p : allPairs()) {
    const CastCpuVariants *table = cast_cpu_variants(p.src.tag, p.dst.tag);
    ASSERT_NE(table, nullptr) << p.label;
    EXPECT_GE(table->count, size_t{1});
    EXPECT_EQ(table->contiguous[table->count - 1].base.isa, SimdIsaNone)
        << p.label;
  }
}

INSTANTIATE_TEST_SUITE_P(
    AllPairs, ISAEquivalence, ::testing::ValuesIn(allPairs()),
    [](const ::testing::TestParamInfo<PairInfo> &paramInfo) {
      return sanitize(paramInfo.param.label);
    });

/**
 * @file ISAEquivalence_test.cpp
 * @brief SIMD-variant equivalence and dispatch-ladder tests.
 *
 * The runtime capabilities are a cached singleton, so equivalence is checked
 * through the live wrapper and by invoking curated variants directly on hosts
 * that advertise their ISA requirements.
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <string_view>
#include <vector>

#include <ncore/core/device.h>
#include <ncore/core/dtype.h>
#include <ncore/headeronly/cast.h>
#include <ncore/headeronly/macros.h>

#ifdef _GNUC_CLANG_
#include <ncore/native/cpu/dtype/casting.h>
#endif

#include <tests/common/Naming.hpp>
#include <tests/oracle/CastingOracle.hpp>
#include <tests/rng/Fill.hpp>

namespace {

using tests::casting::allPairs;
using tests::casting::expectEqualSkippingSrcNan;
using tests::casting::findPairFor;
using tests::casting::kFamilySamples;
using tests::casting::makePair;
using tests::casting::PairInfo;
using tests::common::sanitize;
using tests::rng::kDefaultSeed;

/**
 * @brief True when the host supports every ISA named in @p requirements.
 *
 * Grammar mirrors the cast_tables.h documentation: a comma-separated AND
 * list of tokens where "AVX/AVX2" means AVX OR AVX2. Recognized tokens:
 * SSE4.2, AVX, AVX2, F16C, AVX512F, AVX512BW, AVX512DQ, AVX512VL,
 * AVX512FP16, AVX512BF16.
 */
[[nodiscard]] inline bool isaSupported(std::string_view requirements,
                                       const SIMDCapabilities &caps) {
  size_t pos = 0;
  while (pos < requirements.size()) {
    const size_t comma = requirements.find(',', pos);
    const std::string_view token = requirements.substr(
        pos,
        comma == std::string_view::npos ? std::string_view::npos : comma - pos);
    pos = (comma == std::string_view::npos) ? requirements.size() : comma + 1;

    size_t begin = 0;
    while (begin < token.size() &&
           (token[begin] == ' ' || token[begin] == '\t')) {
      ++begin;
    }
    size_t end = token.size();
    while (end > begin && (token[end - 1] == ' ' || token[end - 1] == '\t')) {
      --end;
    }
    const std::string_view t = token.substr(begin, end - begin);

    bool supported = false;
    if (t == "SSE4.2") {
      supported = caps.sse4_2_;
    } else if (t == "AVX/AVX2") {
      supported = caps.avx_ || caps.avx2_;
    } else if (t == "AVX") {
      supported = caps.avx_;
    } else if (t == "AVX2") {
      supported = caps.avx2_;
    } else if (t == "F16C") {
      supported = caps.f16c_;
    } else if (t == "AVX512F") {
      supported = caps.avx512f_;
    } else if (t == "AVX512BW") {
      supported = caps.avx512_bw_;
    } else if (t == "AVX512DQ") {
      supported = caps.avx512_dq_;
    } else if (t == "AVX512VL") {
      supported = caps.avx512_vl_;
    } else if (t == "AVX512FP16") {
      supported = caps.avx512_fp16_;
    } else if (t == "AVX512BF16") {
      supported = caps.avx512_bf16_;
    } else {
      ADD_FAILURE() << "isaSupported: unknown requirement token '" << t
                    << "' in \"" << requirements << "\"";
      return false;
    }
    if (!supported) {
      return false;
    }
  }
  return true;
}

/// @brief Live capability snapshot accessor.
inline const SIMDCapabilities &hostCaps() { return *get_simd_capabilities(); }

/// @brief Runs scalar and wrapper on identical generator-filled inputs.
void expectWrapperMatchesScalar(DType_ src, DType_ dst, size_t count,
                                uint64_t seed, std::string_view label) {
  const tests::casting::PairInfo *pair = findPairFor(src, dst);
  ASSERT_NE(pair, nullptr) << label;

  auto scalarPair = makePair(src, dst, count, seed);
  auto wrapperPair = makePair(src, dst, count, seed);
  ASSERT_TRUE(scalarPair.ok) << label;
  ASSERT_TRUE(wrapperPair.ok) << label;

  novaStatus_t scalarSt;
  novaStatus_t wrapperSt;
  pair->scalar(&scalarPair.src.mutableCTensor(),
               &scalarPair.dst.mutableCTensor(), &scalarSt);
  pair->wrapper(&wrapperPair.src.mutableCTensor(),
                &wrapperPair.dst.mutableCTensor(), &wrapperSt);
  EXPECT_EQ(scalarSt.err, novaSuccess) << label;
  EXPECT_EQ(wrapperSt.err, novaSuccess) << label;

  expectEqualSkippingSrcNan(scalarPair.src.getCTensor(),
                            scalarPair.dst.getCTensor(),
                            wrapperPair.dst.getCTensor(), count, label);
}

/// @brief Parameterized fixture over every supported cast pair.
class ISAEquivalence : public ::testing::TestWithParam<PairInfo> {};

} // namespace

TEST_P(ISAEquivalence, DispatchMatchesScalarOnDeterministicInputs) {
  const PairInfo &p = GetParam();
  expectWrapperMatchesScalar(p.src, p.dst, 33, kDefaultSeed, p.label);
}

TEST(ISAEquivalence, TailRemainderHandledByAllVariants) {
  for (const auto &sample : kFamilySamples) {
    SCOPED_TRACE(sample.label);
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
      expectWrapperMatchesScalar(sample.src, sample.dst, count, kDefaultSeed,
                                 sample.label);
    }
  }
}

TEST(ISAEquivalence, SingleEntryPairsDelegateToScalar) {
  for (const auto &p : allPairs()) {
    const bool reduced = p.src == kFloat4E2M1fn || p.dst == kFloat4E2M1fn ||
                         p.src == kFloat8E4M3fn || p.dst == kFloat8E4M3fn ||
                         p.src == kFloat8E5M2 || p.dst == kFloat8E5M2 ||
                         p.src == kFloat8E8M0fnu || p.dst == kFloat8E8M0fnu;
    if (!reduced) {
      continue;
    }
    expectWrapperMatchesScalar(p.src, p.dst, 9, kDefaultSeed, p.label);
  }
}

#ifdef _GNUC_CLANG_

namespace {

/// @brief One directly-invocable SIMD variant plus its ISA requirement.
struct LadderEntry {
  const char *label;        ///< Diagnostic tag for failure messages.
  const char *requirements; ///< ISA requirement string per cast_tables.h.
  DType_ src;               ///< Source dtype of the owning registry pair.
  DType_ dst;               ///< Destination dtype of the owning pair.
  CastFn variant;           ///< Directly-invocable SIMD variant.
};

/// Curated ladders with stable symbol names, spanning every ISA family.
std::vector<LadderEntry> buildLadderTable() {
  return {
      {
          .label = "fp16->f32 avx512",
          .requirements = "AVX512F",
          .src = kFloat16,
          .dst = kFloat32,
          .variant = &tfp16_to_f32_avx512,
      },
      {
          .label = "fp16->f32 avx_fp16c",
          .requirements = "AVX/AVX2,F16C",
          .src = kFloat16,
          .dst = kFloat32,
          .variant = &tfp16_to_f32_avx_f16c,
      },
      {
          .label = "fp16->f64 avx512",
          .requirements = "AVX512F,AVX512FP16,AVX512BW,AVX512VL",
          .src = kFloat16,
          .dst = kFloat64,
          .variant = &tfp16_to_f64_avx512,
      },
      {
          .label = "fp16->f64 f16c",
          .requirements = "F16C",
          .src = kFloat16,
          .dst = kFloat64,
          .variant = &tfp16_to_f64_avx_f16c,
      },
      {
          .label = "fp16->bf16 avx512bf16",
          .requirements = "AVX512F,AVX512BF16,AVX512BW,AVX512VL",
          .src = kFloat16,
          .dst = kBFloat16,
          .variant = &tfp16_to_bf16_avx512bf16,
      },
      {
          .label = "f32->fp16 avx512fp16",
          .requirements = "AVX512F,AVX512FP16,AVX512BW,AVX512DQ,AVX512VL",
          .src = kFloat32,
          .dst = kFloat16,
          .variant = &tf32_to_fp16_avx512fp16,
      },
      {
          .label = "f32->fp16 f16c",
          .requirements = "F16C",
          .src = kFloat32,
          .dst = kFloat16,
          .variant = &tf32_to_fp16_avx_f16c,
      },
      {
          .label = "f32->f64 avx512",
          .requirements = "AVX512F",
          .src = kFloat32,
          .dst = kFloat64,
          .variant = &tf32_to_f64_avx512,
      },
      {
          .label = "f32->f64 avx",
          .requirements = "AVX/AVX2",
          .src = kFloat32,
          .dst = kFloat64,
          .variant = &tf32_to_f64_avx_avx2,
      },
      {
          .label = "f32->f64 sse4.2",
          .requirements = "SSE4.2",
          .src = kFloat32,
          .dst = kFloat64,
          .variant = &tf32_to_f64_sse4_2,
      },
      {
          .label = "f32->bf16 avx512bf16",
          .requirements = "AVX512F,AVX512BF16,AVX512BW,AVX512VL",
          .src = kFloat32,
          .dst = kBFloat16,
          .variant = &tf32_to_bf16_avx512bf16,
      },
      {
          .label = "bf16->f32 avx512bf16",
          .requirements = "AVX512BF16,AVX512F,AVX512BW,AVX512VL",
          .src = kBFloat16,
          .dst = kFloat32,
          .variant = &tbf16_to_f32_avx512bf16,
      },
      {
          .label = "bf16->fp16 avx512",
          .requirements = "AVX512F,AVX512BF16,AVX512FP16,AVX512BW,AVX512VL",
          .src = kBFloat16,
          .dst = kFloat16,
          .variant = &tbf16_to_fp16_avx512bf16_fp16,
      },
      {
          .label = "bf16->f64 avx512bf16",
          .requirements = "AVX512F,AVX512BF16,AVX512VL,AVX512BW",
          .src = kBFloat16,
          .dst = kFloat64,
          .variant = &tbf16_to_f64_avx512bf16,
      },
      {
          .label = "f64->fp16 avx512fp16",
          .requirements = "AVX512F,AVX512FP16,AVX512BW,AVX512VL",
          .src = kFloat64,
          .dst = kFloat16,
          .variant = &tf64_to_fp16_avx512fp16,
      },
      {
          .label = "f64->f32 avx512",
          .requirements = "AVX512F",
          .src = kFloat64,
          .dst = kFloat32,
          .variant = &tf64_to_f32_avx512,
      },
      {
          .label = "f64->f32 avx",
          .requirements = "AVX/AVX2",
          .src = kFloat64,
          .dst = kFloat32,
          .variant = &tf64_to_f32_avx_avx2,
      },
      {
          .label = "f64->f32 sse4.2",
          .requirements = "SSE4.2",
          .src = kFloat64,
          .dst = kFloat32,
          .variant = &tf64_to_f32_sse4_2,
      },
      {
          .label = "f64->bf16 avx512bf16",
          .requirements = "AVX512F,AVX512BF16,AVX512VL,AVX512BW",
          .src = kFloat64,
          .dst = kBFloat16,
          .variant = &tf64_to_bf16_avx512bf16,
      },
      {
          .label = "f32->s32 avx512",
          .requirements = "AVX512F",
          .src = kFloat32,
          .dst = kSigned32,
          .variant = &tf32_to_s32_avx512,
      },
      {
          .label = "f32->s32 avx2",
          .requirements = "AVX2",
          .src = kFloat32,
          .dst = kSigned32,
          .variant = &tf32_to_s32_avx2,
      },
      {
          .label = "f32->s32 sse4.2",
          .requirements = "SSE4.2",
          .src = kFloat32,
          .dst = kSigned32,
          .variant = &tf32_to_s32_sse4_2,
      },
      {
          .label = "f32->s8 avx512",
          .requirements = "AVX512F,AVX512BW",
          .src = kFloat32,
          .dst = kSigned8,
          .variant = &tf32_to_s8_avx512,
      },
      {
          .label = "f32->s8 avx2",
          .requirements = "AVX2",
          .src = kFloat32,
          .dst = kSigned8,
          .variant = &tf32_to_s8_avx2,
      },
      {
          .label = "s8->f32 avx512",
          .requirements = "AVX512F",
          .src = kSigned8,
          .dst = kFloat32,
          .variant = &ts8_to_f32_avx512,
      },
      {
          .label = "s8->f32 avx2",
          .requirements = "AVX2",
          .src = kSigned8,
          .dst = kFloat32,
          .variant = &ts8_to_f32_avx2,
      },
      {
          .label = "s8->s32 avx512",
          .requirements = "AVX512F",
          .src = kSigned8,
          .dst = kSigned32,
          .variant = &ts8_to_s32_avx512,
      },
      {
          .label = "s8->s32 avx2",
          .requirements = "AVX2",
          .src = kSigned8,
          .dst = kSigned32,
          .variant = &ts8_to_s32_avx2,
      },
      {
          .label = "s8->s32 sse4.2",
          .requirements = "SSE4.2",
          .src = kSigned8,
          .dst = kSigned32,
          .variant = &ts8_to_s32_sse4_2,
      },
      {
          .label = "u8->s8 avx512",
          .requirements = "AVX512F,AVX512BW",
          .src = kUnSigned8,
          .dst = kSigned8,
          .variant = &tu8_to_s8_avx512,
      },
      {
          .label = "u8->s8 avx2",
          .requirements = "AVX2",
          .src = kUnSigned8,
          .dst = kSigned8,
          .variant = &tu8_to_s8_avx2,
      },
      {
          .label = "u8->s8 sse4.2",
          .requirements = "SSE4.2",
          .src = kUnSigned8,
          .dst = kSigned8,
          .variant = &tu8_to_s8_sse4_2,
      },
  };
}

} // namespace

/**
 * @brief Invokes each curated SIMD variant directly (when the host supports its
 * requirements) and requires bitwise agreement with both the scalar kernel and
 * the live dispatch wrapper.
 */
TEST(ISAEquivalence, DirectVariantLadderMatchesScalarAndWrapper) {
  constexpr size_t kCount = 33; // Straddles vector steps.

  size_t executed = 0;
  size_t skipped = 0;
  for (const LadderEntry &entry : buildLadderTable()) {
    SCOPED_TRACE(entry.label);
    if (!isaSupported(entry.requirements, hostCaps())) {
      ++skipped;
      continue;
    }
    ++executed;

    // Identify the owning pair by dtypes: wrapper addresses are
    // TU-local (static inline dispatchers), so pointer comparison against
    // the registry singleton cannot work across translation units. The
    // scalar/wrapper references come from the registry entry itself.
    const tests::casting::PairInfo *owner = findPairFor(entry.src, entry.dst);
    ASSERT_NE(owner, nullptr) << entry.label;

    auto variantPair = makePair(owner->src, owner->dst, kCount, kDefaultSeed);
    auto scalarPair = makePair(owner->src, owner->dst, kCount, kDefaultSeed);
    auto wrapperPair = makePair(owner->src, owner->dst, kCount, kDefaultSeed);
    ASSERT_TRUE(variantPair.ok);
    ASSERT_TRUE(scalarPair.ok);
    ASSERT_TRUE(wrapperPair.ok);

    novaStatus_t variantSt;
    novaStatus_t scalarSt;
    novaStatus_t wrapperSt;
    entry.variant(&variantPair.src.mutableCTensor(),
                  &variantPair.dst.mutableCTensor(), &variantSt);
    owner->scalar(&scalarPair.src.mutableCTensor(),
                  &scalarPair.dst.mutableCTensor(), &scalarSt);
    owner->wrapper(&wrapperPair.src.mutableCTensor(),
                   &wrapperPair.dst.mutableCTensor(), &wrapperSt);
    ASSERT_EQ(variantSt.err, novaSuccess) << entry.label;
    ASSERT_EQ(scalarSt.err, novaSuccess) << entry.label;
    ASSERT_EQ(wrapperSt.err, novaSuccess) << entry.label;

    expectEqualSkippingSrcNan(variantPair.src.getCTensor(),
                              variantPair.dst.getCTensor(),
                              scalarPair.dst.getCTensor(), kCount, entry.label);
    expectEqualSkippingSrcNan(
        variantPair.src.getCTensor(), variantPair.dst.getCTensor(),
        wrapperPair.dst.getCTensor(), kCount, entry.label);
  }

  if (executed == 0) {
    GTEST_SKIP() << "no curated SIMD variant supported on this host ("
                 << skipped << " skipped)";
  }
  RecordProperty("executed_variants", executed);
  RecordProperty("skipped_variants", skipped);
}

#else

/**
 * @brief Non-GCC/Clang builds collapse every table to the scalar fallback. The
 * degenerate contract is wrapper == scalar everywhere.
 */
TEST(ISAEquivalence, NonGnuClangDegeneratesToScalar) {
  for (const auto &p : allPairs()) {
    expectWrapperMatchesScalar(p.src, p.dst, 4, kDefaultSeed, p.label);
  }
}

#endif

INSTANTIATE_TEST_SUITE_P(
    AllPairs, ISAEquivalence, ::testing::ValuesIn(allPairs()),
    [](const ::testing::TestParamInfo<PairInfo> &paramInfo) {
      return sanitize(paramInfo.param.label);
    });

/**
 * @file DtypePromotion_test.cpp
 * @brief Binary and n-ary dtype promotion rules.
 *
 * Pins the 22x22 promote table, its symmetry and identity diagonal, the
 * documented family rules with absolute expected tags, and every failure
 * path that must leave the caller's output untouched.
 */

#include <gtest/gtest.h>

#include <array>
#include <cstddef>

#include <ncore/core/dtype.h>
#include <ncore/core/status.h>
#include <ncore/headeronly/macros.h>
#include <ncore/tables/dtype_tables.h>

namespace {

/// Distinct output marker proving failed calls never write through out.
constexpr DType_ kSentinel = {
    .tag = static_cast<DTypeTag>(0xFEu),
    .abbr = "sentinel-abbr",
    .repr = "sentinel-repr",
};

/// All canonical dtypes in DTypeTag order, indexed by tag.
constexpr std::array<DType_, NUM_DTYPES> kDtypes{{
    kFloat32,     kFloat64,       kFloat16,      kBFloat16,   kFloat8E4M3fn,
    kFloat8E5M2,  kFloat8E8M0fnu, kFloat4E2M1fn, kSigned8,    kUnSigned8,
    kQSigned8,    kQUnSigned8,    kSigned16,     kUnSigned16, kQSigned16,
    kQUnSigned16, kSigned32,      kUnSigned32,   kQSigned32,  kQUnSigned32,
    kSigned64,    kUnSigned64,
}};

/// The six quantized dtypes, which only combine with their own kind.
constexpr std::array<DType_, 6> kQuantizedDtypes{{
    kQSigned8,
    kQUnSigned8,
    kQSigned16,
    kQUnSigned16,
    kQSigned32,
    kQUnSigned32,
}};

/// One pinned binary promotion with an absolute expected result.
struct BinarySample {
  DType_ lhs;
  DType_ rhs;
  DType_ expected;
  const char *label;
};

constexpr std::array<BinarySample, 7> kBinarySamples{{
    {.lhs = kFloat8E4M3fn,
     .rhs = kFloat8E5M2,
     .expected = kBFloat16,
     .label = "fp8 e4m3 with fp8 e5m2 lifts to bf16"},
    {.lhs = kFloat4E2M1fn,
     .rhs = kSigned8,
     .expected = kBFloat16,
     .label = "fp4 e2m1 with signed 8-bit lifts to bf16"},
    {.lhs = kFloat16,
     .rhs = kSigned64,
     .expected = kFloat16,
     .label = "half precision with signed 64-bit stays half"},
    {.lhs = kUnSigned8,
     .rhs = kSigned8,
     .expected = kSigned16,
     .label = "unsigned 8-bit with signed 8-bit widens to signed 16-bit"},
    {.lhs = kSigned8,
     .rhs = kUnSigned16,
     .expected = kSigned32,
     .label = "signed 8-bit with unsigned 16-bit widens to signed 32-bit"},
    {.lhs = kFloat32,
     .rhs = kFloat64,
     .expected = kFloat64,
     .label = "single with double precision widens to double"},
    {.lhs = kQSigned8,
     .rhs = kQSigned8,
     .expected = kQSigned8,
     .label = "quantized signed 8-bit with itself stays quantized"},
}};

/// One documented unsupported binary pair.
struct InvalidPair {
  DType_ lhs;
  DType_ rhs;
  const char *label;
};

constexpr std::array<InvalidPair, 3> kWideUnsignedPairs{{
    {.lhs = kSigned64, .rhs = kUnSigned64, .label = "s64 with u64"},
    {.lhs = kSigned32, .rhs = kUnSigned64, .label = "s32 with u64"},
    {.lhs = kSigned8, .rhs = kUnSigned64, .label = "s8 with u64"},
}};

/// One pinned n-ary promotion where an invalid integer fold dissolves.
struct TernarySample {
  DType_ first;
  DType_ second;
  DType_ third;
  DType_ expected;
  const char *label;
};

constexpr std::array<TernarySample, 4> kDissolveSamples{{
    {.first = kFloat16,
     .second = kSigned64,
     .third = kUnSigned64,
     .expected = kFloat16,
     .label = "Float16 before the wide integer fold"},
    {.first = kUnSigned64,
     .second = kSigned64,
     .third = kFloat16,
     .expected = kFloat16,
     .label = "Float16 after the reversed wide integer fold"},
    {.first = kFloat8E4M3fn,
     .second = kSigned64,
     .third = kUnSigned64,
     .expected = kBFloat16,
     .label = "F8E4 before the wide integer fold"},
    {.first = kSigned64,
     .second = kFloat8E4M3fn,
     .third = kUnSigned64,
     .expected = kBFloat16,
     .label = "F8E4 between the wide integer inputs"},
}};

/// @brief Assert an error code and a non-null diagnostic message.
void expectError(novaStatus_t st, novaError_t expected, const char *ctx) {
  EXPECT_EQ(st.err, expected)
      << ctx << (st.message != nullptr ? st.message : "");
  EXPECT_NE(st.message, nullptr) << ctx;
}

/// @brief Assert a failed call preserved every field of the output marker.
void expectUntouched(const DType_ &out, const char *ctx) {
  EXPECT_EQ(out.tag, kSentinel.tag) << ctx;
  EXPECT_STREQ(out.abbr, kSentinel.abbr) << ctx;
  EXPECT_STREQ(out.repr, kSentinel.repr) << ctx;
}

/// @brief Assert a result carries the canonical tag and display strings.
void expectCanonical(const DType_ &actual, const DType_ &canonical,
                     const char *ctx) {
  EXPECT_EQ(actual.tag, canonical.tag) << ctx;
  EXPECT_STREQ(actual.abbr, canonical.abbr) << ctx;
  EXPECT_STREQ(actual.repr, canonical.repr) << ctx;
}

/// @brief Promote a single dtype through the n-ary entry point.
novaStatus_t resultOfOne(DType_ a, DType_ *out) {
  const std::array<DType_, 1> types{{a}};
  return dtype_result_type(types.data(), 1, out);
}

/// @brief Promote two dtypes through the n-ary entry point.
novaStatus_t resultOfPair(DType_ a, DType_ b, DType_ *out) {
  const std::array<DType_, 2> types{{a, b}};
  return dtype_result_type(types.data(), 2, out);
}

/// @brief Promote three dtypes through the n-ary entry point.
novaStatus_t resultOfThree(DType_ a, DType_ b, DType_ c, DType_ *out) {
  const std::array<DType_, 3> types{{a, b, c}};
  return dtype_result_type(types.data(), 3, out);
}

} // namespace

/// @brief Verifies the promote table is symmetric with an identity diagonal.
TEST(DtypePromotion, PromoteTableIsSymmetricWithIdentityDiagonal) {
  for (size_t i = 0; i < NUM_DTYPES; ++i) {
    for (size_t j = 0; j < NUM_DTYPES; ++j) {
      EXPECT_EQ(dtype_promote_table[i][j], dtype_promote_table[j][i])
          << "i=" << i << " j=" << j;
    }
    EXPECT_EQ(dtype_promote_table[i][i], kDtypes[i].tag)
        << "diagonal index=" << i;
  }
}

/// @brief Verifies every supported table cell yields its canonical dtype.
TEST(DtypePromotion, PromoteDtypesReturnsCanonicalTagForEverySupportedPair) {
  for (size_t i = 0; i < NUM_DTYPES; ++i) {
    for (size_t j = 0; j < NUM_DTYPES; ++j) {
      const DTypeTag tag = dtype_promote_table[i][j];
      if (tag == NCORE_PROMOTE_INVALID) {
        continue;
      }
      SCOPED_TRACE(testing::Message() << "i=" << i << " j=" << j);
      DType_ out = kSentinel;
      const novaStatus_t st = promote_dtypes(kDtypes[i], kDtypes[j], &out);
      EXPECT_EQ(st.err, novaSuccess)
          << (st.message != nullptr ? st.message : "");
      expectCanonical(out, kDtypes[tag], "supported pair");
    }
  }
}

/// @brief Verifies invalid table cells report an error and preserve out.
TEST(DtypePromotion, PromoteDtypesRejectsInvalidTableCellsWithoutWritingOut) {
  for (size_t i = 0; i < NUM_DTYPES; ++i) {
    for (size_t j = 0; j < NUM_DTYPES; ++j) {
      if (dtype_promote_table[i][j] != NCORE_PROMOTE_INVALID) {
        continue;
      }
      SCOPED_TRACE(testing::Message() << "i=" << i << " j=" << j);
      DType_ out = kSentinel;
      const novaStatus_t st = promote_dtypes(kDtypes[i], kDtypes[j], &out);
      expectError(st, novaDtypeNotSupported, "invalid table cell");
      expectUntouched(out, "invalid table cell");
    }
  }
}

/// @brief Verifies pinned binary family rules in both argument orders.
TEST(DtypePromotion, BinaryPromotionMatchesPinnedFamilyExpectations) {
  for (const BinarySample &sample : kBinarySamples) {
    SCOPED_TRACE(sample.label);
    {
      DType_ out = kSentinel;
      const novaStatus_t st = promote_dtypes(sample.lhs, sample.rhs, &out);
      EXPECT_EQ(st.err, novaSuccess)
          << (st.message != nullptr ? st.message : "");
      expectCanonical(out, sample.expected, "forward order");
    }
    {
      DType_ out = kSentinel;
      const novaStatus_t st = promote_dtypes(sample.rhs, sample.lhs, &out);
      EXPECT_EQ(st.err, novaSuccess)
          << (st.message != nullptr ? st.message : "");
      expectCanonical(out, sample.expected, "reversed order");
    }
  }
}

/// @brief Verifies E8M0 has no promotion with any other tag, in either order.
TEST(DtypePromotion, E8m0RejectsEveryOtherTagInBothPositions) {
  for (size_t i = 0; i < NUM_DTYPES; ++i) {
    if (kDtypes[i] == kFloat8E8M0fnu) {
      continue;
    }
    for (int dir = 0; dir < 2; ++dir) {
      SCOPED_TRACE(testing::Message() << "tag=" << i << " dir=" << dir);
      DType_ out = kSentinel;
      const novaStatus_t st =
          dir == 0 ? promote_dtypes(kFloat8E8M0fnu, kDtypes[i], &out)
                   : promote_dtypes(kDtypes[i], kFloat8E8M0fnu, &out);
      expectError(st, novaDtypeNotSupported, "E8M0 with another tag");
      expectUntouched(out, "E8M0 with another tag");
    }
  }
}

/// @brief Verifies E8M0 pairs with itself on the table diagonal.
TEST(DtypePromotion, E8m0WithItselfPromotesToItself) {
  DType_ out = kSentinel;
  const novaStatus_t st = promote_dtypes(kFloat8E8M0fnu, kFloat8E8M0fnu, &out);
  EXPECT_EQ(st.err, novaSuccess) << (st.message != nullptr ? st.message : "");
  expectCanonical(out, kFloat8E8M0fnu, "E8M0 diagonal");
}

/// @brief Verifies two different quantized dtypes have no common type.
TEST(DtypePromotion, MixedQuantizedPairsAreUnsupported) {
  for (const DType_ &a : kQuantizedDtypes) {
    for (const DType_ &b : kQuantizedDtypes) {
      if (a == b) {
        continue;
      }
      SCOPED_TRACE(testing::Message() << "a=" << static_cast<unsigned>(a.tag)
                                      << " b=" << static_cast<unsigned>(b.tag));
      DType_ out = kSentinel;
      const novaStatus_t st = promote_dtypes(a, b, &out);
      expectError(st, novaDtypeNotSupported, "mixed quantized pair");
      expectUntouched(out, "mixed quantized pair");
    }
  }
}

/// @brief Verifies signed pairs with UnSigned64 are unsupported.
TEST(DtypePromotion, WideUnsignedIntegerPairsAreUnsupported) {
  for (const InvalidPair &pair : kWideUnsignedPairs) {
    SCOPED_TRACE(pair.label);
    for (int dir = 0; dir < 2; ++dir) {
      DType_ out = kSentinel;
      const novaStatus_t st = dir == 0
                                  ? promote_dtypes(pair.lhs, pair.rhs, &out)
                                  : promote_dtypes(pair.rhs, pair.lhs, &out);
      expectError(st, novaDtypeNotSupported, pair.label);
      expectUntouched(out, pair.label);
    }
  }
}

/// @brief Verifies a lone float keeps its own dtype, including low precision.
TEST(DtypePromotion, ResultTypeKeepsSingleFloatAndLowPrecisionFloat) {
  {
    DType_ out = kSentinel;
    const novaStatus_t st = resultOfOne(kFloat16, &out);
    EXPECT_EQ(st.err, novaSuccess) << (st.message != nullptr ? st.message : "");
    expectCanonical(out, kFloat16, "single Float16");
  }
  {
    DType_ out = kSentinel;
    const novaStatus_t st = resultOfOne(kFloat8E4M3fn, &out);
    EXPECT_EQ(st.err, novaSuccess) << (st.message != nullptr ? st.message : "");
    expectCanonical(out, kFloat8E4M3fn, "single F8E4");
  }
}

/// @brief Verifies float-only folds are independent of argument order.
TEST(DtypePromotion, ResultTypeFoldsFloatOnlyInputsInAnyOrder) {
  {
    DType_ out = kSentinel;
    const novaStatus_t st =
        resultOfThree(kFloat64, kFloat16, kFloat8E4M3fn, &out);
    EXPECT_EQ(st.err, novaSuccess) << (st.message != nullptr ? st.message : "");
    expectCanonical(out, kFloat64, "descending precision order");
  }
  {
    DType_ out = kSentinel;
    const novaStatus_t st =
        resultOfThree(kFloat8E4M3fn, kFloat16, kFloat64, &out);
    EXPECT_EQ(st.err, novaSuccess) << (st.message != nullptr ? st.message : "");
    expectCanonical(out, kFloat64, "ascending precision order");
  }
}

/// @brief Verifies integer-only folds are independent of argument order.
TEST(DtypePromotion, ResultTypeFoldsIntegerOnlyInputsInAnyOrder) {
  {
    DType_ out = kSentinel;
    const novaStatus_t st =
        resultOfThree(kUnSigned8, kSigned8, kUnSigned16, &out);
    EXPECT_EQ(st.err, novaSuccess) << (st.message != nullptr ? st.message : "");
    expectCanonical(out, kSigned32, "unsigned 8-bit first");
  }
  {
    DType_ out = kSentinel;
    const novaStatus_t st =
        resultOfThree(kUnSigned16, kSigned8, kUnSigned8, &out);
    EXPECT_EQ(st.err, novaSuccess) << (st.message != nullptr ? st.message : "");
    expectCanonical(out, kSigned32, "unsigned 16-bit first");
  }
}

/// @brief Verifies an invalid integer fold dissolves when a float is present.
TEST(DtypePromotion, InvalidIntegerFoldDissolvesWhenFloatsArePresent) {
  for (const TernarySample &sample : kDissolveSamples) {
    SCOPED_TRACE(sample.label);
    DType_ out = kSentinel;
    const novaStatus_t st =
        resultOfThree(sample.first, sample.second, sample.third, &out);
    EXPECT_EQ(st.err, novaSuccess) << (st.message != nullptr ? st.message : "");
    expectCanonical(out, sample.expected, sample.label);
  }
}

/// @brief Verifies quantized inputs are rejected when any float is present.
TEST(DtypePromotion, ResultTypeRejectsQuantizedInputsWhenFloatsArePresent) {
  {
    DType_ out = kSentinel;
    const novaStatus_t st = resultOfPair(kFloat32, kQSigned8, &out);
    expectError(st, novaDtypeNotSupported, "float with quantized signed");
    expectUntouched(out, "float with quantized signed");
  }
  {
    DType_ out = kSentinel;
    const novaStatus_t st = resultOfPair(kQUnSigned16, kFloat16, &out);
    expectError(st, novaDtypeNotSupported, "quantized unsigned with float");
    expectUntouched(out, "quantized unsigned with float");
  }
  {
    DType_ out = kSentinel;
    const novaStatus_t st =
        resultOfThree(kFloat16, kQSigned8, kFloat8E4M3fn, &out);
    expectError(st, novaDtypeNotSupported, "quantized with two floats");
    expectUntouched(out, "quantized with two floats");
  }
}

/// @brief Verifies unsupported folds without floats are rejected.
TEST(DtypePromotion, ResultTypeRejectsInvalidFoldsWithoutFloats) {
  for (const InvalidPair &pair : kWideUnsignedPairs) {
    SCOPED_TRACE(pair.label);
    for (int dir = 0; dir < 2; ++dir) {
      DType_ out = kSentinel;
      const novaStatus_t st = dir == 0 ? resultOfPair(pair.lhs, pair.rhs, &out)
                                       : resultOfPair(pair.rhs, pair.lhs, &out);
      expectError(st, novaDtypeNotSupported, "invalid integer fold");
      expectUntouched(out, "invalid integer fold");
    }
  }
  {
    DType_ out = kSentinel;
    const novaStatus_t st = resultOfPair(kQSigned8, kQUnSigned8, &out);
    expectError(st, novaDtypeNotSupported, "mixed quantized fold");
    expectUntouched(out, "mixed quantized fold");
  }
}

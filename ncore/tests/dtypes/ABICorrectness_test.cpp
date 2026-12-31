/**
 * @file ABICorrectness_test.cpp
 * @brief Binary-level contract tests for the dtype layer.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include <ncore/core/dtype.h>
#include <ncore/headeronly/dtypes/bfloat16.hh>
#include <ncore/headeronly/dtypes/fp4_e2m1fn_x2.hh>
#include <ncore/headeronly/dtypes/fp8_e4m3fn.hh>
#include <ncore/headeronly/dtypes/fp8_e5m2.hh>
#include <ncore/headeronly/dtypes/fp8_e8m0fnu.hh>
#include <ncore/headeronly/dtypes/half.hh>
#include <ncore/headeronly/macros.h>
#include <ncore/headeronly/wrappers/tensor.hh>
#include <ncore/tables/dtype_tables.h>
#include <ncore/tensor.h>

#include <tests/common/Dtypes.hpp>
#include <tests/tensor/TensorUtils.hpp>

namespace {

// NOTE: no using-declaration for ncore::dtypes::BFloat16: the unscoped
// DTypeTag enumerator "BFloat16" would make unqualified lookup ambiguous.
using ncore::dtypes::Float4_e2m1fn;
using ncore::dtypes::Float4_e2m1fn_x2;
using ncore::dtypes::Float8_e4m3fn;
using ncore::dtypes::Float8_e5m2;
using ncore::dtypes::Float8_e8m0fnu;
using ncore::dtypes::Half;
using ncore::wrappers::TensorCXX;
using tests::common::kDocumentedDtypeSizes;
using tests::tensor::expectBytesEqual;

} // namespace
TEST(ABICorrectness, ReducedStructSizesAndAlignments) {
  static_assert(sizeof(Half) == 2 && alignof(Half) == 2);
  static_assert(sizeof(ncore::dtypes::BFloat16) == 2);
  static_assert(alignof(ncore::dtypes::BFloat16) == 2);
  static_assert(sizeof(Float8_e4m3fn) == 1 && alignof(Float8_e4m3fn) == 1);
  static_assert(sizeof(Float8_e5m2) == 1 && alignof(Float8_e5m2) == 1);
  static_assert(sizeof(Float4_e2m1fn) == 1 && alignof(Float4_e2m1fn) == 1);
  static_assert(sizeof(Float4_e2m1fn_x2) == 1 &&
                alignof(Float4_e2m1fn_x2) == 1);
  static_assert(sizeof(Float8_e8m0fnu) == 1 && alignof(Float8_e8m0fnu) == 1);
}

TEST(ABICorrectness, ReducedStructsAreTriviallyCopyable) {
  static_assert(std::is_trivially_copyable_v<Half>);
  static_assert(std::is_trivially_copyable_v<ncore::dtypes::BFloat16>);
  static_assert(std::is_trivially_copyable_v<Float8_e4m3fn>);
  static_assert(std::is_trivially_copyable_v<Float8_e5m2>);
  static_assert(std::is_trivially_copyable_v<Float4_e2m1fn>);
  static_assert(std::is_trivially_copyable_v<Float4_e2m1fn_x2>);
  static_assert(std::is_trivially_copyable_v<Float8_e8m0fnu>);

  static_assert(std::is_standard_layout_v<Half>);
  static_assert(std::is_standard_layout_v<ncore::dtypes::BFloat16>);
  static_assert(std::is_standard_layout_v<Float8_e4m3fn>);
  static_assert(std::is_standard_layout_v<Float8_e5m2>);
  static_assert(std::is_standard_layout_v<Float8_e8m0fnu>);
  static_assert(std::is_standard_layout_v<Float4_e2m1fn>);
  static_assert(std::is_standard_layout_v<Float4_e2m1fn_x2>);
}

/**
 * @brief Pins the documented compile-time alias dispatch in dtype.h for the active
 * toolchain.
 */
TEST(ABICorrectness, TypeAliasIdentitiesMatchToolchain) {
#ifdef _GNUC_CLANG_
  static_assert(std::is_same_v<float16, _Float16>);
  static_assert(std::is_same_v<bfloat16, __bf16>);
#else
  static_assert(std::is_same_v<float16, unsigned short>);
  static_assert(std::is_same_v<bfloat16, unsigned short>);
#endif
  static_assert(std::is_same_v<float8_e4m3fn, uint8_t>);
  static_assert(std::is_same_v<float8_e5m2, uint8_t>);
  static_assert(std::is_same_v<float4_e2m1fn_x2, uint8_t>);
  static_assert(std::is_same_v<float8_e8m0fnu, uint8_t>);
  EXPECT_EQ(sizeof(float16), size_t{2});
  EXPECT_EQ(sizeof(bfloat16), size_t{2});
}

/**
 * @brief Pins enum stability: underlying type, first/last values, and enumerator
 * count. Enumerator positions are dispatch-table indices. Any reorder must
 * fail here.
 */
TEST(ABICorrectness, DTypeEnumLayoutIsStable) {
  static_assert(std::is_same_v<std::underlying_type_t<DTypeTag>, uint8_t>);
  static_assert(static_cast<uint8_t>(DTypeTag::Float32) == 0);
  static_assert(static_cast<uint8_t>(DTypeTag::UnSigned64) == 21);
  static_assert(static_cast<uint8_t>(DTypeTag::Float8E8M0fnu) == 6);
  static_assert(NUM_DTYPES == 22);
  static_assert(NUM_FLOATS == 8);
  static_assert(NUM_SCALES == 1);
}

TEST(ABICorrectness, DtypeSizeTableMatchesTypeSizes) {
  for (size_t d = 0; d < NUM_DTYPES; ++d) {
    const DType_ dtype = {
        .tag = static_cast<DTypeTag>(d),
        .abbr = nullptr,
        .repr = nullptr,
    };
    EXPECT_EQ(dtype_size(dtype), kDocumentedDtypeSizes[d])
        << "dtype index=" << d;
  }
}

TEST(ABICorrectness, ClassificationTablesMatchDocumentedSets) {
  auto isOneOf = [](DType_ d, std::initializer_list<DType_> set) {
    return std::ranges::any_of(set, [d](DType_ s) { return s == d; });
  };

  for (size_t i = 0; i < NUM_DTYPES; ++i) {
    const DType_ d = {
        .tag = static_cast<DTypeTag>(i),
        .abbr = nullptr,
        .repr = nullptr,
    };

    const bool wantFloating = isOneOf(d, {
                                             kFloat32,
                                             kFloat64,
                                             kFloat16,
                                             kBFloat16,
                                             kFloat8E4M3fn,
                                             kFloat8E5M2,
                                             kFloat4E2M1fn,
                                             kFloat8E8M0fnu,
                                         });
    const bool wantInteger = isOneOf(d, {
                                            kSigned8,
                                            kUnSigned8,
                                            kSigned16,
                                            kUnSigned16,
                                            kSigned32,
                                            kUnSigned32,
                                            kSigned64,
                                            kUnSigned64,
                                        });
    const bool wantSigned =
        isOneOf(d, {kSigned8, kSigned16, kSigned32, kSigned64});
    const bool wantUnsigned =
        isOneOf(d, {kUnSigned8, kUnSigned16, kUnSigned32, kUnSigned64});
    const bool wantQuantizedSigned =
        isOneOf(d, {kQSigned8, kQSigned16, kQSigned32});
    const bool wantQuantizedUnsigned =
        isOneOf(d, {kQUnSigned8, kQUnSigned16, kQUnSigned32});
    const bool wantQuantizable = isOneOf(d, {
                                                kFloat4E2M1fn,
                                                kQSigned8,
                                                kQUnSigned8,
                                                kQSigned16,
                                                kQUnSigned16,
                                                kQSigned32,
                                                kQUnSigned32,
                                            });

    EXPECT_EQ(floating[i][0], wantFloating) << "dtype index=" << i;
    EXPECT_EQ(integer[i][0], wantInteger) << "dtype index=" << i;
    EXPECT_EQ(signed_integer[i][0], wantSigned) << "dtype index=" << i;
    EXPECT_EQ(unsigned_integer[i][0], wantUnsigned) << "dtype index=" << i;
    EXPECT_EQ(quantized_signed_integer[i][0], wantQuantizedSigned)
        << "dtype index=" << i;
    EXPECT_EQ(quantized_unsigned_integer[i][0], wantQuantizedUnsigned)
        << "dtype index=" << i;
    EXPECT_EQ(quantizable_dtype[i][0], wantQuantizable) << "dtype index=" << i;
  }
}

TEST(ABICorrectness, ClassificationPredicatesAgreeWithTables) {
  for (size_t i = 0; i < NUM_DTYPES; ++i) {
    const DType_ dtype = {
        .tag = static_cast<DTypeTag>(i),
        .abbr = nullptr,
        .repr = nullptr,
    };
    // Packed dtypes require an even logical last dimension: one storage
    // unit's worth of logical elements is the minimal valid shape.
    const size_t logicalCount = dtype_packing_factor(dtype);
    novaStatus_t st{};
    TensorCXX ten({logicalCount}, dtype, kDeviceCPU, false, false, &st);
    ASSERT_EQ(st.err, novaSuccess) << "dtype index=" << i;

    const Tensor view = ten.getCTensor();
    EXPECT_EQ(is_floating(&view), floating[i][0]) << "dtype index=" << i;
    EXPECT_EQ(is_integer(&view), integer[i][0]) << "dtype index=" << i;
    EXPECT_EQ(is_signed_integer(&view), signed_integer[i][0])
        << "dtype index=" << i;
    EXPECT_EQ(is_unsigned_integer(&view), unsigned_integer[i][0])
        << "dtype index=" << i;
    EXPECT_EQ(is_quantized_signed_integer(&view),
              quantized_signed_integer[i][0])
        << "dtype index=" << i;
    EXPECT_EQ(is_quantized_unsigned_integer(&view),
              quantized_unsigned_integer[i][0])
        << "dtype index=" << i;
  }
}

TEST(ABICorrectness, DataPtrUnionMembersAliasSameBytes) {
  // FP4: one storage byte viewed through .data and .fp4e2m1fn_x2.
  {
    novaStatus_t st{};
    TensorCXX ten({2}, kFloat4E2M1fn, kDeviceCPU, false, false, &st);
    ASSERT_EQ(st.err, novaSuccess);
    Tensor view = ten.mutableCTensor();
    ASSERT_TRUE(is_allocated(&view));
    EXPECT_EQ(view.size, size_t{1});

    view.data.data[0] = UINT8_C(0xAB);
    EXPECT_EQ(view.data.fp4e2m1fn_x2[0], UINT8_C(0xAB));
  }

  // FP16: one 2-byte element viewed through .data and .half.
  {
    novaStatus_t st{};
    TensorCXX ten({1}, kFloat16, kDeviceCPU, false, false, &st);
    ASSERT_EQ(st.err, novaSuccess);
    Tensor view = ten.mutableCTensor();
    ASSERT_TRUE(is_allocated(&view));

    view.data.data[0] = UINT8_C(0x00);
    view.data.data[1] = UINT8_C(0x3C); // 0x3C00 = 1.0 in binary16.
    expectBytesEqual(view.data.half, view.data.data, 2, "half alias");

    const float16 h = view.data.half[0];
    constexpr float16 kOne = static_cast<float16>(1.0F);
    expectBytesEqual(&h, &kOne, sizeof(h), "half value alias");
  }

  // E8M0: one 1-byte scale exponent viewed through .data and .fp8e8m0fnu.
  {
    novaStatus_t st{};
    TensorCXX ten({1}, kFloat8E8M0fnu, kDeviceCPU, false, false, &st);
    ASSERT_EQ(st.err, novaSuccess);
    Tensor view = ten.mutableCTensor();
    ASSERT_TRUE(is_allocated(&view));

    view.data.data[0] = UINT8_C(0x80); // Scale 2^0.
    EXPECT_EQ(view.data.fp8e8m0fnu[0], UINT8_C(0x80));
  }
}

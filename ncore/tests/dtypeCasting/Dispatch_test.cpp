/**
 * @file Dispatch_test.cpp
 * @brief Tests for cast pair availability and public entry dispatch.
 */

#include <gtest/gtest.h>

#include <array>
#include <cstring>
#include <vector>

#include <ncore/core/device.h>
#include <ncore/core/dtype.h>
#include <ncore/core/status.h>
#include <ncore/headeronly/macros.h>
#include <ncore/headeronly/wrappers/tensor.hh>
#include <ncore/native/cpu/dtype/cast.h>
#include <ncore/tensor.h>

#include <tests/common/Dtypes.hpp>
#include <tests/common/Status.hpp>
#include <tests/oracle/CastingOracle.hpp>

namespace {

using tests::casting::allPairs;
using tests::casting::kExpectedCastPairCount;
using tests::casting::kFamilySamples;
using tests::casting::makePair;
using tests::casting::readRaw;
using tests::casting::writeRaw;
using tests::common::kDocumentedDtypeSizes;
using tests::common::kQuantizedDtypes;

} // namespace

/// @brief Every supported pair resolves to contiguous variants and a strided map.
TEST(Dispatch, AllSupportedPairsExposeTables) {
  const auto &pairs = allPairs();
  ASSERT_EQ(pairs.size(), kExpectedCastPairCount);

  for (const auto &p : pairs) {
    SCOPED_TRACE(p.label);
    EXPECT_TRUE(cast_supported(p.src, p.dst));
    const CastCpuVariants *variants = cast_cpu_variants(p.src.tag, p.dst.tag);
    ASSERT_NE(variants, nullptr);
    ASSERT_NE(variants->contiguous, nullptr);
    EXPECT_GT(variants->count, size_t{0});
    EXPECT_EQ(variants->contiguous[variants->count - 1].base.isa, SimdIsaNone);
    EXPECT_NE(variants->strided, nullptr);
  }
}

/// @brief Identity dtype pairs are absent from the cast tables.
TEST(Dispatch, DiagonalPairsAreUnsupported) {
  for (size_t i = 0; i < NUM_DTYPES; ++i) {
    const DType_ d = {
        .tag = static_cast<DTypeTag>(i),
        .abbr = nullptr,
        .repr = nullptr,
    };
    EXPECT_FALSE(cast_supported(d, d)) << "dtype index=" << i;
    EXPECT_EQ(cast_cpu_variants(d.tag, d.tag), nullptr) << "dtype index=" << i;
  }
}

/// @brief Quantized dtype pairs expose no cast maps in either direction.
TEST(Dispatch, QuantizedPairsAreUnsupported) {
  for (const DType_ q : kQuantizedDtypes) {
    for (size_t i = 0; i < NUM_DTYPES; ++i) {
      const DType_ d = {
          .tag = static_cast<DTypeTag>(i),
          .abbr = nullptr,
          .repr = nullptr,
      };
      EXPECT_FALSE(cast_supported(q, d))
          << "row q=" << static_cast<int>(q.tag) << " d=" << i;
      EXPECT_FALSE(cast_supported(d, q))
          << "col d=" << i << " q=" << static_cast<int>(q.tag);
    }
  }
}

/// @brief Unsupported cast requests report @ref novaCastNotSupported.
TEST(Dispatch, UnsupportedPairsReturnCastNotSupported) {
  auto pair = makePair(kFloat32, kFloat32, 4, 1U);
  ASSERT_TRUE(pair.ok);
  EXPECT_EQ(
      cast(&pair.src.mutableCTensor(), &pair.dst.mutableCTensor(), kFloat32)
          .err,
      novaCastNotSupported);
}

/// @brief One representative pair per cast family writes the expected bytes.
TEST(Dispatch, CastWritesExpectedValuesPerFamily) {
  for (const auto &sample : kFamilySamples) {
    SCOPED_TRACE(sample.label);
    auto pair = makePair(sample.src, sample.dst, 4, 1U);
    ASSERT_TRUE(pair.ok);

    writeRaw(pair.src.mutableCTensor(), 0, sample.srcPattern);
    const novaStatus_t st = cast(&pair.src.mutableCTensor(),
                                 &pair.dst.mutableCTensor(), sample.dst);
    ASSERT_EQ(st.err, novaSuccess);

    EXPECT_EQ(readRaw(pair.dst.getCTensor(), 0), sample.dstPattern)
        << sample.label;
  }
}

/// @brief Casting preserves destination metadata and logical size.
TEST(Dispatch, CastPreservesMetadataAndLogicalSize) {
  {
    SCOPED_TRACE("f32->f16");
    auto pair = makePair(kFloat32, kFloat16, 8, 1U);
    ASSERT_TRUE(pair.ok);

    const novaStatus_t st =
        cast(&pair.src.mutableCTensor(), &pair.dst.mutableCTensor(), kFloat16);
    ASSERT_EQ(st.err, novaSuccess);

    const Tensor view = pair.dst.getCTensor();
    EXPECT_TRUE(is_allocated(&view));
    EXPECT_EQ(view.dtype, kFloat16);
    EXPECT_EQ(view.device, kDeviceCPU);
    EXPECT_EQ(view.ndims, size_t{1});
    EXPECT_EQ(view.shape[0], size_t{8});
    EXPECT_EQ(view.size, size_t{8});
    EXPECT_EQ(view.logical_size, size_t{8});
  }
  {
    SCOPED_TRACE("f32->fp4");
    auto pair = makePair(kFloat32, kFloat4E2M1fn, 8, 1U);
    ASSERT_TRUE(pair.ok);
    ASSERT_EQ(pair.dst.getSize(), size_t{4}); // Packed storage units.

    const novaStatus_t st = cast(&pair.src.mutableCTensor(),
                                 &pair.dst.mutableCTensor(), kFloat4E2M1fn);
    ASSERT_EQ(st.err, novaSuccess);

    const Tensor view = pair.dst.getCTensor();
    EXPECT_TRUE(is_allocated(&view));
    EXPECT_EQ(view.dtype, kFloat4E2M1fn);
    EXPECT_EQ(view.size, size_t{4});
    EXPECT_EQ(view.logical_size, size_t{8}); // 2 logical elements per byte.
  }
}

/// @brief Every dtype byte size matches its storage C type size.
TEST(Dispatch, DtypeSizeMatchesStorageTypeSizeof) {
  for (size_t i = 0; i < NUM_DTYPES; ++i) {
    EXPECT_EQ(dtype_size(DType_{static_cast<DTypeTag>(i), nullptr, nullptr}),
              kDocumentedDtypeSizes[i])
        << "dtype index=" << i;
  }
}

/// @brief Only the packed FP4 dtype reports a packing factor of two.
TEST(Dispatch, PackingFactorIsTwoOnlyForFloat4) {
  for (size_t i = 0; i < NUM_DTYPES; ++i) {
    const DType_ d = {
        .tag = static_cast<DTypeTag>(i),
        .abbr = nullptr,
        .repr = nullptr,
    };
    EXPECT_EQ(dtype_packing_factor(d),
              d == kFloat4E2M1fn ? size_t{2} : size_t{1})
        << "dtype index=" << i;
  }
}

/**
 * @file Dispatch_test.cpp
 * @brief Tests for the load-time cast dispatch machinery.
 *
 * Unsupported pairs are exercised only through @c get_dispatched_cast_func().
 * @c cast() is never called with a null resolved pointer.
 */

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

#include <ncore/core/device.h>
#include <ncore/core/dtype.h>
#include <ncore/core/status.h>
#include <ncore/headeronly/cast.h>
#include <ncore/headeronly/macros.h>
#include <ncore/headeronly/wrappers/tensor.hh>
#include <ncore/tensor.h>

#include <tests/common/Dtypes.hpp>
#include <tests/common/Status.hpp>
#include <tests/oracle/CastingOracle.hpp>

namespace {

using tests::casting::allPairs;
using tests::casting::findPairFor;
using tests::casting::kExpectedCastPairCount;
using tests::casting::kFamilySamples;
using tests::casting::makePair;
using tests::casting::payloadEqual;
using tests::casting::readRaw;
using tests::casting::writeRaw;
using tests::common::kDocumentedDtypeSizes;
using tests::common::kQuantizedDtypes;

} // namespace

TEST(Dispatch, AllSupportedPairsResolveToNonNull) {
  const auto &pairs = allPairs();
  ASSERT_EQ(pairs.size(), kExpectedCastPairCount);

  for (const auto &p : pairs) {
    EXPECT_NE(get_dispatched_cast_func(p.src, p.dst), nullptr) << p.label;
  }
}

TEST(Dispatch, DiagonalPairsAreNull) {
  for (size_t i = 0; i < NUM_DTYPES; ++i) {
    const DType_ d = {
        .tag = static_cast<DTypeTag>(i),
        .abbr = nullptr,
        .repr = nullptr,
    };
    EXPECT_EQ(get_dispatched_cast_func(d, d), nullptr) << "dtype index=" << i;
  }
}

TEST(Dispatch, QuantizedPairsAreNull) {
  for (const DType_ q : kQuantizedDtypes) {
    for (size_t i = 0; i < NUM_DTYPES; ++i) {
      const DType_ d = {
          .tag = static_cast<DTypeTag>(i),
          .abbr = nullptr,
          .repr = nullptr,
      };
      EXPECT_EQ(get_dispatched_cast_func(q, d), nullptr)
          << "row q=" << static_cast<int>(q.tag) << " d=" << i;
      EXPECT_EQ(get_dispatched_cast_func(d, q), nullptr)
          << "col d=" << i << " q=" << static_cast<int>(q.tag);
    }
  }
}

TEST(Dispatch, ResolvedPointerMatchesDispatchWrapper) {
  for (const auto &sample : kFamilySamples) {
    SCOPED_TRACE(sample.label);
    const tests::casting::PairInfo *pair = findPairFor(sample.src, sample.dst);
    ASSERT_NE(pair, nullptr) << sample.label;

    CastFn resolved = get_dispatched_cast_func(sample.src, sample.dst);
    ASSERT_NE(resolved, nullptr);

    auto viaWrapper = makePair(sample.src, sample.dst, 4, 1U);
    auto viaResolved = makePair(sample.src, sample.dst, 4, 1U);
    ASSERT_TRUE(viaWrapper.ok);
    ASSERT_TRUE(viaResolved.ok);

    novaStatus_t wrapperSt;
    novaStatus_t resolvedSt;
    pair->wrapper(&viaWrapper.src.mutableCTensor(),
                  &viaWrapper.dst.mutableCTensor(), &wrapperSt);
    resolved(&viaResolved.src.mutableCTensor(),
             &viaResolved.dst.mutableCTensor(), &resolvedSt);
    ASSERT_EQ(wrapperSt.err, novaSuccess) << sample.label;
    ASSERT_EQ(resolvedSt.err, novaSuccess) << sample.label;

    size_t mismatch = 0;
    EXPECT_TRUE(payloadEqual(viaWrapper.dst.getCTensor(),
                             viaResolved.dst.getCTensor(), 4, &mismatch))
        << sample.label << " first mismatch at " << mismatch;
  }
}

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

TEST(Dispatch, DtypeSizeMatchesStorageTypeSizeof) {
  for (size_t i = 0; i < NUM_DTYPES; ++i) {
    EXPECT_EQ(dtype_size(DType_{static_cast<DTypeTag>(i), nullptr, nullptr}),
              kDocumentedDtypeSizes[i])
        << "dtype index=" << i;
  }
}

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

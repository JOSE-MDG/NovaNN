/**
 * @file TensorErrorPaths_test.cpp
 * @brief Failed tensor operations return a zeroed tensor and leave inputs intact.
 */

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

#include <ncore/core/device.h>
#include <ncore/core/dtype.h>
#include <ncore/core/status.h>
#include <ncore/headeronly/tensor_utils.h>
#include <ncore/tensor.h>

#include <tests/common/Status.hpp>
#include <tests/rng/Fill.hpp>
#include <tests/tensor/TensorUtils.hpp>

namespace {

using tests::common::expectError;
using tests::common::expectOk;
using tests::rng::fillTensor;
using tests::tensor::expectBytesEqual;
using tests::tensor::expectMetadataEqual;

bool isZeroed(const Tensor &t) {
  const Tensor zero{};
  return std::memcmp(&t, &zero, sizeof(Tensor)) == 0;
}

std::vector<uint8_t> snapshotBytes(const Tensor &ten) {
  return {ten.data.data, ten.data.data + (ten.size * ten.item_size)};
}

void expectSourceIntact(const Tensor &before, const Tensor &src,
                        const std::vector<uint8_t> &bytes) {
  expectMetadataEqual(before, src);
  expectBytesEqual(bytes.data(), src.data.data, bytes.size(),
                   "source payload must stay untouched");
}

Tensor makeSource(novaStatus_t *st) {
  const shape_t shape{2, 3};
  return create_tensor(shape, kFloat32, kDeviceCPU, false, false, 2, st);
}

} // namespace

TEST(TensorErrorPaths, TransposeOutOfRangeReturnsZeroed) {
  novaStatus_t st{};
  Tensor sv = makeSource(&st);
  expectOk(st, "source allocation");
  ASSERT_TRUE(is_allocated(&sv));
  expectOk(fillTensor(sv), "source fill");
  const Tensor before = sv;
  const std::vector<uint8_t> bytes = snapshotBytes(sv);

  const Tensor view = transpose(&sv, &st, 0, 5);
  expectError(st, novaInvalidValue, "out-of-range transpose");
  EXPECT_TRUE(isZeroed(view));

  expectSourceIntact(before, sv, bytes);
  expectOk(collect(&sv), "collect source");
}

TEST(TensorErrorPaths, PermuteDuplicateReturnsZeroed) {
  novaStatus_t st{};
  Tensor sv = makeSource(&st);
  expectOk(st, "source allocation");
  ASSERT_TRUE(is_allocated(&sv));
  expectOk(fillTensor(sv), "source fill");
  const Tensor before = sv;
  const std::vector<uint8_t> bytes = snapshotBytes(sv);

  const std::array<int, NOVA_MAX_DIMS> dims{0, 0};
  const Tensor view = permute(&sv, &st, dims.data());
  expectError(st, novaInvalidValue, "duplicate permutation");
  EXPECT_TRUE(isZeroed(view));

  expectSourceIntact(before, sv, bytes);
  expectOk(collect(&sv), "collect source");
}

TEST(TensorErrorPaths, StorageShapeWritesStatusOnSuccess) {
  const shape_t shape = {5};
  shape_t storage = {};
  novaStatus_t st = error(novaInvalidValue, "stale");

  storage_shape_(storage, shape, kFloat32, 1, &st);
  expectOk(st, "storage_shape one dimension");
  EXPECT_EQ(storage[0], size_t{5});

  st = error(novaInvalidValue, "stale");
  shape_t zeroStorage = {};
  storage_shape_(zeroStorage, shape, kFloat32, 0, &st);
  expectOk(st, "storage_shape zero dimensions");
}

TEST(TensorErrorPaths, ContiguousAfterTransposeCopiesDenseLayout) {
  novaStatus_t st{};
  Tensor sv = makeSource(&st);
  expectOk(st, "source allocation");
  ASSERT_TRUE(is_allocated(&sv));
  for (size_t i = 0; i < sv.size; ++i) {
    sv.data.f32[i] = static_cast<float>(i + 1);
  }

  Tensor transposed = transpose(&sv, &st, 0, 1);
  ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
  ASSERT_TRUE(is_allocated(&transposed));

  Tensor dense = contiguous(&transposed, &st);
  ASSERT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
  ASSERT_TRUE(is_contiguous(&dense));
  EXPECT_EQ(dense.shape[0], size_t{3});
  EXPECT_EQ(dense.shape[1], size_t{2});
  const std::array<float, 6> expected{1.0F, 4.0F, 2.0F, 5.0F, 3.0F, 6.0F};
  expectBytesEqual(dense.data.f32, expected.data(), sizeof(expected),
                   "densified transposed payload");

  expectOk(collect(&dense), "collect dense");
  expectOk(collect(&transposed), "collect transposed");
  expectOk(collect(&sv), "collect source");
}

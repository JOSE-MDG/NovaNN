/**
 * @file TensorUtils.hpp
 * @brief Shared comparisons and allocation helpers for the tensor suites.
 *
 * Ownership rule: tensors are owned by @c ncore::wrappers::TensorCXX.
 * Unallocated destinations are built through its tagged constructor and
 * handed to the C API through @c mutableCTensor().
 */

#pragma once

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>

#include <ncore/core/alloc.h>
#include <ncore/core/device.h>
#include <ncore/core/status.h>
#include <ncore/headeronly/wrappers/tensor.hh>
#include <ncore/tensor.h>

namespace tests::tensor {

/// @brief Non-fatal bitwise comparison of two buffers with context.
inline void expectBytesEqual(const void *a, const void *b, size_t bytes,
                             std::string_view ctx) {
  EXPECT_EQ(0, std::memcmp(a, b, bytes)) << ctx;
}

/// @brief Non-fatal bitwise inequality check of two buffers with context.
inline void expectBytesDiffer(const void *a, const void *b, size_t bytes,
                              std::string_view ctx) {
  EXPECT_NE(0, std::memcmp(a, b, bytes)) << ctx;
}

/// @brief Read a tensor's current shared mutation version.
inline uint32_t tensorVersion(const Tensor &ten) {
  return version_handle_load(&ten.version);
}

/// @brief Field-by-field metadata equality including the fixed fields.
inline void expectMetadataEqual(const Tensor &a, const Tensor &b) {
  ASSERT_EQ(a.ndims, b.ndims);
  for (size_t dim = 0; dim < a.ndims; ++dim) {
    EXPECT_EQ(a.shape[dim], b.shape[dim]) << "shape[" << dim << "]";
    EXPECT_EQ(a.strides[dim], b.strides[dim]) << "strides[" << dim << "]";
  }
  EXPECT_EQ(a.item_size, b.item_size);
  EXPECT_EQ(a.size, b.size);
  EXPECT_EQ(a.logical_size, b.logical_size);
  EXPECT_EQ(a.dtype, b.dtype);
  EXPECT_EQ(a.device, b.device);
  EXPECT_EQ(a.scale_, b.scale_);
  EXPECT_EQ(a.zero_point_, b.zero_point_);
  EXPECT_EQ(a.requires_grad_, b.requires_grad_);
  EXPECT_EQ(a.retain_grad_, b.retain_grad_);
  EXPECT_EQ(a.is_pinned_, b.is_pinned_);

  EXPECT_TRUE(b.is_leaf_);
  EXPECT_FALSE(b.is_view_);
  EXPECT_EQ(b.offset, size_t{0});
  EXPECT_EQ(tensorVersion(b), uint32_t{0});
  EXPECT_EQ(b.grad_fn_, nullptr);
}

/// @brief Allocates backing storage for an unallocated gradient tensor.
inline novaStatus_t allocateGrad(Tensor &ten) {
  return safe_allocator(ten.grad->size * ten.grad->item_size, ten.grad->device,
                        ten.grad->is_pinned_, nullptr, ten.grad, true);
}

/// @brief Stack tensor with wiring for metadata-only helper tests.
struct FakeTensor {
  Tensor ten{};
  TensorStorage storage{};
  std::array<unsigned char, 512> backing{};

  FakeTensor(DType_ dtype, Device_ device, size_t ndims, size_t size,
             size_t logical, size_t item, size_t requestedBytes,
             size_t allocatedBytes = 0)
      : ten{}, storage{} {
    storage.ptr.data = backing.data();
    storage.handle.requested_bytes = requestedBytes;
    storage.handle.bytes =
        allocatedBytes == 0 ? requestedBytes : allocatedBytes;
    storage.handle.id = 1;
    ten.dtype = dtype;
    ten.device = device;
    ten.ndims = ndims;
    ten.size = size;
    ten.logical_size = logical;
    ten.item_size = item;
    ten.storage = &storage;
    ten.data.data = backing.data();
    ten.is_allocated_ = true;
  }

  FakeTensor(const FakeTensor &) = delete;
  FakeTensor &operator=(const FakeTensor &) = delete;
};

} // namespace tests::tensor

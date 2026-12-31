/**
 * @file ReduceKey.hh
 * @brief cuDNN reduction kind and cache key.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include <ncore/core/dtype.h>
#include <ncore/headeronly/ops/reduction/canonical.h>

namespace ncore::cudnn {

/// @brief Reduction algorithm of one cached cuDNN problem.
enum class CudnnReduceKind : uint8_t {
  Sum = 0,
  Mean = 1,
  Max = 2,
  Min = 3,
  Mul = 4,
};

/// @brief Identity of one cached cuDNN reduction problem.
struct CudnnReduceKey {
  DTypeTag src_dtype;
  DTypeTag dst_dtype;
  CudnnReduceKind kind;
  size_t ndims;
  shape_t src_dims;
  strides_t src_strides;
  shape_t dst_dims;
  strides_t dst_strides;
};

/// @brief Fill one cuDNN reduction key from a canonical form.
inline void fillReduceKey(const ReduceCanonicalForm &form, DTypeTag srcDtype,
                          DTypeTag dstDtype, CudnnReduceKind kind,
                          CudnnReduceKey *key) noexcept {
  std::memset(key, 0, sizeof(*key));
  key->src_dtype = srcDtype;
  key->dst_dtype = dstDtype;
  key->kind = kind;
  key->ndims = form.ndims;
  const size_t bytes = form.ndims * sizeof(size_t);
  std::memcpy(key->src_dims, form.src_dims, bytes);
  std::memcpy(key->src_strides, form.src_strides, bytes);
  std::memcpy(key->dst_dims, form.dst_dims, bytes);
  std::memcpy(key->dst_strides, form.dst_strides, bytes);
}

/// @brief Product of the canonical destination sizes.
inline size_t keyOutNumel(const CudnnReduceKey &key) noexcept {
  size_t count = 1U;
  for (size_t dim = 0U; dim < key.ndims; ++dim) {
    if (key.dst_dims[dim] == 0U || count > SIZE_MAX / key.dst_dims[dim]) {
      return 0U;
    }
    count *= key.dst_dims[dim];
  }
  return count;
}

/// @brief Report whether the canonical source is row-major dense.
inline bool keySourceDense(const CudnnReduceKey &key) noexcept {
  size_t expected = 1U;
  for (size_t dim = key.ndims; dim-- > 0U;) {
    if (key.src_dims[dim] == 1U) {
      continue;
    }
    if (key.src_strides[dim] != expected ||
        key.src_dims[dim] > SIZE_MAX / expected) {
      return false;
    }
    expected *= key.src_dims[dim];
  }
  return true;
}

/// @brief Report whether a canonical key contains a positive stride only.
inline bool keyStridesPositive(const CudnnReduceKey &key) noexcept {
  for (size_t dim = 0U; dim < key.ndims; ++dim) {
    if (key.src_strides[dim] == 0U || key.dst_strides[dim] == 0U) {
      return false;
    }
  }
  return true;
}

} // namespace ncore::cudnn

/**
 * @file ReduceKey.hh
 * @brief MIOpen reduction kind and cache key.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include <ncore/core/dtype.h>
#include <ncore/headeronly/ops/reduction/canonical.h>

namespace ncore::miopen {

/// @brief Reduction algorithm of one cached MIOpen problem.
enum class MiopenReduceKind : uint8_t {
  Sum = 0,
  Mean = 1,
  Max = 2,
  Min = 3,
  Mul = 4,
};

/// @brief Identity of one cached MIOpen reduction problem.
struct MiopenReduceKey {
  DTypeTag src_dtype;
  DTypeTag dst_dtype;
  MiopenReduceKind kind;
  size_t ndims;
  shape_t src_dims;
  strides_t src_strides;
  shape_t dst_dims;
  strides_t dst_strides;
};

/// @brief Fill one MIOpen reduction key from a canonical form.
inline void fillReduceKey(const ReduceCanonicalForm &form, DTypeTag srcDtype,
                          DTypeTag dstDtype, MiopenReduceKind kind,
                          MiopenReduceKey *key) noexcept {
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

} // namespace ncore::miopen

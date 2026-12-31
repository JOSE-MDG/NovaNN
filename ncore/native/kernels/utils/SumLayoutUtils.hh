/**
 * @file SumLayoutUtils.hh
 * @brief Shared canonical layout and dtype traits for GPU sum kernels.
 *
 * @details
 * Converts a canonical reduction form into compact idle and reduced
 * coordinate layouts and provides the load and store conversions that
 * keep the CUDA and HIP leaves bit-compatible with the CPU sum rules.
 * Only data description and arithmetic helpers live here; each backend
 * owns its kernels and launch geometry.
 */

#pragma once

#include <cstddef>
#include <cstdint>

#include <ncore/core/dtype.h>
#include <ncore/headeronly/dtypes/bfloat16.hh>
#include <ncore/headeronly/dtypes/fp8_e4m3fn.hh>
#include <ncore/headeronly/dtypes/fp8_e5m2.hh>
#include <ncore/headeronly/dtypes/half.hh>
#include <ncore/headeronly/macros.h>
#include <ncore/headeronly/ops/reduction/canonical.h>

namespace ncore::kernels::utils::sum {

/// @brief Maximum canonical rank carried by @ref SumLayout.
inline constexpr uint32_t kMaxRank = NOVA_MAX_DIMS;

/**
 * @struct SumLayout
 * @brief Coordinate layout of one canonical reduction.
 *
 * @details
 * Idle groups describe the output coordinates and map an output linear
 * index to both source and destination byte offsets. Reduced groups
 * describe the source coordinates summed into each output. The trailing
 * reduced group is the dense inner run when @ref hasDenseInner is set.
 */
struct SumLayout {
  uint32_t idleNdim = 0U;           ///< Idle canonical groups.
  uint32_t redNdim = 0U;            ///< Reduced canonical groups.
  uint32_t hasDenseInner = 0U;      ///< Trailing reduced group is dense.
  uint32_t reserved = 0U;           ///< Padding to an 8-byte boundary.
  uint64_t innerLen = 0U;           ///< Trailing reduced group size.
  uint64_t outerRedCount = 0U;      ///< Product of non-inner reduced groups.
  uint64_t idleDims[kMaxRank] = {}; ///< Idle extents.
  uint64_t idleSrcStrides[kMaxRank] = {}; ///< Idle source byte strides.
  uint64_t idleDstStrides[kMaxRank] = {}; ///< Idle destination byte strides.
  uint64_t redDims[kMaxRank] = {};        ///< Reduced extents.
  uint64_t redSrcStrides[kMaxRank] = {};  ///< Reduced source byte strides.
};

/// @brief Build the coordinate layout of one canonical form.
inline void buildSumLayout(const ReduceCanonicalForm &form, size_t itemSize,
                           SumLayout *layout) noexcept {
  SumLayout out{};
  size_t lastReduced = 0U;
  bool hasLastReduced = false;
  for (size_t dim = 0U; dim < form.ndims; ++dim) {
    if (form.reduced[dim]) {
      const uint32_t index = out.redNdim;
      out.redDims[index] = form.src_dims[dim];
      out.redSrcStrides[index] =
          form.src_strides[dim] * static_cast<uint64_t>(itemSize);
      ++out.redNdim;
      lastReduced = dim;
      hasLastReduced = true;
    } else {
      const uint32_t index = out.idleNdim;
      out.idleDims[index] = form.src_dims[dim];
      out.idleSrcStrides[index] =
          form.src_strides[dim] * static_cast<uint64_t>(itemSize);
      out.idleDstStrides[index] =
          form.dst_strides[dim] * static_cast<uint64_t>(itemSize);
      ++out.idleNdim;
    }
  }
  if (!hasLastReduced || lastReduced + 1U != form.ndims ||
      form.src_strides[lastReduced] != 1U) {
    out.hasDenseInner = 0U;
    out.innerLen = 0U;
    out.outerRedCount = 0U;
  } else {
    out.hasDenseInner = 1U;
    out.innerLen = static_cast<uint64_t>(form.src_dims[lastReduced]);
    uint64_t outer = 1U;
    for (uint32_t i = 0U; i + 1U < out.redNdim; ++i) {
      outer *= out.redDims[i];
    }
    out.outerRedCount = outer;
  }
  *layout = out;
}

/// @brief Cap heuristic splits to the blocks needed to fill one device wave.
///
/// @details
/// The dense-inner grid already caps `grid.x` at @p blockCap and loops over
/// outputs. Splitting every reduction into thousands of tiny blocks adds
/// launch and partial-combine overhead without improving bandwidth. Keep
/// the heuristic split count when it is smaller, otherwise cap it so the
/// first pass lands near one full wave of blocks.
NCORE_HOST_DEVICE inline uint32_t
capDenseInnerSplits(uint32_t heuristicSplits, uint64_t outputs,
                    uint32_t blockCap) noexcept {
  if (heuristicSplits <= 1U || blockCap == 0U) {
    return heuristicSplits <= 1U ? 1U : heuristicSplits;
  }
  const uint64_t gridX = outputs < blockCap ? outputs : blockCap;
  if (gridX == 0U) {
    return 1U;
  }
  const uint64_t target = static_cast<uint64_t>(blockCap) * 8U;
  const uint64_t desired = (target + gridX - 1U) / gridX;
  const uint32_t cap =
      desired > UINT32_MAX ? UINT32_MAX : static_cast<uint32_t>(desired);
  return heuristicSplits < cap ? heuristicSplits : cap;
}

/// @brief Split total block splits across outer and inner reduced axes.
NCORE_HOST_DEVICE inline void
splitReductionWork(uint32_t totalSplits, uint64_t outerCount,
                   uint32_t *outerSplits, uint32_t *innerSplits,
                   uint32_t *usedSplits) noexcept {
  if (totalSplits <= 1U) {
    *outerSplits = 1U;
    *innerSplits = 1U;
    *usedSplits = 1U;
    return;
  }
  if (outerCount <= 1U) {
    *outerSplits = 1U;
    *innerSplits = totalSplits;
    *usedSplits = totalSplits;
    return;
  }
  const uint64_t outer = outerCount < static_cast<uint64_t>(totalSplits)
                             ? outerCount
                             : static_cast<uint64_t>(totalSplits);
  const uint32_t outerSlot = static_cast<uint32_t>(outer);
  const uint32_t innerSlot = totalSplits / outerSlot;
  *outerSplits = outerSlot;
  *innerSplits = innerSlot == 0U ? 1U : innerSlot;
  *usedSplits = outerSlot * (*innerSplits);
}

/// @brief Decode one output index into source and destination byte offsets.
NCORE_HOST_DEVICE inline void decodeIdle(const SumLayout &layout,
                                         uint64_t index, uint64_t *srcOffset,
                                         uint64_t *dstOffset) noexcept {
  uint64_t rem = index;
  uint64_t src = 0U;
  uint64_t dst = 0U;
  for (uint32_t i = layout.idleNdim; i-- > 0U;) {
    const uint64_t dim = layout.idleDims[i];
    const uint64_t coord = rem % dim;
    rem /= dim;
    src += coord * layout.idleSrcStrides[i];
    dst += coord * layout.idleDstStrides[i];
  }
  *srcOffset = src;
  *dstOffset = dst;
}

/// @brief Decode one output index into its destination byte offset.
NCORE_HOST_DEVICE inline uint64_t decodeDstIdle(const SumLayout &layout,
                                                uint64_t index) noexcept {
  uint64_t rem = index;
  uint64_t dst = 0U;
  for (uint32_t i = layout.idleNdim; i-- > 0U;) {
    const uint64_t dim = layout.idleDims[i];
    const uint64_t coord = rem % dim;
    rem /= dim;
    dst += coord * layout.idleDstStrides[i];
  }
  return dst;
}

/// @brief Decode one outer reduced coordinate into its source byte offset.
NCORE_HOST_DEVICE inline uint64_t decodeOuterRed(const SumLayout &layout,
                                                 uint64_t index) noexcept {
  uint64_t rem = index;
  uint64_t offset = 0U;
  for (uint32_t i = layout.redNdim; i-- > 1U;) {
    const uint64_t dim = layout.redDims[i - 1U];
    const uint64_t coord = rem % dim;
    rem /= dim;
    offset += coord * layout.redSrcStrides[i - 1U];
  }
  return offset;
}

/// @brief Decode one reduced linear index into its source byte offset.
NCORE_HOST_DEVICE inline uint64_t decodeReduced(const SumLayout &layout,
                                                uint64_t index) noexcept {
  uint64_t rem = index;
  uint64_t offset = 0U;
  for (uint32_t i = layout.redNdim; i-- > 0U;) {
    const uint64_t dim = layout.redDims[i];
    const uint64_t coord = rem % dim;
    rem /= dim;
    offset += coord * layout.redSrcStrides[i];
  }
  return offset;
}

/// @brief Typed raw load and store helpers for naturally aligned elements.
template <typename T>
NCORE_HOST_DEVICE inline T loadRaw(const unsigned char *ptr) noexcept {
  return *reinterpret_cast<const T *>(ptr);
}

template <typename T>
NCORE_HOST_DEVICE inline void storeRaw(unsigned char *ptr, T value) noexcept {
  *reinterpret_cast<T *>(ptr) = value;
}

/// @brief Load and store conversions of one compute dtype.
template <DTypeTag Tag> struct SumTraits;

template <> struct SumTraits<Float64> {
  using Acc = double;
  static constexpr uint32_t kItemBytes = 8U;
  static NCORE_HOST_DEVICE Acc load(const unsigned char *ptr) {
    return loadRaw<double>(ptr);
  }
  static NCORE_HOST_DEVICE void store(unsigned char *ptr, Acc value) {
    storeRaw<double>(ptr, value);
  }
};

template <> struct SumTraits<Float32> {
  using Acc = float;
  static constexpr uint32_t kItemBytes = 4U;
  static NCORE_HOST_DEVICE Acc load(const unsigned char *ptr) {
    return loadRaw<float>(ptr);
  }
  static NCORE_HOST_DEVICE void store(unsigned char *ptr, Acc value) {
    storeRaw<float>(ptr, value);
  }
};

template <> struct SumTraits<Float16> {
  using Acc = float;
  static constexpr uint32_t kItemBytes = 2U;
  static NCORE_HOST_DEVICE Acc load(const unsigned char *ptr) {
    const uint16_t bits = loadRaw<uint16_t>(ptr);
    return ncore::dtypes::detail::fp16_ieee_to_fp32_value(bits);
  }
  static NCORE_HOST_DEVICE void store(unsigned char *ptr, Acc value) {
    const ncore::dtypes::Half half(value);
    storeRaw<uint16_t>(ptr, half.x);
  }
};

template <> struct SumTraits<BFloat16> {
  using Acc = float;
  static constexpr uint32_t kItemBytes = 2U;
  static NCORE_HOST_DEVICE Acc load(const unsigned char *ptr) {
    return ncore::dtypes::detail::f32_from_bits(loadRaw<uint16_t>(ptr));
  }
  static NCORE_HOST_DEVICE void store(unsigned char *ptr, Acc value) {
    storeRaw<uint16_t>(ptr,
                       ncore::dtypes::detail::round_to_nearest_even(value));
  }
};

template <> struct SumTraits<Float8E4M3fn> {
  using Acc = float;
  static constexpr uint32_t kItemBytes = 1U;
  static NCORE_HOST_DEVICE Acc load(const unsigned char *ptr) {
    return ncore::dtypes::detail::fp8e4m3fn_to_fp32_value(*ptr);
  }
  static NCORE_HOST_DEVICE void store(unsigned char *ptr, Acc value) {
    *ptr = ncore::dtypes::detail::fp8e4m3fn_from_fp32_value(value);
  }
};

template <> struct SumTraits<Float8E5M2> {
  using Acc = float;
  static constexpr uint32_t kItemBytes = 1U;
  static NCORE_HOST_DEVICE Acc load(const unsigned char *ptr) {
    return ncore::dtypes::detail::fp8e5m2_to_fp32_value(*ptr);
  }
  static NCORE_HOST_DEVICE void store(unsigned char *ptr, Acc value) {
    *ptr = ncore::dtypes::detail::fp8e5m2_from_fp32_value(value);
  }
};

template <> struct SumTraits<Signed8> {
  using Acc = int64_t;
  static constexpr uint32_t kItemBytes = 1U;
  static NCORE_HOST_DEVICE Acc load(const unsigned char *ptr) {
    return static_cast<int64_t>(loadRaw<int8_t>(ptr));
  }
  static NCORE_HOST_DEVICE void store(unsigned char *ptr, Acc value) {
    if (value < -128) {
      value = -128;
    } else if (value > 127) {
      value = 127;
    }
    storeRaw<int8_t>(ptr, static_cast<int8_t>(value));
  }
};

template <> struct SumTraits<Signed16> {
  using Acc = int64_t;
  static constexpr uint32_t kItemBytes = 2U;
  static NCORE_HOST_DEVICE Acc load(const unsigned char *ptr) {
    return static_cast<int64_t>(loadRaw<int16_t>(ptr));
  }
  static NCORE_HOST_DEVICE void store(unsigned char *ptr, Acc value) {
    storeRaw<int16_t>(ptr, static_cast<int16_t>(value));
  }
};

template <> struct SumTraits<Signed32> {
  using Acc = int64_t;
  static constexpr uint32_t kItemBytes = 4U;
  static NCORE_HOST_DEVICE Acc load(const unsigned char *ptr) {
    return static_cast<int64_t>(loadRaw<int32_t>(ptr));
  }
  static NCORE_HOST_DEVICE void store(unsigned char *ptr, Acc value) {
    storeRaw<int32_t>(ptr, static_cast<int32_t>(value));
  }
};

template <> struct SumTraits<Signed64> {
  using Acc = int64_t;
  static constexpr uint32_t kItemBytes = 8U;
  static NCORE_HOST_DEVICE Acc load(const unsigned char *ptr) {
    return loadRaw<int64_t>(ptr);
  }
  static NCORE_HOST_DEVICE void store(unsigned char *ptr, Acc value) {
    storeRaw<int64_t>(ptr, value);
  }
};

template <> struct SumTraits<UnSigned8> {
  using Acc = uint64_t;
  static constexpr uint32_t kItemBytes = 1U;
  static NCORE_HOST_DEVICE Acc load(const unsigned char *ptr) {
    return static_cast<uint64_t>(loadRaw<uint8_t>(ptr));
  }
  static NCORE_HOST_DEVICE void store(unsigned char *ptr, Acc value) {
    value = value > 255U ? 255U : value;
    storeRaw<uint8_t>(ptr, static_cast<uint8_t>(value));
  }
};

template <> struct SumTraits<UnSigned16> {
  using Acc = uint64_t;
  static constexpr uint32_t kItemBytes = 2U;
  static NCORE_HOST_DEVICE Acc load(const unsigned char *ptr) {
    return static_cast<uint64_t>(loadRaw<uint16_t>(ptr));
  }
  static NCORE_HOST_DEVICE void store(unsigned char *ptr, Acc value) {
    storeRaw<uint16_t>(ptr, static_cast<uint16_t>(value));
  }
};

template <> struct SumTraits<UnSigned32> {
  using Acc = uint64_t;
  static constexpr uint32_t kItemBytes = 4U;
  static NCORE_HOST_DEVICE Acc load(const unsigned char *ptr) {
    return static_cast<uint64_t>(loadRaw<uint32_t>(ptr));
  }
  static NCORE_HOST_DEVICE void store(unsigned char *ptr, Acc value) {
    storeRaw<uint32_t>(ptr, static_cast<uint32_t>(value));
  }
};

template <> struct SumTraits<UnSigned64> {
  using Acc = uint64_t;
  static constexpr uint32_t kItemBytes = 8U;
  static NCORE_HOST_DEVICE Acc load(const unsigned char *ptr) {
    return loadRaw<uint64_t>(ptr);
  }
  static NCORE_HOST_DEVICE void store(unsigned char *ptr, Acc value) {
    storeRaw<uint64_t>(ptr, value);
  }
};

} // namespace ncore::kernels::utils::sum

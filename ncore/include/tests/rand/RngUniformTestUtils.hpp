/**
 * @file RngUniformTestUtils.hpp
 * @brief Shared helpers for the uniform fill GoogleTest suites.
 */

#pragma once

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <vector>

#include <ncore/core/device.h>
#include <ncore/core/dtype.h>
#include <ncore/core/status.h>
#include <ncore/headeronly/rand/uniform_math.h>
#include <ncore/headeronly/tensor_utils.h>
#include <ncore/headeronly/wrappers/tensor.hh>
#include <ncore/rand/generator.h>
#include <ncore/rand/uniform.h>
#include <ncore/tensor.h>

#include <tests/common/Status.hpp>
#include <tests/tensor/TensorUtils.hpp>

namespace tests::rand {

/// @brief Seed shared by every uniform test handle.
constexpr uint64_t kUniformSeed = 20261230ULL;
/// @brief Subsequence shared by every uniform test handle.
constexpr uint64_t kUniformSubsequence = 17ULL;

/// @brief One supported dtype with a sampling interval that fits it.
struct UniformDtypeCase {
  DType_ dtype;      ///< Supported destination dtype.
  const char *label; ///< Stable label for trace output.
  float low;         ///< Lower bound that resolves for the dtype.
  float high;        ///< Exclusive upper bound that resolves for the dtype.
};

/// @brief All six sampleable floating dtypes with dtype-safe ranges.
inline constexpr std::array<UniformDtypeCase, 6> kUniformDtypes{
    {
        {.dtype = kFloat32, .label = "f32", .low = -2.25F, .high = 7.75F},
        {.dtype = kFloat64, .label = "f64", .low = -11.5F, .high = 23.25F},
        {.dtype = kFloat16, .label = "f16", .low = -1.3F, .high = 5.3F},
        {.dtype = kBFloat16, .label = "bf16", .low = -1.3F, .high = 5.3F},
        {
            .dtype = kFloat8E4M3fn,
            .label = "fp8e4m3",
            .low = -1.3F,
            .high = 5.3F,
        },
        {.dtype = kFloat8E5M2, .label = "fp8e5m2", .low = -2.3F, .high = 5.7F},
    },
};

/// @brief Sizes crossing Philox tails and multi-lane SIMD remainders.
inline constexpr std::array<size_t, 23> kUniformSizes{
    1,  2,  3,  4,  5,  7,  8,  9,  10, 11, 13,  14,
    15, 16, 17, 18, 19, 22, 23, 31, 33, 35, 257,
};

/// @brief Extreme reduced-precision ranges exercising grid-clamped encoding.
inline constexpr std::array<UniformDtypeCase, 16> kExtremeReducedRanges{
    {
        {
            .dtype = kFloat16,
            .label = "f16 symmetric max",
            .low = -65504.0F,
            .high = 65504.0F,
        },
        {
            .dtype = kFloat16,
            .label = "f16 positive max",
            .low = 0.0F,
            .high = 65504.0F,
        },
        {
            .dtype = kFloat16,
            .label = "f16 negative max",
            .low = -65504.0F,
            .high = 0.0F,
        },
        {
            .dtype = kFloat16,
            .label = "f16 zero to min normal",
            .low = 0.0F,
            .high = 6.103515625e-5F,
        },
        {
            .dtype = kBFloat16,
            .label = "bf16 symmetric wide",
            .low = -1.5e38F,
            .high = 1.5e38F,
        },
        {
            .dtype = kBFloat16,
            .label = "bf16 positive max",
            .low = 0.0F,
            .high = 3.38953139e38F,
        },
        {
            .dtype = kBFloat16,
            .label = "bf16 negative max",
            .low = -3.38953139e38F,
            .high = 0.0F,
        },
        {
            .dtype = kBFloat16,
            .label = "bf16 zero to min normal",
            .low = 0.0F,
            .high = 1.17549435e-38F,
        },
        {
            .dtype = kFloat8E4M3fn,
            .label = "fp8e4m3 symmetric max",
            .low = -448.0F,
            .high = 448.0F,
        },
        {
            .dtype = kFloat8E4M3fn,
            .label = "fp8e4m3 positive max",
            .low = 0.0F,
            .high = 448.0F,
        },
        {
            .dtype = kFloat8E4M3fn,
            .label = "fp8e4m3 negative max",
            .low = -448.0F,
            .high = 0.0F,
        },
        {
            .dtype = kFloat8E4M3fn,
            .label = "fp8e4m3 subnormal crossing",
            .low = -0.00390625F,
            .high = 0.00390625F,
        },
        {
            .dtype = kFloat8E5M2,
            .label = "fp8e5m2 symmetric max",
            .low = -57344.0F,
            .high = 57344.0F,
        },
        {
            .dtype = kFloat8E5M2,
            .label = "fp8e5m2 positive max",
            .low = 0.0F,
            .high = 57344.0F,
        },
        {
            .dtype = kFloat8E5M2,
            .label = "fp8e5m2 negative max",
            .low = -57344.0F,
            .high = 0.0F,
        },
        {
            .dtype = kFloat8E5M2,
            .label = "fp8e5m2 subnormal crossing",
            .low = -0.00390625F,
            .high = 0.00390625F,
        },
    },
};

/// @brief Extreme bounds for full-precision sampling parity.
inline constexpr std::array<UniformDtypeCase, 4> kExtremeFloatRanges{
    {
        {
            .dtype = kFloat32,
            .label = "f32 unit",
            .low = 0.0F,
            .high = 1.0F,
        },
        {
            .dtype = kFloat32,
            .label = "f32 symmetric 448",
            .low = -448.0F,
            .high = 448.0F,
        },
        {
            .dtype = kFloat64,
            .label = "f64 unit",
            .low = 0.0F,
            .high = 1.0F,
        },
        {
            .dtype = kFloat64,
            .label = "f64 symmetric 448",
            .low = -448.0F,
            .high = 448.0F,
        },
    },
};

/// @brief Looks up the canonical range case for one supported dtype.
inline const UniformDtypeCase &uniformCaseFor(DType_ dtype) {
  for (const UniformDtypeCase &entry : kUniformDtypes) {
    if (dtype_equal(entry.dtype, dtype)) {
      return entry;
    }
  }
  return kUniformDtypes[0];
}

/// @brief Owns a Tensor returned by view construction or transpose/permute.
class ScopedTensor {
public:
  ScopedTensor() = default;

  explicit ScopedTensor(Tensor ten) : ten_{ten} {}

  ~ScopedTensor() { reset(); }

  ScopedTensor(const ScopedTensor &) = delete;
  ScopedTensor &operator=(const ScopedTensor &) = delete;

  ScopedTensor(ScopedTensor &&other) noexcept : ten_{other.ten_} {
    other.ten_ = Tensor{};
  }

  ScopedTensor &operator=(ScopedTensor &&other) noexcept {
    if (this != &other) {
      reset();
      ten_ = other.ten_;
      other.ten_ = Tensor{};
    }
    return *this;
  }

  /// @brief Mutable view pointer for the operation under test.
  [[nodiscard]] Tensor *get() noexcept { return &ten_; }
  /// @brief Const view pointer for metadata assertions.
  [[nodiscard]] const Tensor *get() const noexcept { return &ten_; }
  /// @brief Mutable view reference for direct field access.
  [[nodiscard]] Tensor &ref() noexcept { return ten_; }

private:
  /// @brief Releases the view storage before clearing its slot.
  void reset() noexcept {
    if (ten_.storage != nullptr) {
      (void)collect(&ten_);
    }
    ten_ = Tensor{};
  }

  Tensor ten_{};
};

/// @brief Deterministic byte pattern used to detect stray writes.
inline std::vector<unsigned char> makePatternBytes(size_t bytes,
                                                   unsigned char salt = 0x5AU) {
  std::vector<unsigned char> out(bytes);
  for (size_t i = 0; i < bytes; ++i) {
    out[i] = static_cast<unsigned char>(
        (static_cast<size_t>(salt) + (i * size_t{73})) & size_t{0xFF});
  }
  return out;
}

/**
 * @brief Build a view over contiguous backing storage with an explicit layout.
 *
 * @details
 * The view retains the backing storage through create_view(). Callers keep the
 * backing TensorCXX alive while the returned ScopedTensor exists.
 */
inline ScopedTensor makeViewOver(Tensor *base, const std::vector<size_t> &shape,
                                 const std::vector<size_t> &strides,
                                 size_t offset, novaStatus_t *st) {
  shape_t linear = {};
  linear[0] = base->size;
  Tensor view = create_view(base, linear, 1, st);
  if (st->err != novaSuccess) {
    return ScopedTensor(view);
  }
  view.ndims = shape.size();
  size_t elements = 1;
  for (size_t dim = 0; dim < shape.size(); ++dim) {
    view.shape[dim] = shape[dim];
    view.strides[dim] = strides[dim];
    elements *= shape[dim];
  }
  for (size_t dim = shape.size(); dim < NOVA_MAX_DIMS; ++dim) {
    view.shape[dim] = 0;
    view.strides[dim] = 0;
  }
  view.size = elements;
  view.logical_size = elements * dtype_packing_factor(view.dtype);
  view.offset = offset;
  st->err = novaSuccess;
  st->message = nova_get_error_msg(novaSuccess, nullptr);
  return ScopedTensor(view);
}

/// @brief Decode a logical row-major index to a byte offset in the view.
/// @brief Decode a row-major logical index to a byte offset in a layout.
inline size_t logicalByteOffset(const shape_t shape, const strides_t strides,
                                size_t ndims, size_t index) {
  size_t rem = index;
  size_t offset = 0;
  for (size_t dim = ndims; dim-- > 0;) {
    const size_t extent = shape[dim];
    offset += (rem % extent) * strides[dim];
    rem /= extent;
  }
  return offset;
}

/// @brief Decode a logical index with the tensor's own shape and strides.
inline size_t logicalByteOffset(const Tensor &ten, size_t index) {
  return logicalByteOffset(ten.shape, ten.strides, ten.ndims, index);
}

/// @brief Build one generator handle and assert initialization succeeds.
inline Generator_ makeGenerator(RngEngine engine, Device_ device,
                                uint64_t seed = kUniformSeed,
                                uint64_t subsequence = kUniformSubsequence) {
  Generator_ gen{};
  const novaStatus_t st =
      generator_init(&gen, engine, device, seed, subsequence);
  EXPECT_EQ(st.err, novaSuccess)
      << "generator_init: " << tests::common::messageOf(st);
  return gen;
}

/// @brief Clone a generator handle and assert the copy succeeds.
inline Generator_ cloneGenerator(const Generator_ &gen) {
  Generator_ copy{};
  const novaStatus_t st = generator_clone(&gen, &copy);
  EXPECT_EQ(st.err, novaSuccess)
      << "generator_clone: " << tests::common::messageOf(st);
  return copy;
}

/// @brief Compare active stream state fields, ignoring the placement device.
inline void expectGeneratorCoreEqual(const Generator_ &actual,
                                     const Generator_ &expected,
                                     std::string_view ctx) {
  EXPECT_EQ(actual.seed, expected.seed) << ctx;
  EXPECT_EQ(actual.subsequence, expected.subsequence) << ctx;
  EXPECT_EQ(actual.offset, expected.offset) << ctx;
  EXPECT_EQ(actual.engine, expected.engine) << ctx;
  EXPECT_EQ(actual.lane_count, expected.lane_count) << ctx;
  const size_t activeLanes = actual.lane_count < expected.lane_count
                                 ? static_cast<size_t>(actual.lane_count)
                                 : static_cast<size_t>(expected.lane_count);
  for (size_t i = 0; i < activeLanes; ++i) {
    EXPECT_EQ(actual.lane_cache[i], expected.lane_cache[i])
        << ctx << " lane_cache[" << i << "]";
  }
  if (actual.engine != expected.engine) {
    ADD_FAILURE() << ctx << " engine mismatch";
    return;
  }
  if (actual.engine == Philox4x32) {
    for (size_t i = 0; i < 4U; ++i) {
      EXPECT_EQ(actual.state.philox.ctr[i], expected.state.philox.ctr[i])
          << ctx << " ctr[" << i << "]";
    }
    for (size_t i = 0; i < 2U; ++i) {
      EXPECT_EQ(actual.state.philox.key[i], expected.state.philox.key[i])
          << ctx << " key[" << i << "]";
    }
  } else {
    for (size_t i = 0; i < 4U; ++i) {
      EXPECT_EQ(actual.state.xoshiro.s[i], expected.state.xoshiro.s[i])
          << ctx << " xoshiro[" << i << "]";
    }
  }
}

/// @brief Also compare inactive cache slots for identical operation history.
inline void expectGeneratorExactEqual(const Generator_ &actual,
                                      const Generator_ &expected,
                                      std::string_view ctx) {
  expectGeneratorCoreEqual(actual, expected, ctx);
  for (size_t i = 0; i < static_cast<size_t>(RAND_LANE_CACHE_CAP); ++i) {
    EXPECT_EQ(actual.lane_cache[i], expected.lane_cache[i])
        << ctx << " full lane_cache[" << i << "]";
  }
}

/// @brief Decode a stored sample to double for interval checks.
inline double decodeUniformValue(DType_ dtype, const unsigned char *bytes) {
  switch (dtype.tag) {
  case Float32: {
    float value = 0.0F;
    std::memcpy(&value, bytes, sizeof value);
    return static_cast<double>(value);
  }
  case Float64: {
    double value = 0.0;
    std::memcpy(&value, bytes, sizeof value);
    return value;
  }
  case Float16: {
    uint16_t bits = 0;
    std::memcpy(&bits, bytes, sizeof bits);
    return static_cast<double>(uniform_fp16_value(bits));
  }
  case BFloat16: {
    uint16_t bits = 0;
    std::memcpy(&bits, bytes, sizeof bits);
    return static_cast<double>(uniform_bf16_value(bits));
  }
  case Float8E4M3fn:
    return static_cast<double>(
        uniform_fp8e4m3_value(static_cast<uint16_t>(bytes[0])));
  case Float8E5M2:
    return static_cast<double>(
        uniform_fp8e5m2_value(static_cast<uint16_t>(bytes[0])));
  default:
    return 0.0;
  }
}

/// @brief Check a stored sample is finite and inside [@p low, @p high).
inline void expectUniformValueInRange(DType_ dtype, float low, float high,
                                      const unsigned char *bytes,
                                      std::string_view ctx) {
  const double value = decodeUniformValue(dtype, bytes);
  const double lo = static_cast<double>(low);
  const double hi = static_cast<double>(high);
  EXPECT_TRUE(std::isfinite(value)) << ctx;
  EXPECT_GE(value, lo) << ctx;
  EXPECT_LT(value, hi) << ctx;
}

} // namespace tests::rand

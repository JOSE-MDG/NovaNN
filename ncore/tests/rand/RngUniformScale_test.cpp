/**
 * @file RngUniformScale_test.cpp
 * @brief Canonical mapping of raw 32-bit and 64-bit lanes into (0, 1).
 */

#include <gtest/gtest.h>

#include <array>
#include <cstdint>

#include <ncore/headeronly/rand/uniform_math.h>

namespace {

/// @brief Scale of the 24-bit float32 unit interval.
constexpr float kInv24 = 0x1p-24f;
/// @brief Scale of the 53-bit float64 unit interval.
constexpr double kInv53 = 0x1p-53;

} // namespace

/// @brief Mapped float and double samples stay strictly inside the open unit interval.
TEST(RngUniformScale, StaysInOpenUnitInterval) {
  constexpr std::array<uint32_t, 7> kF32Corners{
      0U, 1U, 0x7FFFFFFFU, 0x80000000U, 0xFFFFFF80U, 0xFFFFFFFEU, 0xFFFFFFFFU,
  };
  for (const uint32_t raw : kF32Corners) {
    const float u = uniform_unit_f32(raw);
    EXPECT_GT(u, 0.0F) << raw;
    EXPECT_LT(u, 1.0F) << raw;
    EXPECT_GE(u, kInv24) << raw;
    EXPECT_LE(u, 1.0F - kInv24) << raw;
  }
  for (uint64_t raw = 0; raw <= 0xFFFFFFFFULL; raw += 4099U) {
    const float u = uniform_unit_f32(static_cast<uint32_t>(raw));
    EXPECT_GT(u, 0.0F);
    EXPECT_LT(u, 1.0F);
  }

  constexpr std::array<uint64_t, 7> kF64Corners{
      0ULL,
      1ULL,
      0x7FFFFFFFFFFFFFFFULL,
      0x8000000000000000ULL,
      0xFFFFFFFFFFFFF800ULL,
      0xFFFFFFFFFFFFFFFEULL,
      0xFFFFFFFFFFFFFFFFULL,
  };
  for (const uint64_t raw : kF64Corners) {
    const double u = uniform_unit_f64(raw);
    EXPECT_GT(u, 0.0) << raw;
    EXPECT_LT(u, 1.0) << raw;
    EXPECT_GE(u, kInv53) << raw;
    EXPECT_LE(u, 1.0 - kInv53) << raw;
  }
  for (uint64_t index = 0; index < 250000U; ++index) {
    const uint64_t raw = index * 0x9E3779B97F4A7C15ULL;
    const double u = uniform_unit_f64(raw);
    EXPECT_GT(u, 0.0);
    EXPECT_LT(u, 1.0);
    EXPECT_GE(u, kInv53);
    EXPECT_LE(u, 1.0 - kInv53);
  }
}

/// @brief Forced odd mantissas keep float and double samples away from zero.
TEST(RngUniformScale, AlwaysOddScaled) {
  for (uint64_t m = 0; m <= 0xFFFFFFULL; m += 1021U) {
    const uint32_t raw = static_cast<uint32_t>(m) << 8;
    const auto scaled = static_cast<long>(uniform_unit_f32(raw) / kInv24);
    EXPECT_EQ(scaled % 2, 1) << m;
    EXPECT_EQ(scaled, (static_cast<long>(m) | 1L)) << m;
  }
  for (uint64_t index = 0; index < 4096U; ++index) {
    const uint64_t m = (index * 0x9E3779B97F4A7C15ULL) >> 11;
    const uint64_t raw = m << 11;
    const auto scaled = static_cast<uint64_t>(uniform_unit_f64(raw) / kInv53);
    EXPECT_EQ(scaled % uint64_t{2}, uint64_t{1}) << m;
    EXPECT_EQ(scaled, m | uint64_t{1}) << m;
  }
}

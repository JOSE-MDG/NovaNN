/**
 * @file RngUniformScale_test.cpp
 * @brief Canonical mapping of raw 32-bit lanes into (0, 1) uniforms.
 */

#include <gtest/gtest.h>

#include <array>
#include <cstdint>

namespace {

constexpr float kInv24 = 0x1p-24f;

/// @brief Canonical uniform: 24 mantissa bits, odd-forced, inside (0, 1).
float uniformUnit(uint32_t raw) {
  return static_cast<float>((raw >> 8) | 1U) * kInv24;
}

} // namespace

TEST(RngUniformScale, StaysInOpenUnitInterval) {
  constexpr std::array<uint32_t, 7> kCorners{
      0U, 1U, 0x7FFFFFFFU, 0x80000000U, 0xFFFFFF80U, 0xFFFFFFFEU, 0xFFFFFFFFU,
  };
  for (const uint32_t raw : kCorners) {
    const float u = uniformUnit(raw);
    EXPECT_GT(u, 0.0F) << raw;
    EXPECT_LT(u, 1.0F) << raw;
    EXPECT_GE(u, kInv24) << raw;
    EXPECT_LE(u, 1.0F - kInv24) << raw;
  }
  for (uint64_t raw = 0; raw <= 0xFFFFFFFFULL; raw += 4099U) {
    const float u = uniformUnit(static_cast<uint32_t>(raw));
    EXPECT_GT(u, 0.0F);
    EXPECT_LT(u, 1.0F);
  }
}

TEST(RngUniformScale, AlwaysOddScaled) {
  for (uint64_t m = 0; m <= 0xFFFFFFULL; m += 1021U) {
    const uint32_t raw = static_cast<uint32_t>(m) << 8;
    const auto scaled = static_cast<long>(uniformUnit(raw) / kInv24);
    EXPECT_EQ(scaled % 2, 1) << m;
    EXPECT_EQ(scaled, (static_cast<long>(m) | 1L)) << m;
  }
}

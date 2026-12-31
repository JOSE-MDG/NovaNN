/**
 * @file RngXoshiroJump_test.cpp
 * @brief Arbitrary-distance jumps of the xoshiro256++ engine.
 */

#include <gtest/gtest.h>

#include <array>
#include <cstdint>

#include <ncore/core/status.h>
#include <ncore/rand/xoshiro256.h>

#include <tests/common/Status.hpp>
#include <tests/tensor/TensorUtils.hpp>

namespace {

using tests::common::expectError;
using tests::common::expectOk;
using tests::tensor::expectBytesDiffer;
using tests::tensor::expectBytesEqual;

constexpr uint64_t kSeed = 0x0E5577ULL;

/// Distances around the walk fast path boundary (1024) and beyond.
constexpr std::array<uint64_t, 12> kJumpSteps{
    1, 2, 3, 17, 255, 1023, 1024, 1025, 4095, 4096, 4097, 65536,
};

void expectJumpLandsWhereWalkingDoes(uint64_t seed, uint64_t steps) {
  XoshiroState walked{};
  XoshiroState jumped{};
  expectOk(xoshiro256_init(&walked, seed), "walked init");
  expectOk(xoshiro256_init(&jumped, seed), "jumped init");

  for (uint64_t i = 0; i < steps; ++i) {
    (void)xoshiro256_next(&walked);
  }
  expectOk(xoshiro256_jump_to(&jumped, steps), "jump");

  expectBytesEqual(walked.s, jumped.s, sizeof(walked.s),
                   "jump_to drifted from the sequential walk");
}

TEST(RngXoshiroJump, JumpToZeroLeavesTheStateIntact) {
  XoshiroState state{};
  XoshiroState reference{};
  expectOk(xoshiro256_init(&state, kSeed), "state init");
  expectOk(xoshiro256_init(&reference, kSeed), "reference init");

  expectOk(xoshiro256_jump_to(&state, 0), "zero jump");
  expectBytesEqual(reference.s, state.s, sizeof(reference.s),
                   "zero jump must not touch the state");
}

TEST(RngXoshiroJump, JumpToMatchesSequentialCallsAroundTheFastPath) {
  for (const uint64_t steps : kJumpSteps) {
    SCOPED_TRACE(::testing::Message() << "steps=" << steps);
    expectJumpLandsWhereWalkingDoes(kSeed, steps);
    expectJumpLandsWhereWalkingDoes(0, steps);
    expectJumpLandsWhereWalkingDoes(0xDEADBEEFCAFEBABEULL, steps);
  }
}

TEST(RngXoshiroJump, DeepJumpMatchesSequentialCalls) {
  expectJumpLandsWhereWalkingDoes(kSeed, 1ULL << 20);
}

TEST(RngXoshiroJump, ConsecutiveJumpsComposeIntoOneJump) {
  constexpr uint64_t kA = 0x0000000F00000001ULL;
  constexpr uint64_t kB = 0x0000001000000007ULL;

  XoshiroState composed{};
  XoshiroState single{};
  expectOk(xoshiro256_init(&composed, kSeed), "composed init");
  expectOk(xoshiro256_init(&single, kSeed), "single init");

  expectOk(xoshiro256_jump_to(&composed, kA), "jump a");
  expectOk(xoshiro256_jump_to(&composed, kB), "jump b");
  expectOk(xoshiro256_jump_to(&single, kA + kB), "jump a+b");

  expectBytesEqual(single.s, composed.s, sizeof(single.s),
                   "jump(a) then jump(b) must land at jump(a + b)");
}

TEST(RngXoshiroJump, JumpOrderDoesNotMatterAroundTheFastPath) {
  constexpr uint64_t kSmall = 3;
  constexpr uint64_t kLarge = 4096;

  XoshiroState smallFirst{};
  XoshiroState largeFirst{};
  XoshiroState single{};
  expectOk(xoshiro256_init(&smallFirst, kSeed), "smallFirst init");
  expectOk(xoshiro256_init(&largeFirst, kSeed), "largeFirst init");
  expectOk(xoshiro256_init(&single, kSeed), "single init");

  expectOk(xoshiro256_jump_to(&smallFirst, kSmall), "smallFirst small");
  expectOk(xoshiro256_jump_to(&smallFirst, kLarge), "smallFirst large");
  expectOk(xoshiro256_jump_to(&largeFirst, kLarge), "largeFirst large");
  expectOk(xoshiro256_jump_to(&largeFirst, kSmall), "largeFirst small");
  expectOk(xoshiro256_jump_to(&single, kSmall + kLarge), "single sum");

  expectBytesEqual(single.s, smallFirst.s, sizeof(single.s),
                   "small-first order diverged");
  expectBytesEqual(single.s, largeFirst.s, sizeof(single.s),
                   "large-first order diverged");
}

TEST(RngXoshiroJump, SameSeedReproducesTheJumpedState) {
  XoshiroState first{};
  XoshiroState second{};
  XoshiroState other{};
  expectOk(xoshiro256_init(&first, kSeed), "first init");
  expectOk(xoshiro256_init(&second, kSeed), "second init");
  expectOk(xoshiro256_init(&other, kSeed + 1), "other init");

  expectOk(xoshiro256_jump_to(&first, 1ULL << 40), "first jump");
  expectOk(xoshiro256_jump_to(&second, 1ULL << 40), "second jump");
  expectOk(xoshiro256_jump_to(&other, 1ULL << 40), "other jump");

  expectBytesEqual(first.s, second.s, sizeof(first.s),
                   "same seed must reproduce the jumped state");
  expectBytesDiffer(first.s, other.s, sizeof(first.s),
                    "different seed must land elsewhere");
}

TEST(RngXoshiroJump, JumpToRejectsNullState) {
  expectError(xoshiro256_jump_to(nullptr, 1), novaInvalidPointer, "null state");
}

} // namespace

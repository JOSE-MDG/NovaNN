/**
 * @file StatusHelpers_test.cpp
 * @brief Inline status constructors preserve codes and message resolution.
 */

#include <gtest/gtest.h>

#include <ncore/core/status.h>

namespace {

/// @brief Error code outside the dispatch table.
constexpr novaError_t kUnknownCode = static_cast<novaError_t>(NUM_ERRORS);

} // namespace

TEST(StatusHelpers, OkUsesTableSuccessMessage) {
  const novaStatus_t st = ok();
  EXPECT_EQ(st.err, novaSuccess);
  EXPECT_STREQ(st.message, "Success\n");
}

TEST(StatusHelpers, ErrorPrefersCustomMessage) {
  const novaStatus_t st = error(novaInvalidValue, "custom message");
  EXPECT_EQ(st.err, novaInvalidValue);
  EXPECT_STREQ(st.message, "custom message");
}

TEST(StatusHelpers, ErrorUsesTableMessageWhenMsgIsNull) {
  const novaStatus_t st = error(novaOutOfMemory, nullptr);
  EXPECT_EQ(st.err, novaOutOfMemory);
  EXPECT_STREQ(st.message,
               "Out of memory: allocation request could not be satisfied\n");
}

TEST(StatusHelpers, ErrorUnknownCodeUsesUnknownError) {
  const novaStatus_t st = error(kUnknownCode, nullptr);
  EXPECT_EQ(st.err, kUnknownCode);
  EXPECT_STREQ(st.message, "Unknown error");
}

TEST(StatusHelpers, ErrorPreservesEmptyCustomMessage) {
  const novaStatus_t st = error(novaInvalidValue, "");
  EXPECT_EQ(st.err, novaInvalidValue);
  EXPECT_STREQ(st.message, "");
}

TEST(StatusHelpers, ErrorKeepsCodeWithCustomSuccessMessage) {
  const novaStatus_t st = error(novaSuccess, "custom success");
  EXPECT_EQ(st.err, novaSuccess);
  EXPECT_STREQ(st.message, "custom success");
}

TEST(StatusHelpers, ErrorwfUsesTableBeforeFallback) {
  const novaStatus_t st = errorwf(novaInvalidValue, nullptr, "unused fallback");
  EXPECT_EQ(st.err, novaInvalidValue);
  EXPECT_STREQ(st.message,
               "One or more input values are invalid or out of range\n");
}

TEST(StatusHelpers, ErrorwfUsesFallbackForUnknownCode) {
  const novaStatus_t st = errorwf(kUnknownCode, nullptr, "known fallback");
  EXPECT_EQ(st.err, kUnknownCode);
  EXPECT_STREQ(st.message, "known fallback");
}

TEST(StatusHelpers, ErrorwfDefaultsToUnknownError) {
  const novaStatus_t st = errorwf(kUnknownCode, nullptr, nullptr);
  EXPECT_EQ(st.err, kUnknownCode);
  EXPECT_STREQ(st.message, "Unknown error");
}

TEST(StatusHelpers, ErrorwfPrefersCustomMessage) {
  const novaStatus_t st = errorwf(novaInvalidValue, "custom", "fallback");
  EXPECT_EQ(st.err, novaInvalidValue);
  EXPECT_STREQ(st.message, "custom");

  const novaStatus_t unknown = errorwf(kUnknownCode, "custom", "fallback");
  EXPECT_EQ(unknown.err, kUnknownCode);
  EXPECT_STREQ(unknown.message, "custom");
}

TEST(StatusHelpers, AllErrorCodesResolveTableMessages) {
  for (int i = 0; i < NUM_ERRORS; ++i) {
    const char *msg = nova_get_error_msg(static_cast<novaError_t>(i), nullptr);
    ASSERT_NE(msg, nullptr) << i;
    EXPECT_STRNE(msg, "Unknown error") << i;
    EXPECT_NE(msg[0], '\0') << i;
  }
}

/**
 * @file Status.hpp
 * @brief Shared gtest assertions over nova status codes.
 */

#pragma once

#include <gtest/gtest.h>

#include <string_view>

#include <ncore/core/status.h>

namespace tests::common {

/// @brief Returns the status message as a view, empty when it is null.
inline std::string_view messageOf(const novaStatus_t st) {
  return st.message != nullptr ? std::string_view{st.message}
                               : std::string_view{};
}

/// @brief Reports a failure unless @p st holds the success code.
inline void expectOk(const novaStatus_t st, std::string_view ctx) {
  EXPECT_EQ(st.err, novaSuccess) << ctx << messageOf(st);
}

/// @brief Non-fatal check of an error code.
inline void expectError(const novaStatus_t st, novaError_t expected,
                        std::string_view ctx) {
  EXPECT_EQ(st.err, expected) << ctx << messageOf(st);
}

/// @brief Non-fatal check of an error code and its non-null message.
inline void expectErrorWithMessage(const novaStatus_t st, novaError_t expected,
                                   std::string_view ctx) {
  expectError(st, expected, ctx);
  EXPECT_NE(st.message, nullptr) << ctx;
}

} // namespace tests::common

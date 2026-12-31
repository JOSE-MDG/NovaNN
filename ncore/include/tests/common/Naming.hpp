/**
 * @file Naming.hpp
 * @brief Label sanitization for gtest value-parameterized test names.
 */

#pragma once

#include <string>
#include <string_view>

namespace tests::common {

/// @brief Replaces the glyphs gtest rejects in a parameterized test name.
inline std::string sanitize(std::string_view label) {
  std::string out(label);
  for (char &c : out) {
    if (c == '-' || c == '>') {
      c = '_';
    }
  }
  return out;
}

} // namespace tests::common

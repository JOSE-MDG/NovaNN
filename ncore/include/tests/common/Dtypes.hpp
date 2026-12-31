/**
 * @file Dtypes.hpp
 * @brief Canonical dtype tables shared by the dtype and cast test suites.
 */

#pragma once

#include <array>
#include <cstddef>

#include <ncore/core/dtype.h>

namespace tests::common {

/// @brief All canonical dtypes in DTypeTag order.
inline constexpr std::array<DType_, NUM_DTYPES> kCanonicalDtypes{
    {
        kFloat32,     kFloat64,       kFloat16,      kBFloat16,   kFloat8E4M3fn,
        kFloat8E5M2,  kFloat8E8M0fnu, kFloat4E2M1fn, kSigned8,    kUnSigned8,
        kQSigned8,    kQUnSigned8,    kSigned16,     kUnSigned16, kQSigned16,
        kQUnSigned16, kSigned32,      kUnSigned32,   kQSigned32,  kQUnSigned32,
        kSigned64,    kUnSigned64,
    },
};

/// @brief The six quantized dtypes, which only combine with their own kind.
inline constexpr std::array<DType_, 6> kQuantizedDtypes{
    {
        kQSigned8,
        kQUnSigned8,
        kQSigned16,
        kQUnSigned16,
        kQSigned32,
        kQUnSigned32,
    },
};

/// @brief Documented storage byte width per dtype, in DTypeTag order.
inline constexpr std::array<size_t, NUM_DTYPES> kDocumentedDtypeSizes{
    {
        4, 8,       // Float32, Float64
        2, 2,       // Float16, BFloat16
        1, 1, 1, 1, // Float8E4M3fn, Float8E5M2, Float8E8M0fnu, Float4E2M1fn
        1, 1, 1, 1, // Signed8, UnSigned8, QSigned8, QUnSigned8
        2, 2, 2, 2, // Signed16, UnSigned16, QSigned16, QUnSigned16
        4, 4, 4, 4, // Signed32, UnSigned32, QSigned32, QUnSigned32
        8, 8,       // Signed64, UnSigned64
    },
};

} // namespace tests::common

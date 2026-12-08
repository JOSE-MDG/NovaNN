/**
 * @file dtype_tables.c
 * @brief Definitions of dtype classification and size lookup tables.
 *
 * @details
 * Global @c const lookup tables declared in @ref dtype_tables.h.
 * Each classification table is a @c NUM_DTYPES × 1 array of @c bool,
 * populated with C99 designated initializers listing every row
 * explicitly; unlisted indices default to @c false. All tables are
 * read-only after process startup and safe to access from any thread.
 *
 * @see dtype_tables.h  Public declarations.
 * @see dtype.c         Classification functions using these tables.
 * @see dtype.h         DType_ enumeration.
 */

#include <ncore/core/dtype.h>
#include <ncore/headeronly/macros.h>
#include <ncore/tables/dtype_tables.h>

#define INVALID NCORE_PROMOTE_INVALID

/**
 * @var dtype_promote_table
 * @brief Binary promotion result for each ordered pair of tags.
 *
 * The table is symmetric and carries the same tag on the diagonal.
 * Low-precision floats lift to BF16 when mixed with integers, and the
 * E8M0 row and column are invalid except for the diagonal because the
 * format carries block scales rather than element data.
 */
const DTypeTag dtype_promote_table[NUM_DTYPES][NUM_DTYPES] = {
    [Float32] = {Float32, Float64, Float32, Float32, Float32, Float32,
                 INVALID, Float32, Float32, Float32, INVALID, INVALID,
                 Float32, Float32, INVALID, INVALID, Float32, Float32,
                 INVALID, INVALID, Float32, Float32},
    [Float64] = {Float64, Float64, Float64, Float64, Float64, Float64,
                 INVALID, Float64, Float64, Float64, INVALID, INVALID,
                 Float64, Float64, INVALID, INVALID, Float64, Float64,
                 INVALID, INVALID, Float64, Float64},
    [Float16] = {Float32, Float64, Float16, Float32, Float32, Float32,
                 INVALID, Float32, Float16, Float16, INVALID, INVALID,
                 Float16, Float16, INVALID, INVALID, Float16, Float16,
                 INVALID, INVALID, Float16, Float16},
    [BFloat16] = {Float32,  Float64,  Float32,  BFloat16, BFloat16, BFloat16,
                  INVALID,  BFloat16, BFloat16, BFloat16, INVALID,  INVALID,
                  BFloat16, BFloat16, INVALID,  INVALID,  BFloat16, BFloat16,
                  INVALID,  INVALID,  BFloat16, BFloat16},
    [Float8E4M3fn] = {Float32,  Float64,  Float32,      BFloat16, Float8E4M3fn,
                      BFloat16, INVALID,  Float8E4M3fn, BFloat16, BFloat16,
                      INVALID,  INVALID,  BFloat16,     BFloat16, INVALID,
                      INVALID,  BFloat16, BFloat16,     INVALID,  INVALID,
                      BFloat16, BFloat16},
    [Float8E5M2] = {Float32,    Float64,  Float32,  BFloat16, BFloat16,
                    Float8E5M2, INVALID,  BFloat16, BFloat16, BFloat16,
                    INVALID,    INVALID,  BFloat16, BFloat16, INVALID,
                    INVALID,    BFloat16, BFloat16, INVALID,  INVALID,
                    BFloat16,   BFloat16},
    [Float8E8M0fnu] = {INVALID, INVALID,       INVALID, INVALID, INVALID,
                       INVALID, Float8E8M0fnu, INVALID, INVALID, INVALID,
                       INVALID, INVALID,       INVALID, INVALID, INVALID,
                       INVALID, INVALID,       INVALID, INVALID, INVALID,
                       INVALID, INVALID},
    [Float4E2M1fn] = {Float32,  Float64,  Float32,      BFloat16, Float8E4M3fn,
                      BFloat16, INVALID,  Float4E2M1fn, BFloat16, BFloat16,
                      INVALID,  INVALID,  BFloat16,     BFloat16, INVALID,
                      INVALID,  BFloat16, BFloat16,     INVALID,  INVALID,
                      BFloat16, BFloat16},
    [Signed8] = {Float32,  Float64,  Float16,  BFloat16, BFloat16, BFloat16,
                 INVALID,  BFloat16, Signed8,  Signed16, INVALID,  INVALID,
                 Signed16, Signed32, INVALID,  INVALID,  Signed32, Signed64,
                 INVALID,  INVALID,  Signed64, INVALID},
    [UnSigned8] = {Float32,  Float64,   Float16,    BFloat16,   BFloat16,
                   BFloat16, INVALID,   BFloat16,   Signed16,   UnSigned8,
                   INVALID,  INVALID,   Signed16,   UnSigned16, INVALID,
                   INVALID,  Signed32,  UnSigned32, INVALID,    INVALID,
                   Signed64, UnSigned64},
    [QSigned8] = {INVALID, INVALID, INVALID, INVALID, INVALID,  INVALID,
                  INVALID, INVALID, INVALID, INVALID, QSigned8, INVALID,
                  INVALID, INVALID, INVALID, INVALID, INVALID,  INVALID,
                  INVALID, INVALID, INVALID, INVALID},
    [QUnSigned8] = {INVALID, INVALID, INVALID, INVALID, INVALID, INVALID,
                    INVALID, INVALID, INVALID, INVALID, INVALID, QUnSigned8,
                    INVALID, INVALID, INVALID, INVALID, INVALID, INVALID,
                    INVALID, INVALID, INVALID, INVALID},
    [Signed16] = {Float32,  Float64,  Float16,  BFloat16, BFloat16, BFloat16,
                  INVALID,  BFloat16, Signed16, Signed16, INVALID,  INVALID,
                  Signed16, Signed32, INVALID,  INVALID,  Signed32, Signed64,
                  INVALID,  INVALID,  Signed64, INVALID},
    [UnSigned16] = {Float32,  Float64,   Float16,    BFloat16,   BFloat16,
                    BFloat16, INVALID,   BFloat16,   Signed32,   UnSigned16,
                    INVALID,  INVALID,   Signed32,   UnSigned16, INVALID,
                    INVALID,  Signed32,  UnSigned32, INVALID,    INVALID,
                    Signed64, UnSigned64},
    [QSigned16] = {INVALID, INVALID, INVALID,   INVALID, INVALID, INVALID,
                   INVALID, INVALID, INVALID,   INVALID, INVALID, INVALID,
                   INVALID, INVALID, QSigned16, INVALID, INVALID, INVALID,
                   INVALID, INVALID, INVALID,   INVALID},
    [QUnSigned16] = {INVALID, INVALID, INVALID, INVALID,     INVALID, INVALID,
                     INVALID, INVALID, INVALID, INVALID,     INVALID, INVALID,
                     INVALID, INVALID, INVALID, QUnSigned16, INVALID, INVALID,
                     INVALID, INVALID, INVALID, INVALID},
    [Signed32] = {Float32,  Float64,  Float16,  BFloat16, BFloat16, BFloat16,
                  INVALID,  BFloat16, Signed32, Signed32, INVALID,  INVALID,
                  Signed32, Signed32, INVALID,  INVALID,  Signed32, Signed64,
                  INVALID,  INVALID,  Signed64, INVALID},
    [UnSigned32] = {Float32,  Float64,   Float16,    BFloat16,   BFloat16,
                    BFloat16, INVALID,   BFloat16,   Signed64,   UnSigned32,
                    INVALID,  INVALID,   Signed64,   UnSigned32, INVALID,
                    INVALID,  Signed64,  UnSigned32, INVALID,    INVALID,
                    Signed64, UnSigned64},
    [QSigned32] = {INVALID,   INVALID, INVALID, INVALID, INVALID, INVALID,
                   INVALID,   INVALID, INVALID, INVALID, INVALID, INVALID,
                   INVALID,   INVALID, INVALID, INVALID, INVALID, INVALID,
                   QSigned32, INVALID, INVALID, INVALID},
    [QUnSigned32] = {INVALID, INVALID,     INVALID, INVALID, INVALID, INVALID,
                     INVALID, INVALID,     INVALID, INVALID, INVALID, INVALID,
                     INVALID, INVALID,     INVALID, INVALID, INVALID, INVALID,
                     INVALID, QUnSigned32, INVALID, INVALID},
    [Signed64] = {Float32,  Float64,  Float16,  BFloat16, BFloat16, BFloat16,
                  INVALID,  BFloat16, Signed64, Signed64, INVALID,  INVALID,
                  Signed64, Signed64, INVALID,  INVALID,  Signed64, Signed64,
                  INVALID,  INVALID,  Signed64, INVALID},
    [UnSigned64] = {Float32,  Float64,   Float16,    BFloat16,   BFloat16,
                    BFloat16, INVALID,   BFloat16,   INVALID,    UnSigned64,
                    INVALID,  INVALID,   INVALID,    UnSigned64, INVALID,
                    INVALID,  INVALID,   UnSigned64, INVALID,    INVALID,
                    INVALID,  UnSigned64},
};

#undef INVALID

/**
 * @var floating
 * @brief Boolean mask for floating-point dtypes.
 *
 * @details
 * @c floating[dtype][0] answers a format question: "is the stored pattern a
 * floating-point encoding?"  It is @c true for @c Float32, @c Float64,
 * @c Float16, @c BFloat16, @c Float8E4M3fn, @c Float8E5M2,
 * @c Float4E2M1fn, and the E8M0 scale factor @c Float8E8M0fnu, whose
 * exponent-only layout is itself a floating-point format. Any other
 * entries are @c false. Scale-only status (no element arithmetic)
 * is a role property tracked by @c NUM_SCALES, not by this table. Used by
 * @ref is_floating() in @ref dtype.c.
 */
const bool floating[NUM_DTYPES][1] = {
    [Float32] = {true},       [Float64] = {true},      [Float16] = {true},
    [BFloat16] = {true},      [Float8E4M3fn] = {true}, [Float8E5M2] = {true},
    [Float4E2M1fn] = {true},  [Signed8] = {false},     [UnSigned8] = {false},
    [Float8E8M0fnu] = {true}, [QSigned8] = {false},    [QUnSigned8] = {false},
    [Signed16] = {false},     [UnSigned16] = {false},  [QSigned16] = {false},
    [QUnSigned16] = {false},  [Signed32] = {false},    [UnSigned32] = {false},
    [QSigned32] = {false},    [QUnSigned32] = {false}, [Signed64] = {false},
    [UnSigned64] = {false},
};

/**
 * @var integer
 * @brief Boolean mask for all non-quantized integer dtypes (signed
 *        and unsigned).
 *
 * @details
 * @c integer[dtype][0] is @c true for @c Signed8, @c UnSigned8,
 * @c Signed16, @c UnSigned16, @c Signed32, @c UnSigned32,
 * @c Signed64, @c UnSigned64.  Quantized dtypes (@c QSigned8,
 * @c QUnSigned8, ...) are @c false: they are backed by integer
 * storage but represent quantized floating-point ranges and are
 * classified via @ref quantized_signed_integer and
 * @ref quantized_unsigned_integer instead.  All float types are
 * @c false.  Used by @ref is_integer() in @ref dtype.c.
 */
const bool integer[NUM_DTYPES][1] = {
    [Float32] = {false},      [Float64] = {false},       [Float16] = {false},
    [BFloat16] = {false},     [Float8E4M3fn] = {false},  [Float8E5M2] = {false},
    [Float4E2M1fn] = {false}, [Float8E8M0fnu] = {false}, [Signed8] = {true},
    [UnSigned8] = {true},     [QSigned8] = {false},      [QUnSigned8] = {false},
    [Signed16] = {true},      [UnSigned16] = {true},     [QSigned16] = {false},
    [QUnSigned16] = {false},  [Signed32] = {true},       [UnSigned32] = {true},
    [QSigned32] = {false},    [QUnSigned32] = {false},   [Signed64] = {true},
    [UnSigned64] = {true},
};

/**
 * @var signed_integer
 * @brief Boolean mask for non-quantized signed integer dtypes.
 *
 * @details
 * @c signed_integer[dtype][0] is @c true for @c Signed8, @c Signed16,
 * @c Signed32, and @c Signed64.  Quantized dtypes (@c QSigned8,
 * @c QSigned16, @c QSigned32) are @c false: although they are backed
 * by signed storage types, they represent quantized floating-point
 * ranges and are classified via @ref quantized_signed_integer.
 * Used by @ref is_signed_integer() in @ref dtype.c.
 */
const bool signed_integer[NUM_DTYPES][1] = {
    [Float32] = {false},      [Float64] = {false},
    [Float16] = {false},      [BFloat16] = {false},
    [Float8E4M3fn] = {false}, [Float8E5M2] = {false},
    [Float4E2M1fn] = {false}, [Float8E8M0fnu] = {false},
    [Signed8] = {true},       [UnSigned64] = {false},
    [UnSigned8] = {false},    [QSigned8] = {false},
    [QUnSigned8] = {false},   [Signed16] = {true},
    [UnSigned16] = {false},   [QSigned16] = {false},
    [QUnSigned16] = {false},  [Signed32] = {true},
    [UnSigned32] = {false},   [QSigned32] = {false},
    [QUnSigned32] = {false},  [Signed64] = {true},
};

/**
 * @var unsigned_integer
 * @brief Boolean mask for non-quantized unsigned integer dtypes.
 *
 * @details
 * @c unsigned_integer[dtype][0] is @c true for @c UnSigned8,
 * @c UnSigned16, @c UnSigned32, and @c UnSigned64.  Quantized
 * dtypes (@c QUnSigned8, @c QUnSigned16, @c QUnSigned32) are
 * @c false: although they are backed by unsigned storage types, they
 * represent quantized floating-point ranges and are classified via
 * @ref quantized_unsigned_integer.  Used by
 * @ref is_unsigned_integer() in @ref dtype.c.
 */
const bool unsigned_integer[NUM_DTYPES][1] = {
    [Float32] = {false},      [Float64] = {false},
    [Float16] = {false},      [BFloat16] = {false},
    [Float8E4M3fn] = {false}, [Float8E5M2] = {false},
    [Float4E2M1fn] = {false}, [Signed8] = {false},
    [UnSigned8] = {true},     [QSigned8] = {false},
    [QUnSigned8] = {false},   [Signed16] = {false},
    [UnSigned16] = {true},    [QSigned16] = {false},
    [QUnSigned16] = {false},  [Signed32] = {false},
    [UnSigned32] = {true},    [QSigned32] = {false},
    [QUnSigned32] = {false},  [Signed64] = {false},
    [UnSigned64] = {true},    [Float8E8M0fnu] = {false},
};

/**
 * @var quantized_signed_integer
 * @brief Boolean mask for quantized signed integer dtypes.
 *
 * @details
 * @c quantized_signed_integer[dtype][0] is @c true for @c QSigned8,
 * @c QSigned16, and @c QSigned32.  Used by
 * @ref is_quantized_signed_integer() in @ref dtype.c.
 */
const bool quantized_signed_integer[NUM_DTYPES][1] = {
    [Float32] = {false},      [Float64] = {false},
    [Float16] = {false},      [BFloat16] = {false},
    [Float8E4M3fn] = {false}, [Float8E5M2] = {false},
    [Float4E2M1fn] = {false}, [Signed8] = {false},
    [UnSigned8] = {false},    [QSigned8] = {true},
    [QUnSigned8] = {false},   [Signed16] = {false},
    [UnSigned16] = {false},   [QSigned16] = {true},
    [QUnSigned16] = {false},  [Signed32] = {false},
    [UnSigned32] = {false},   [QSigned32] = {true},
    [QUnSigned32] = {false},  [Signed64] = {false},
    [UnSigned64] = {false},   [Float8E8M0fnu] = {false},
};

/**
 * @var quantized_unsigned_integer
 * @brief Boolean mask for quantized unsigned integer dtypes.
 *
 * @details
 * @c quantized_unsigned_integer[dtype][0] is @c true for
 * @c QUnSigned8, @c QUnSigned16, and @c QUnSigned32.  Used by
 * @ref is_quantized_unsigned_integer() in @ref dtype.c.
 */
const bool quantized_unsigned_integer[NUM_DTYPES][1] = {
    [Float32] = {false},       [Float64] = {false},      [Float16] = {false},
    [BFloat16] = {false},      [Float8E4M3fn] = {false}, [Float8E5M2] = {false},
    [Float4E2M1fn] = {false},  [Signed8] = {false},      [UnSigned8] = {false},
    [QSigned8] = {false},      [QUnSigned8] = {true},    [Signed16] = {false},
    [UnSigned16] = {false},    [QSigned16] = {false},    [QUnSigned16] = {true},
    [Signed32] = {false},      [UnSigned32] = {false},   [QSigned32] = {false},
    [QUnSigned32] = {true},    [Signed64] = {false},     [UnSigned64] = {false},
    [Float8E8M0fnu] = {false},
};

/**
 * @var quantizable_dtype
 * @brief Boolean mask for dtypes that can be quantized.
 *
 * @details
 * @c quantizable_dtype[dtype][0] is @c true for @c Float4E2M1fn,
 * @c QSigned8, @c QUnSigned8, @c QSigned16, @c QUnSigned16,
 * @c QSigned32, and @c QUnSigned32.  Used by
 * @ref is_quantizable_dtype() in @ref dtype.c.
 */
const bool quantizable_dtype[NUM_DTYPES][1] = {
    [Float32] = {false},       [Float64] = {false},      [Float16] = {false},
    [BFloat16] = {false},      [Float8E4M3fn] = {false}, [Float8E5M2] = {false},
    [Float4E2M1fn] = {true},   [Signed8] = {false},      [UnSigned8] = {false},
    [QSigned8] = {true},       [QUnSigned8] = {true},    [Signed16] = {false},
    [UnSigned16] = {false},    [QSigned16] = {true},     [QUnSigned16] = {true},
    [Signed32] = {false},      [UnSigned32] = {false},   [QSigned32] = {true},
    [QUnSigned32] = {true},    [Signed64] = {false},     [UnSigned64] = {false},
    [Float8E8M0fnu] = {false},
};

/**
 * @var lookup_dtype_sizes
 * @brief Byte-width of each @ref DType_, indexed by the enum value.
 *
 * @details
 * @c lookup_dtype_sizes[dtype] returns @c sizeof the corresponding
 * C type for that dtype.  Used by @ref dtype_size() in @ref dtype.c.
 */
const size_t lookup_dtype_sizes[NUM_DTYPES] = {
    [Float32] = sizeof(float32),
    [Float64] = sizeof(float64),
    [Float16] = sizeof(float16),
    [BFloat16] = sizeof(bfloat16),
    [Float8E4M3fn] = sizeof(float8_e4m3fn),
    [Float8E5M2] = sizeof(float8_e5m2),
    [Float8E8M0fnu] = sizeof(float8_e8m0fnu),
    [Float4E2M1fn] = sizeof(float4_e2m1fn_x2),
    [Signed8] = sizeof(int8),
    [UnSigned8] = sizeof(uint8),
    [QSigned8] = sizeof(qint8),
    [QUnSigned8] = sizeof(quint8),
    [Signed16] = sizeof(int16),
    [UnSigned16] = sizeof(uint16),
    [QSigned16] = sizeof(qint16),
    [QUnSigned16] = sizeof(quint16),
    [Signed32] = sizeof(int32),
    [UnSigned32] = sizeof(uint32),
    [QSigned32] = sizeof(qint32),
    [QUnSigned32] = sizeof(quint32),
    [Signed64] = sizeof(int64),
    [UnSigned64] = sizeof(uint64),
};

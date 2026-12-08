/**
 * @file dtype.h
 * @brief Data-type aliases and classification for the NovaNN library.
 *
 * Public aliases use lowercase names (@c float32, @c int8, ...) and
 * map straight to standard C types. The OCP MX scale-factor type
 * @c float8_e8m0fnu is storage-only: it carries block-scale exponents and
 * defines no arithmetic semantics.
 */

#pragma once

#include <stddef.h>
#include <stdint.h>

#include <ncore/core/status.h>
#include <ncore/headeronly/macros.h>

#ifdef __cplusplus
extern "C" {
#endif

struct Tensor;                ///< Forward declaration of the Tensor struct.
typedef struct Tensor Tensor; ///< Type alias for the Tensor struct.

/// @brief 32-bit IEEE 754 single-precision float.
typedef float float32;

/// @brief 64-bit IEEE 754 double-precision float.
typedef double float64;

#ifdef _GNUC_CLANG_
/// @brief 16-bit IEEE 754 half-precision float (compiler extension).
typedef _Float16 float16;

/// @brief Brain Floating Point 16-bit (compiler extension).
typedef __bf16 bfloat16;
#else
/// @brief 16-bit IEEE 754 half-precision float (native implementation).
typedef unsigned short float16;

/// @brief Brain Floating Point 16-bit (native implementation).
typedef unsigned short bfloat16;
#endif

/// @brief Floating Point 8-bit (FP8 E4M3FN native implementation).
typedef uint8_t float8_e4m3fn;

/// @brief Floating Point 8-bit (FP8 E5M2 native implementation).
typedef uint8_t float8_e5m2;

/** @brief Floating Point 4-bit (FP4 E2M1FN packed-pair native
 * implementation). */
typedef uint8_t float4_e2m1fn_x2;

/** @brief Scale factor 8-bit (FP8 E8M0, OCP MX, unsigned exponent-only
 * representation). */
typedef uint8_t float8_e8m0fnu;

/// @brief Signed 8-bit two's-complement integer.
typedef int8_t int8;

/// @brief Unsigned 8-bit integer.
typedef uint8_t uint8;

/// @brief Quantized signed 8-bit integer (int8 storage).
typedef int8_t qint8;

/// @brief Quantized unsigned 8-bit integer (uint8 storage).
typedef uint8_t quint8;

/// @brief Signed 16-bit two's-complement integer.
typedef int16_t int16;

/// @brief Unsigned 16-bit integer.
typedef uint16_t uint16;

/// @brief Quantized signed 16-bit integer (int16 storage).
typedef int16_t qint16;

/// @brief Quantized unsigned 16-bit integer (uint16 storage).
typedef uint16_t quint16;

/// @brief Signed 32-bit two's-complement integer.
typedef int32_t int32;

/// @brief Unsigned 32-bit integer.
typedef uint32_t uint32;

/// @brief Quantized Signed 32-bit two's-complement integer (int32 storage).
typedef int32_t qint32;

/// @brief Quantized unsigned 32-bit integer (uint32 storage).
typedef uint32_t quint32;

/// @brief Signed 64-bit two's-complement integer.
typedef int64_t int64;

/// @brief Unsigned 64-bit integer.
typedef uint64_t uint64;

/**
 * @brief Cast function pointer type.
 * @param[in]  src Source tensor (read-only)
 * @param[out] dst Destination tensor (write-only, must be same size as src)
 */
typedef void (*CastFn)(const Tensor *restrict, Tensor *restrict,
                       novaStatus_t *status);

/**
 * @enum DTypeTag
 * @brief Runtime data-type tag, sequential from 0 so it indexes dispatch
 *        tables (@c cast_dispatch, @c lookup_dtype_sizes). Backed by
 *        @c uint8_t (C23).
 */
typedef enum DTypeTag : uint8_t {
  Float32,       ///< 32-bit floating point.
  Float64,       ///< 64-bit floating point (double precision).
  Float16,       ///< 16-bit floating point (half precision).
  BFloat16,      ///< Brain floating point (16-bit).
  Float8E4M3fn,  ///< 8-bit floating point E4M3fn
  Float8E5M2,    ///< 8-bit floating point E5M2
  Float8E8M0fnu, ///< 8-bit scale factor E8M0 (OCP MX).
  Float4E2M1fn,  ///< 4-bit packed-pair floating point E2M1
  Signed8,       ///< Signed 8-bit integer.
  UnSigned8,     ///< Unsigned 8-bit integer.
  QSigned8,      ///< Quantized signed 8-bit integer.
  QUnSigned8,    ///< Quantized unsigned 8-bit integer.
  Signed16,      ///< Signed 16-bit integer.
  UnSigned16,    ///< Unsigned 16-bit integer.
  QSigned16,     ///< Quantized signed 16-bit integer.
  QUnSigned16,   ///< Quantized unsigned 16-bit integer.
  Signed32,      ///< Signed 32-bit integer.
  UnSigned32,    ///< Unsigned 32-bit integer.
  QSigned32,     ///< Quantized signed 32-bit integer.
  QUnSigned32,   ///< Quantized unsigned 32-bit integer.
  Signed64,      ///< Signed 64-bit integer.
  UnSigned64,    ///< Unsigned 64-bit integer.
} DTypeTag;

/**
 * @struct DType_
 * @brief Data-type value: tag plus its display strings.
 *
 * The tag drives dispatch and classification. The strings are display
 * data only; a zero-initialized value has null strings, which the
 * accessors replace with the canonical ones for its tag.
 */
typedef struct DType_ {
  DTypeTag tag;     ///< Numeric identity used by lookup tables.
  const char *abbr; ///< Short name, for example @c bf16.
  const char *repr; ///< Fully qualified name, for example @c nova.bfloat16.
} DType_;

/**
 * @def DTYPE_CONST_SPEC
 * @brief Linkage and constness for the canonical dtype constants.
 *
 * C++ needs @c constexpr so the constants can initialize @c constexpr
 * arrays; C uses internal-linkage @c static const to avoid warning
 * about unused header objects.
 */
#ifdef __cplusplus
#define DTYPE_CONST_SPEC inline constexpr
#else
#define DTYPE_CONST_SPEC [[maybe_unused]] static const
#endif

DTYPE_CONST_SPEC DType_ kFloat32 = {Float32, "f32", "nova.float32"};
DTYPE_CONST_SPEC DType_ kFloat64 = {Float64, "f64", "nova.float64"};
DTYPE_CONST_SPEC DType_ kFloat16 = {Float16, "f16", "nova.float16"};
DTYPE_CONST_SPEC DType_ kBFloat16 = {BFloat16, "bf16", "nova.bfloat16"};
DTYPE_CONST_SPEC DType_ kFloat8E4M3fn = {Float8E4M3fn, "f8e4m3fn",
                                         "nova.float8_e4m3fn"};
DTYPE_CONST_SPEC DType_ kFloat8E5M2 = {Float8E5M2, "f8e5m2",
                                       "nova.float8_e5m2"};
DTYPE_CONST_SPEC DType_ kFloat8E8M0fnu = {Float8E8M0fnu, "f8e8m0fnu",
                                          "nova.float8_e8m0fnu"};
DTYPE_CONST_SPEC DType_ kFloat4E2M1fn = {Float4E2M1fn, "f4e2m1fn",
                                         "nova.float4_e2m1fn"};
DTYPE_CONST_SPEC DType_ kSigned8 = {Signed8, "i8", "nova.int8"};
DTYPE_CONST_SPEC DType_ kUnSigned8 = {UnSigned8, "u8", "nova.uint8"};
DTYPE_CONST_SPEC DType_ kQSigned8 = {QSigned8, "qi8", "nova.qint8"};
DTYPE_CONST_SPEC DType_ kQUnSigned8 = {QUnSigned8, "qu8", "nova.quint8"};
DTYPE_CONST_SPEC DType_ kSigned16 = {Signed16, "i16", "nova.int16"};
DTYPE_CONST_SPEC DType_ kUnSigned16 = {UnSigned16, "u16", "nova.uint16"};
DTYPE_CONST_SPEC DType_ kQSigned16 = {QSigned16, "qi16", "nova.qint16"};
DTYPE_CONST_SPEC DType_ kQUnSigned16 = {QUnSigned16, "qu16", "nova.quint16"};
DTYPE_CONST_SPEC DType_ kSigned32 = {Signed32, "i32", "nova.int32"};
DTYPE_CONST_SPEC DType_ kUnSigned32 = {UnSigned32, "u32", "nova.uint32"};
DTYPE_CONST_SPEC DType_ kQSigned32 = {QSigned32, "qi32", "nova.qint32"};
DTYPE_CONST_SPEC DType_ kQUnSigned32 = {QUnSigned32, "qu32", "nova.quint32"};
DTYPE_CONST_SPEC DType_ kSigned64 = {Signed64, "i64", "nova.int64"};
DTYPE_CONST_SPEC DType_ kUnSigned64 = {UnSigned64, "u64", "nova.uint64"};

#undef DTYPE_CONST_SPEC

/**
 * @brief Compare two data types by tag.
 *
 * Display strings do not take part, so a zero-initialized value still
 * compares equal to its canonical tag. C callers use this helper; C++
 * callers use @c operator==.
 *
 * @param[in] a  First data type.
 * @param[in] b  Second data type.
 * @return @c true when the tags match.
 */
static inline bool dtype_equal(DType_ a, DType_ b) { return a.tag == b.tag; }

/**
 * @brief Promote two data types to their common type.
 *
 * The NovaNN rules widen within a family and lift low-precision floats to
 * BF16 when they meet integers. The E8M0 scale format, mixed quantized
 * types, and signed pairs with UnSigned64 have no common type.
 * These rules are deliberately broader than PyTorch, which leaves
 * promotion for shell dtypes, FP8, and wide unsigned integers undefined.
 *
 * @param[in]  type1 First data type.
 * @param[in]  type2 Second data type.
 * @param[out] out   Receives the canonical data type. Unchanged on failure.
 *
 * @return @c novaSuccess on success, or @c novaDtypeNotSupported for an
 *         unsupported pair.
 */
novaStatus_t promote_dtypes(DType_ type1, DType_ type2, DType_ *out);

/**
 * @brief Promote a sequence of data types to one common type.
 *
 * Floats and non-floats fold separately through @ref promote_dtypes. A
 * quantized input rejects the fold when a float is present. An integer
 * fold that has no common type, such as Signed64 with UnSigned64, dissolves
 * to Signed8 in a float fold so that the integer only contributes its
 * presence; this keeps the result independent of argument order.
 *
 * @param[in]  types Array of data types to promote.
 * @param[in]  n     Number of entries in @p types. Must be positive.
 * @param[out] out   Receives the canonical data type. Unchanged on failure.
 *
 * @return @c novaSuccess on success, or @c novaDtypeNotSupported when
 *         the entries have no common type.
 */
novaStatus_t dtype_result_type(const DType_ types[], int n, DType_ *out);

/**
 * @enum ScaledDType_
 * @brief Taxonomy of the scale storage formats the block-quantized recipes
 *        may adopt.
 *
 * @details
 * A block-quantized tensor carries a scale per data block, and each recipe
 * chooses the type that stores that scale: OCP MX mandates the E8M0 factor
 * ( @c ScaledFloat8E8M0fnu, the only one materialized today, counted by
 * @c NUM_SCALES in @ref macros.h); the NVFP4 recipes keep FP8 E4M3f and FP32
 * scales. Do not confuse the three roles listed here with concrete
 * @ref DTypeTag members.
 */
typedef enum : uint8_t {
  ScaledFloat32,       ///< Scale stored as a 32-bit float.
  ScaledFloat8E4M3fn,  ///< Scale stored as FP8 E4M3f (NVFP4 role).
  ScaledFloat8E8M0fnu, ///< Scale stored as E8M0 factor (OCP MX role).
} ScaledDType_;

/**
 * @brief Check whether a tensor's dtype is a floating-point type.
 *
 * @param[in] input  Pointer to the tensor to query.  Must not be
 *                   @c nullptr.
 *
 * @return @c true when @c input->dtype is one of the floating types,
 *         @c false otherwise.
 */
bool is_floating(const Tensor *restrict input);

/**
 * @brief Check whether a tensor's dtype is a (non-quantized) integer type
 *
 * @param[in] input  Pointer to the tensor to query.  Must not be
 *                   @c nullptr.
 *
 * @return @c true when @c input->dtype is a non-quantized signed or
 *         unsigned integer, @c false otherwise.
 */
bool is_integer(const Tensor *restrict input);

/**
 * @brief Check whether a tensor's dtype is a signed integer type
 *
 * @param[in] input  Pointer to the tensor to query.  Must not be
 *                   @c nullptr.
 * @return @c true for @c Signed8/16/32/64, @c false otherwise.
 */
bool is_signed_integer(const Tensor *restrict input);

/**
 * @brief Check whether a tensor's dtype is an unsigned integer type
 *
 * @param[in] input  Pointer to the tensor to query.  Must not be
 *                   @c nullptr.
 * @return @c true for @c UnSigned8/16/32/64, @c false otherwise.
 */
bool is_unsigned_integer(const Tensor *restrict input);

/**
 * @brief Check whether a tensor's dtype is a quantized signed
 *        integer type.
 *
 * @param[in] input  Pointer to the tensor to query.  Must not be
 *                   @c nullptr.
 * @return @c true for @c QSigned8/16/32, @c false otherwise.
 */
bool is_quantized_signed_integer(const Tensor *restrict input);

/**
 * @brief Check whether a tensor's dtype is a quantized unsigned
 *        integer type.
 *
 * @param[in] input  Pointer to the tensor to query.  Must not be
 *                   @c nullptr.
 * @return @c true for @c QUnSigned8/16/32, @c false otherwise.
 */
bool is_quantized_unsigned_integer(const Tensor *restrict input);

/**
 * @brief Check whether a given @ref DTypeTag can be quantized.
 *
 * @param[in] dtype  The data type to query.
 *
 * @return @c true for quantized types and @ref Float4E2M1fn,
 *         @c false otherwise.
 */
bool is_quantizable_dtype(DType_ dtype);

/* Cast and size utilities */

/**
 * @brief Cast a tensor's data to a different dtype.
 *
 * Tensors on the compute device dispatch to the GPU casting kernels,
 * which report their own launch status. All other tensors dispatch
 * through the @c cast_dispatch table (defined in @ref dtype.c).  The
 * destination tensor must be pre-allocated with the target dtype and
 * matching shape.
 *
 * @param[in]  src           Source tensor.  Must not be @c nullptr.
 * @param[out] dst           Destination tensor (must be
 *                           pre-allocated).  Must not be @c nullptr.
 * @param[in]  target_dtype  Desired output @ref DTypeTag.
 *
 * @return The selected kernel's status with @p dst holding the
 *         type-converted copy on success, an error status otherwise
 *         (unsupported pair or a GPU launch error).
 *
 * @pre  @p dst must have been created via
 *       @c create_unallocated_tensor() with the correct shape.
 */
novaStatus_t cast(const Tensor *restrict src, Tensor *restrict dst,
                  DType_ target_dtype);

/**
 * @brief Return the @ref CastFn registered for a (source, target)
 *        dtype pair.
 *
 * Looks up @c cast_dispatch[src_dtype][target_dtype] without
 * executing anything. Identity pairs and unsupported pairs store
 * @c nullptr, so check the pointer before invoking.
 *
 * @param[in] src_dtype    Source data type.
 * @param[in] target_dtype Destination data type.
 * @return The stored kernel, or @c nullptr.
 */
CastFn get_dispatched_cast_func(DType_ src_dtype, DType_ target_dtype);

/**
 * @brief Return the size in bytes of a given @ref DTypeTag.
 *
 * Looked up from the @c lookup_dtype_sizes table.
 *
 * @param[in] dtype  The data type to query.
 * @return Size of one element of @p dtype in bytes.
 */
size_t dtype_size(DType_ dtype);

/**
 * @brief Return the packing factor of a given @ref DTypeTag.
 *
 * 1 for types where one storage unit holds one element, 2 for packed
 * types like @ref Float4E2M1fn (two elements per byte).
 *
 * @param[in] dtype  The data type to query.
 * @return Number of logical elements packed into one storage unit.
 */
size_t dtype_packing_factor(DType_ dtype);

/**
 * @brief Return the display name of a data type.
 *
 * Uses the value's string when present and falls back to the canonical
 * string for its tag. Out-of-range tags yield @c "unknown".
 *
 * @param[in] dtype  Data type to query.
 * @return Display name, never @c nullptr.
 */
const char *dtype_repr(DType_ dtype);

/**
 * @brief Return the short name of a data type.
 *
 * The fallback follows the same rules as @ref dtype_repr().
 *
 * @param[in] dtype  Data type to query.
 * @return Abbreviation, never @c nullptr.
 */
const char *dtype_abbr(DType_ dtype);

#ifdef __cplusplus
} // extern "C"

/// @brief Compare data types by tag.
inline bool operator==(DType_ a, DType_ b) { return dtype_equal(a, b); }
/// @brief Compare data types by tag.
inline bool operator!=(DType_ a, DType_ b) { return !dtype_equal(a, b); }
#endif

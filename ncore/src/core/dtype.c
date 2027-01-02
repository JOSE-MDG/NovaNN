/**
 * @file dtype.c
 * @brief Implementation of dtype classification and casting functions.
 *
 * @details
 * Classification queries index precomputed boolean lookup tables
 * from @ref dtype_tables.h (O(1), no switch); casting validates the
 * request once and routes host tensors to @ref cast_cpu_impl() and
 * device tensors to the GPU casting kernels.  All state is read-only
 * after process startup, so every function is thread-safe.
 *
 * @see dtype.h          Public API declarations and DTypeTag enum.
 * @see dtype_tables.h   Precomputed classification and size tables.
 * @see cast.h           CPU leaf entry point and variant tables.
 * @see tensor.h         Tensor struct embedding a DType_ field.
 */

#include <stddef.h>
#include <stdint.h>

#include <ncore/core/device.h>
#include <ncore/core/dtype.h>
#include <ncore/core/status.h>
#include <ncore/native/cpu/dtype/cast.h>
#include <ncore/native/kernels/casting.h>
#include <ncore/tables/dtype_tables.h>
#include <ncore/tensor.h>

/**
 * @var dtype_table
 * @brief Canonical values indexed by tag.
 *
 * Used only when a value carries no strings of its own, as with a
 * zero-initialized tensor. Entries point at the constants declared in
 * @ref dtype.h so each string has a single definition.
 */
static const DType_ *const dtype_table[NUM_DTYPES] = {
    [Float32] = &kFloat32,
    [Float64] = &kFloat64,
    [Float16] = &kFloat16,
    [BFloat16] = &kBFloat16,
    [Float8E4M3fn] = &kFloat8E4M3fn,
    [Float8E5M2] = &kFloat8E5M2,
    [Float8E8M0fnu] = &kFloat8E8M0fnu,
    [Float4E2M1fn] = &kFloat4E2M1fn,
    [Signed8] = &kSigned8,
    [UnSigned8] = &kUnSigned8,
    [QSigned8] = &kQSigned8,
    [QUnSigned8] = &kQUnSigned8,
    [Signed16] = &kSigned16,
    [UnSigned16] = &kUnSigned16,
    [QSigned16] = &kQSigned16,
    [QUnSigned16] = &kQUnSigned16,
    [Signed32] = &kSigned32,
    [UnSigned32] = &kUnSigned32,
    [QSigned32] = &kQSigned32,
    [QUnSigned32] = &kQUnSigned32,
    [Signed64] = &kSigned64,
    [UnSigned64] = &kUnSigned64,
};

/**
 * @brief Return the short name of a data type.
 *
 * A zero-initialized value carries no string, so it falls back to the
 * canonical one for its tag. Out-of-range tags yield @c "unknown".
 *
 * @param[in] dtype  Data type to query.
 * @return Abbreviation, never @c nullptr.
 */
const char *dtype_abbr(DType_ dtype) {
  if (dtype.abbr != nullptr) {
    return dtype.abbr;
  }
  if ((unsigned)dtype.tag >= NUM_DTYPES) {
    return "unknown";
  }
  return dtype_table[dtype.tag]->abbr;
}

/**
 * @brief Return the display name of a data type.
 *
 * The fallback keeps repr output defined for tensors built by
 * @c memset or value-initialization, whose strings are null.
 *
 * @param[in] dtype  Data type to query.
 * @return Fully qualified name, never @c nullptr.
 */
const char *dtype_repr(DType_ dtype) {
  if (dtype.repr != nullptr) {
    return dtype.repr;
  }
  if ((unsigned)dtype.tag >= NUM_DTYPES) {
    return "unknown";
  }
  return dtype_table[dtype.tag]->repr;
}

/**
 * @brief Check whether a tensor's dtype is a floating-point type.
 *
 * @param[in] input  Pointer to the tensor to query.  Must not be
 *                   @c nullptr and must have a valid @c dtype field.
 *
 * @return @c true if @c input->dtype is a floating-point type,
 *         @c false otherwise.
 *
 * @see is_integer()
 * @see is_signed_integer()
 * @see is_unsigned_integer()
 */
bool is_floating(const Tensor *restrict input) {
  return floating[input->dtype.tag][0];
}

/**
 * @brief Check whether a tensor's dtype is an integer type
 *
 * @param[in] input  Pointer to the tensor to query.  Must not be
 *                   @c nullptr and must have a valid @c dtype field.
 *
 * @return @c true if @c input->dtype is any non-quantized integer
 *         type, @c false otherwise.
 *
 * @see is_floating()
 * @see is_signed_integer()
 * @see is_unsigned_integer()
 */
bool is_integer(const Tensor *restrict input) {
  return integer[input->dtype.tag][0];
}

/**
 * @brief Check whether a tensor's dtype is a signed integer type
 *
 * @param[in] input  Pointer to the tensor to query.  Must not be
 *                   @c nullptr and must have a valid @c dtype field.
 *
 * @return @c true if @c input->dtype is a non-quantized signed
 *         integer type, @c false otherwise.
 *
 * @see is_unsigned_integer()
 * @see is_quantized_signed_integer()
 * @see is_integer()
 */
bool is_signed_integer(const Tensor *restrict input) {
  return signed_integer[input->dtype.tag][0];
}

/**
 * @brief Check whether a tensor's dtype is an unsigned integer type
 *
 * @param[in] input  Pointer to the tensor to query.  Must not be
 *                   @c nullptr and must have a valid @c dtype field.
 *
 * @return @c true if @c input->dtype is a non-quantized unsigned
 *         integer type, @c false otherwise.
 *
 * @see is_signed_integer()
 * @see is_quantized_unsigned_integer()
 * @see is_integer()
 */
bool is_unsigned_integer(const Tensor *restrict input) {
  return unsigned_integer[input->dtype.tag][0];
}

/**
 * @brief Check whether a tensor's dtype is a quantized signed
 *        integer type.
 *
 * @param[in] input  Pointer to the tensor to query.  Must not be
 *                   @c nullptr and must have a valid @c dtype field.
 *
 * @return @c true if @c input->dtype is @c QSigned8, @c false
 *         otherwise.
 *
 * @see is_quantized_unsigned_integer()
 * @see is_signed_integer()
 * @see is_integer()
 */
bool is_quantized_signed_integer(const Tensor *restrict input) {
  return quantized_signed_integer[input->dtype.tag][0];
}

/**
 * @brief Check whether a tensor's dtype is a quantized unsigned
 *        integer type.
 *
 * @param[in] input  Pointer to the tensor to query.  Must not be
 *                   @c nullptr and must have a valid @c dtype field.
 *
 * @return @c true if @c input->dtype is @c QUnSigned8, @c false
 *         otherwise.
 *
 * @see is_quantized_signed_integer()
 * @see is_unsigned_integer()
 * @see is_integer()
 */
bool is_quantized_unsigned_integer(const Tensor *restrict input) {
  return quantized_unsigned_integer[input->dtype.tag][0];
}

/**
 * @brief Check whether a given @ref DTypeTag can be quantized.
 *
 * @param[in] dtype  The data type to query.
 *
 * @return @c true if @p dtype is a quantizable type, @c false otherwise.
 *
 * @see is_floating()
 * @see is_integer()
 * @see quantizable_dtype  Underlying lookup table.
 */
bool is_quantizable_dtype(DType_ dtype) {
  return quantizable_dtype[dtype.tag][0];
}

/**
 * @brief Check that two tensors carry the same logical shape.
 *
 * Packed dtypes store shape and strides in storage units, so the last
 * dimension is scaled by each side's packing factor before comparison.
 *
 * @param[in] src  Source tensor.
 * @param[in] dst  Destination tensor.
 * @return @c true when both tensors have the same logical shape.
 */
static inline bool cast_shapes_match(const Tensor *src, const Tensor *dst) {
  if (src->ndims != dst->ndims) {
    return false;
  }
  const size_t spack = dtype_packing_factor(src->dtype);
  const size_t dpack = dtype_packing_factor(dst->dtype);
  if (src->ndims == 0U) {
    return spack == 1U && dpack == 1U;
  }
  for (size_t d = 0; d + 1U < src->ndims; ++d) {
    if (src->shape[d] != dst->shape[d]) {
      return false;
    }
  }
  const size_t last = src->ndims - 1U;
  if (src->shape[last] > SIZE_MAX / spack ||
      dst->shape[last] > SIZE_MAX / dpack) {
    return false;
  }
  const size_t src_last = src->shape[last] * spack;
  const size_t dst_last = dst->shape[last] * dpack;
  return src_last == dst_last;
}

/**
 * @brief Report whether a (source, target) pair has cast maps.
 *
 * @param[in] src_dtype     Source data type.
 * @param[in] target_dtype  Destination data type.
 * @return @c true when the CPU variant table supports the pair.
 */
bool cast_supported(DType_ src_dtype, DType_ target_dtype) {
  return cast_cpu_variants(src_dtype.tag, target_dtype.tag) != nullptr;
}

/**
 * @brief Cast a tensor's data to a different dtype.
 *
 * @details
 * Validates the pair, logical shapes, dtype and placement once, then
 * routes host tensors to @ref cast_cpu_impl() and device tensors to the
 * native GPU launcher. The source may be a strided, broadcast or offset
 * view; the destination must be a dense row-major copy with the target
 * dtype. Meta and empty destinations succeed without touching storage and
 * the operation does not advance destination version counters.
 *
 * @param[in]  src           Source tensor.
 * @param[out] dst           Dense row-major destination tensor whose
 *                           dtype is @p target_dtype.
 * @param[in]  target_dtype  Desired output @ref DTypeTag.
 *
 * @return @ref novaSuccess with @p dst holding the converted copy, or an
 *         error status describing validation or backend failure.
 *
 * @pre  @p src and @p dst must not be @c nullptr.
 * @pre  @p dst must have @p target_dtype and a dense row-major layout.
 *
 * @see cast_supported()  Pair predicate used by dispatch and reduction.
 * @see cast_cpu_impl()   CPU leaf entry point.
 * @see DType_            Runtime data-type identifier.
 */
novaStatus_t cast(const Tensor *restrict src, Tensor *restrict dst,
                  DType_ target_dtype) {
  if (dst->dtype.tag != target_dtype.tag) {
    return error(novaInvalidDtype,
                 "Cast destination dtype must match target_dtype.\n");
  }
  if (!cast_supported(src->dtype, target_dtype)) {
    return error(novaCastNotSupported, nullptr);
  }
  if (!cast_shapes_match(src, dst)) {
    return error(novaShapeMismatch,
                 "Cast source and destination logical shapes must match.\n");
  }
  if (!device_equal(src->device, dst->device)) {
    return error(novaInvalidDevice,
                 "Cast requires source and destination on the same device.\n");
  }
  const bool src_meta = is_meta(src);
  const bool dst_meta = is_meta(dst);
  if (src_meta || dst_meta) {
    if (src_meta != dst_meta) {
      return error(novaInvalidDevice,
                   "Cast requires source and destination on matching "
                   "placements.\n");
    }
    return ok();
  }
  if (!is_allocated(src) || !is_allocated(dst)) {
    return error(novaInvalidTensor, "Cast needs allocated tensors.\n");
  }
  if (!is_contiguous(dst) || dst->offset != 0U) {
    return error(novaInvalidMemoryLayout,
                 "Cast destination must be a dense contiguous copy with no "
                 "offset.\n");
  }
  if (dtype_packing_factor(src->dtype) > 1U && src->ndims > 0U &&
      src->strides[src->ndims - 1U] != src->item_size) {
    return error(novaInvalidMemoryLayout,
                 "Packed cast sources must keep the innermost storage stride "
                 "dense.\n");
  }
  if (src->size == 0U || dst->size == 0U) {
    return ok();
  }
  if (in_device(src)) {
    return launchDtypeCastingKernel(src, dst);
  }
  if (in_host(src)) {
    const CastCpuParams params = {
        .src = src,
        .dst = dst,
    };
    return cast_cpu_impl(&params);
  }
  return error(novaInvalidTensor, "Cast needs host, device or meta tensors.\n");
}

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
novaStatus_t promote_dtypes(DType_ type1, DType_ type2, DType_ *out) {
  const DTypeTag result = dtype_promote_table[type1.tag][type2.tag];
  if (result == NCORE_PROMOTE_INVALID) {
    return error(novaDtypeNotSupported, nullptr);
  }
  *out = *dtype_table[result];
  return ok();
}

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
novaStatus_t dtype_result_type(const DType_ types[], int n, DType_ *out) {
  bool have_float = false;
  bool have_int = false;
  bool have_quant = false;
  bool int_invalid = false;
  DTypeTag float_tag = NCORE_PROMOTE_INVALID;
  DTypeTag int_tag = NCORE_PROMOTE_INVALID;

  for (int k = 0; k < n; ++k) {
    const DTypeTag tag = types[k].tag;
    if (quantized_signed_integer[tag][0] ||
        quantized_unsigned_integer[tag][0]) {
      have_quant = true;
    }
    if (floating[tag][0]) {
      if (!have_float) {
        float_tag = tag;
        have_float = true;
      } else {
        float_tag = dtype_promote_table[float_tag][tag];
        if (float_tag == NCORE_PROMOTE_INVALID) {
          return error(novaDtypeNotSupported, nullptr);
        }
      }
      continue;
    }
    if (!int_invalid) {
      int_tag = have_int ? dtype_promote_table[int_tag][tag] : tag;
      have_int = true;
      if (int_tag == NCORE_PROMOTE_INVALID) {
        int_invalid = true;
      }
    }
  }

  if (!have_float) {
    if (int_invalid || !have_int) {
      return error(novaDtypeNotSupported, nullptr);
    }
    *out = *dtype_table[int_tag];
    return ok();
  }
  if (have_quant) {
    return error(novaDtypeNotSupported, nullptr);
  }
  if (!have_int) {
    *out = *dtype_table[float_tag];
    return ok();
  }

  const DTypeTag result =
      dtype_promote_table[float_tag][int_invalid ? Signed8 : int_tag];
  if (result == NCORE_PROMOTE_INVALID) {
    return error(novaDtypeNotSupported, nullptr);
  }
  *out = *dtype_table[result];
  return ok();
}

/**
 * @brief Return the size in bytes of a given @ref DTypeTag.
 *
 * @details
 * Looks up the byte-width from the precomputed
 * @c lookup_dtype_sizes table, which is indexed by @ref DTypeTag
 * values.  For example, @c dtype_size(Float32) returns @c 4 and
 * @c dtype_size(Signed64) returns @c 8.
 *
 * @param[in] dtype  The data type to query.  Should be a valid
 *                   @ref DTypeTag value.
 *
 * @return Size of one element of @p dtype in bytes.
 *
 * @see DType_              Data-type enumeration.
 * @see lookup_dtype_sizes  Underlying lookup table.
 */
size_t dtype_size(DType_ dtype) { return lookup_dtype_sizes[dtype.tag]; }

/**
 * @brief Return the packing factor of a given @ref DTypeTag.
 *
 * @details
 * The packing factor indicates how many logical elements are stored
 * in a single storage unit.  For most types this is 1, meaning one
 * element per storage byte (or word).  For packed types such as
 * @ref Float4E2M1fn the factor is 2, because each byte holds two
 * 4-bit elements.
 *
 * @param[in] dtype  The data type to query.
 *
 * @return Number of logical elements packed into one storage unit.
 *         Typically 1, except for packed types where it is 2.
 *
 * @see dtype_size()
 * @see DType_
 */
size_t dtype_packing_factor(DType_ dtype) {
  if (dtype_equal(dtype, kFloat4E2M1fn)) {
    return 2;
  }
  return 1;
}

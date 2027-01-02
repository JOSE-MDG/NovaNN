/**
 * @file cast.h
 * @brief CPU dtype-cast entry point and per-ISA variant descriptors.
 *
 * @details
 * The public @ref cast() operation validates the request and forwards host
 * tensors to @ref cast_cpu_impl(). The leaf selects the contiguous ISA map
 * from the pair's static variant table when the source is contiguous with an
 * element-aligned byte offset, or the pair's portable strided map otherwise.
 * Destination storage is always a dense row-major copy.
 *
 * @see DTypeCasting.c   Generated CPU maps, tables and leaf entry.
 * @see simd.h           ISA masks used by the variant descriptor.
 */

#pragma once

#include <stddef.h>

#include <ncore/core/dtype.h>
#include <ncore/core/status.h>
#include <ncore/simd/simd.h>
#include <ncore/tensor.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @typedef CastMapFn
 * @brief Signature of one CPU cast map.
 *
 * @details
 * The map reads @p src and writes @p dst according to the pair it serves.
 * Destination storage is a dense row-major tensor; the source may use
 * arbitrary byte strides and a byte offset.
 *
 * @param[in]  src     Source tensor.
 * @param[out] dst     Destination tensor.
 * @param[out] status  Caller-owned status. Must not be @c nullptr.
 */
typedef void (*CastMapFn)(const Tensor *restrict src, Tensor *restrict dst,
                          novaStatus_t *status);

/**
 * @struct CastVariant
 * @brief One contiguous cast variant plus its ISA requirement.
 *
 * @remarks
 * @ref base must stay the first member so @ref SIMD_SELECT scans a table of
 * this type through the embedded descriptor.
 */
typedef struct {
  SimdVariant base; ///< Instruction-set requirement.
  CastMapFn fn;     ///< Contiguous map invoked when the requirement is met.
} CastVariant;

static_assert(alignof(CastVariant) == alignof(SimdVariant),
              "CastVariant must match SimdVariant alignment");

/**
 * @struct CastCpuVariants
 * @brief Complete CPU map set for one source/destination dtype pair.
 */
typedef struct {
  const CastVariant *contiguous; ///< ISA-tiered contiguous variants.
  size_t count;                  ///< Number of contiguous variants.
  CastMapFn strided;             ///< Portable map for a strided source.
} CastCpuVariants;

/**
 * @struct CastCpuParams
 * @brief Parameters of the CPU dtype-cast leaf.
 */
typedef struct {
  const Tensor *src; ///< Source tensor.
  Tensor *dst;       ///< Dense row-major destination tensor.
} CastCpuParams;

/**
 * @brief Cast @p params->src into @p params->dst on the CPU.
 *
 * @details
 * Contiguous sources run the first host-supported contiguous variant;
 * non-contiguous sources run the portable strided map. The public
 * @ref cast() entry owns validation, so the leaf trusts the pair, shapes,
 * contiguous destination and placement contract.
 *
 * @param[in]  params  Validated source and destination pair.
 *
 * @return @ref novaSuccess or the selected map status.
 *
 * @pre  @p params, @p params->src and @p params->dst must not be
 *       @c nullptr.
 * @pre  @p params->src must hold allocated host storage and the pair
 *       must be supported by @ref cast_supported().
 * @pre  @p params->dst must hold allocated host storage with the target
 *       dtype, matching logical shape and dense row-major layout.
 */
novaStatus_t cast_cpu_impl(const CastCpuParams *params);

/**
 * @brief Return the static variant table for one dtype pair.
 *
 * @details
 * The table is process-static and read-only, so callers hold the pointer
 * indefinitely. Unsupported pairs and out-of-range tags return @c nullptr.
 * This narrow accessor exists for leaf introspection and per-ISA tests.
 *
 * @param[in] src  Source dtype tag.
 * @param[in] dst  Destination dtype tag.
 *
 * @return The pair's table, or @c nullptr when unsupported.
 */
const CastCpuVariants *cast_cpu_variants(DTypeTag src, DTypeTag dst);

#ifdef __cplusplus
}
#endif

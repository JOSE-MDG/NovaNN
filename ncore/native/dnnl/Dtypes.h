/**
 * @file Dtypes.h
 * @brief Translation of Nova dtypes into oneDNN dtypes.
 */

#include <ncore/core/dtype.h>
#include <oneapi/dnnl/dnnl_common_types.h>

#ifdef NOVA_HAS_DNNL

#include <oneapi/dnnl/dnnl_types.h>

/**
 * @brief Map a Nova dtype tag to the oneDNN data type.
 *
 * @details
 * A superset of the dtype set the dnnl rung gate admits. Tags outside
 * the map return @c dnnl_data_type_undef; creators must descend on
 * that instead of building a descriptor.
 *
 * @param[in] tag  Nova dtype tag.
 *
 * @return The oneDNN data type.
 */
static inline dnnl_data_type_t dnnl_map_dtype(DTypeTag tag) {
  switch (tag) {
  case Float32:
    return dnnl_f32;
  case Float64:
    return dnnl_f64;
  case BFloat16:
    return dnnl_bf16;
  case Float16:
    return dnnl_f16;
  case Signed8:
    return dnnl_s8;
  case UnSigned8:
    return dnnl_u8;
  case Signed32:
    return dnnl_s32;
  case Signed64:
    return dnnl_s64;
  case Float8E4M3fn:
    return dnnl_f8_e4m3;
  case Float8E5M2:
    return dnnl_f8_e5m2;
  case Float4E2M1fn:
    return dnnl_f4_e2m1;
  default:
    return dnnl_data_type_undef;
  }
}
#endif

/**
 * @file Errors.h
 * @brief Translation of oneDNN statuses into Nova statuses.
 */

#pragma once

#include <ncore/core/status.h>

#ifdef NOVA_HAS_DNNL
#include <oneapi/dnnl/dnnl.h>
#include <oneapi/dnnl/dnnl_common_types.h>

/**
 * @brief Translate a oneDNN status into a Nova status.
 *
 * @param[in] status  oneDNN status to translate.
 *
 * @return The Nova counterpart, per the mapping in the file header.
 */
static inline novaStatus_t dnnl_map_status(dnnl_status_t status) {
  switch (status) {
  case dnnl_success:
    return ok();
  case dnnl_out_of_memory:
    return error(novaOutOfMemory, nullptr);
  case dnnl_invalid_arguments:
    return error(novaInvalidValue, nullptr);
  case dnnl_unimplemented:
  case dnnl_last_impl_reached:
    return error(novaStepDown, nullptr);
  case dnnl_runtime_error:
    return error(novaRuntimeError, nullptr);
  case dnnl_invalid_shape:
    return error(novaInvalidShape, nullptr);
  default:
    return error(novaInternalError, nullptr);
  }
}

#endif

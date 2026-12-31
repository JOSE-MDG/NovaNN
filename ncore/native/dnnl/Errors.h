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
    return (novaStatus_t){
        .err = novaSuccess,
        .message = nova_get_error_msg(novaSuccess, nullptr),
    };
  case dnnl_out_of_memory:
    return (novaStatus_t){
        .err = novaOutOfMemory,
        .message = nova_get_error_msg(novaOutOfMemory, nullptr),
    };
  case dnnl_invalid_arguments:
    return (novaStatus_t){
        .err = novaInvalidValue,
        .message = nova_get_error_msg(novaInvalidValue, nullptr),
    };
  case dnnl_unimplemented:
  case dnnl_last_impl_reached:
    return (novaStatus_t){
        .err = novaStepDown,
        .message = nova_get_error_msg(novaStepDown, nullptr),
    };
  case dnnl_runtime_error:
    return (novaStatus_t){
        .err = novaRuntimeError,
        .message = nova_get_error_msg(novaRuntimeError, nullptr),
    };
  case dnnl_invalid_shape:
    return (novaStatus_t){
        .err = novaInvalidShape,
        .message = nova_get_error_msg(novaInvalidShape, nullptr),
    };
  default:
    return (novaStatus_t){
        .err = novaInternalError,
        .message = nova_get_error_msg(novaInternalError, nullptr),
    };
  }
}

#endif

/**
 * @file traversal.c
 * @brief Implementation of the operand normalization for operations.
 *
 * @details
 * The builder collects the operands, then traversal_build() validates
 * the group, normalizes the layouts into the broadcast shape, and
 * resolves the common dtype of the inputs. Normalization reuses the
 * shape-only broadcast rules (broadcast_shapes for the group shape,
 * expand_layout_ per operand), so a traversal group and the
 * tensor-level broadcast agree by construction, including on
 * mixed-dtype groups that the tensor-level entry points refuse.
 *
 * Operands are borrowed: build() reads the operands and writes the
 * normalized layouts into the config; it never mutates an operand.
 *
 * @see traversal.h  Public API declarations.
 * @see broadcast.h  Broadcast shape rules.
 * @see dtype.h      Dtype promotion.
 */

#include <string.h>

#include <ncore/core/broadcast.h>
#include <ncore/core/device.h>
#include <ncore/core/dtype.h>
#include <ncore/core/status.h>
#include <ncore/core/traversal.h>
#include <ncore/headeronly/broadcast_utils.h>
#include <ncore/headeronly/tensor_utils.h>
#include <ncore/tensor.h>

/**
 * @brief Report the success status.
 *
 * @return Status with @c err set to @ref novaSuccess.
 */
static inline novaStatus_t traversal_ok() {
  return (novaStatus_t){
      .err = novaSuccess,
      .message = nova_get_error_msg(novaSuccess, nullptr),
  };
}

/**
 * @brief Reset a config and apply the flag defaults.
 *
 * @param[out] cfg  Config to reset.
 */
void traversal_config_init(TensorTraversalConfig *cfg) {
  *cfg = (TensorTraversalConfig){
      .check_all_same_dtype = true,
      .check_all_same_device = true,
      .check_mem_overlap = true,
      .resize_outputs = true,
  };
}

/**
 * @brief Append an output operand.
 *
 * @param[in,out] cfg  Config under construction.
 * @param[in]     t    Output operand.
 *
 * @return @ref novaStatus_t: @ref novaSuccess, or @ref novaInvalidValue
 *         when the output operand array is full.
 */
novaStatus_t traversal_add_output(TensorTraversalConfig *cfg,
                                  const TensorTraversal *t) {
  if (cfg->num_outputs >= TRAVERSAL_MAX_OPERANDS) {
    return (novaStatus_t){
        .err = novaInvalidValue,
        .message = "The output operand array of a traversal is full.\n",
    };
  }
  cfg->outputs[cfg->num_outputs] = t;
  ++cfg->num_outputs;
  return traversal_ok();
}

/**
 * @brief Append an input operand.
 *
 * @param[in,out] cfg  Config under construction.
 * @param[in]     t    Input operand.
 *
 * @return @ref novaStatus_t: @ref novaSuccess, or @ref novaInvalidValue
 *         when the input operand array is full.
 */
novaStatus_t traversal_add_input(TensorTraversalConfig *cfg,
                                 const TensorTraversal *t) {
  if (cfg->num_inputs >= TRAVERSAL_MAX_OPERANDS) {
    return (novaStatus_t){
        .err = novaInvalidValue,
        .message = "The input operand array of a traversal is full.\n",
    };
  }
  cfg->inputs[cfg->num_inputs] = t;
  ++cfg->num_inputs;
  return traversal_ok();
}

/**
 * @brief Set @ref TensorTraversalConfig::check_all_same_dtype.
 *
 * @details
 * When set, traversal_build() requires one dtype across inputs and
 * defined outputs.
 *
 * @param[in,out] cfg    Config under construction.
 * @param[in]     check  New flag value.
 */
void traversal_set_check_all_same_dtype(TensorTraversalConfig *cfg,
                                        bool check) {
  cfg->check_all_same_dtype = check;
}

/**
 * @brief Set @ref TensorTraversalConfig::promote_inputs_to_common_dtype.
 *
 * @details
 * Setting the flag also clears @c check_all_same_dtype.
 *
 * @param[in,out] cfg      Config under construction.
 * @param[in]     promote  New flag value.
 */
void traversal_set_promote_inputs_to_common_dtype(TensorTraversalConfig *cfg,
                                                  bool promote) {
  cfg->promote_inputs_to_common_dtype = promote;
  if (promote) {
    cfg->check_all_same_dtype = false;
  }
}

/**
 * @brief Set @ref TensorTraversalConfig::promote_integer_inputs_to_float.
 *
 * @details
 * Requires @c promote_inputs_to_common_dtype; traversal_build() rejects
 * the combination when the latter is off.
 *
 * @param[in,out] cfg      Config under construction.
 * @param[in]     promote  New flag value.
 */
void traversal_set_promote_integer_inputs_to_float(TensorTraversalConfig *cfg,
                                                   bool promote) {
  cfg->promote_integer_inputs_to_float = promote;
}

/**
 * @brief Set @ref TensorTraversalConfig::cast_common_dtype_to_outputs.
 *
 * @details
 * Setting the flag also clears @c check_all_same_dtype.
 *
 * @param[in,out] cfg   Config under construction.
 * @param[in]     cast  New flag value.
 */
void traversal_set_cast_common_dtype_to_outputs(TensorTraversalConfig *cfg,
                                                bool cast) {
  cfg->cast_common_dtype_to_outputs = cast;
  if (cast) {
    cfg->check_all_same_dtype = false;
  }
}

/**
 * @brief Set @ref TensorTraversalConfig::enforce_safe_casting_to_output.
 *
 * @details
 * When set, traversal_build() requires a computable common dtype and
 * a safe cast from it to every output.
 *
 * @param[in,out] cfg      Config under construction.
 * @param[in]     enforce  New flag value.
 */
void traversal_set_enforce_safe_casting_to_output(TensorTraversalConfig *cfg,
                                                  bool enforce) {
  cfg->enforce_safe_casting_to_output = enforce;
}

/**
 * @brief Set @ref TensorTraversalConfig::check_all_same_device.
 *
 * @details
 * When set, traversal_build() requires one device across operands,
 * with the @c allow_cpu_scalars exception.
 *
 * @param[in,out] cfg    Config under construction.
 * @param[in]     check  New flag value.
 */
void traversal_set_check_all_same_device(TensorTraversalConfig *cfg,
                                         bool check) {
  cfg->check_all_same_device = check;
}

/**
 * @brief Set @ref TensorTraversalConfig::check_mem_overlap.
 *
 * @details
 * When set, traversal_build() rejects operands that share one
 * storage.
 *
 * @param[in,out] cfg    Config under construction.
 * @param[in]     check  New flag value.
 */
void traversal_set_check_mem_overlap(TensorTraversalConfig *cfg, bool check) {
  cfg->check_mem_overlap = check;
}

/**
 * @brief Set @ref TensorTraversalConfig::allow_cpu_scalars.
 *
 * @details
 * When set, one CPU scalar input may differ from the common device.
 *
 * @param[in,out] cfg    Config under construction.
 * @param[in]     allow  New flag value.
 */
void traversal_set_allow_cpu_scalars(TensorTraversalConfig *cfg, bool allow) {
  cfg->allow_cpu_scalars = allow;
}

/**
 * @brief Set @ref TensorTraversalConfig::resize_outputs.
 *
 * @details
 * When set, outputs do not take part in the broadcast shape and a
 * mismatched output follows the broadcast shape instead.
 *
 * @param[in,out] cfg     Config under construction.
 * @param[in]     resize  New flag value.
 */
void traversal_set_resize_outputs(TensorTraversalConfig *cfg, bool resize) {
  cfg->resize_outputs = resize;
}

/**
 * @brief Set @ref TensorTraversalConfig::is_reduction.
 *
 * @details
 * When set, outputs keep their own reduced shape and stay out of the
 * broadcast shape.
 *
 * @param[in,out] cfg        Config under construction.
 * @param[in]     reduction  New flag value.
 */
void traversal_set_is_reduction(TensorTraversalConfig *cfg, bool reduction) {
  cfg->is_reduction = reduction;
}

/**
 * @brief Report whether @p src promotes to @p dst without narrowing.
 *
 * @param[in] src  Source dtype.
 * @param[in] dst  Destination dtype.
 *
 * @return @c true when the promotion of the pair lands on @p dst.
 */
static inline bool can_safely_cast_to(const DType_ src, const DType_ dst) {
  DType_ promoted = {};
  const novaStatus_t status = promote_dtypes(src, dst, &promoted);
  return status.err == novaSuccess && dtype_equal(promoted, dst);
}

/**
 * @brief Report whether an operand's shape equals a normalized shape.
 *
 * @param[in] operand  Operand to compare.
 * @param[in] shape    Normalized shape.
 * @param[in] ndims    Normalized rank.
 *
 * @return @c true when rank and every dimension match.
 */
static inline bool operand_shape_matches(const TensorTraversal *operand,
                                         const shape_t shape, size_t ndims) {
  if (operand->ndims != ndims) {
    return false;
  }
  for (size_t dim = 0; dim < ndims; ++dim) {
    if (operand->shape[dim] != shape[dim]) {
      return false;
    }
  }
  return true;
}

/**
 * @brief Check that every operand lives on the common device.
 *
 * @details
 * The common device is the first non-CPU operand device. With
 * @c allow_cpu_scalars, one CPU scalar input may differ from it.
 *
 * @param[in] cfg    Config under construction.
 * @param[in] group  Operands, outputs first.
 * @param[in] count  Operand count.
 *
 * @return @ref novaStatus_t describing the outcome.
 */
static inline novaStatus_t
traversal_check_devices(const TensorTraversalConfig *cfg,
                        const TensorTraversal *const group[], size_t count) {
  if (!cfg->check_all_same_device) {
    return traversal_ok();
  }

  Device_ common_device = group[0]->device;
  for (size_t i = 0; i < count; ++i) {
    if (!device_tag_equal(group[i]->device, kDeviceCPU)) {
      common_device = group[i]->device;
      break;
    }
  }

  size_t cpu_scalars = 0;
  for (size_t i = 0; i < count; ++i) {
    if (device_equal(group[i]->device, common_device)) {
      continue;
    }
    const bool cpu_scalar_exception =
        cfg->allow_cpu_scalars && i >= cfg->num_outputs &&
        device_tag_equal(group[i]->device, kDeviceCPU) && is_scalar(group[i]);
    if (cpu_scalar_exception) {
      if (++cpu_scalars > 1) {
        return (novaStatus_t){
            .err = novaInvalidDevice,
            .message = "Too many CPU scalar inputs for a device "
                       "traversal.\n",
        };
      }
      continue;
    }
    return (novaStatus_t){
        .err = novaInvalidDevice,
        .message = "The operands of a traversal live on different "
                   "devices.\n",
    };
  }
  return traversal_ok();
}

/**
 * @brief Check that no two operands share one storage.
 *
 * @param[in] cfg    Config under construction.
 * @param[in] group  Operands, outputs first.
 * @param[in] count  Operand count.
 *
 * @return @ref novaStatus_t describing the outcome.
 */
static inline novaStatus_t
traversal_check_overlap(const TensorTraversalConfig *cfg,
                        const TensorTraversal *const group[], size_t count) {
  if (!cfg->check_mem_overlap) {
    return traversal_ok();
  }

  for (size_t i = 0; i < count; ++i) {
    for (size_t j = i + 1; j < count; ++j) {
      if (group[i] != group[j] && group[i]->storage != nullptr &&
          !is_meta(group[i]) && !is_meta(group[j]) &&
          group[i]->storage == group[j]->storage) {
        return (novaStatus_t){
            .err = novaInvalidValue,
            .message = "Two operands of a traversal share one storage.\n",
        };
      }
    }
  }
  return traversal_ok();
}

/**
 * @brief Resolve @c common_dtype from the input dtypes and the flags.
 *
 * @details
 * The same-dtype check covers inputs and outputs. The common dtype is
 * defined when the inputs share a dtype or promotion folds them;
 * casting to outputs and safe-cast enforcement require it. An integral
 * common dtype lifts to float when integer promotion is set.
 *
 * @param[in,out] cfg    Config under construction.
 * @param[in]     group  Operands, outputs first.
 * @param[in]     count  Operand count.
 *
 * @return @ref novaStatus_t describing the outcome.
 */
static inline novaStatus_t
traversal_resolve_dtypes(TensorTraversalConfig *cfg,
                         const TensorTraversal *const group[], size_t count) {
  DType_ input_dtypes[TRAVERSAL_MAX_OPERANDS];
  for (size_t i = 0; i < cfg->num_inputs; ++i) {
    input_dtypes[i] = group[cfg->num_outputs + i]->dtype;
  }

  bool same_input_dtype = true;
  for (size_t i = 1; i < cfg->num_inputs; ++i) {
    if (!dtype_equal(input_dtypes[i], input_dtypes[0])) {
      same_input_dtype = false;
      break;
    }
  }

  if (cfg->check_all_same_dtype) {
    for (size_t i = 0; i < count; ++i) {
      if (!dtype_equal(group[i]->dtype, input_dtypes[0])) {
        return (novaStatus_t){
            .err = novaInvalidDtype,
            .message = "The operands of a traversal do not share one "
                       "dtype.\n",
        };
      }
    }
  }

  if (cfg->promote_integer_inputs_to_float &&
      !cfg->promote_inputs_to_common_dtype) {
    return (novaStatus_t){
        .err = novaInvalidValue,
        .message = "Promoting integer inputs to float requires promoting "
                   "inputs to a common dtype.\n",
    };
  }

  bool has_common_dtype = same_input_dtype;
  DType_ common_dtype = input_dtypes[0];
  if (cfg->promote_inputs_to_common_dtype) {
    DType_ folded = {};
    const novaStatus_t promote =
        dtype_result_type(input_dtypes, (int)cfg->num_inputs, &folded);
    if (promote.err != novaSuccess) {
      return (novaStatus_t){
          .err = novaInvalidDtype,
          .message = "The inputs of a traversal have no common dtype.\n",
      };
    }
    common_dtype = folded;
    has_common_dtype = true;
  }

  if ((cfg->cast_common_dtype_to_outputs ||
       cfg->enforce_safe_casting_to_output) &&
      !has_common_dtype) {
    return (novaStatus_t){
        .err = novaInvalidDtype,
        .message = "The inputs of a traversal have no common dtype.\n",
    };
  }

  if (cfg->promote_integer_inputs_to_float && has_common_dtype) {
    bool any_floating = false;
    bool any_integer = false;
    for (size_t i = 0; i < cfg->num_inputs; ++i) {
      const TensorTraversal *input = group[cfg->num_outputs + i];
      any_floating = any_floating || is_floating(input);
      any_integer = any_integer || is_integer(input);
    }
    if (!any_floating && any_integer) {
      common_dtype = kFloat32;
    }
  }

  if (cfg->enforce_safe_casting_to_output) {
    for (size_t i = 0; i < cfg->num_outputs; ++i) {
      if (!can_safely_cast_to(common_dtype, group[i]->dtype)) {
        return (novaStatus_t){
            .err = novaInvalidDtype,
            .message = "The common dtype cannot be safely cast to an "
                       "output dtype.\n",
        };
      }
    }
  }

  cfg->common_dtype = common_dtype;
  cfg->has_common_dtype = has_common_dtype;
  return traversal_ok();
}

/**
 * @brief Compute the broadcast shape and the normalized operand layouts.
 *
 * @details
 * Outputs take part only when they cannot be resized and the operation
 * is not a reduction. Reduction outputs keep their own shape. A
 * mismatched output follows the broadcast shape when resizing is set.
 *
 * @param[in,out] cfg    Config under construction.
 * @param[in]     group  Operands, outputs first.
 * @param[in]     count  Operand count.
 *
 * @return @ref novaStatus_t describing the outcome.
 */
static inline novaStatus_t
traversal_normalize_shapes(TensorTraversalConfig *cfg,
                           const TensorTraversal *const group[], size_t count) {
  shape_t shapes[2 * TRAVERSAL_MAX_OPERANDS];
  size_t ndims[2 * TRAVERSAL_MAX_OPERANDS];
  size_t shape_count = 0;
  for (size_t i = 0; i < count; ++i) {
    const bool output = i < cfg->num_outputs;
    if (output && (cfg->resize_outputs || cfg->is_reduction)) {
      continue;
    }
    memcpy(shapes[shape_count], group[i]->shape, sizeof(shape_t));
    ndims[shape_count] = group[i]->ndims;
    ++shape_count;
  }

  const novaStatus_t shapes_status = broadcast_shapes(
      shapes, ndims, shape_count, cfg->broadcast_shape, &cfg->broadcast_ndims);
  if (shapes_status.err != novaSuccess) {
    return shapes_status;
  }

  for (size_t i = 0; i < count; ++i) {
    if (i < cfg->num_outputs && cfg->is_reduction) {
      cfg->operand_ndims[i] = group[i]->ndims;
      memcpy(cfg->operand_shape[i], group[i]->shape, sizeof(shape_t));
      memcpy(cfg->operand_strides[i], group[i]->strides, sizeof(strides_t));
      continue;
    }

    cfg->operand_ndims[i] = cfg->broadcast_ndims;
    if (i < cfg->num_outputs &&
        !operand_shape_matches(group[i], cfg->broadcast_shape,
                               cfg->broadcast_ndims)) {
      bool read_write = false;
      for (size_t j = 0; j < cfg->num_inputs; ++j) {
        if (group[cfg->num_outputs + j] == group[i]) {
          read_write = true;
          break;
        }
      }
      if (!cfg->resize_outputs || read_write) {
        return (novaStatus_t){
            .err = novaInvalidShape,
            .message = "An output operand does not match the broadcast "
                       "shape.\n",
        };
      }
      memcpy(cfg->operand_shape[i], cfg->broadcast_shape, sizeof(shape_t));
      compute_strides_(cfg->operand_shape[i], cfg->broadcast_ndims,
                       group[i]->item_size, cfg->operand_strides[i]);
      continue;
    }

    expand_layout_(group[i]->shape, group[i]->strides, group[i]->ndims,
                   cfg->broadcast_shape, cfg->broadcast_ndims,
                   cfg->operand_shape[i], cfg->operand_strides[i]);
  }
  return traversal_ok();
}

/**
 * @brief Validate flags, normalize layouts, and resolve @c common_dtype.
 *
 * @details
 * The group order is the operand order: outputs first, then inputs.
 * The device and overlap guards run before the dtype and shape checks,
 * so each failure isolates one guard for the caller. The normalized
 * layouts reuse the shape-only broadcast rules, which keep working on
 * mixed-dtype groups that the tensor-level broadcast refuses.
 *
 * @param[in,out] cfg  Config under construction.
 *
 * @return @ref novaStatus_t describing the outcome.
 */
novaStatus_t traversal_build(TensorTraversalConfig *cfg) {
  cfg->has_common_dtype = false;
  const size_t count = cfg->num_outputs + cfg->num_inputs;
  if (cfg->num_inputs == 0) {
    return (novaStatus_t){
        .err = novaInvalidValue,
        .message = "A traversal needs at least one input operand.\n",
    };
  }

  const TensorTraversal *group[2 * TRAVERSAL_MAX_OPERANDS];
  for (size_t i = 0; i < cfg->num_outputs; ++i) {
    group[i] = cfg->outputs[i];
  }
  for (size_t i = 0; i < cfg->num_inputs; ++i) {
    group[cfg->num_outputs + i] = cfg->inputs[i];
  }

  novaStatus_t status = traversal_check_devices(cfg, group, count);
  if (status.err != novaSuccess) {
    return status;
  }
  status = traversal_check_overlap(cfg, group, count);
  if (status.err != novaSuccess) {
    return status;
  }
  status = traversal_resolve_dtypes(cfg, group, count);
  if (status.err != novaSuccess) {
    return status;
  }
  status = traversal_normalize_shapes(cfg, group, count);
  if (status.err != novaSuccess) {
    cfg->has_common_dtype = false;
  }
  return status;
}

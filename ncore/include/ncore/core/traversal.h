/**
 * @file traversal.h
 * @brief Operand normalization for element-wise and reduction operations.
 *
 * @details
 * A traversal config collects the operands of one operation, normalizes
 * their shapes and strides onto a common broadcast shape, and resolves
 * the common dtype of the inputs according to the configured promotion
 * and casting flags. Operations consume the normalized layouts instead
 * of writing their own shape algebra.
 */

#pragma once

#include <stddef.h>

#include <ncore/core/dtype.h>
#include <ncore/core/status.h>
#include <ncore/headeronly/macros.h>
#include <ncore/tensor.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @def TRAVERSAL_MAX_OPERANDS
 * @brief Capacity of the operand arrays in @ref TensorTraversalConfig.
 */
#define TRAVERSAL_MAX_OPERANDS 8

/**
 * @typedef TensorTraversal
 * @brief Alias naming the role of an operand inside
 *        @ref TensorTraversalConfig.
 */
typedef Tensor TensorTraversal;

/**
 * @struct TensorTraversalConfig
 * @brief Builder and normalized view of one operation's operands.
 *
 * @details
 * Lifecycle: @ref traversal_config_init(), then @ref traversal_add_output()
 * and @ref traversal_add_input() for each operand, the flag setters as
 * needed, then @ref traversal_build(). After a successful build the config
 * carries the broadcast shape and every operand's normalized shape and
 * byte strides, outputs first then inputs.
 *
 * Operands are borrowed: the caller owns the operands and build() never
 * mutates them. build() resolves @c common_dtype from the input dtypes
 * honoring the promotion/casting flags and validates the group per the
 * check/enforce flags; performing any operand casting or output resize
 * is the consuming operation's job.
 */
typedef struct TensorTraversalConfig {
  const TensorTraversal *outputs[TRAVERSAL_MAX_OPERANDS]; ///< Output operands.
  size_t num_outputs;                                     ///< Output count.
  const TensorTraversal *inputs[TRAVERSAL_MAX_OPERANDS];  ///< Input operands.
  size_t num_inputs;                                      ///< Input count.

  bool check_all_same_dtype; ///< Require one dtype across inputs/outputs.
  bool
      promote_inputs_to_common_dtype; ///< Compute common input dtype via promotion.
  bool
      promote_integer_inputs_to_float; ///< Promote integral common dtype to float.
  bool cast_common_dtype_to_outputs; ///< Outputs follow common_dtype.
  bool
      enforce_safe_casting_to_output; ///< Refuse unsafe output casts (canCast).
  bool check_all_same_device;         ///< Require one device everywhere.
  bool check_mem_overlap;             ///< Reject overlapping operand memory.
  bool allow_cpu_scalars;             ///< Accept CPU scalars in device groups.
  bool resize_outputs;                ///< Outputs follow the broadcast shape.
  bool is_reduction;                  ///< Operation reduces dimensions.

  DType_ common_dtype;   ///< Common input dtype, resolved by traversal_build().
  bool has_common_dtype; ///< Whether common_dtype was resolved by build().
  shape_t broadcast_shape; ///< Broadcast shape of the group.
  size_t broadcast_ndims;  ///< Rank of broadcast_shape.
  shape_t operand_shape[2 * TRAVERSAL_MAX_OPERANDS]; ///< Shape per operand.
  strides_t
      operand_strides[2 * TRAVERSAL_MAX_OPERANDS];  ///< Strides per operand.
  size_t operand_ndims[2 * TRAVERSAL_MAX_OPERANDS]; ///< Rank per operand.

  const void *params; ///< Opaque operation parameters carried through dispatch.
} TensorTraversalConfig;

/**
 * @brief Reset a config and apply the flag defaults.
 *
 * @details
 * Defaults mirror PyTorch's TensorIteratorConfig: @c check_all_same_dtype,
 * @c check_all_same_device, @c check_mem_overlap and @c resize_outputs are
 * @c true; every other flag is @c false.
 *
 * @param[out] cfg  Config to reset. Must not be @c nullptr.
 */
void traversal_config_init(TensorTraversalConfig *cfg);

/**
 * @brief Append an output operand.
 *
 * @details
 * Outputs are added before inputs: the normalized arrays index outputs
 * first, then inputs. The config borrows @p t; the caller owns it.
 *
 * @param[in,out] cfg  Config under construction. Must not be @c nullptr.
 * @param[in]     t    Output operand.
 *
 * @return @ref novaStatus_t: @ref novaSuccess, or @ref novaInvalidValue
 *         when the output operand array is full.
 */
novaStatus_t traversal_add_output(TensorTraversalConfig *cfg,
                                  const TensorTraversal *t);

/**
 * @brief Append an input operand.
 *
 * @details
 * The config borrows @p t; the caller owns it.
 *
 * @param[in,out] cfg  Config under construction. Must not be @c nullptr.
 * @param[in]     t    Input operand. Must not be @c nullptr.
 *
 * @return @ref novaStatus_t: @ref novaSuccess, or @ref novaInvalidValue
 *         when the input operand array is full.
 */
novaStatus_t traversal_add_input(TensorTraversalConfig *cfg,
                                 const TensorTraversal *t);

/**
 * @brief Set @ref TensorTraversalConfig::check_all_same_dtype.
 *
 * @param[in,out] cfg    Config under construction. Must not be @c nullptr.
 * @param[in]     check  New flag value.
 */
void traversal_set_check_all_same_dtype(TensorTraversalConfig *cfg, bool check);

/**
 * @brief Set @ref TensorTraversalConfig::promote_inputs_to_common_dtype.
 *
 * @details
 * When enabled, build() always resolves a common input dtype via
 * promotion; mutually exclusive in effect with @c check_all_same_dtype.
 *
 * @param[in,out] cfg      Config under construction. Must not be @c nullptr.
 * @param[in]     promote  New flag value.
 */
void traversal_set_promote_inputs_to_common_dtype(TensorTraversalConfig *cfg,
                                                  bool promote);

/**
 * @brief Set @ref TensorTraversalConfig::promote_integer_inputs_to_float.
 *
 * @details
 * Meaningful only with @c promote_inputs_to_common_dtype enabled.
 *
 * @param[in,out] cfg      Config under construction. Must not be @c nullptr.
 * @param[in]     promote  New flag value.
 */
void traversal_set_promote_integer_inputs_to_float(TensorTraversalConfig *cfg,
                                                   bool promote);

/**
 * @brief Set @ref TensorTraversalConfig::cast_common_dtype_to_outputs.
 *
 * @details
 * When enabled, outputs are expected to follow @c common_dtype.
 *
 * @param[in,out] cfg   Config under construction. Must not be @c nullptr.
 * @param[in]     cast  New flag value.
 */
void traversal_set_cast_common_dtype_to_outputs(TensorTraversalConfig *cfg,
                                                bool cast);

/**
 * @brief Set @ref TensorTraversalConfig::enforce_safe_casting_to_output.
 *
 * @details
 * When enabled, the common dtype must be computable and safely castable
 * to every output dtype.
 *
 * @param[in,out] cfg      Config under construction. Must not be @c nullptr.
 * @param[in]     enforce  New flag value.
 */
void traversal_set_enforce_safe_casting_to_output(TensorTraversalConfig *cfg,
                                                  bool enforce);

/**
 * @brief Set @ref TensorTraversalConfig::check_all_same_device.
 *
 * @param[in,out] cfg    Config under construction. Must not be @c nullptr.
 * @param[in]     check  New flag value.
 */
void traversal_set_check_all_same_device(TensorTraversalConfig *cfg,
                                         bool check);

/**
 * @brief Set @ref TensorTraversalConfig::check_mem_overlap.
 *
 * @param[in,out] cfg    Config under construction. Must not be @c nullptr.
 * @param[in]     check  New flag value.
 */
void traversal_set_check_mem_overlap(TensorTraversalConfig *cfg, bool check);

/**
 * @brief Set @ref TensorTraversalConfig::allow_cpu_scalars.
 *
 * @details
 * When enabled, CPU scalar operands are exempted from the device check.
 *
 * @param[in,out] cfg    Config under construction. Must not be @c nullptr.
 * @param[in]     allow  New flag value.
 */
void traversal_set_allow_cpu_scalars(TensorTraversalConfig *cfg, bool allow);

/**
 * @brief Set @ref TensorTraversalConfig::resize_outputs.
 *
 * @param[in,out] cfg     Config under construction. Must not be @c nullptr.
 * @param[in]     resize  New flag value.
 */
void traversal_set_resize_outputs(TensorTraversalConfig *cfg, bool resize);

/**
 * @brief Set @ref TensorTraversalConfig::is_reduction.
 *
 * @param[in,out] cfg        Config under construction. Must not be @c nullptr.
 * @param[in]     reduction  New flag value.
 */
void traversal_set_is_reduction(TensorTraversalConfig *cfg, bool reduction);

/**
 * @brief Validate flags, normalize layouts, and resolve @c common_dtype.
 *
 * @details
 * Requires at least one input. Normalization aligns the operand shapes
 * to the broadcast shape of the group and records byte strides per
 * operand, with stride 0 on stretched dimensions; @c common_dtype folds
 * the input dtypes honoring the promotion flags. Operands are never
 * mutated.
 *
 * @param[in,out] cfg  Config under construction. Must not be @c nullptr.
 *
 * @return @ref novaStatus_t: @ref novaSuccess, or the validation failure
 *         (@ref novaInvalidValue, @ref novaInvalidDtype,
 *         @ref novaInvalidDevice, or @ref novaInvalidShape).
 */
novaStatus_t traversal_build(TensorTraversalConfig *cfg);

#ifdef __cplusplus
}
#endif

/**
 * @file uniform.c
 * @brief Public uniform fill entry point and device host path.
 *
 * @details
 * The public entry validates parameters, layout and range once, then
 * dispatches to the CPU computation leaf or the device host path.
 * Device tensors plan the generator transition through the shared Philox
 * helpers, pass parked lanes to the native uniform kernel, and commit
 * the handle only after the launch succeeds.
 */

#include <stddef.h>
#include <stdint.h>

#include <ncore/core/device.h>
#include <ncore/core/dtype.h>
#include <ncore/core/status.h>
#include <ncore/headeronly/macros.h>
#include <ncore/headeronly/rand/uniform_math.h>
#include <ncore/headeronly/tensor_utils.h>
#include <ncore/native/cpu/random/uniform.h>
#include <ncore/native/kernels/random/uniform.h>
#include <ncore/rand/generator.h>
#include <ncore/rand/uniform.h>
#include <ncore/tensor.h>

/**
 * @brief Build a status value for internal uniform validation.
 *
 * @param[in] err     Error code.
 * @param[in] message Diagnostic message.
 *
 * @return Initialized status.
 */
static inline novaStatus_t uniform_status(novaError_t err,
                                          const char *message) {
  return (novaStatus_t){.err = err, .message = message};
}

/**
 * @brief Build the standard success status for uniform paths.
 *
 * @return Status with @c err set to @c novaSuccess.
 */
static inline novaStatus_t uniform_ok_status() {
  return uniform_status(novaSuccess, nova_get_error_msg(novaSuccess, nullptr));
}

/**
 * @brief Validate parameters shared by CPU, GPU, and meta paths.
 *
 * @param[in] params Uniform fill parameters.
 *
 * @pre @p params and @p params->ten were checked by @ref uniform().
 * @return @c novaNotImplemented for storage-only floating formats,
 *         @c novaInvalidDtype for non-floating tensors,
 *         @c novaInvalidDevice for a generator on another non-meta
 *         device, or @c novaInvalidValue when the range is not ordered.
 */
static inline novaStatus_t
uniform_validate_params(const UniformParams *params) {
  Tensor *ten = params->ten;
  if (ten->dtype.tag == Float4E2M1fn || ten->dtype.tag == Float8E8M0fnu) {
    return uniform_status(novaNotImplemented,
                          "Uniform fills need a sampleable floating "
                          "point type, not a storage-only format.\n");
  }
  if (!is_floating(ten)) {
    return uniform_status(novaInvalidDtype,
                          "Uniform fills need a floating point tensor.\n");
  }
  if (!device_tag_equal(ten->device, kDeviceMeta) &&
      params->generator != nullptr &&
      !device_equal(params->generator->device, ten->device)) {
    return uniform_status(novaInvalidDevice,
                          "Device mismatch, cannot use a generator where the "
                          "Generator.device != Tensor.device.\n");
  }
  if (!(params->low < params->high)) {
    return uniform_status(
        novaInvalidValue,
        "Uniform fills need an ordered range. Use low < high.\n");
  }
  return uniform_ok_status();
}

/**
 * @brief Reject layouts that would write one address from several elements.
 *
 * @details
 * Shape-one dimensions do not add addresses. Positive strides are
 * sorted and checked against the byte span covered below them, matching
 * Fill; an expanded dimension (stride zero with extent greater than
 * one) is also rejected because random fills write distinct values.
 *
 * @param[in] ten Tensor layout to validate.
 *
 * @return @c novaSuccess, or @c novaInvalidMemoryLayout with a message
 *         describing the repeated or overlapping addresses.
 */
static inline novaStatus_t uniform_check_layout(const Tensor *ten) {
  strides_t strides = {};
  shape_t shape = {};
  size_t count = 0;
  for (size_t dim = 0; dim < ten->ndims; ++dim) {
    if (ten->shape[dim] <= 1) {
      continue;
    }
    if (ten->strides[dim] == 0) {
      return uniform_status(novaInvalidMemoryLayout,
                            "Uniform cannot write an expanded tensor whose "
                            "elements share one address.\n");
    }
    size_t pos = count;
    while (pos > 0 && strides[pos - 1] > ten->strides[dim]) {
      strides[pos] = strides[pos - 1];
      shape[pos] = shape[pos - 1];
      --pos;
    }
    strides[pos] = ten->strides[dim];
    shape[pos] = ten->shape[dim];
    ++count;
  }
  size_t span = ten->item_size;
  for (size_t i = 0; i < count; ++i) {
    if (strides[i] < span) {
      return uniform_status(
          novaInvalidMemoryLayout,
          "Uniform cannot write a strided tensor with overlapping "
          "strides.\n");
    }
    span += (shape[i] - 1) * strides[i];
  }
  return uniform_ok_status();
}

/**
 * @struct UniformResolvedRange
 * @brief Range values resolved once by the public entry.
 */
typedef struct {
  UniformRangeU32 range32; ///< Range for 32-bit-sourced dtypes.
  double base64;           ///< Lower end for Float64.
  double span64;           ///< Width for Float64.
} UniformResolvedRange;

/**
 * @struct UniformPrepared
 * @brief Launch preparation shared by CPU and device execution leaves.
 */
typedef struct {
  UniformResolvedRange range; ///< Resolved sampling range.
  bool strided;               ///< Destination uses a collapsed strided view.
  CollapsedView layout;       ///< Collapsed layout when @c strided is true.
} UniformPrepared;

/**
 * @brief Resolve the sampling range for a destination dtype.
 *
 * @param[in]  dtype   Destination dtype tag.
 * @param[in]  low     Lower bound of the interval.
 * @param[in]  high    Exclusive upper bound of the interval.
 * @param[out] range   Receives the resolved range.
 *
 * @return @ref novaSuccess when the range resolved, or an error status
 *         describing the unsupported dtype or unrepresentable bounds.
 */
static novaStatus_t uniform_resolve_range(DTypeTag dtype, float low, float high,
                                          UniformResolvedRange *range) {
  bool ok = false;
  const char *message = nullptr;
  novaError_t error = novaInvalidValue;
  switch (dtype) {
  case Float32:
    message = "The interval does not fit float32. Use bounds float32 can "
              "hold.\n";
    ok = uniform_range_f32(low, high, &range->range32);
    break;
  case Float64:
    message = "The interval does not fit float64. Use bounds float64 can "
              "hold.\n";
    ok = uniform_range_f64(low, high, &range->base64, &range->span64);
    break;
  case Float16:
    message = "The interval does not fit the float16 format. Use bounds "
              "the format can hold.\n";
    ok = uniform_range_narrow(low, high, uniform_fp16_value,
                              uniform_fp16_pattern, UNIFORM_GRID_MASK_16,
                              UNIFORM_FP16_MAX_FINITE, &range->range32);
    break;
  case BFloat16:
    message = "The interval does not fit the bfloat16 format. Use bounds "
              "the format can hold.\n";
    ok = uniform_range_narrow(low, high, uniform_bf16_value,
                              uniform_bf16_pattern, UNIFORM_GRID_MASK_16,
                              UNIFORM_BF16_MAX_FINITE, &range->range32);
    break;
  case Float8E4M3fn:
    message = "The interval does not fit the float8_e4m3fn format. Use "
              "bounds the format can hold.\n";
    ok = uniform_range_narrow(low, high, uniform_fp8e4m3_value,
                              uniform_fp8e4m3_pattern, UNIFORM_GRID_MASK_8,
                              UNIFORM_FP8E4M3_MAX_FINITE, &range->range32);
    break;
  case Float8E5M2:
    message = "The interval does not fit the float8_e5m2 format. Use "
              "bounds the format can hold.\n";
    ok = uniform_range_narrow(low, high, uniform_fp8e5m2_value,
                              uniform_fp8e5m2_pattern, UNIFORM_GRID_MASK_8,
                              UNIFORM_FP8E5M2_MAX_FINITE, &range->range32);
    break;
  default:
    message = "No uniform operation for this data type.\n";
    error = novaDtypeNotSupported;
    break;
  }
  if (ok) {
    return uniform_ok_status();
  }
  return (novaStatus_t){.err = error, .message = message};
}

/**
 * @brief Release a held default lease while preserving a primary error.
 */
static novaStatus_t uniform_release_lease(DefaultGeneratorLease *lease,
                                          bool leased, novaStatus_t primary) {
  if (!leased) {
    return primary;
  }
  const novaStatus_t released = default_generator_return(lease);
  if (primary.err != novaSuccess) {
    return primary;
  }
  return released;
}

/**
 * @brief Fill a validated device tensor with uniform samples.
 *
 * @param[in] params   Validated public fill parameters.
 * @param[in] prepared Range and layout resolved by @ref uniform().
 *
 * @return Status with @c err set to @c novaSuccess on success.
 */
static novaStatus_t uniform_device_fill(const UniformParams *params,
                                        const UniformPrepared *prepared) {
  Tensor *ten = params->ten;
  const DTypeTag dtype = ten->dtype.tag;
  const bool is_f64 = dtype == Float64;
  const bool strided = prepared->strided;

  DefaultGeneratorLease lease = {};
  bool leased = false;
  Generator_ *gen = params->generator;
  if (gen == nullptr) {
    const novaStatus_t acquired = default_generator_lease(ten->device, &lease);
    if (acquired.err != novaSuccess) {
      return acquired;
    }
    gen = lease.gen;
    leased = true;
  }

  GeneratorGpuFillPlan plan = {};
  if (is_f64) {
    generator_gpu_plan_u64(gen, ten->size, &plan);
  } else {
    generator_gpu_plan_u32(gen, ten->size, &plan);
  }

  UniformKernelArgs args = {};
  args.key[0] = plan.key[0];
  args.key[1] = plan.key[1];
  args.base_ctr[0] = plan.base_ctr[0];
  args.base_ctr[1] = plan.base_ctr[1];
  args.base_ctr[2] = plan.base_ctr[2];
  args.base_ctr[3] = plan.base_ctr[3];
  args.dst = ten->data.data + ten->offset;
  args.n = plan.fresh;
  args.dtype = dtype;
  args.range32 = prepared->range.range32;
  args.base64 = prepared->range.base64;
  args.span64 = prepared->range.span64;
  args.strided = strided;
  if (strided) {
    args.layout = prepared->layout;
  }
  args.parked_count = (uint32_t)plan.take;
  if (is_f64) {
    if (plan.take > 0U) {
      args.parked[0] = gen->lane_cache[0];
      args.parked[1] = gen->lane_cache[1];
    }
  } else {
    for (size_t k = 0; k < plan.take; ++k) {
      args.parked[k] = gen->lane_cache[k];
    }
  }

  const novaStatus_t launched = launchUniformKernel(&args, ten->device.id);
  if (launched.err != novaSuccess) {
    return uniform_release_lease(&lease, leased, launched);
  }
  if (is_f64) {
    generator_gpu_commit_u64(gen, &plan);
  } else {
    generator_gpu_commit_u32(gen, &plan);
  }
  version_handle_bump(&ten->version);
  return uniform_release_lease(&lease, leased, uniform_ok_status());
}

/**
 * @brief Fill a tensor with uniform samples drawn from [low, high).
 *
 * @details
 * Validates parameters, layout and range once for every placement and
 * classifies the layout before dispatching. Meta and zero-size tensors
 * succeed without touching storage while still advancing their version
 * counter. Host tensors delegate to @ref uniform_cpu_impl(); device
 * tensors launch the native uniform kernel without adding a temporary
 * buffer or a host synchronization. The version counter advances once
 * on success.
 *
 * @param[in] params Destination tensor, interval, and optional generator.
 *
 * @return Status with @c err set to @c novaSuccess on success.
 */
novaStatus_t uniform(const UniformParams *params) {
  const novaStatus_t valid = uniform_validate_params(params);
  if (valid.err != novaSuccess) {
    return valid;
  }
  Tensor *ten = params->ten;
  const bool meta = is_meta(ten);
  const bool host = in_host(ten);
  const bool device = in_device(ten);
  if (!meta && !host && !device) {
    return (novaStatus_t){
        .err = novaInvalidTensor,
        .message = "Uniform fills need an allocated host, device or meta "
                   "tensor.\n",
    };
  }
  const novaStatus_t layout_status = uniform_check_layout(ten);
  if (layout_status.err != novaSuccess) {
    return layout_status;
  }
  UniformPrepared prepared = {};
  const novaStatus_t range_status = uniform_resolve_range(
      ten->dtype.tag, params->low, params->high, &prepared.range);
  if (range_status.err != novaSuccess) {
    return range_status;
  }
  if (meta) {
    version_handle_bump(&ten->version);
    return uniform_ok_status();
  }
  if (device && params->generator != nullptr &&
      params->generator->engine != Philox4x32) {
    return (novaStatus_t){
        .err = novaInvalidValue,
        .message = "Xoshiro cannot run on device. Use Philox4x32 for GPU "
                   "streams.\n",
    };
  }
  if (ten->size == 0U) {
    version_handle_bump(&ten->version);
    return uniform_ok_status();
  }
  prepared.strided = !is_contiguous(ten);
  const uintptr_t addr = (uintptr_t)(ten->data.data + ten->offset);
  const bool cpu_scatter =
      host && (prepared.strided || (addr % ten->item_size) != 0U);
  if (prepared.strided || cpu_scatter) {
    prepared.layout = collapse(ten);
  }
  novaStatus_t result;
  if (host) {
    const UniformCpuExecParams exec = {
        .ten = ten,
        .layout = cpu_scatter ? &prepared.layout : nullptr,
        .contiguous = !prepared.strided,
        .range32 = prepared.range.range32,
        .base64 = prepared.range.base64,
        .span64 = prepared.range.span64,
        .generator = params->generator,
    };
    result = uniform_cpu_impl(&exec);
  } else {
    return uniform_device_fill(params, &prepared);
  }
  if (result.err == novaSuccess) {
    version_handle_bump(&ten->version);
  }
  return result;
}

/**
 * @file distribution.c
 * @brief Cost-based planning for local GPU work.
 *
 * @details
 * Implements @ref resolveDevicesFor(), the opt-in local multi-GPU planner.
 * It compares a roofline single-device estimate against a sharded estimate
 * and only recommends sharding when the predicted gain clears the caller's
 * safety margin.  On any missing or invalid fact it fails closed: a
 * one-device plan is returned with @c novaSuccess, never an error.
 *
 * The cost model is:
 * @li single time  = max(total_bytes / local_bandwidth,
 *                      flops / local_peak_compute) + launch_overhead
 * @li sharded time = max(total_bytes / sum_bandwidth,
 *                      flops / sum_peak_compute) + link_time +
 *                   summed_launch + host_combine
 * @li link_time    = forced_cross_device_bytes / slowest required link
 * @li shard only if single >= required_speedup * sharded
 *
 * Missing facts, unknown residency, insufficient grain per device, or
 * unavailable peer access for forced traffic all refuse sharding without
 * reporting an error.  The planner never allocates and never launches
 * work; it only records the decision in @p plan.
 */

#include <math.h>
#include <string.h>

#include <ncore/core/device.h>
#include <ncore/heuristics/distribution.h>

/**
 * @brief Installs the safe one-device plan before considering sharding.
 *
 * @details
 * Used as the default state before any sharding condition is checked.
 * Every refusal path leaves this plan in place so callers always receive
 * a valid single-device fallback instead of an error.  The shard covers
 * the whole output in storage units starting at offset zero.
 *
 * @param[in]  out      Output tensor whose size defines the shard range.
 * @param[in]  device   Device that owns the single-device shard.
 * @param[in,out] plan  Receives the one-device plan.
 * @param[in]   reason  Why the single-device plan was selected.
 */
static void set_single_device_plan(const Tensor *out, Device_ device,
                                   DevicePlan *plan, DevicePlanReason reason) {
  plan->count = 1U;
  plan->sharded = false;
  plan->reason = reason;
  plan->shards[0] = (ShardDescriptor){
      .device_id = device.id,
      .elem_begin = 0U,
      .elem_end = out->size,
      .out_view = nullptr,
      .event_done = nullptr,
  };
}

/**
 * @brief Checks whether one GPU's measured cost record is usable.
 *
 * @details
 * Validates every numeric field that feeds the roofline estimate:
 * bandwidth, compute, launch overhead and link bandwidth must be finite
 * and non-negative.  When peer traffic is required the link bandwidth
 * must also be strictly positive, because a zero link would make the
 * sharded estimate infinite and the comparison meaningless.
 *
 * @param[in] costs      Cost record for one GPU ordinal.
 * @param[in] require_link  @c true when peer traffic is forced for this
 *                          ordinal, in which case link bandwidth must be > 0.
 * @return @c true when every required field is finite and usable.
 */
static bool cost_facts_valid(const DeviceCostFacts *costs, bool require_link) {
  return isfinite(costs->memory_bandwidth_bytes_per_second) &&
         costs->memory_bandwidth_bytes_per_second > 0.0 &&
         isfinite(costs->peak_compute_flops_per_second) &&
         costs->peak_compute_flops_per_second > 0.0 &&
         isfinite(costs->launch_overhead_seconds) &&
         costs->launch_overhead_seconds >= 0.0 &&
         isfinite(costs->link_bandwidth_bytes_per_second) &&
         costs->link_bandwidth_bytes_per_second >= 0.0 &&
         (!require_link || costs->link_bandwidth_bytes_per_second > 0.0);
}

/**
 * @brief Keeps a size conversion finite for the cost estimate.
 *
 * @details
 * Converts a byte-count-derived time estimate to @c double for the
 * plan's timing fields.  Rejects negative, non-finite or overflowing
 * values so the roofline comparison never operates on garbage.
 *
 * @param[in]  value  Time estimate in seconds as @c long double.
 * @param[out] out    Receives the converted @c double value.
 * @return @c true when the value is finite, non-negative and representable
 *         as @c double.
 */
static bool finite_seconds(long double value, double *out) {
  if (!isfinite(value) || value < 0.0L || value > (long double)HUGE_VAL) {
    return false;
  }
  *out = (double)value;
  return isfinite(*out);
}

/**
 * @brief Choose between one GPU and an opt-in local multi-GPU plan.
 *
 * @details
 * Compares a roofline single-device estimate against a sharded estimate
 * and recommends sharding only when the predicted gain clears the caller's
 * safety margin (@p facts->required_speedup).  The planner never
 * allocates memory and never launches work; it only records the decision
 * in @p plan.
 *
 * Fail-closed behaviour: every missing or invalid fact leaves a
 * one-device plan in @p plan with @c novaSuccess, never an error.
 * Reasons include unknown facts, input/output placement mismatch,
 * unsupported residency, insufficient grain per device, invalid cost
 * facts, unavailable peer access for forced traffic, and no predicted
 * gain above the margin.
 *
 * The output device must be CPU, GPU or meta.  GPU output is normalized
 * before validation: a sentinel ordinal resolves to the calling thread's
 * current device, and a concrete ordinal is checked against the detected
 * count and the executable cap.
 *
 * @param[in]  out    Output tensor whose storage-unit count is partitioned.
 * @param[in]  facts  Operation and per-device measurements; null means
 *                    unknown and triggers the one-device fallback.
 * @param[out] plan   Receives the one-device fallback or sharded plan.
 * @return @ref novaSuccess for a valid output and plan, or an input error
 *         (@ref novaInvalidPointer when @p plan or @p out is null,
 *         @ref novaInvalidDevice for an unsupported output tag).
 */
novaStatus_t resolveDevicesFor(const Tensor *out, const OpFacts *facts,
                               DevicePlan *plan) {
  if (plan == nullptr) {
    return (novaStatus_t){
        .err = novaInvalidPointer,
        .message = "Device planning needs a live output plan.\n",
    };
  }
  memset(plan, 0, sizeof(*plan));
  if (out == nullptr) {
    return (novaStatus_t){
        .err = novaInvalidPointer,
        .message = "Device planning needs an output tensor.\n",
    };
  }

  Device_ output_device = out->device;
  if (device_tag_equal(output_device, kDeviceGPU)) {
    const novaStatus_t normalized = normalize_device(&output_device);
    if (normalized.err != novaSuccess) {
      return normalized;
    }
  } else if (!device_tag_equal(output_device, kDeviceCPU) &&
             !device_tag_equal(output_device, kDeviceMeta)) {
    return (novaStatus_t){
        .err = novaInvalidDevice,
        .message = "Device planning requires a CPU, GPU or meta output.\n",
    };
  }
  set_single_device_plan(out, output_device, plan, DevicePlanUnknownFacts);

  if (!device_tag_equal(output_device, kDeviceGPU)) {
    plan->reason = DevicePlanSingleDevice;
    return (novaStatus_t){
        .err = novaSuccess,
        .message = nova_get_error_msg(novaSuccess, nullptr),
    };
  }
  if (facts == nullptr || !facts->complete) {
    return (novaStatus_t){
        .err = novaSuccess,
        .message = nova_get_error_msg(novaSuccess, nullptr),
    };
  }
  if (!facts->inputs_match_output) {
    plan->reason = DevicePlanInputPlacementMismatch;
    return (novaStatus_t){
        .err = novaSuccess,
        .message = nova_get_error_msg(novaSuccess, nullptr),
    };
  }
  if (facts->residency != DeviceResidencyPartitioned &&
      facts->residency != DeviceResidencyRemoteKnown) {
    plan->reason = DevicePlanUnsupportedResidency;
    return (novaStatus_t){
        .err = novaSuccess,
        .message = nova_get_error_msg(novaSuccess, nullptr),
    };
  }

  plan->bytes_read = facts->bytes_read;
  plan->bytes_written = facts->bytes_written;
  plan->flops = facts->flops;
  const int32_t detected_count = get_device_count();
  if (detected_count < 2) {
    plan->reason = DevicePlanSingleDevice;
    return (novaStatus_t){
        .err = novaSuccess,
        .message = nova_get_error_msg(novaSuccess, nullptr),
    };
  }
  if (detected_count > NCORE_COMPILE_TIME_MAX_GPUS ||
      facts->device_cost_count != (uint32_t)detected_count ||
      output_device.id >= detected_count) {
    plan->reason = DevicePlanInvalidCostFacts;
    return (novaStatus_t){
        .err = novaSuccess,
        .message = nova_get_error_msg(novaSuccess, nullptr),
    };
  }
  if (facts->minimum_grain_units == 0U ||
      out->size / (size_t)detected_count < facts->minimum_grain_units) {
    plan->reason = DevicePlanInsufficientGrain;
    return (novaStatus_t){
        .err = novaSuccess,
        .message = nova_get_error_msg(novaSuccess, nullptr),
    };
  }
  if (!isfinite(facts->flops) || facts->flops < 0.0 ||
      !isfinite(facts->required_speedup) || facts->required_speedup <= 1.0 ||
      !isfinite(facts->host_combine_seconds) ||
      facts->host_combine_seconds < 0.0) {
    plan->reason = DevicePlanInvalidCostFacts;
    return (novaStatus_t){
        .err = novaSuccess,
        .message = nova_get_error_msg(novaSuccess, nullptr),
    };
  }

  long double aggregate_bandwidth = 0.0L;
  long double aggregate_compute = 0.0L;
  long double aggregate_launch = 0.0L;
  double minimum_link_bandwidth = HUGE_VAL;
  for (int32_t id = 0; id < detected_count; ++id) {
    const DeviceCostFacts *costs = &facts->devices[id];
    // Forced traffic crosses between the output device and every other
    // selected ordinal, so the output is one end of that link too.
    const bool require_link = facts->forced_cross_device_bytes > 0U;
    if (!cost_facts_valid(costs, require_link)) {
      plan->reason = DevicePlanInvalidCostFacts;
      return (novaStatus_t){
          .err = novaSuccess,
          .message = nova_get_error_msg(novaSuccess, nullptr),
      };
    }
    if (require_link) {
      if (!costs->peer_access_bidirectional) {
        plan->reason = DevicePlanPeerUnavailable;
        return (novaStatus_t){
            .err = novaSuccess,
            .message = nova_get_error_msg(novaSuccess, nullptr),
        };
      }
      if (costs->link_bandwidth_bytes_per_second < minimum_link_bandwidth) {
        minimum_link_bandwidth = costs->link_bandwidth_bytes_per_second;
      }
    }
    aggregate_bandwidth +=
        (long double)costs->memory_bandwidth_bytes_per_second;
    aggregate_compute += (long double)costs->peak_compute_flops_per_second;
    aggregate_launch += (long double)costs->launch_overhead_seconds;
    if (!isfinite(aggregate_bandwidth) || !isfinite(aggregate_compute) ||
        !isfinite(aggregate_launch)) {
      plan->reason = DevicePlanInvalidCostFacts;
      return (novaStatus_t){
          .err = novaSuccess,
          .message = nova_get_error_msg(novaSuccess, nullptr),
      };
    }
  }

  const DeviceCostFacts *single_cost = &facts->devices[output_device.id];
  const long double total_bytes =
      (long double)facts->bytes_read + (long double)facts->bytes_written;
  const long double single_work = fmaxl(
      total_bytes / (long double)single_cost->memory_bandwidth_bytes_per_second,
      (long double)facts->flops /
          (long double)single_cost->peak_compute_flops_per_second);
  const long double sharded_work =
      fmaxl(total_bytes / aggregate_bandwidth,
            (long double)facts->flops / aggregate_compute);
  long double link_seconds = 0.0L;
  if (facts->forced_cross_device_bytes > 0U) {
    link_seconds = (long double)facts->forced_cross_device_bytes /
                   (long double)minimum_link_bandwidth;
  }
  if (!finite_seconds(link_seconds, &plan->estimated_link_seconds) ||
      !finite_seconds(aggregate_launch, &plan->estimated_launch_seconds)) {
    plan->reason = DevicePlanInvalidCostFacts;
    return (novaStatus_t){
        .err = novaSuccess,
        .message = nova_get_error_msg(novaSuccess, nullptr),
    };
  }
  plan->estimated_combine_seconds = facts->host_combine_seconds;
  if (!finite_seconds(single_work +
                          (long double)single_cost->launch_overhead_seconds,
                      &plan->estimated_single_seconds) ||
      !finite_seconds(sharded_work + link_seconds + aggregate_launch +
                          (long double)facts->host_combine_seconds,
                      &plan->estimated_sharded_seconds)) {
    plan->reason = DevicePlanInvalidCostFacts;
    return (novaStatus_t){
        .err = novaSuccess,
        .message = nova_get_error_msg(novaSuccess, nullptr),
    };
  }
  if (plan->estimated_sharded_seconds <= 0.0 ||
      plan->estimated_single_seconds <
          facts->required_speedup * plan->estimated_sharded_seconds) {
    plan->reason = DevicePlanNoPredictedGain;
    return (novaStatus_t){.err = novaSuccess,
                          .message = nova_get_error_msg(novaSuccess, nullptr)};
  }

  plan->count = (uint32_t)detected_count;
  plan->sharded = true;
  plan->reason = DevicePlanSharded;
  const size_t base_units = out->size / (size_t)detected_count;
  const size_t remainder = out->size % (size_t)detected_count;
  size_t cursor = 0U;
  for (int32_t slot = 0; slot < detected_count; ++slot) {
    const size_t units = base_units + ((size_t)slot < remainder ? 1U : 0U);
    const int32_t device_id = (output_device.id + slot) % detected_count;
    plan->shards[slot] = (ShardDescriptor){
        .device_id = device_id,
        .elem_begin = cursor,
        .elem_end = cursor + units,
        .out_view = nullptr,
        .event_done = nullptr,
    };
    cursor += units;
  }
  return (novaStatus_t){
      .err = novaSuccess,
      .message = nova_get_error_msg(novaSuccess, nullptr),
  };
}

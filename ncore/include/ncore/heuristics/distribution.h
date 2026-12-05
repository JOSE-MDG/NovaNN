/**
 * @file distribution.h
 * @brief Opt-in cost-based planning across local GPUs.
 */

#pragma once

#include <stddef.h>
#include <stdint.h>

#include <ncore/core/status.h>
#include <ncore/headeronly/macros.h>
#include <ncore/tensor.h>

#ifdef __cplusplus
extern "C" {
#endif

/// @brief Residency facts required before work can be partitioned.
typedef enum DeviceResidency : uint8_t {
  DeviceResidencyUnknown = 0, ///< Residency is not known.
  DeviceResidencyPartitioned, ///< Inputs are already partitioned by device.
  DeviceResidencyRemoteKnown  ///< Remote data and required traffic are known.
} DeviceResidency;

/// @brief Measured throughput and launch cost for one GPU ordinal.
typedef struct DeviceCostFacts {
  double memory_bandwidth_bytes_per_second; ///< Sustainable local bandwidth.
  double peak_compute_flops_per_second;     ///< Sustained compute throughput.
  double link_bandwidth_bytes_per_second;   ///< Bidirectional peer link rate.
  double launch_overhead_seconds;           ///< One launch's host/device cost.
  bool peer_access_bidirectional;           ///< Peer mapping works both ways.
} DeviceCostFacts;

/**
 * @brief Work and measured hardware facts used by the distribution planner.
 *
 * Set @c complete only when every required field is measured or otherwise
 * known. Missing or invalid facts make the planner choose one device.
 */
typedef struct OpFacts {
  size_t bytes_read;          ///< Total input traffic for one-device work.
  size_t bytes_written;       ///< Total output traffic for one-device work.
  double flops;               ///< Floating-point operations for the work.
  size_t minimum_grain_units; ///< Minimum storage units assigned per GPU.
  double required_speedup;    ///< Safety factor, strictly greater than 1.
  size_t forced_cross_device_bytes; ///< Traffic required by the partition.
  double host_combine_seconds;      ///< Host-side combine time after GPU work.
  DeviceResidency residency;        ///< Residency category for every input.
  uint32_t device_cost_count;       ///< Number of initialized cost records.
  bool complete;                    ///< All operation facts are known.
  bool inputs_match_output; ///< Every input has the output's tag and id.
  DeviceCostFacts devices[NCORE_COMPILE_TIME_MAX_GPUS]; ///< Costs by ordinal.
} OpFacts;

/// @brief Cost-model decision recorded with each proposed shard.
typedef enum DevicePlanReason : uint8_t {
  DevicePlanUnknownFacts = 0,       ///< Facts are missing or incomplete.
  DevicePlanSingleDevice,           ///< Fewer than two GPUs are available.
  DevicePlanInsufficientGrain,      ///< A shard would be below the grain limit.
  DevicePlanUnsupportedResidency,   ///< Inputs cannot be placed safely.
  DevicePlanInputPlacementMismatch, ///< Inputs do not share the output device.
  DevicePlanInvalidCostFacts,       ///< A measured cost is missing or invalid.
  DevicePlanPeerUnavailable,        ///< Required peer access is not available.
  DevicePlanNoPredictedGain, ///< The measured model does not clear the margin.
  DevicePlanSharded          ///< Predicted cost clears the required margin.
} DevicePlanReason;

/// @brief One contiguous storage-unit range assigned to a GPU.
typedef struct ShardDescriptor {
  int32_t device_id; ///< GPU ordinal that owns this range.
  size_t elem_begin; ///< Inclusive storage-unit offset.
  size_t elem_end;   ///< Exclusive storage-unit offset.
  Tensor *out_view; ///< Executor-owned view; null until an executor creates it.
  void *event_done; ///< Executor-owned completion event; initially null.
} ShardDescriptor;

/// @brief A single-device fallback or multi-device shard plan.
typedef struct DevicePlan {
  uint32_t count; ///< One on refusal; otherwise one entry per selected GPU.
  bool sharded;   ///< True only when the cost model selected multiple GPUs.
  DevicePlanReason reason; ///< Why the model selected one or several devices.
  size_t bytes_read;       ///< Workload input bytes used by the estimate.
  size_t bytes_written;    ///< Workload output bytes used by the estimate.
  double flops;            ///< Workload operations used by the estimate.
  double estimated_link_seconds;    ///< Forced peer traffic estimate.
  double estimated_launch_seconds;  ///< Aggregate launch estimate.
  double estimated_combine_seconds; ///< Host combine estimate.
  double estimated_single_seconds;  ///< Predicted single-GPU time.
  double estimated_sharded_seconds; ///< Predicted multi-GPU time.
  ShardDescriptor shards[NCORE_COMPILE_TIME_MAX_GPUS]; ///< Planned ranges.
} DevicePlan;

/**
 * @brief Choose between one GPU and an opt-in local multi-GPU plan.
 *
 * The planner uses no allocations and launches no work. Missing facts,
 * incompatible input placement, unsupported residency, insufficient grain,
 * missing peer access for forced traffic, or a predicted gain below the
 * caller's safety factor leave a one-device plan in @p plan.
 *
 * @param[in] out Output metadata whose storage-unit count is partitioned.
 * @param[in] facts Operation and per-device measurements; null means unknown.
 * @param[out] plan Receives one-device fallback or a sharded plan.
 * @return @ref novaSuccess for a valid output and plan, or an input error.
 */
novaStatus_t resolveDevicesFor(const Tensor *out, const OpFacts *facts,
                               DevicePlan *plan);

#ifdef __cplusplus
}
#endif

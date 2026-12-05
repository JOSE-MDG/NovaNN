/**
 * @file DeviceDistribution_test.cpp
 * @brief Pins the cost-based local GPU distribution plan.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <ncore/core/device.h>
#include <ncore/core/dtype.h>
#include <ncore/core/status.h>
#include <ncore/headeronly/wrappers/tensor.hh>
#include <ncore/heuristics/distribution.h>

#include <tests/common/Gpu.hpp>

namespace {

using ncore::wrappers::TensorCXX;
using ncore::wrappers::unallocated;

constexpr size_t kLogicalPackedElements = 258;

Device_ gpuAt(int32_t id) {
  return Device_{
      .tag = DeviceGPU,
      .id = id,
      .repr = nullptr,
  };
}

TensorCXX makePackedOutput(Device_ device, novaStatus_t &status) {
  return TensorCXX(unallocated, {kLogicalPackedElements}, kFloat4E2M1fn, device,
                   false, false, &status);
}

OpFacts favorableFacts(uint32_t deviceCount) {
  OpFacts facts{};
  facts.bytes_read = 1U << 20U;
  facts.bytes_written = 1U << 20U;
  facts.flops = 1.0e9;
  facts.minimum_grain_units = 1U;
  facts.required_speedup = 1.1;
  facts.forced_cross_device_bytes = 0U;
  facts.host_combine_seconds = 0.0;
  facts.residency = DeviceResidencyPartitioned;
  facts.device_cost_count = deviceCount;
  facts.complete = true;
  facts.inputs_match_output = true;
  const uint32_t initializedCount =
      std::min(deviceCount, static_cast<uint32_t>(NCORE_COMPILE_TIME_MAX_GPUS));
  for (uint32_t id = 0; id < initializedCount; ++id) {
    facts.devices[id] = {
        .memory_bandwidth_bytes_per_second = 1.0e12,
        .peak_compute_flops_per_second = 1.0e9,
        .link_bandwidth_bytes_per_second = 1.0e9,
        .launch_overhead_seconds = 1.0e-4,
        .peer_access_bidirectional = true,
    };
  }
  return facts;
}

void expectSingleDeviceFallback(const Tensor &output, const OpFacts *facts,
                                DevicePlanReason reason) {
  DevicePlan plan{};
  const novaStatus_t status = resolveDevicesFor(&output, facts, &plan);

  EXPECT_EQ(status.err, novaSuccess) << status.message;
  if (status.err != novaSuccess) {
    return;
  }
  EXPECT_EQ(plan.count, 1U);
  EXPECT_FALSE(plan.sharded);
  EXPECT_EQ(plan.reason, reason);
  EXPECT_EQ(plan.shards[0].device_id, output.device.id);
  EXPECT_EQ(plan.shards[0].elem_begin, 0U);
  EXPECT_EQ(plan.shards[0].elem_end, output.size);
  EXPECT_EQ(plan.shards[0].out_view, nullptr);
  EXPECT_EQ(plan.shards[0].event_done, nullptr);
}

TEST(DeviceDistribution, MissingFactsFallBackToOneDevice) {
  NOVA_TEST_REQUIRE_GPU();
  novaStatus_t status{};
  TensorCXX output = makePackedOutput(gpuAt(0), status);
  ASSERT_EQ(status.err, novaSuccess) << status.message;
  const Tensor outputTensor = output.getCTensor();

  ASSERT_EQ(outputTensor.size, 129U);
  ASSERT_EQ(outputTensor.logical_size, kLogicalPackedElements);
  expectSingleDeviceFallback(outputTensor, nullptr,
                             DevicePlanReason::DevicePlanUnknownFacts);

  OpFacts incomplete =
      favorableFacts(static_cast<uint32_t>(get_device_count()));
  incomplete.complete = false;
  expectSingleDeviceFallback(outputTensor, &incomplete,
                             DevicePlanReason::DevicePlanUnknownFacts);
}

TEST(DeviceDistribution, KnownPackedOutputPartitionsStorageUnits) {
  if (get_device_count() < 2) {
    GTEST_SKIP() << "requires 2 GPUs";
  }
  novaStatus_t status{};
  TensorCXX output = makePackedOutput(gpuAt(0), status);
  ASSERT_EQ(status.err, novaSuccess) << status.message;
  const Tensor outputTensor = output.getCTensor();
  ASSERT_EQ(outputTensor.size, 129U);
  ASSERT_EQ(outputTensor.logical_size, kLogicalPackedElements);

  const uint32_t deviceCount = static_cast<uint32_t>(get_device_count());
  const OpFacts facts = favorableFacts(deviceCount);
  if (deviceCount > NCORE_COMPILE_TIME_MAX_GPUS) {
    expectSingleDeviceFallback(outputTensor, &facts,
                               DevicePlanReason::DevicePlanInvalidCostFacts);
    return;
  }
  DevicePlan plan{};
  status = resolveDevicesFor(&outputTensor, &facts, &plan);

  ASSERT_EQ(status.err, novaSuccess) << status.message;
  ASSERT_TRUE(plan.sharded);
  ASSERT_EQ(plan.reason, DevicePlanSharded);
  ASSERT_EQ(plan.count, deviceCount);
  EXPECT_GE(plan.estimated_single_seconds,
            facts.required_speedup * plan.estimated_sharded_seconds);

  size_t cursor = 0U;
  std::vector<bool> seen(deviceCount, false);
  for (uint32_t idx = 0; idx < plan.count; ++idx) {
    const ShardDescriptor &shard = plan.shards[idx];
    EXPECT_EQ(shard.elem_begin, cursor);
    EXPECT_GE(shard.elem_end, shard.elem_begin);
    EXPECT_LT(shard.device_id, static_cast<int32_t>(deviceCount));
    ASSERT_GE(shard.device_id, 0);
    EXPECT_FALSE(seen[static_cast<size_t>(shard.device_id)]);
    seen[static_cast<size_t>(shard.device_id)] = true;
    EXPECT_EQ(shard.out_view, nullptr);
    EXPECT_EQ(shard.event_done, nullptr);
    cursor = shard.elem_end;
  }
  EXPECT_EQ(cursor, outputTensor.size);
  EXPECT_TRUE(
      std::all_of(seen.begin(), seen.end(), [](bool value) { return value; }));
}

TEST(DeviceDistribution, InvalidCostsGrainMismatchAndNoGainFallBack) {
  if (get_device_count() < 2) {
    GTEST_SKIP() << "requires 2 GPUs";
  }
  novaStatus_t status{};
  TensorCXX output = makePackedOutput(gpuAt(0), status);
  ASSERT_EQ(status.err, novaSuccess) << status.message;
  const Tensor outputTensor = output.getCTensor();
  const uint32_t deviceCount = static_cast<uint32_t>(get_device_count());
  const OpFacts base = favorableFacts(deviceCount);

  OpFacts invalidCosts = base;
  invalidCosts.device_cost_count -= 1U;
  expectSingleDeviceFallback(outputTensor, &invalidCosts,
                             DevicePlanReason::DevicePlanInvalidCostFacts);

  OpFacts zeroBandwidth = base;
  zeroBandwidth.devices[0].memory_bandwidth_bytes_per_second = 0.0;
  expectSingleDeviceFallback(outputTensor, &zeroBandwidth,
                             DevicePlanReason::DevicePlanInvalidCostFacts);

  OpFacts insufficientGrain = base;
  insufficientGrain.minimum_grain_units =
      (outputTensor.size / static_cast<size_t>(deviceCount)) + 1U;
  expectSingleDeviceFallback(outputTensor, &insufficientGrain,
                             DevicePlanReason::DevicePlanInsufficientGrain);

  OpFacts mismatchedInputs = base;
  mismatchedInputs.inputs_match_output = false;
  expectSingleDeviceFallback(
      outputTensor, &mismatchedInputs,
      DevicePlanReason::DevicePlanInputPlacementMismatch);

  OpFacts noGain = base;
  const uint32_t initializedCount =
      std::min(deviceCount, static_cast<uint32_t>(NCORE_COMPILE_TIME_MAX_GPUS));
  for (uint32_t id = 0; id < initializedCount; ++id) {
    noGain.devices[id].launch_overhead_seconds = 10.0;
  }
  expectSingleDeviceFallback(outputTensor, &noGain,
                             DevicePlanReason::DevicePlanNoPredictedGain);
}

TEST(DeviceDistribution, MissingPeerAccessRefusesForcedCrossDeviceTraffic) {
  if (get_device_count() < 2) {
    GTEST_SKIP() << "requires 2 GPUs";
  }
  novaStatus_t status{};
  TensorCXX output = makePackedOutput(gpuAt(0), status);
  ASSERT_EQ(status.err, novaSuccess) << status.message;
  const Tensor outputTensor = output.getCTensor();
  const uint32_t deviceCount = static_cast<uint32_t>(get_device_count());
  OpFacts facts = favorableFacts(deviceCount);
  facts.forced_cross_device_bytes = 4096U;
  facts.devices[1].peer_access_bidirectional = false;

  expectSingleDeviceFallback(outputTensor, &facts,
                             DevicePlanReason::DevicePlanPeerUnavailable);
}

TEST(DeviceDistribution,
     OutputDevicePeerAccessRefusesForcedCrossDeviceTraffic) {
  if (get_device_count() < 2) {
    GTEST_SKIP() << "requires 2 GPUs";
  }
  novaStatus_t status{};
  TensorCXX output = makePackedOutput(gpuAt(0), status);
  ASSERT_EQ(status.err, novaSuccess) << status.message;
  const Tensor outputTensor = output.getCTensor();

  OpFacts facts = favorableFacts(static_cast<uint32_t>(get_device_count()));
  facts.forced_cross_device_bytes = 4096U;
  facts.devices[outputTensor.device.id].peer_access_bidirectional = false;

  expectSingleDeviceFallback(outputTensor, &facts,
                             DevicePlanReason::DevicePlanPeerUnavailable);
}

TEST(DeviceDistribution, OutputLinkBandwidthIsRequiredForForcedTraffic) {
  if (get_device_count() < 2) {
    GTEST_SKIP() << "requires 2 GPUs";
  }
  novaStatus_t status{};
  TensorCXX output = makePackedOutput(gpuAt(0), status);
  ASSERT_EQ(status.err, novaSuccess) << status.message;
  const Tensor outputTensor = output.getCTensor();

  OpFacts facts = favorableFacts(static_cast<uint32_t>(get_device_count()));
  facts.forced_cross_device_bytes = 4096U;
  facts.devices[outputTensor.device.id].link_bandwidth_bytes_per_second = 0.0;

  expectSingleDeviceFallback(outputTensor, &facts,
                             DevicePlanReason::DevicePlanInvalidCostFacts);
}

} // namespace

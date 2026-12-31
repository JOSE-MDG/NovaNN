/**
 * @file MultiGpu_test.cpp
 * @brief Pins single-process multi-GPU placement and thread selection.
 */

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include <ncore/core/device.h>
#include <ncore/core/dtype.h>
#include <ncore/core/status.h>
#include <ncore/headeronly/wrappers/generator.hh>
#include <ncore/headeronly/wrappers/tensor.hh>
#include <ncore/native/kernels/layout/contiguous.h>
#include <ncore/rand/generator.h>
#include <ncore/tensor.h>

#include <tests/common/Device.hpp>
#include <tests/common/Gpu.hpp>
#include <tests/common/Status.hpp>
#include <tests/tensor/TensorUtils.hpp>

#if defined(NOVA_OPENMP)
#include <omp.h>
#endif

namespace {

using ncore::wrappers::GeneratorCXX;
using ncore::wrappers::TensorCXX;
using tests::common::gpuAt;
using tests::common::messageOf;
using tests::common::ScopedCurrentDevice;
using tests::common::ScopedDefaultLease;
using tests::tensor::expectBytesEqual;

/// @brief Destroys a device event on scope exit.
struct ScopedDeviceEvent {
  int32_t owner_id;
  void *handle;

  explicit ScopedDeviceEvent(int32_t owner)
      : owner_id{owner}, handle{nullptr} {}
  ScopedDeviceEvent(const ScopedDeviceEvent &) = delete;
  ScopedDeviceEvent &operator=(const ScopedDeviceEvent &) = delete;

  ~ScopedDeviceEvent() {
    if (handle != nullptr) {
      (void)device_event_destroy(owner_id, &handle);
    }
  }
};

TEST(MultiGpu, InvalidSelectionPreservesCurrentDevice) {
  NOVA_TEST_REQUIRE_GPU();
  const int32_t current = get_device_id();
  ASSERT_GE(current, 0);

  const novaStatus_t status = set_device(get_device_count());
  EXPECT_EQ(status.err, novaInvalidDeviceId);
  EXPECT_EQ(get_device_id(), current);

  Device_ beyondCount = gpuAt(get_device_count());
  EXPECT_EQ(normalize_device(&beyondCount).err, novaInvalidDeviceId);
  EXPECT_EQ(beyondCount.id, get_device_count());
}

TEST(MultiGpu, InvalidSentinelIdsFailNormalizationWithoutADeviceProbe) {
  Device_ invalid = gpuAt(-2);
  EXPECT_EQ(normalize_device(&invalid).err, novaInvalidDeviceId);
  EXPECT_EQ(invalid.id, -2);

  EXPECT_EQ(normalize_device(nullptr).err, novaInvalidPointer);
}

TEST(MultiGpu, UnavailableGpuSentinelFailsNormalization) {
  if (get_device_count() != 0) {
    GTEST_SKIP() << "requires no visible GPU";
  }

  Device_ sentinel = kDeviceGPU;
  EXPECT_EQ(normalize_device(&sentinel).err, novaDeviceNotAvailable);
  EXPECT_EQ(sentinel.id, -1);
}

TEST(MultiGpu, SentinelNormalizationUsesCurrentOrdinal) {
  if (get_device_count() < 2) {
    GTEST_SKIP() << "requires 2 GPUs";
  }
  ScopedCurrentDevice restore;
  ASSERT_EQ(set_device(1).err, novaSuccess);

  Device_ sentinel = kDeviceGPU;
  ASSERT_EQ(normalize_device(&sentinel).err, novaSuccess);
  EXPECT_EQ(sentinel.id, 1);
  EXPECT_EQ(get_device_id(), 1);
}

TEST(MultiGpu, PerOrdinalDefaultsAndSentinelSnapshotUseCurrentOrdinal) {
  if (get_device_count() < 2) {
    GTEST_SKIP() << "requires 2 GPUs";
  }
  ScopedCurrentDevice restore;
  const Device_ gpu0 = gpuAt(0);
  const Device_ gpu1 = gpuAt(1);

  ScopedDefaultLease hold0;
  DefaultGeneratorLease &lease0 = hold0.lease;
  ASSERT_EQ(default_generator_lease(gpu0, &lease0).err, novaSuccess);
  ASSERT_NE(lease0.gen, nullptr);
  Generator_ *const default0 = lease0.gen;
  const int32_t leasedId0 = lease0.gen->device.id;
  const Device_ leasedDevice0 = lease0.device;
  const novaStatus_t returned0 = default_generator_return(&lease0);

  ScopedDefaultLease hold1;
  DefaultGeneratorLease &lease1 = hold1.lease;
  ASSERT_EQ(default_generator_lease(gpu1, &lease1).err, novaSuccess);
  ASSERT_NE(lease1.gen, nullptr);
  Generator_ *const default1 = lease1.gen;
  const int32_t leasedId1 = lease1.gen->device.id;
  const Device_ leasedDevice1 = lease1.device;
  const novaStatus_t returned1 = default_generator_return(&lease1);

  EXPECT_EQ(returned0.err, novaSuccess);
  EXPECT_EQ(returned1.err, novaSuccess);
  EXPECT_NE(default0, default1);
  EXPECT_EQ(leasedId0, 0);
  EXPECT_EQ(leasedId1, 1);
  EXPECT_TRUE(device_equal(leasedDevice0, gpu0));
  EXPECT_TRUE(device_equal(leasedDevice1, gpu1));

  ASSERT_EQ(set_device(1).err, novaSuccess);
  Generator_ sentinelSnapshot{};
  ASSERT_EQ(default_generator(kDeviceGPU, &sentinelSnapshot).err, novaSuccess);
  EXPECT_EQ(sentinelSnapshot.device.id, 1);
  EXPECT_EQ(get_device_id(), 1);
}

TEST(MultiGpu, GeneratorRejectsDifferentOrdinalBeforeWritingTensor) {
  if (get_device_count() < 2) {
    GTEST_SKIP() << "requires 2 GPUs";
  }
  ScopedCurrentDevice restore;
  ASSERT_EQ(set_device(0).err, novaSuccess);

  constexpr size_t kCount = 8;
  constexpr uint32_t kSentinel = 0xA5A55A5AU;
  const Device_ gpu0 = gpuAt(0);
  const Device_ gpu1 = gpuAt(1);
  novaStatus_t status{};
  GeneratorCXX generator(RngEngine::Philox4x32, gpu0, 123, 0, &status);
  ASSERT_EQ(status.err, novaSuccess) << messageOf(status);

  TensorCXX before({kCount}, kUnSigned32, kDeviceCPU, false, false, &status);
  ASSERT_EQ(status.err, novaSuccess) << messageOf(status);
  TensorCXX after({kCount}, kUnSigned32, kDeviceCPU, false, false, &status);
  ASSERT_EQ(status.err, novaSuccess) << messageOf(status);
  TensorCXX target({kCount}, kUnSigned32, gpu1, false, false, &status);
  ASSERT_EQ(status.err, novaSuccess) << messageOf(status);

  Tensor &beforeTensor = before.mutableCTensor();
  Tensor &afterTensor = after.mutableCTensor();
  Tensor &targetTensor = target.mutableCTensor();
  for (size_t idx = 0; idx < kCount; ++idx) {
    beforeTensor.data.u32[idx] = kSentinel;
  }
  status = transf_tensor_from_host(&beforeTensor, &targetTensor, false);
  ASSERT_EQ(status.err, novaSuccess) << messageOf(status);

  const novaStatus_t rejected = generator.fill(target);
  EXPECT_EQ(rejected.err, novaInvalidDevice);

  status = transf_tensor_from_device(&targetTensor, &afterTensor, false);
  ASSERT_EQ(status.err, novaSuccess) << messageOf(status);
  expectBytesEqual(beforeTensor.data.v, afterTensor.data.v,
                   kCount * sizeof(uint32_t), "rejected fill kept target");
  EXPECT_EQ(get_device_id(), 0);
}

TEST(MultiGpu, GeneratorFillsMatchingNonCurrentOrdinalAndRestoresSelection) {
  if (get_device_count() < 2) {
    GTEST_SKIP() << "requires 2 GPUs";
  }
  ScopedCurrentDevice restore;
  ASSERT_EQ(set_device(0).err, novaSuccess);

  constexpr size_t kCount = 16;
  constexpr uint64_t kSeed = 1234;
  novaStatus_t status{};
  GeneratorCXX gpuGenerator(RngEngine::Philox4x32, gpuAt(1), kSeed, 0, &status);
  ASSERT_EQ(status.err, novaSuccess) << messageOf(status);
  GeneratorCXX cpuReference(RngEngine::Philox4x32, kDeviceCPU, kSeed, 0,
                            &status);
  ASSERT_EQ(status.err, novaSuccess) << messageOf(status);

  std::array<uint32_t, kCount> expected{};
  ASSERT_EQ(cpuReference.fillU32(expected.data(), expected.size()).err,
            novaSuccess);

  TensorCXX target({kCount}, kUnSigned32, gpuAt(1), false, false, &status);
  ASSERT_EQ(status.err, novaSuccess) << messageOf(status);
  ASSERT_EQ(target.getDevice().id, 1);
  EXPECT_EQ(get_device_id(), 0);

  status = gpuGenerator.fill(target);
  ASSERT_EQ(status.err, novaSuccess) << messageOf(status);
  EXPECT_EQ(get_device_id(), 0);

  TensorCXX host({kCount}, kUnSigned32, kDeviceCPU, false, false, &status);
  ASSERT_EQ(status.err, novaSuccess) << messageOf(status);
  Tensor &targetTensor = target.mutableCTensor();
  Tensor &hostTensor = host.mutableCTensor();
  status = transf_tensor_from_device(&targetTensor, &hostTensor, false);
  ASSERT_EQ(status.err, novaSuccess) << messageOf(status);
  expectBytesEqual(expected.data(), hostTensor.data.u32,
                   kCount * sizeof(uint32_t), "non-current ordinal fill");
  EXPECT_EQ(get_device_id(), 0);
}

TEST(MultiGpu, ContiguousLaunchRejectsDifferentOrdinalsBeforeDispatch) {
  if (get_device_count() < 2) {
    GTEST_SKIP() << "requires 2 GPUs";
  }
  ScopedCurrentDevice restore;
  ASSERT_EQ(set_device(0).err, novaSuccess);

  novaStatus_t status{};
  TensorCXX source(ncore::wrappers::unallocated, {8}, kFloat32, gpuAt(0), false,
                   false, &status);
  ASSERT_EQ(status.err, novaSuccess) << messageOf(status);
  TensorCXX destination(ncore::wrappers::unallocated, {8}, kFloat32, gpuAt(1),
                        false, false, &status);
  ASSERT_EQ(status.err, novaSuccess) << messageOf(status);
  ASSERT_FALSE(source.getCTensor().is_allocated_);
  ASSERT_FALSE(destination.getCTensor().is_allocated_);

  Tensor sourceTensor = source.getCTensor();
  Tensor &destinationTensor = destination.mutableCTensor();
  const novaStatus_t launch =
      launchContiguousKernel(&sourceTensor, &destinationTensor);
  EXPECT_EQ(launch.err, novaInvalidDevice);
  EXPECT_FALSE(destinationTensor.is_allocated_);
  EXPECT_EQ(destinationTensor.data.v, nullptr);
  EXPECT_EQ(get_device_id(), 0);
}

TEST(MultiGpu, ScalarRefAccessesNonCurrentOrdinalAndRestoresSelection) {
  if (get_device_count() < 2) {
    GTEST_SKIP() << "requires 2 GPUs";
  }
  ScopedCurrentDevice restore;
  ASSERT_EQ(set_device(0).err, novaSuccess);

  constexpr size_t kCount = 4;
  constexpr size_t kIndex = 2;
  constexpr int32_t kExpected = 1729;
  novaStatus_t status{};
  TensorCXX target({kCount}, kSigned32, gpuAt(1), false, false, &status);
  ASSERT_EQ(status.err, novaSuccess) << messageOf(status);
  ASSERT_EQ(target.getDevice().id, 1);
  EXPECT_EQ(get_device_id(), 0);

  target.at<int32_t>(kIndex) = kExpected;
  EXPECT_EQ(get_device_id(), 0);
  const int32_t observed = target.at<int32_t>(kIndex);
  EXPECT_EQ(get_device_id(), 0);
  EXPECT_EQ(observed, kExpected);

  TensorCXX host({kCount}, kSigned32, kDeviceCPU, false, false, &status);
  ASSERT_EQ(status.err, novaSuccess) << messageOf(status);
  Tensor &targetTensor = target.mutableCTensor();
  Tensor &hostTensor = host.mutableCTensor();
  status = transf_tensor_from_device(&targetTensor, &hostTensor, false);
  ASSERT_EQ(status.err, novaSuccess) << messageOf(status);
  EXPECT_EQ(hostTensor.data.s32[kIndex], kExpected);
  EXPECT_EQ(get_device_id(), 0);
}

TEST(MultiGpu, ExplicitOrdinalCastRunsAndRestoresCurrentDevice) {
  if (get_device_count() < 2) {
    GTEST_SKIP() << "requires 2 GPUs";
  }
  ScopedCurrentDevice restore;
  ASSERT_EQ(set_device(0).err, novaSuccess);

  constexpr size_t kCount = 16;
  novaStatus_t status{};
  TensorCXX home({kCount}, kFloat32, kDeviceCPU, false, false, &status);
  ASSERT_EQ(status.err, novaSuccess) << messageOf(status);
  Tensor &homeTensor = home.mutableCTensor();
  for (size_t idx = 0; idx < kCount; ++idx) {
    homeTensor.data.f32[idx] = (static_cast<float>(idx) * 0.25F) - 1.0F;
  }

  {
    TensorCXX onGpu1({kCount}, kFloat32, gpuAt(1), false, false, &status);
    ASSERT_EQ(status.err, novaSuccess) << messageOf(status);
    ASSERT_EQ(onGpu1.getDevice().id, 1);
    Tensor &gpuTensor = onGpu1.mutableCTensor();
    status = transf_tensor_from_host(&homeTensor, &gpuTensor, false);
    ASSERT_EQ(status.err, novaSuccess) << messageOf(status);

    TensorCXX gpuBfloat = onGpu1.to(kBFloat16, status);
    ASSERT_EQ(status.err, novaSuccess) << messageOf(status);
    TensorCXX gpuResult = gpuBfloat.to(kDeviceCPU, false, status);
    ASSERT_EQ(status.err, novaSuccess) << messageOf(status);

    TensorCXX cpuResult = home.to(kBFloat16, status);
    ASSERT_EQ(status.err, novaSuccess) << messageOf(status);
    expectBytesEqual(
        cpuResult.mutableCTensor().data.v, gpuResult.mutableCTensor().data.v,
        kCount * dtype_size(kBFloat16), "explicit ordinal cast parity");
    EXPECT_EQ(get_device_id(), 0);
  }
  EXPECT_EQ(get_device_id(), 0);
}

TEST(MultiGpu, EngineEventWaitUsesProducerAndConsumerOrdinals) {
  if (get_device_count() < 2) {
    GTEST_SKIP() << "requires 2 GPUs";
  }
  ScopedCurrentDevice restore;
  ScopedDeviceEvent event(0);

  ASSERT_EQ(device_event_record(event.owner_id, &event.handle).err,
            novaSuccess);
  ASSERT_NE(event.handle, nullptr);
  ASSERT_EQ(device_event_wait(1, event.handle).err, novaSuccess);
  EXPECT_EQ(device_event_destroy(event.owner_id, &event.handle).err,
            novaSuccess);
  EXPECT_EQ(event.handle, nullptr);
  EXPECT_EQ(get_device_id(), restore.id());
}

TEST(MultiGpu, PeerTransferCopiesOrReturnsUnsupportedWithoutWriting) {
  if (get_device_count() < 2) {
    GTEST_SKIP() << "requires 2 GPUs";
  }
  ScopedCurrentDevice restore;

  constexpr size_t kCount = 8;
  constexpr uint32_t kDestinationSentinel = 0xDEADBEEFU;
  novaStatus_t status{};
  TensorCXX hostSource({kCount}, kUnSigned32, kDeviceCPU, false, false,
                       &status);
  ASSERT_EQ(status.err, novaSuccess) << messageOf(status);
  TensorCXX hostDestination({kCount}, kUnSigned32, kDeviceCPU, false, false,
                            &status);
  ASSERT_EQ(status.err, novaSuccess) << messageOf(status);
  TensorCXX hostObserved({kCount}, kUnSigned32, kDeviceCPU, false, false,
                         &status);
  ASSERT_EQ(status.err, novaSuccess) << messageOf(status);
  TensorCXX gpuSource({kCount}, kUnSigned32, gpuAt(0), false, false, &status);
  ASSERT_EQ(status.err, novaSuccess) << messageOf(status);
  TensorCXX gpuDestination({kCount}, kUnSigned32, gpuAt(1), false, false,
                           &status);
  ASSERT_EQ(status.err, novaSuccess) << messageOf(status);

  Tensor &sourceHost = hostSource.mutableCTensor();
  Tensor &destinationHost = hostDestination.mutableCTensor();
  Tensor &observedHost = hostObserved.mutableCTensor();
  Tensor &sourceGpu = gpuSource.mutableCTensor();
  Tensor &destinationGpu = gpuDestination.mutableCTensor();
  for (size_t idx = 0; idx < kCount; ++idx) {
    sourceHost.data.u32[idx] = static_cast<uint32_t>(idx + 11U);
    destinationHost.data.u32[idx] = kDestinationSentinel;
  }

  status = transf_tensor_from_host(&sourceHost, &sourceGpu, false);
  ASSERT_EQ(status.err, novaSuccess) << messageOf(status);
  status = transf_tensor_from_host(&destinationHost, &destinationGpu, false);
  ASSERT_EQ(status.err, novaSuccess) << messageOf(status);

  const novaStatus_t peerStatus =
      transfer_to(sourceGpu.device, destinationGpu.device, sourceGpu.data.data,
                  destinationGpu.data.data, kCount * sizeof(uint32_t), false);
  ASSERT_TRUE(peerStatus.err == novaSuccess ||
              peerStatus.err == novaBackendNotSupported)
      << messageOf(peerStatus);

  status = transf_tensor_from_device(&destinationGpu, &observedHost, false);
  ASSERT_EQ(status.err, novaSuccess) << messageOf(status);
  if (peerStatus.err == novaSuccess) {
    expectBytesEqual(sourceHost.data.v, observedHost.data.v,
                     kCount * sizeof(uint32_t), "peer copy source bytes");
  } else {
    expectBytesEqual(destinationHost.data.v, observedHost.data.v,
                     kCount * sizeof(uint32_t), "unsupported peer kept bytes");
  }
  EXPECT_EQ(get_device_id(), restore.id());
}

TEST(MultiGpu, PeerTransferKeepsScopedSourceAliveUntilCopyCompletes) {
  if (get_device_count() < 2) {
    GTEST_SKIP() << "requires 2 GPUs";
  }
  ScopedCurrentDevice restore;
  ASSERT_EQ(set_device(0).err, novaSuccess);

  constexpr size_t kCount = 8;
  constexpr uint32_t kDestinationSentinel = 0xDEADBEEFU;
  novaStatus_t status{};
  TensorCXX hostSource({kCount}, kUnSigned32, kDeviceCPU, false, false,
                       &status);
  ASSERT_EQ(status.err, novaSuccess) << messageOf(status);
  TensorCXX hostDestination({kCount}, kUnSigned32, kDeviceCPU, false, false,
                            &status);
  ASSERT_EQ(status.err, novaSuccess) << messageOf(status);
  TensorCXX hostObserved({kCount}, kUnSigned32, kDeviceCPU, false, false,
                         &status);
  ASSERT_EQ(status.err, novaSuccess) << messageOf(status);
  TensorCXX gpuDestination({kCount}, kUnSigned32, gpuAt(1), false, false,
                           &status);
  ASSERT_EQ(status.err, novaSuccess) << messageOf(status);

  Tensor &sourceHost = hostSource.mutableCTensor();
  Tensor &destinationHost = hostDestination.mutableCTensor();
  Tensor &observedHost = hostObserved.mutableCTensor();
  Tensor &destinationGpu = gpuDestination.mutableCTensor();
  for (size_t idx = 0; idx < kCount; ++idx) {
    sourceHost.data.u32[idx] = static_cast<uint32_t>(idx + 29U);
    destinationHost.data.u32[idx] = kDestinationSentinel;
  }

  status = transf_tensor_from_host(&destinationHost, &destinationGpu, false);
  ASSERT_EQ(status.err, novaSuccess) << messageOf(status);
  {
    TensorCXX gpuSource({kCount}, kUnSigned32, gpuAt(0), false, false, &status);
    ASSERT_EQ(status.err, novaSuccess) << messageOf(status);
    Tensor &sourceGpu = gpuSource.mutableCTensor();
    status = transf_tensor_from_host(&sourceHost, &sourceGpu, false);
    ASSERT_EQ(status.err, novaSuccess) << messageOf(status);

    const novaStatus_t peerStatus = transfer_to(
        sourceGpu.device, destinationGpu.device, sourceGpu.data.data,
        destinationGpu.data.data, kCount * sizeof(uint32_t), false);
    if (peerStatus.err == novaBackendNotSupported) {
      GTEST_SKIP() << "peer access unsupported";
    }
    ASSERT_EQ(peerStatus.err, novaSuccess) << messageOf(peerStatus);
  }

  EXPECT_EQ(get_device_id(), 0);
  status = transf_tensor_from_device(&destinationGpu, &observedHost, false);
  ASSERT_EQ(status.err, novaSuccess) << messageOf(status);
  expectBytesEqual(sourceHost.data.v, observedHost.data.v,
                   kCount * sizeof(uint32_t), "peer copy source bytes");
  EXPECT_EQ(get_device_id(), 0);
}

TEST(GpuOmpMulti, DeviceSelectionAndSentinelNormalizationAreThreadLocal) {
  if (get_device_count() < 2) {
    GTEST_SKIP() << "requires 2 GPUs";
  }
#ifndef NOVA_OPENMP
  GTEST_SKIP() << "OpenMP support is not enabled";
#else
  ScopedCurrentDevice restore;
  ASSERT_EQ(set_device(0).err, novaSuccess);

  std::array<novaStatus_t, 2> selectionStatus{};
  std::array<novaStatus_t, 2> normalizationStatus{};
  std::array<novaStatus_t, 2> restorationStatus{};
  std::array<int32_t, 2> selectedIds{-1, -1};
  std::array<int32_t, 2> normalizedIds{-1, -1};
  std::array<int32_t, 2> restoredIds{-1, -1};
  int teamSize = 0;

#pragma omp parallel num_threads(2)                                            \
    shared(selectionStatus, normalizationStatus, restorationStatus,            \
               selectedIds, normalizedIds, restoredIds, teamSize)
  {
    const int tid = omp_get_thread_num();
#pragma omp single
    {
      teamSize = omp_get_num_threads();
    }

    selectionStatus[static_cast<size_t>(tid)] = set_device(tid);
#pragma omp barrier
    if (selectionStatus[static_cast<size_t>(tid)].err == novaSuccess) {
      selectedIds[static_cast<size_t>(tid)] = get_device_id();
      Device_ sentinel = kDeviceGPU;
      normalizationStatus[static_cast<size_t>(tid)] =
          normalize_device(&sentinel);
      normalizedIds[static_cast<size_t>(tid)] = sentinel.id;
    }
#pragma omp barrier
    restorationStatus[static_cast<size_t>(tid)] = set_device(0);
    restoredIds[static_cast<size_t>(tid)] = get_device_id();
  }

  if (teamSize < 2) {
    GTEST_SKIP() << "OpenMP runtime supplied fewer than two workers";
  }
  for (size_t tid = 0; tid < 2; ++tid) {
    EXPECT_EQ(selectionStatus[tid].err, novaSuccess);
    EXPECT_EQ(selectedIds[tid], static_cast<int32_t>(tid));
    EXPECT_EQ(normalizationStatus[tid].err, novaSuccess);
    EXPECT_EQ(normalizedIds[tid], static_cast<int32_t>(tid));
    EXPECT_EQ(restorationStatus[tid].err, novaSuccess);
    EXPECT_EQ(restoredIds[tid], 0);
  }
  EXPECT_EQ(get_device_id(), 0);
#endif
}

} // namespace

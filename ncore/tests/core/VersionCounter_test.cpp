/**
 * @file VersionCounter_test.cpp
 * @brief Shared version handle lifecycle and alias visibility tests.
 */

#include <gtest/gtest.h>

#include <cstddef>

#include <ncore/core/broadcast.h>
#include <ncore/core/copy.h>
#include <ncore/core/device.h>
#include <ncore/core/dtype.h>
#include <ncore/core/status.h>
#include <ncore/core/version.h>
#include <ncore/headeronly/tensor_utils.h>
#include <ncore/tensor.h>

#include <tests/common/Status.hpp>

namespace {

using tests::common::messageOf;

/// @brief Create an allocated CPU tensor for version-sharing tests.
Tensor makeCpuTensor(const shape_t shape, size_t ndims) {
  novaStatus_t st{};
  Tensor ten =
      create_tensor(shape, kFloat32, kDeviceCPU, false, false, ndims, &st);
  EXPECT_EQ(st.err, novaSuccess) << messageOf(st);
  return ten;
}

/// @brief Build a same-shape view over a contiguous source tensor.
Tensor makeViewOf(const Tensor &src, novaStatus_t *status) {
  shape_t shape = {};
  for (size_t dim = 0; dim < src.ndims; ++dim) {
    shape[dim] = src.shape[dim];
  }
  return create_view(&src, shape, src.ndims, status);
}

TEST(VersionCounter, HandleLifecycle) {
  novaStatus_t st{};
  VersionHandle handle = version_handle_create(&st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  ASSERT_NE(handle.cell, nullptr);
  EXPECT_EQ(version_handle_load(&handle), 0U);

  version_handle_bump(&handle);
  EXPECT_EQ(version_handle_load(&handle), 1U);

  VersionHandle copy = handle;
  ASSERT_EQ(version_handle_retain(&copy).err, novaSuccess);
  version_handle_release(&handle);
  EXPECT_EQ(handle.cell, nullptr);
  EXPECT_EQ(version_handle_load(&copy), 1U);

  version_handle_bump(&copy);
  EXPECT_EQ(version_handle_load(&copy), 2U);
  version_handle_release(&copy);
  EXPECT_EQ(copy.cell, nullptr);

  VersionHandle invalid = {};
  EXPECT_EQ(version_handle_retain(&invalid).err, novaInvalidHandle);
  EXPECT_EQ(version_handle_load(&invalid), 0U);
  version_handle_release(&invalid);
}

TEST(VersionCounter, NewTensorsOwnIndependentCounters) {
  shape_t shape = {4};
  Tensor first = makeCpuTensor(shape, 1);
  Tensor second = makeCpuTensor(shape, 1);
  ASSERT_NE(first.version.cell, nullptr);
  ASSERT_NE(second.version.cell, nullptr);
  EXPECT_NE(first.version.cell, second.version.cell);

  version_handle_bump(&first.version);
  EXPECT_EQ(version_handle_load(&first.version), 1U);
  EXPECT_EQ(version_handle_load(&second.version), 0U);

  ASSERT_EQ(collect(&first).err, novaSuccess);
  ASSERT_EQ(collect(&second).err, novaSuccess);
}

TEST(VersionCounter, ViewsShareMutationsAndOutliveTheBase) {
  shape_t shape = {4};
  Tensor base = makeCpuTensor(shape, 1);
  novaStatus_t st{};
  Tensor view = makeViewOf(base, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  ASSERT_NE(view.version.cell, nullptr);
  EXPECT_EQ(view.version.cell, base.version.cell);

  version_handle_bump(&view.version);
  EXPECT_EQ(version_handle_load(&base.version), 1U);

  version_handle_bump(&base.version);
  EXPECT_EQ(version_handle_load(&view.version), 2U);

  ASSERT_EQ(collect(&base).err, novaSuccess);
  version_handle_bump(&view.version);
  EXPECT_EQ(version_handle_load(&view.version), 3U);
  ASSERT_EQ(collect(&view).err, novaSuccess);
}

TEST(VersionCounter, DeepCopyOwnsAnIndependentCounter) {
  shape_t shape = {4};
  Tensor src = makeCpuTensor(shape, 1);
  version_handle_bump(&src.version);
  version_handle_bump(&src.version);

  novaStatus_t st{};
  Tensor dst = create_unallocated_tensor(shape, kFloat32, kDeviceCPU, false,
                                         false, 1, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  VersionHandle old_handle = dst.version;
  ASSERT_EQ(version_handle_retain(&old_handle).err, novaSuccess);
  deepcopy(&src, &dst, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);

  EXPECT_NE(dst.version.cell, src.version.cell);
  EXPECT_NE(dst.version.cell, old_handle.cell);
  EXPECT_EQ(version_handle_load(&dst.version), 0U);
  version_handle_bump(&src.version);
  version_handle_bump(&old_handle);
  EXPECT_EQ(version_handle_load(&dst.version), 0U);

  version_handle_release(&old_handle);
  ASSERT_EQ(collect(&src).err, novaSuccess);
  ASSERT_EQ(collect(&dst).err, novaSuccess);
}

TEST(VersionCounter, MoveTransfersTheHandleOnce) {
  shape_t shape = {4};
  Tensor src = makeCpuTensor(shape, 1);
  version_handle_bump(&src.version);

  Tensor dst = {};
  ASSERT_EQ(move_tensor(&dst, &src).err, novaSuccess);
  EXPECT_EQ(src.version.cell, nullptr);
  EXPECT_EQ(version_handle_load(&dst.version), 1U);

  ASSERT_EQ(collect(&src).err, novaSuccess);
  ASSERT_EQ(collect(&dst).err, novaSuccess);
}

TEST(VersionCounter, FillThroughViewBumpsSharedVersion) {
  shape_t shape = {4};
  Tensor base = makeCpuTensor(shape, 1);
  novaStatus_t st{};
  Tensor view = makeViewOf(base, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);

  float uniform_value = 2.0F;
  data_ptr payload = {};
  payload.f32 = &uniform_value;
  ASSERT_EQ(fill(&view, payload).err, novaSuccess);
  EXPECT_EQ(version_handle_load(&base.version), 1U);
  EXPECT_EQ(version_handle_load(&view.version), 1U);

  float patterned_value = 2.5F;
  payload.f32 = &patterned_value;
  ASSERT_EQ(fill(&base, payload).err, novaSuccess);
  EXPECT_EQ(version_handle_load(&view.version), 2U);

  ASSERT_EQ(collect(&base).err, novaSuccess);
  ASSERT_EQ(collect(&view).err, novaSuccess);
}

TEST(VersionCounter, BroadcastRejectsDestinationWithVersionHandle) {
  shape_t input_shape = {4};
  shape_t output_shape = {4};
  Tensor input = makeCpuTensor(input_shape, 1);
  novaStatus_t st{};
  Tensor output = create_unallocated_tensor(output_shape, kFloat32, kDeviceCPU,
                                            false, false, 1, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  ASSERT_NE(output.version.cell, nullptr);

  const Tensor *inputs[] = {&input};
  Tensor *outputs[] = {&output};
  EXPECT_EQ(broadcast(inputs, outputs, 1).err, novaInvalidTensor);
  EXPECT_EQ(version_handle_load(&output.version), 0U);

  ASSERT_EQ(collect(&input).err, novaSuccess);
  ASSERT_EQ(collect(&output).err, novaSuccess);
}

} // namespace

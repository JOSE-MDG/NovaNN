/**
 * @file TensorReprMetadataPin_test.cpp
 * @brief Pins tensor-repr metadata output for @ref DType_ and @ref Device_.
 */

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <string_view>

#include <ncore/core/device.h>
#include <ncore/core/dtype.h>
#include <ncore/core/status.h>
#include <ncore/repr/tensor_repr.h>
#include <ncore/tensor.h>

#include <tests/common/Device.hpp>
#include <tests/common/Gpu.hpp>
#include <tests/common/Status.hpp>

namespace {

using tests::common::gpuReprForId;
using tests::common::messageOf;
using tests::common::ScopedCurrentDevice;

/// @brief Renders a tensor to an owning string. Empty on failure.
std::string renderRepr(const Tensor *ten, bool debug) {
  char *raw = nullptr;
  const novaStatus_t st =
      debug ? tensor_repr_debug(ten, &raw) : tensor_repr(ten, &raw);
  EXPECT_EQ(st.err, novaSuccess) << messageOf(st);
  if (st.err != novaSuccess || raw == nullptr) {
    return {};
  }
  std::unique_ptr<char, decltype(&std::free)> out(raw, &std::free);
  return std::string{out.get()};
}

/// @brief Creates an allocated, zero-filled CPU tensor.
Tensor makeCpuTensor(const std::array<size_t, 2> &shape, DType_ dtype) {
  shape_t dims = {shape[0], shape[1]};
  novaStatus_t st{};
  Tensor ten = create_tensor(dims, dtype, kDeviceCPU, /*requires_grad=*/false,
                             /*pin_memory=*/false, /*ndims=*/2, &st);
  EXPECT_EQ(st.err, novaSuccess) << messageOf(st);
  if (st.err == novaSuccess && ten.is_allocated_ && ten.data.v != nullptr) {
    std::memset(ten.data.v, 0, ten.size * ten.item_size);
  }
  return ten;
}

/// @brief Creates a 32x32 META tensor.
Tensor makeMetaTensor(DType_ dtype) {
  shape_t dims = {32, 32};
  novaStatus_t st{};
  Tensor ten = create_tensor(dims, dtype, kDeviceMeta, /*requires_grad=*/false,
                             /*pin_memory=*/false, /*ndims=*/2, &st);
  EXPECT_EQ(st.err, novaSuccess) << messageOf(st);
  return ten;
}

void expectContains(std::string_view haystack, std::string_view needle) {
  EXPECT_NE(haystack.find(needle), std::string_view::npos)
      << "missing substring: " << needle << "\nin: " << haystack;
}

void expectNotContains(std::string_view haystack, std::string_view needle) {
  EXPECT_EQ(haystack.find(needle), std::string_view::npos)
      << "unexpected substring: " << needle << "\nin: " << haystack;
}

} // namespace

/**
 * @brief Debug mode on CPU BFloat16 emits canonical dtype + shape + device
 *        metadata.
 */
TEST(TensorReprMetadataPin, DebugCpuBFloat16Metadata) {
  Tensor ten = makeCpuTensor({32, 32}, kBFloat16);
  const std::string out = renderRepr(&ten, /*debug=*/true);

  EXPECT_EQ(collect(&ten).err, novaSuccess);

  expectContains(out, "dtype=nova.bfloat16");
  expectContains(out, "shape=(32, 32)");
  expectContains(out, "device='cpu'");
  // Exact contiguous metadata run (debug ordering: dtype, shape, device).
  expectContains(out, "dtype=nova.bfloat16, shape=(32, 32), device='cpu'");
}

/**
 * @brief Debug mode on CPU Float32 emits canonical dtype + shape + device
 * metadata.
 */
TEST(TensorReprMetadataPin, DebugCpuFloat32Metadata) {
  Tensor ten = makeCpuTensor({32, 32}, kFloat32);
  const std::string out = renderRepr(&ten, /*debug=*/true);

  EXPECT_EQ(collect(&ten).err, novaSuccess);

  expectContains(out, "dtype=nova.float32");
  expectContains(out, "shape=(32, 32)");
  expectContains(out, "device='cpu'");
  expectContains(out, "dtype=nova.float32, shape=(32, 32), device='cpu'");
}

/// @brief Normal mode omits dtype= for CPU Float32.
TEST(TensorReprMetadataPin, NormalCpuFloat32OmitsDtype) {
  Tensor ten = makeCpuTensor({32, 32}, kFloat32);
  const std::string out = renderRepr(&ten, /*debug=*/false);

  EXPECT_EQ(collect(&ten).err, novaSuccess);

  expectNotContains(out, "dtype=");
  expectNotContains(out, "nova.float32");
  // Normal mode on CPU also does not emit a device footer here.
  expectNotContains(out, "device=");
}

/// @brief Normal mode keeps dtype= for non-Float32 CPU tensors.
TEST(TensorReprMetadataPin, NormalCpuBFloat16KeepsDtype) {
  Tensor ten = makeCpuTensor({32, 32}, kBFloat16);
  const std::string out = renderRepr(&ten, /*debug=*/false);

  EXPECT_EQ(collect(&ten).err, novaSuccess);

  expectContains(out, "dtype=nova.bfloat16");
  // Normal (non-meta, non-GPU) mode does not append a device footer.
  expectNotContains(out, "device=");
}

/// @brief META tensors print device='meta'.
TEST(TensorReprMetadataPin, MetaPrintsDeviceMeta) {
  Tensor ten = makeMetaTensor(kFloat32);

  const std::string dbg = renderRepr(&ten, /*debug=*/true);
  expectContains(dbg, "device='meta'");
  expectContains(dbg, "shape=(32, 32)");

  const std::string norm = renderRepr(&ten, /*debug=*/false);
  expectContains(norm, "device='meta'");

  EXPECT_EQ(collect(&ten).err, novaSuccess);
}

/// @brief GPU placement prints the canonical active-device repr in debug mode.
TEST(TensorReprMetadataPin, DebugGpuMetadata) {
  NOVA_TEST_REQUIRE_GPU();

  shape_t dims = {32, 32};
  novaStatus_t st{};
  Tensor ten =
      create_tensor(dims, kBFloat16, kDeviceGPU, /*requires_grad=*/false,
                    /*pin_memory=*/false, /*ndims=*/2, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  version_handle_bump(&ten.version);
  const uint32_t versionBefore = version_handle_load(&ten.version);

  const std::string out = renderRepr(&ten, /*debug=*/true);
  EXPECT_EQ(version_handle_load(&ten.version), versionBefore);

  EXPECT_EQ(collect(&ten).err, novaSuccess);

  const std::string expectedDevice = gpuReprForId(get_device_id());
  expectContains(out, "dtype=nova.bfloat16");
  expectContains(out, "shape=(32, 32)");
  expectContains(out, std::string("device=") + expectedDevice);
  // dtype + shape + device contiguous run, device string last.
  expectContains(out,
                 std::string("dtype=nova.bfloat16, shape=(32, 32), device=") +
                     expectedDevice);
}

/// @brief An explicit ordinal survives tensor construction and repr.
TEST(TensorReprMetadataPin, DebugGpuOrdinalOneMetadata) {
  if (get_device_count() < 2) {
    GTEST_SKIP() << "requires 2 GPUs";
  }
  ScopedCurrentDevice restore;
  ASSERT_EQ(set_device(0).err, novaSuccess);

  const Device_ gpu1{
      .tag = DeviceGPU,
      .id = 1,
      .repr = nullptr,
  };
  shape_t dims = {32, 32};
  novaStatus_t st{};
  Tensor ten = create_tensor(dims, kBFloat16, gpu1, /*requires_grad=*/false,
                             /*pin_memory=*/false, /*ndims=*/2, &st);
  ASSERT_EQ(st.err, novaSuccess) << messageOf(st);
  ASSERT_EQ(ten.device.id, 1);

  const std::string out = renderRepr(&ten, /*debug=*/true);
  expectContains(out, "device=" + gpuReprForId(1));
  EXPECT_EQ(collect(&ten).err, novaSuccess);
  EXPECT_EQ(get_device_id(), 0);
}

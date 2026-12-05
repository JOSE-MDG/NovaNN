/**
 * @file TensorReprMetadataPin_test.cpp
 * @brief Pins tensor-repr metadata output for @ref DType_ / @ref Device_.
 *
 * Constructs CPU tensors with @c kFloat32 / @c kBFloat16 and pins the
 * exact metadata substrings emitted by @ref tensor_repr and
 * @ref tensor_repr_debug (not full tensor contents):
 *   - debug mode always emits @c dtype=..., @c shape=(...),
 *     @c device=... with canonical strings;
 *   - normal mode omits @c dtype= for CPU Float32;
 *   - normal mode keeps @c dtype= for non-Float32 CPU tensors;
 *   - META tensors print @c device='meta';
 *   - GPU placement prints its explicit ordinal, while sentinel
 *     placement follows the current device; GPU storage checks skip
 *     when no device is available.
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

#include <ncore/core/device.h>
#include <ncore/core/dtype.h>
#include <ncore/core/status.h>
#include <ncore/repr/tensor_repr.h>
#include <ncore/tensor.h>

#include <tests/common/Gpu.hpp>

namespace {

/// Render a tensor to an owning std::string; empty string on failure.
std::string renderRepr(const Tensor *ten, bool debug) {
  char *out = nullptr;
  const novaStatus_t st =
      debug ? tensor_repr_debug(ten, &out) : tensor_repr(ten, &out);
  EXPECT_EQ(st.err, novaSuccess) << st.message;
  if (st.err != novaSuccess || out == nullptr) {
    return std::string{};
  }
  std::string result{out};
  std::free(out);
  return result;
}

/// Create an allocated, zero-filled CPU tensor; asserts success.
Tensor makeCpuTensor(const size_t (&shape)[2], DType_ dtype) {
  shape_t dims = {shape[0], shape[1]};
  novaStatus_t st{};
  Tensor ten = create_tensor(dims, dtype, kDeviceCPU, /*requires_grad=*/false,
                             /*pin_memory=*/false, /*ndims=*/2, &st);
  EXPECT_EQ(st.err, novaSuccess) << st.message;
  if (st.err == novaSuccess && ten.is_allocated_ && ten.data.v != nullptr) {
    std::memset(ten.data.v, 0, ten.size * ten.item_size);
  }
  return ten;
}

/// Create a zero-shape META tensor; asserts success.
Tensor makeMetaTensor(DType_ dtype) {
  shape_t dims = {32, 32};
  novaStatus_t st{};
  Tensor ten = create_tensor(dims, dtype, kDeviceMeta, /*requires_grad=*/false,
                             /*pin_memory=*/false, /*ndims=*/2, &st);
  EXPECT_EQ(st.err, novaSuccess) << st.message;
  return ten;
}

void expectContains(const std::string &haystack, const std::string &needle) {
  EXPECT_NE(haystack.find(needle), std::string::npos)
      << "missing substring: " << needle << "\nin: " << haystack;
}

void expectNotContains(const std::string &haystack, const std::string &needle) {
  EXPECT_EQ(haystack.find(needle), std::string::npos)
      << "unexpected substring: " << needle << "\nin: " << haystack;
}

std::string gpuReprForId(int32_t id) {
#ifdef NOVA_HAS_HIP
  return std::string("'hip:") + std::to_string(id) + "'";
#elifdef NOVA_HAS_CUDA
  return std::string("'cuda:") + std::to_string(id) + "'";
#else
  (void)id;
  return "'null'";
#endif
}

struct CurrentDeviceRestorer {
  int32_t id{get_device_id()};

  ~CurrentDeviceRestorer() {
    if (id >= 0) {
      (void)set_device(id);
    }
  }
};

} // namespace

/**
 * @brief Debug mode on CPU BFloat16 emits canonical dtype + shape +
 *        device metadata.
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
 * @brief Debug mode on CPU Float32 emits canonical dtype + shape +
 *        device metadata.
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

/**
 * @brief GPU placement prints device=device_repr(kDeviceGPU) in debug mode.
 *
 * Skipped when no GPU backend/device is available.
 */
TEST(TensorReprMetadataPin, DebugGpuMetadata) {
  NOVA_TEST_REQUIRE_GPU();

  shape_t dims = {32, 32};
  novaStatus_t st{};
  Tensor ten =
      create_tensor(dims, kBFloat16, kDeviceGPU, /*requires_grad=*/false,
                    /*pin_memory=*/false, /*ndims=*/2, &st);
  ASSERT_EQ(st.err, novaSuccess) << st.message;

  const std::string out = renderRepr(&ten, /*debug=*/true);

  EXPECT_EQ(collect(&ten).err, novaSuccess);

  expectContains(out, "dtype=nova.bfloat16");
  expectContains(out, "shape=(32, 32)");
  expectContains(out, std::string("device=") + device_repr(kDeviceGPU));
  // dtype + shape + device contiguous run, device string last.
  expectContains(out,
                 std::string("dtype=nova.bfloat16, shape=(32, 32), device=") +
                     device_repr(kDeviceGPU));
}

/**
 * @brief An explicit ordinal survives tensor construction and repr.
 *
 * This pins ordinal 1 on a two-device system independently of the
 * calling thread's current selection.
 */
TEST(TensorReprMetadataPin, DebugGpuOrdinalOneMetadata) {
  if (get_device_count() < 2) {
    GTEST_SKIP() << "requires 2 GPUs";
  }
  CurrentDeviceRestorer restore;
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
  ASSERT_EQ(st.err, novaSuccess) << st.message;
  ASSERT_EQ(ten.device.id, 1);

  const std::string out = renderRepr(&ten, /*debug=*/true);
  expectContains(out, "device=" + gpuReprForId(1));
  EXPECT_EQ(get_device_id(), 0);
}

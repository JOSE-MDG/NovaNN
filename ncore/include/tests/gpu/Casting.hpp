/**
 * @file Casting.hpp
 * @brief Device tensor fixtures for the GPU dtype casting suites.
 */

#pragma once

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

#include <ncore/core/device.h>
#include <ncore/core/dtype.h>
#include <ncore/core/status.h>
#include <ncore/headeronly/macros.h>
#include <ncore/headeronly/wrappers/tensor.hh>
#include <ncore/tensor.h>

#include <tests/common/Status.hpp>
#include <tests/oracle/CastingOracle.hpp>
#include <tests/tensor/TensorUtils.hpp>

#ifdef NOVA_HAS_CUDA
#include <cuda_runtime.h>

/// @brief Launches the CUDA dtype-casting kernel on @p stream.
extern "C" novaStatus_t launchCudaDtypeCastingKernel(const Tensor *restrict src,
                                                     Tensor *restrict dst,
                                                     cudaStream_t stream);
#endif
#ifdef NOVA_HAS_HIP
#include <hip/hip_runtime.h>

/// @brief Launches the HIP dtype-casting kernel on @p stream.
extern "C" novaStatus_t launchHipDtypeCastingKernel(const Tensor *restrict src,
                                                    Tensor *restrict dst,
                                                    hipStream_t stream);
#endif

namespace tests::gpu {

using ncore::wrappers::TensorCXX;

/// @brief Host reference pair plus matching device tensors.
struct GpuCastPair {
  tests::casting::CastPair host; ///< CPU staging buffers and reference.
  TensorCXX devSrc;              ///< Source tensor on the active GPU backend.
  TensorCXX devDst;              ///< Destination tensor on the GPU backend.
  TensorCXX home;                ///< CPU buffer receiving the device result.
  bool ok = false;               ///< True when every step below succeeded.
};

/// @brief Calls the compiled-in backend launcher directly.
inline novaStatus_t callBackendLauncher(const Tensor *restrict src,
                                        Tensor *restrict dst) {
#ifdef NOVA_HAS_CUDA
  return launchCudaDtypeCastingKernel(src, dst, nullptr);
#elifdef NOVA_HAS_HIP
  return launchHipDtypeCastingKernel(src, dst, nullptr);
#else
  (void)src;
  (void)dst;
  return error(novaBackendNotCompiled, nullptr);
#endif
}

/// @brief Sets the quiet bit of signaling NaN source patterns in place.
inline void quietSignalingNaNs(Tensor &staged) {
  switch (staged.dtype.tag) {
  case DTypeTag::Float16:
  case DTypeTag::BFloat16:
  case DTypeTag::Float8E5M2:
  case DTypeTag::Float32:
  case DTypeTag::Float64: {
    const tests::casting::FormatSpec spec =
        tests::casting::specOf(staged.dtype);
    const uint64_t maxExp = (1ULL << spec.expBits) - 1ULL;
    const uint64_t manMask = (1ULL << spec.manBits) - 1ULL;
    const uint64_t quietBit = 1ULL << (spec.manBits - 1);
    for (size_t i = 0; i < staged.size; ++i) {
      const uint64_t bits = tests::casting::readRaw(staged, i);
      const uint64_t exp = (bits >> spec.manBits) & maxExp;
      const uint64_t man = bits & manMask;
      if (exp == maxExp && man != 0ULL && (man & quietBit) == 0ULL) {
        tests::casting::writeRaw(staged, i, bits | quietBit);
      }
    }
    break;
  }
  default:
    break;
  }
}

/// @brief Allocates a host reference pair plus matching device tensors.
[[nodiscard]] inline GpuCastPair
makeDevicePair(DType_ from, DType_ to, size_t logicalCount, uint64_t seed) {
  GpuCastPair pair;
  pair.host = tests::casting::makePair(from, to, logicalCount, seed);
  if (!pair.host.ok) {
    return pair;
  }
  // Signaling NaN inputs have no portable quiet-vs-preserve result across
  // compiler and backend paths, so quietize them in the staging buffer.
  {
    Tensor staged = pair.host.src.mutableCTensor();
    quietSignalingNaNs(staged);
  }
  novaStatus_t st{};
  size_t n = logicalCount;
  if (dtype_packing_factor(from) == 2 || dtype_packing_factor(to) == 2) {
    n += n % 2;
  }
  const std::vector<size_t> shape{n};
  constexpr bool kNoGrad = false;
  constexpr bool kNoPin = false;
  pair.devSrc = TensorCXX(shape, from, kDeviceGPU, kNoGrad, kNoPin, &st);
  if (st.err != novaSuccess) {
    ADD_FAILURE() << "makeDevicePair: device src allocation failed: "
                  << tests::common::messageOf(st);
    return pair;
  }
  pair.devDst = TensorCXX(shape, to, kDeviceGPU, kNoGrad, kNoPin, &st);
  if (st.err != novaSuccess) {
    ADD_FAILURE() << "makeDevicePair: device dst allocation failed: "
                  << tests::common::messageOf(st);
    return pair;
  }
  pair.home = TensorCXX(shape, to, kDeviceCPU, kNoGrad, kNoPin, &st);
  if (st.err != novaSuccess) {
    ADD_FAILURE() << "makeDevicePair: home allocation failed: "
                  << tests::common::messageOf(st);
    return pair;
  }
  if (pair.devSrc.getSize() != pair.host.src.getSize() ||
      pair.devDst.getSize() != pair.host.dst.getSize()) {
    ADD_FAILURE() << "makeDevicePair: device/host size mismatch";
    return pair;
  }
  Tensor staged = pair.host.src.mutableCTensor();
  Tensor device = pair.devSrc.mutableCTensor();
  st = transf_tensor_from_host(&staged, &device, false);
  if (st.err != novaSuccess) {
    ADD_FAILURE() << "makeDevicePair: stage to device failed: "
                  << tests::common::messageOf(st);
    return pair;
  }
  pair.ok = true;
  return pair;
}

/// @brief Re-stages the host source buffer to the device source.
inline novaStatus_t stageToDevice(GpuCastPair &pair) {
  Tensor staged = pair.host.src.mutableCTensor();
  Tensor device = pair.devSrc.mutableCTensor();
  return transf_tensor_from_host(&staged, &device, false);
}

/// @brief Runs cast() on the device pair (public entry point).
inline novaStatus_t castOnDevice(GpuCastPair &pair, DType_ target) {
  Tensor src = pair.devSrc.mutableCTensor();
  Tensor dst = pair.devDst.mutableCTensor();
  return cast(&src, &dst, target);
}

/// @brief Runs the CPU reference cast on the host pair.
inline void scalarRef(GpuCastPair &pair,
                      const tests::casting::PairInfo * /*info*/) {
  Tensor src = pair.host.src.mutableCTensor();
  Tensor dst = pair.host.dst.mutableCTensor();
  const novaStatus_t st = cast(&src, &dst, pair.host.dst.getDType());
  EXPECT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
}

/// @brief Transfers the device result into the home buffer.
inline novaStatus_t fetchHome(GpuCastPair &pair) {
  Tensor device = pair.devDst.mutableCTensor();
  Tensor home = pair.home.mutableCTensor();
  return transf_tensor_from_device(&device, &home, false);
}

/// @brief Expects the fetched device result to equal the host reference.
inline void expectHomeEqualRef(GpuCastPair &pair, std::string_view label) {
  const Tensor &home = pair.home.getCTensor();
  const Tensor &ref = pair.host.dst.getCTensor();
  const size_t homeBytes = pair.home.getSize() * pair.home.itemSize();
  const size_t refBytes = pair.host.dst.getSize() * pair.host.dst.itemSize();
  ASSERT_EQ(homeBytes, refBytes) << label;
  tests::tensor::expectBytesEqual(home.data.data, ref.data.data, homeBytes,
                                  label);
}

} // namespace tests::gpu

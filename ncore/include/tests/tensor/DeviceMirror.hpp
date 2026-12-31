/**
 * @file DeviceMirror.hpp
 * @brief Device buffer with its host mirror for the RNG parity suites.
 */

#pragma once

#include <gtest/gtest.h>

#include <cstddef>
#include <vector>

#include <ncore/core/device.h>
#include <ncore/core/dtype.h>
#include <ncore/core/status.h>
#include <ncore/headeronly/wrappers/tensor.hh>
#include <ncore/tensor.h>

#include <tests/common/Status.hpp>

namespace tests::tensor {

/// @brief GPU tensor plus its CPU mirror, both allocated through TensorCXX.
class DeviceMirror final {
public:
  DeviceMirror(size_t n, DType_ dtype)
      : st{}, dev(std::vector<size_t>{n}, dtype, kDeviceGPU, false, false, &st),
        homeSt_{}, home(std::vector<size_t>{n}, dtype, kDeviceCPU, false, false,
                        &homeSt_) {
    if (st.err == novaSuccess) {
      st = homeSt_;
    }
  }

  /// @brief Status of the last allocation or transfer.
  novaStatus_t st{};

  /// @brief Device tensor carrying the data under test.
  Tensor &devTen() { return dev.mutableCTensor(); }

  /// @brief Host tensor receiving the device-to-host copy.
  Tensor &homeTen() { return home.mutableCTensor(); }

  /// @brief Fetches the device tensor into its host mirror.
  void fetch() {
    st = transf_tensor_from_device(&devTen(), &homeTen(), false);
    EXPECT_EQ(st.err, novaSuccess) << tests::common::messageOf(st);
  }

private:
  ncore::wrappers::TensorCXX dev;
  novaStatus_t homeSt_{};
  ncore::wrappers::TensorCXX home;
};

} // namespace tests::tensor

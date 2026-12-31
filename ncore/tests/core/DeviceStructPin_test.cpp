/**
 * @file DeviceStructPin_test.cpp
 * @brief Contract pins for the @ref Device_ value and @ref DeviceTag enum.
 */

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <ncore/core/device.h>

#include <tests/common/Device.hpp>

namespace {

using tests::common::gpuReprForId;

/// Number of @ref DeviceTag enumerators.
constexpr uint8_t kNumDeviceTags = 3;

} // namespace

/// @brief DeviceTag is an unscoped uint8_t enum {CPU=0, GPU=1, Meta=2}.
TEST(DeviceStructPin, TagDomainIsUnscopedUint8) {
  static_assert(std::is_same_v<std::underlying_type_t<DeviceTag>, uint8_t>,
                "DeviceTag must be backed by uint8_t");
  static_assert(!std::is_scoped_enum_v<DeviceTag>,
                "DeviceTag must be unscoped");
  static_assert(std::is_convertible_v<DeviceTag, int>,
                "unscoped enum converts to int");

  static_assert(DeviceTag::DeviceCPU == 0);
  static_assert(DeviceTag::DeviceGPU == 1);
  static_assert(DeviceTag::DeviceMeta == 2);
}

/// @brief Device_ is a plain {tag, id, repr} struct.
TEST(DeviceStructPin, StructLayoutTagIdRepr) {
  static_assert(std::is_standard_layout_v<Device_>);
  static_assert(std::is_same_v<decltype(&Device_::tag), DeviceTag Device_::*>);
  static_assert(std::is_same_v<decltype(&Device_::id), int32_t Device_::*>);
  static_assert(
      std::is_same_v<decltype(&Device_::repr), const char *Device_::*>);
  static_assert(offsetof(Device_, tag) == 0);
  EXPECT_EQ(kDeviceCPU.id, 0);
  EXPECT_EQ(kDeviceGPU.id, -1);
  EXPECT_EQ(kDeviceMeta.id, 0);

  constexpr Device_ kProbe{
      .tag = DeviceTag::DeviceCPU,
      .id = 0,
      .repr = "x",
  };
  static_assert(kProbe.tag == DeviceTag::DeviceCPU);
  static_assert(kProbe.repr[0] == 'x');
}

/// @brief Canonical k* device repr strings.
TEST(DeviceStructPin, CanonicalReprStrings) {
  EXPECT_EQ(kDeviceCPU.tag, DeviceTag::DeviceCPU);
  EXPECT_STREQ(kDeviceCPU.repr, "'cpu'");

  EXPECT_EQ(kDeviceMeta.tag, DeviceTag::DeviceMeta);
  EXPECT_STREQ(kDeviceMeta.repr, "'meta'");

  EXPECT_EQ(kDeviceGPU.tag, DeviceTag::DeviceGPU);
  EXPECT_EQ(kDeviceGPU.repr, nullptr);
  // Explicit ordinals render without requiring a visible device.
  const Device_ onGpu0{
      .tag = DeviceTag::DeviceGPU,
      .id = 0,
      .repr = nullptr,
  };
  const Device_ onGpu1{
      .tag = DeviceTag::DeviceGPU,
      .id = 1,
      .repr = nullptr,
  };
  EXPECT_STREQ(device_repr(onGpu0), gpuReprForId(0).c_str());
  EXPECT_STREQ(device_repr(onGpu1), gpuReprForId(1).c_str());
  EXPECT_STREQ(device_repr(kDeviceGPU), gpuReprForId(get_device_id()).c_str());
}

/// @brief Strict identity includes tag and ordinal. Operators compare tags.
TEST(DeviceStructPin, StrictIdentityAndTagOnlyOperatorsAreDistinct) {
  constexpr Device_ kBareCPU{
      .tag = DeviceTag::DeviceCPU,
      .id = 0,
      .repr = nullptr,
  };
  constexpr Device_ kCustomCPU{
      .tag = DeviceTag::DeviceCPU,
      .id = 0,
      .repr = "my-cpu",
  };
  constexpr Device_ kGpuSameStrings{
      .tag = DeviceTag::DeviceGPU,
      .id = 0,
      .repr = "'cpu'",
  };
  constexpr Device_ kGpu1{
      .tag = DeviceTag::DeviceGPU,
      .id = 1,
      .repr = nullptr,
  };

  // Repr does not participate in either identity predicate.
  EXPECT_TRUE(device_equal(kDeviceCPU, kBareCPU));
  EXPECT_TRUE(device_equal(kBareCPU, kCustomCPU));
  EXPECT_TRUE(device_tag_equal(kDeviceCPU, kCustomCPU));

  // Strict identity includes ordinal while tag comparisons do not.
  EXPECT_FALSE(device_equal(kGpuSameStrings, kGpu1));
  EXPECT_FALSE(device_equal(kDeviceGPU, kGpuSameStrings));
  EXPECT_TRUE(device_tag_equal(kGpuSameStrings, kGpu1));
  EXPECT_TRUE(device_tag_equal(kDeviceGPU, kGpuSameStrings));
  // C++ operators are deliberately tag-only, unlike device_equal.
  EXPECT_EQ(kDeviceCPU, kBareCPU);
  EXPECT_EQ(kBareCPU, kCustomCPU);
  EXPECT_EQ(kGpuSameStrings, kGpu1);
  EXPECT_FALSE(kGpuSameStrings != kGpu1);
  EXPECT_EQ(kDeviceGPU, kGpuSameStrings);

  // Different tag, identical strings -> not equal.
  EXPECT_NE(kDeviceCPU, kGpuSameStrings);

  // Cross-tag inequality.
  EXPECT_NE(kDeviceCPU, kDeviceGPU);
  EXPECT_NE(kDeviceCPU, kDeviceMeta);
  EXPECT_NE(kDeviceGPU, kDeviceMeta);
}

/// @brief Null repr falls back to the canonical string for the tag.
TEST(DeviceStructPin, NullReprFallsBackToCanonical) {
  const Device_ bareCPU{
      .tag = DeviceTag::DeviceCPU,
      .id = 0,
      .repr = nullptr,
  };
  EXPECT_STREQ(device_repr(bareCPU), "'cpu'");
  EXPECT_EQ(bareCPU, kDeviceCPU);

  const Device_ bareGPU{
      .tag = DeviceTag::DeviceGPU,
      .id = -1,
      .repr = nullptr,
  };
  EXPECT_STREQ(device_repr(bareGPU), gpuReprForId(get_device_id()).c_str());
  EXPECT_EQ(bareGPU, kDeviceGPU);

  const Device_ bareMeta{
      .tag = DeviceTag::DeviceMeta,
      .id = 0,
      .repr = nullptr,
  };
  EXPECT_STREQ(device_repr(bareMeta), "'meta'");
  EXPECT_EQ(bareMeta, kDeviceMeta);

  // Non-null repr wins over the canonical fallback.
  constexpr Device_ kCustom{
      .tag = DeviceTag::DeviceCPU,
      .id = 0,
      .repr = "my-placement",
  };
  EXPECT_STREQ(device_repr(kCustom), "my-placement");
}

/// @brief Out-of-range tag yields "'unknown'" when repr is null.
TEST(DeviceStructPin, OutOfRangeTagYieldsUnknown) {
  const Device_ firstInvalid{
      .tag = static_cast<DeviceTag>(kNumDeviceTags), // 3
      .id = 0,
      .repr = nullptr,
  };
  EXPECT_STREQ(device_repr(firstInvalid), "'unknown'");

  const Device_ maxTag{
      .tag = static_cast<DeviceTag>(UINT8_MAX),
      .id = 0,
      .repr = nullptr,
  };
  EXPECT_STREQ(device_repr(maxTag), "'unknown'");
}

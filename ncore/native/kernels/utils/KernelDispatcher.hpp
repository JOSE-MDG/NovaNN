/**
 * @file KernelDispatcher.hpp
 * @brief Shared backend-resolution flow for native kernel launchers.
 *
 * @details
 * Every device-agnostic launcher is used to repeat the same
 * detection flow: cached kind, probe CUDA/HIP, run when exactly
 * one backend answers. That logic lives here exactly once.
 * Each operation keeps only its genuinely per-op data: the backend
 * entry points and the table saying which backends provide them.
 *
 * The launcher is a template so future operations can change
 * signatures freely: @p KernelFn and the forwarded arguments are
 * deduced at each call site, and this file never needs to change
 * for a new signature.
 */

#pragma once

#include <unordered_map>
#include <utility>

#include <ncore/core/device.h>
#include <ncore/core/status.h>

#include "common.hh"

namespace ncore::dispatch {

/**
 * @brief Resolve the active backend kernel and invoke it, optionally on
 *        a concrete GPU ordinal.
 *
 * @details
 * Mirrors the hand-written dispatchers: a cached detection kind is
 * used directly, otherwise CUDA/HIP availability is probed and the
 * request continues only when exactly one backend answers.  A null
 * table entry (backend not compiled for this op) or
 * @c NULL_DEVICE resolves to @ref novaDeviceNotInitialized;
 * anything else is @ref novaDeviceNotAvailable.
 *
 * When @p device_id is >= 0 and a GPU backend is compiled, the calling
 * thread's current device is switched to @p device_id before the
 * kernel runs and restored afterwards.  When @p device_id is < 0 (or
 * no GPU backend is compiled), no device switch is performed and the
 * kernel runs on whatever device is currently selected.  Passing a
 * negative ordinal is the CPU-only / legacy calling convention.
 *
 * @tparam KernelFn  Backend function pointer type (deduced). Must be
 *                   callable with @p args and return @c novaStatus_t.
 * @tparam Args      Launcher argument types (deduced, forwarded).
 *
 * @param[in] device_id  Runtime device ordinal to run on, or -1 to keep
 *                       the calling thread's current device.
 * @param[in] table      Backend table indexed by @c DeviceKind. Entries
 *                       for uncompiled backends must be @c nullptr.
 * @param[in] args       Arguments forwarded untouched to the backend
 *                       kernel.
 *
 * @return Whatever the backend kernel returns, or the detection
 *         / device-switch error when no backend can run or the device
 *         cannot be selected.
 *
 * @note Thread-safe as long as the backend kernels are: this flow
 *       keeps no state and only reads the detection cache.
 */
template <typename KernelFn, typename... Args>
novaStatus_t launch(int32_t device_id,
                    const std::unordered_map<DeviceKind, KernelFn> &table,
                    Args &&...args) {
  novaStatus_t status;

  auto run = [&](DeviceKind kind) -> novaStatus_t {
    if (kind != CUDA_DEVICE && kind != HIP_DEVICE && kind != NULL_DEVICE) {
      status.err = novaInvalidDevice;
      status.message = "Invalid device kind specified for kernel dispatch\n";
      return status;
    }
    const KernelFn kernel = table.at(kind);
    if (kernel == nullptr || kind == NULL_DEVICE) {
      status.err = novaDeviceNotInitialized;
      status.message = "No kernel available for the detected device; device "
                       "may not be initialized\n";
      return status;
    }
    return kernel(std::forward<Args>(args)...);
  };

#if defined(NOVA_HAS_CUDA) || defined(NOVA_HAS_HIP)
  if (device_id >= 0) {
    const int32_t previous = get_device_id();
    if (previous < 0) {
      return {.err = novaDeviceNotAvailable,
              .message = "The calling thread's current GPU could not be "
                         "read; the kernel was not launched.\n"};
    }
    const novaStatus_t selected = set_device(device_id);
    if (selected.err != novaSuccess) {
      return selected;
    }
    const novaStatus_t result = run(get_detected_device_kind());
    const novaStatus_t restored = set_device(previous);
    if (restored.err != novaSuccess) {
      if (result.err != novaSuccess) {
        return statusWithSecondaryFailure(
            result, restored.err,
            "restoring the calling thread's GPU after kernel launch");
      }
      return restored;
    }
    return result;
  }
#endif

  if (is_device_detection_done()) {
    return run(get_detected_device_kind());
  }

  if ((is_cuda_available() && !is_hip_available()) ||
      (!is_cuda_available() && is_hip_available())) {
    return run(get_detected_device_kind());
  }

  status.err = novaDeviceNotAvailable;
  status.message = "No compute device available; cannot launch kernel\n";
  return status;
}

} // namespace ncore::dispatch

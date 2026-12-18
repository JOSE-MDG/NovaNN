/**
 * @file device.h
 * @brief Public C API for device placement, backend queries, and
 *        inter-backend memory transfers.
 *
 * Device tiers:
 *
 * @li @c DeviceCPU - 0 - Host memory (default).
 * @li @c DeviceGPU - 1 - Accelerator memory (CUDA/ROCm).
 * @li @c DeviceMeta - 2 - Placeholder with no backing storage.
 *
 * META tensors carry dtype and shape metadata only; nothing is
 * allocated, which makes them useful for shape inference and graph
 * construction.
 */

#pragma once

#include <stdint.h>

#include <ncore/core/status.h>
#include <ncore/headeronly/macros.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @enum DeviceTag
 * @brief Target device tag for tensor data placement.
 *
 * Backed by a @c uint8_t underlying type (C23) to keep the footprint
 * small in frequently copied structs. The tag indexes transfer
 * dispatch; display text lives in @ref Device_.
 */
typedef enum DeviceTag : uint8_t {
  DeviceCPU = 0, ///< Host memory; accessible by all CPU kernels.
  DeviceGPU = 1, ///< Accelerator memory; requires GPU-capable backend.
  DeviceMeta = 2 ///< Placeholder; no data buffer is allocated.
} DeviceTag;

/**
 * @struct Device_
 * @brief Device value: tag plus the string shown in tensor reprs.
 *
 * The string includes its display quotes. A zero-initialized value has
 * a null string, which @ref device_repr() replaces with the canonical
 * one for its tag.
 */
typedef struct Device_ {
  DeviceTag tag;    ///< Numeric identity used by transfer dispatch.
  int32_t id;       ///< Backend ordinal; -1 when no device.
  const char *repr; ///< Display string, for example @c "'cuda:0'".
} Device_;

/**
 * @def DEVICE_CONST_SPEC
 * @brief Linkage and constness for the canonical device constants.
 *
 * C++ needs @c constexpr for the constants to initialize @c constexpr
 * arrays; C uses internal-linkage @c static const to avoid warning
 * about unused header objects.
 */
#ifdef __cplusplus
#define DEVICE_CONST_SPEC inline constexpr
#else
#define DEVICE_CONST_SPEC [[maybe_unused]] static const
#endif

DEVICE_CONST_SPEC Device_ kDeviceCPU = {
    .tag = DeviceCPU, .id = 0, .repr = "'cpu'"};
/**
 * @brief GPU sentinel: current device at the point of use.
 *
 * A value with @c id -1 resolves through @ref normalize_device() before
 * it reaches storage. A tensor bound to a concrete GPU carries its own
 * @c id, so the same constant can render @c 'cuda:1' without changing it.
 */
DEVICE_CONST_SPEC Device_ kDeviceGPU = {
    .tag = DeviceGPU, .id = -1, .repr = nullptr};
DEVICE_CONST_SPEC Device_ kDeviceMeta = {
    .tag = DeviceMeta, .id = 0, .repr = "'meta'"};

#undef DEVICE_CONST_SPEC

/**
 * @brief Compare device identity: tag and ordinal.
 *
 * The display string never takes part. Use @ref device_tag_equal for
 * capability questions such as "is this a GPU?" where the ordinal is
 * irrelevant: a concrete GPU tensor must still answer true against the
 * @ref kDeviceGPU sentinel.
 *
 * @param[in] a  First device.
 * @param[in] b  Second device.
 * @return @c true when tag and ordinal both match.
 */
static inline bool device_equal(Device_ a, Device_ b) {
  return a.tag == b.tag && a.id == b.id;
}

/**
 * @brief Compare only the device tags.
 *
 * @param[in] a  First device.
 * @param[in] b  Second device.
 * @return @c true when the tags match.
 */
static inline bool device_tag_equal(Device_ a, Device_ b) {
  return a.tag == b.tag;
}

/**
 * @enum DeviceKind
 * @brief Runtime backend used for GPU operations.
 *
 * Sequential values so they index directly into dispatch tables.
 * Backed by @c uint8_t for the same reason as @ref DeviceTag.
 */
typedef enum DeviceKind : uint8_t {
  CUDA_DEVICE = 0, ///< NVIDIA CUDA runtime backend.
  HIP_DEVICE = 1,  ///< AMD ROCm HIP runtime backend.
  NULL_DEVICE = 2  ///< No supported GPU backend detected.
} DeviceKind;

/**
 * @enum TransferKind
 * @brief Device-agnostic memory transfer direction.
 *
 * Mirrors the copy directions of CUDA and HIP without exposing their
 * runtime-local enums. Values 1-3 match @c cudaMemcpyKind and
 * @c hipMemcpyKind, so dispatching needs no translation. @c deviceMemcpyNone
 * is the zero sentinel for (src, dst) pairs that carry no transfer; the
 * @ref transf_dispatch table (in @ref device.c) maps each pair to a value
 * here and leaves the meaningless pairs at this sentinel. The sentinel is
 * never dispatched: the guards in @ref transfer_to reject those pairs
 * before the lookup, and the backend rejects an out-of-range direction.
 */
typedef enum TransferKind : uint8_t {
  deviceMemcpyNone = 0,          ///< No transfer; the (src, dst) pair is meaningless.
  deviceMemcpyHostToDevice = 1,  ///< Copy from host memory into device memory.
  deviceMemcpyDeviceToHost = 2,  ///< Copy from device memory into host memory.
  deviceMemcpyDeviceToDevice = 3 ///< Copy between two device-memory buffers.
} TransferKind;

/// @brief Forward declaration; the full type lives in @c tensor.h.
struct Tensor;

/// @brief Type alias for the Tensor struct.
typedef struct Tensor Tensor;

/// @brief Pointer-to-Tensor type alias, commonly used for gradient tensors.
typedef Tensor *TensorGrad;

/**
 * @brief Check whether a GPU backend is available.
 *
 * The first call performs the actual runtime probe and only a
 * successful probe is cached: later calls for the same kind return
 * from the cache without touching the runtime API, while a different
 * kind, or any call after a failed probe, probes again. This assumes
 * a single GPU vendor per process (CUDA _or_ HIP, never both).
 *
 * @param[in] kind     Requested backend kind.  Must be a valid
 *                     @ref DeviceKind value.
 * @param[in] verbose  If @c true, backend detection may print runtime
 *                     diagnostics to @c stdout.
 * @return @c true when the requested backend reports an available
 *         device.  @c false otherwise, including when
 *         @c NOVA_HAS_CUDA / @c NOVA_HAS_HIP are not defined.
 *
 * Thread-safe: the cache is mutex-protected and initialized through
 * @c call_once/@c InitOnceExecuteOnce.
 */
bool is_device_available(DeviceKind kind, bool verbose);

/**
 * @brief Check whether CUDA is available.
 *
 * Calls @ref is_device_available(CUDA_DEVICE, false), so no
 * diagnostics get printed.
 *
 * @return @c true when CUDA reports an available device.
 */
bool is_cuda_available();

/**
 * @brief Check whether HIP is available.
 *
 * Calls @ref is_device_available(HIP_DEVICE, false), so no
 * diagnostics get printed.
 *
 * @return @c true when HIP reports an available device.
 */
bool is_hip_available();

/**
 * @brief Transfer memory between device backends.
 *
 * Resolves the @ref TransferKind from @ref transf_dispatch for the
 * @c (src, dst) pair and forwards to @c deviceTransfer() (declared in
 * @ref ffi.hpp). The dispatch table is statically initialized in
 * @ref device.c.
 *
 * @param[in]  src       Source device placement.
 * @param[in]  dst       Target device placement.
 * @param[in]  src_buf   Source buffer, valid for at least @p bytes
 *                       in the source memory space.
 * @param[out] dst_buf   Destination buffer, valid for at least
 *                       @p bytes in the destination memory space.
 * @param[in]  bytes        Number of bytes to transfer.  Must be > 0.
 * @param[in]  non_blocking Skip the host wait on host-involving copies.
 *
 * @return @ref novaStatus_t: @ref novaSuccess on success, an error
 *         status with a descriptive message otherwise.
 *
 * @note @c CPU to @c CPU is rejected with
 *       @ref novaInvalidTransfDirection; use @c memcpy() or
 *       @ref deepcopy() for host-to-host copies.
 * @note Read-only dispatch table after initialization, safe to call
 *       from multiple threads.
 */
NCORE_HOST_DEVICE novaStatus_t transfer_to(Device_ src, Device_ dst,
                                           const void *src_buf, void *dst_buf,
                                           size_t bytes, bool non_blocking);

/** @brief Record completion of one GPU's engine stream.
 *
 * The event is recorded on the engine stream of @p device_id and the
 * opaque handle is returned through @p event. Consumer streams on any
 * GPU can then wait on it with @ref device_event_wait(). The caller
 * owns the handle and must release it with @ref device_event_destroy().
 *
 * @param[in]  device_id  GPU ordinal owning the engine stream.
 * @param[out] event      Receives the opaque event handle. Must not be
 *                        nullptr and must point to an empty slot.
 * @return @ref novaSuccess on success, @ref novaInvalidPointer when
 *         @p event is nullptr, @ref novaInvalidValue when the output
 *         slot is not empty, or a backend status on failure.
 */
novaStatus_t device_event_record(int32_t device_id, void **event);

/**
 * @brief Make one GPU's engine stream wait for an event.
 *
 * Enqueues a wait on the engine stream of @p device_id for @p event,
 * which may have been recorded on any GPU's engine stream. This is the
 * supported cross-device ordering primitive.
 *
 * @param[in] device_id  GPU ordinal whose engine stream waits.
 * @param[in]  event     Opaque event previously recorded.
 * @return @ref novaSuccess on success, @ref novaInvalidPointer when
 *         @p event is nullptr, or a backend status on failure.
 */
novaStatus_t device_event_wait(int32_t device_id, void *event);

/**
 * @brief Destroy an event created by @ref device_event_record().
 *
 * Releases the opaque event handle and clears the caller's slot on
 * success.
 *
 * @param[in]  owner_device_id  GPU ordinal that owns the event.
 * @param[out] event            Pointer to the event handle slot; set to
 *                              nullptr on successful destruction. May be
 *                              nullptr when the slot is already empty.
 * @return @ref novaSuccess on success (also when the slot was empty),
 *         @ref novaInvalidPointer when @p event is nullptr.
 */
novaStatus_t device_event_destroy(int32_t owner_device_id, void **event);

/**
 * @brief Return the number of GPU devices detected in this process.
 *
 * Forces detection on the first call and reuses the successful probe
 * afterwards. Zero means no backend is compiled, no device is visible,
 * or the runtime probe failed. The result is the detected count, which
 * can exceed the executable cap used for tensor placement.
 *
 * @return Detected device count, or zero when no device is usable.
 */
int32_t get_device_count();

/**
 * @brief Select the current GPU device for the calling host thread.
 *
 * @details
 * Validates @p device_id against the detected count and the executable
 * cap, then delegates to @c cudaSetDevice or @c hipSetDevice. The
 * current device is thread-local in both runtimes. Does not synchronize
 * and does not affect other host threads.
 *
 * @param[in] device_id  Runtime ordinal to select.
 * @return @ref novaStatus_t: @ref novaSuccess on success,
 *         @ref novaInvalidDeviceId when out of range,
 *         @ref novaDeviceNotAvailable when no GPU is detected, or
 *         @ref novaBackendNotCompiled.
 */
novaStatus_t set_device(int32_t device_id);

/**
 * @brief Return the calling thread's current runtime GPU ordinal.
 *
 * @details
 * Delegates to `cudaGetDevice` or `hipGetDevice`. The process snapshot's
 * `default_id` is only a repr fallback and is not updated by
 * @ref set_device(). A @ref Device_ value may carry its own ordinal;
 * this function supplies the id when the value has the @c -1 sentinel.
 *
 * @return Current runtime ordinal, or @c -1 when no GPU is available.
 */
int32_t get_device_id(void);

/**
 * @brief Resolve a device value to one this process can place data on.
 *
 * @details
 * Used by every tensor creation path before storage is touched. CPU and
 * meta normalize to ordinal zero. A GPU sentinel resolves from the
 * detection snapshot; a concrete GPU ordinal is checked against the
 * detected count first and the executable limit second, so inspection
 * of a higher ordinal stays possible through @ref print_device_info.
 *
 * @param[in,out] device  Device to normalize in place. Must not be nullptr.
 * @return @ref novaSuccess, @ref novaDeviceNotAvailable when no GPU was
 *         detected, @ref novaInvalidDeviceId for a rejected ordinal, or
 *         @ref novaInvalidDevice for an unknown tag.
 */
novaStatus_t normalize_device(Device_ *device);

/**
 * @brief Print detailed or concise information about one GPU device.
 *
 * Only @ref kDeviceGPU is queryable. The ordinal names the device to
 * inspect and is validated against the detected count, not against the
 * executable cap, so a second ordinal can be examined on a multi-device
 * machine while placement there is still refused.
 *
 * @param[in] device   GPU device whose ordinal selects the device.
 * @param[in] verbose  If @c true, print the detailed block.
 * @return @ref novaSuccess on success, @ref novaInvalidValue for a
 *         non-GPU device, @ref novaDeviceNotAvailable when no GPU was
 *         detected, or @ref novaInvalidDeviceId for an out-of-range
 *         ordinal.
 */
novaStatus_t print_device_info(Device_ device, bool verbose);

/**
 * @brief Return the cached device kind from the last detection.
 *
 * @return The detected @ref DeviceKind, or @c NULL_DEVICE if no
 *         detection has occurred or no GPU was found.
 */
DeviceKind get_detected_device_kind();

/**
 * @brief Check whether device detection has already run.
 *
 * @return @c true after any of the availability functions completed
 *         at least once.
 */
bool is_device_detection_done();

/**
 * @brief Return the display string of a device.
 *
 * A GPU value renders from its @c id, or from @ref get_device_id() when
 * the value carries no ordinal, so the number tracks the real device.
 * Other values use their own string, then the canonical one for the
 * tag. Out-of-range tags yield @c "'unknown'". The returned GPU string
 * lives in a thread-local buffer valid until the next call.
 *
 * @param[in] device  Device to query.
 * @return Display string, never @c nullptr.
 */
const char *device_repr(Device_ device);

#ifdef __cplusplus
} // extern "C"

/// @brief Compare device tags. Ordinals do not take part.
inline bool operator==(Device_ a, Device_ b) { return device_tag_equal(a, b); }
/// @brief Compare device tags. Ordinals do not take part.
inline bool operator!=(Device_ a, Device_ b) { return !device_tag_equal(a, b); }
#endif

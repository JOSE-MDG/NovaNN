/**
 * @file device.c
 * @brief Device-backend detection, dispatch-table setup, and
 *        inter-backend memory transfers for the core C layer.
 *
 * @details
 * Glue layer for the public device API declared in @ref device.h.
 * Detection is delegated to backend-specific modules
 * (@c DetectCudaDevice.cpp, @c DetectHipDevice.cpp); transfers are
 * routed through @ref transfer_to(), which resolves the copy
 * direction from the startup-initialized @ref transf_dispatch table
 * and forwards to the C-callable @c deviceTransfer() wrapper.  This
 * indirection means application code never needs to @c #include CUDA
 * or HIP headers directly.
 *
 * Device detection runs once and the successful probe is cached in
 * @ref device_snapshot: a process only ever uses a single GPU vendor
 * (CUDA or HIP), so repeated runtime probes would buy nothing. Writers
 * take @ref runtime_flags_mtx behind a platform one-shot initializer
 * and publish @c done last with release ordering; readers use acquire
 * ordering and never observe a half-filled snapshot. A failed probe is
 * not cached, so a later call can retry it.
 *
 * @see device.h              Public API declarations.
 * @see DetectCudaDevice.cpp  CUDA detection implementation.
 * @see DetectHipDevice.cpp   HIP detection implementation.
 * @see status.h              novaStatus_t struct.
 * @see ffi.hpp               C-callable deviceTransfer() wrapper.
 */

#include <stdatomic.h>
#include <stdio.h>

#include <ncore/core/device.h>
#include <ncore/core/status.h>
#include <ncore/headeronly/macros.h>
#include <ncore/headeronly/mtx.h>

/**
 * @brief Transfer memory between address spaces via the active GPU
 *        backend.
 *
 * @details
 * Defined in @c ncore/memory/csrc/ffi.cpp; dispatches to CUDA or HIP
 * based on the runtime-detected GPU kind.
 *
 * @param[in]  src   Pointer to the source buffer.
 * @param[out] dst   Pointer to the destination buffer.
 * @param[in]  kind  Copy direction (@ref TransferKind).
 * @param[in]  bytes        Number of bytes to transfer.
 * @param[in]  stream       Nullable CUDA or HIP stream ordering the copy. Null
 *                          selects the device engine stream.
 * @param[in]  non_blocking Skip the host wait on host-involving copies.
 *
 * @return @ref novaStatus_t with @c err set to @ref novaSuccess on
 *         success, or an appropriate error code on failure.
 */
extern novaStatus_t deviceTransfer(const void *src, void *dst,
                                   TransferKind kind, size_t bytes,
                                   void *stream, bool non_blocking,
                                   int32_t device_id);
extern novaStatus_t devicePeerTransfer(const void *src, void *dst, size_t bytes,
                                       int32_t src_id, int32_t dst_id);

/**
 * @var device_table
 * @brief Canonical device values indexed by tag.
 *
 * A zero-initialized device has no string of its own; the accessor
 * falls back to these constants instead of embedding duplicate text.
 */
static const Device_ *const device_table[3] = {
    [DeviceCPU] = &kDeviceCPU,
    [DeviceGPU] = &kDeviceGPU,
    [DeviceMeta] = &kDeviceMeta,
};

/**
 * @def GPU_DEVICE_PREFIX
 * @brief Backend name used to render a GPU device.
 *
 * The build selects one GPU vendor, so the prefix is fixed at compile
 * time while the ordinal comes from the device value or the runtime.
 */
#ifdef NOVA_HAS_HIP
#define GPU_DEVICE_PREFIX "hip"
#elifdef NOVA_HAS_CUDA
#define GPU_DEVICE_PREFIX "cuda"
#else
#define GPU_DEVICE_PREFIX nullptr
#endif

/**
 * @brief Return the display string of a device.
 *
 * @param[in] device  Device to query.
 * @return Display string, never @c nullptr.
 */
const char *device_repr(Device_ device) {
  if (device.tag == DeviceGPU) {
    if (GPU_DEVICE_PREFIX == nullptr) {
      return "'null'";
    }
    if (device.id < -1) {
      return "'null'";
    }
    const int32_t id = (device.id == -1) ? get_device_id() : device.id;
    if (id < 0) {
      return "'null'";
    }
#if defined(NOVA_HAS_HIP) || defined(NOVA_HAS_CUDA)
    static thread_local char buf[32];
    snprintf(buf, sizeof(buf), "'%s:%d'", GPU_DEVICE_PREFIX, id);
    return buf;
#else
    return "'null'";
#endif
  }
  if (device.repr != nullptr) {
    return device.repr;
  }
  if ((unsigned)device.tag >= 3) {
    return "'unknown'";
  }
  return device_table[device.tag]->repr;
}

#ifdef NOVA_HAS_CUDA

/**
 * @brief Probe the CUDA runtime for the number of devices.
 *
 * @details
 * Defined in @c ncore/native/cuda/DetectCudaDevice.cpp. The probe is
 * pure: it allocates nothing, prints nothing and selects no device.
 *
 * @param[out] count  Receives the device count when the runtime
 *                    answered, including zero devices.
 * @return @ref novaSuccess when the probe completed, an error status
 *         when the runtime could not be queried.
 */
extern novaStatus_t probeCudaDevice(int32_t *count);

/**
 * @brief Select the current CUDA device for the calling host thread.
 * @param[in] device_id Runtime ordinal.
 * @return Status from the CUDA backend.
 */
extern novaStatus_t setCudaDeviceId(int32_t device_id);

/**
 * @brief Query the calling host thread's current CUDA ordinal.
 * @param[out] device_id Receives the ordinal, or -1 on error.
 * @return Status from the CUDA backend.
 */
extern novaStatus_t getCudaDeviceId(int32_t *device_id);

/**
 * @brief Print CUDA properties for one ordinal to stdout.
 *
 * @details
 * Defined in @c ncore/native/cuda/DetectCudaDeviceInfo.cpp.
 *
 * @param[in] device_id  Ordinal to inspect.
 * @param[in] verbose    If @c true, print the full property block.
 * @return @ref novaStatus_t with the result of the query.
 */
extern novaStatus_t printCudaDeviceInfo(int32_t device_id, bool verbose);

#endif /* NOVA_HAS_CUDA */

#ifdef NOVA_HAS_HIP

/**
 * @brief Probe the HIP runtime for the number of devices.
 *
 * @details
 * Defined in @c ncore/native/hip/DetectHipDevice.cpp. The probe is
 * pure: it allocates nothing, prints nothing and selects no device.
 *
 * @param[out] count  Receives the device count when the runtime
 *                    answered, including zero devices.
 * @return @ref novaSuccess when the probe completed, an error status
 *         when the runtime could not be queried.
 */
extern novaStatus_t probeHipDevice(int32_t *count);

/**
 * @brief Select the current HIP device for the calling host thread.
 * @param[in] device_id Runtime ordinal.
 * @return Status from the HIP backend.
 */
extern novaStatus_t setHipDeviceId(int32_t device_id);

/**
 * @brief Query the calling host thread's current HIP ordinal.
 * @param[out] device_id Receives the ordinal, or -1 on error.
 * @return Status from the HIP backend.
 */
extern novaStatus_t getHipDeviceId(int32_t *device_id);

/**
 * @brief Print HIP properties for one ordinal to stdout.
 *
 * @details
 * Defined in @c ncore/native/hip/DetectHipDeviceInfo.cpp.
 *
 * @param[in] device_id  Ordinal to inspect.
 * @param[in] verbose    If @c true, print the full property block.
 * @return @ref novaStatus_t with the result of the query.
 */
extern novaStatus_t printHipDeviceInfo(int32_t device_id, bool verbose);

#endif /* NOVA_HAS_HIP */

/**
 * @struct DeviceDetectionSnapshot_
 * @brief Cached outcome of the one successful backend probe.
 *
 * @details
 * The writer fills @c kind, @c count and @c default_id under
 * @ref runtime_flags_mtx, then publishes @c done with release ordering.
 * Readers acquire @c done before reading any other member, so a visible
 * snapshot is always complete. A failed probe leaves @c done unset and
 * may be retried by a later call.
 */
typedef struct DeviceDetectionSnapshot_ {
  DeviceKind kind;    ///< Backend that answered the probe.
  int32_t count;      ///< Number of devices that backend reported.
  int32_t default_id; ///< First detected ordinal, used as a fallback.
  _Atomic bool done;  ///< Published last; guards every other member.
} DeviceDetectionSnapshot;

/**
 * @var device_snapshot
 * @brief Process-wide detection result, initially empty.
 */
static DeviceDetectionSnapshot device_snapshot = {
    .kind = NULL_DEVICE, .count = 0, .default_id = -1, .done = false};

#ifdef __linux__
/**
 * @var runtime_flags_once
 * @brief C11 @c call_once guard so @ref runtime_flags_mtx is
 *        initialized exactly once, even under concurrent access.
 */
static once_flag runtime_flags_once = {};
#elifdef _WIN64
/**
 * @var runtime_flags_once
 * @brief Windows one-time initialization guard so
 *        @ref runtime_flags_mtx is initialized exactly once.
 */
static INIT_ONCE runtime_flags_once = INIT_ONCE_STATIC_INIT;
#endif

/**
 * @var runtime_flags_mtx
 * @brief Mutex protecting writes to @ref device_snapshot.
 *
 * @details
 * Portable @c MTX_T storage (@c mtx_t on Linux, @c CRITICAL_SECTION on
 * Windows), initialized lazily via @ref init_runtime_flags_lock() through
 * the platform one-shot guard. Only taken for write operations; reads are
 * safe without locking due to the single-writer pattern. Use
 * @c MTX_LOCK/@c MTX_UNLOCK to access it.
 */
static MTX_T runtime_flags_mtx;

#ifdef __linux__
/**
 * @brief Lazy initializer for @ref runtime_flags_mtx.
 *
 * @details
 * Passed to C11 @c call_once so that the mutex is created exactly
 * once, regardless of how many threads race to call detection
 * functions.  The return value of @c mtx_init is discarded
 * (@c (void) cast) because the C11 mutex API does not provide a
 * meaningful error path for @c mtx_plain.
 */
static void init_runtime_flags_lock() {
  (void)mtx_init(&runtime_flags_mtx, mtx_plain);
}
#elifdef _WIN64
/**
 * @brief Lazy initializer for @ref runtime_flags_mtx.
 *
 * @details
 * Passed to Windows @c InitOnceExecuteOnce so that the critical
 * section is created exactly once, regardless of how many threads
 * race to call detection functions.
 */
static BOOL CALLBACK init_runtime_flags_lock(PINIT_ONCE once, PVOID param,
                                             PVOID *ctx) {
  (void)once;
  (void)param;
  (void)ctx;
  InitializeCriticalSection(&runtime_flags_mtx);
  return TRUE;
}
#endif

/**
 * @var transf_dispatch
 * @brief Lookup table mapping (src, dst) device pairs to a transfer
 *        kind.
 *
 * @details
 * 3x3 matrix indexed by @ref DeviceTag (@c DeviceCPU=0,
 * @c DeviceGPU=1, @c DeviceMeta=2).  Initialized by
 * @ref init_transf_dispatch() at program startup and read-only
 * afterwards, so it is safe to access from any thread.
 *
 * Only three entries are populated: CPU to GPU, GPU to CPU and GPU
 * to GPU.  Every other entry stays zero and is reported as
 * @ref novaInvalidTransfDirection by @ref transfer_to().
 *
 * @see init_transf_dispatch()
 * @see transfer_to()
 * @see TransferKind
 */
static TransferKind transf_dispatch[3][3] = {};

/**
 * @brief Populate the transfer dispatch table at program startup.
 *
 * @details
 * Runs once through @c INITIALIZE before any thread can call
 * @ref transfer_to(), so no locking is needed.  Entries involving
 * @c DeviceMeta and host-to-host stay zero: those pairs are
 * meaningless here (host-to-host copies belong to @c memcpy(), META
 * has no backing storage).
 *
 * @see transf_dispatch
 * @see transfer_to()
 */
INITIALIZE(init_transf_dispatch) {
  transf_dispatch[DeviceGPU][DeviceCPU] = deviceMemcpyDeviceToHost;
  transf_dispatch[DeviceCPU][DeviceGPU] = deviceMemcpyHostToDevice;
  transf_dispatch[DeviceGPU][DeviceGPU] = deviceMemcpyDeviceToDevice;
}

/**
 * @brief Force the one successful backend probe for this process.
 *
 * @details
 * Probes CUDA first, then HIP, and caches only a probe that answered
 * with at least one device. Failed probes stay uncached so a later call
 * can retry them. The writer holds @ref runtime_flags_mtx and publishes
 * @c done last with release ordering; an acquiring reader therefore
 * never sees a kind, count or default id from an unfinished probe.
 *
 * A multi-device result emits one process-wide warning because this
 * phase still executes tensor work on ordinal 0. The message is printed
 * inside the single successful probe, so repeated detection cannot
 * duplicate it.
 *
 * @param[in] verbose  If @c true, print device information after the
 *                     first successful probe.
 */
static void ensure_device_detection(bool verbose) {
  if (atomic_load_explicit(&device_snapshot.done, memory_order_acquire)) {
    return;
  }
#ifdef __linux__
  call_once(&runtime_flags_once, init_runtime_flags_lock);
#elifdef _WIN64
  InitOnceExecuteOnce(&runtime_flags_once, init_runtime_flags_lock, nullptr,
                      nullptr);
#endif

  bool detected = false;
  MTX_LOCK(&runtime_flags_mtx);
  if (!atomic_load_explicit(&device_snapshot.done, memory_order_relaxed)) {
    DeviceKind kind = NULL_DEVICE;
    int32_t count = 0;
#ifdef NOVA_HAS_CUDA
    int32_t cuda_count = 0;
    if (probeCudaDevice(&cuda_count).err == novaSuccess && cuda_count > 0) {
      kind = CUDA_DEVICE;
      count = cuda_count;
    }
#endif
#ifdef NOVA_HAS_HIP
    if (kind == NULL_DEVICE) {
      int32_t hip_count = 0;
      if (probeHipDevice(&hip_count).err == novaSuccess && hip_count > 0) {
        kind = HIP_DEVICE;
        count = hip_count;
      }
    }
#endif
    if (kind != NULL_DEVICE) {
      device_snapshot.kind = kind;
      device_snapshot.count = count;
      device_snapshot.default_id = 0;
      if (count > 1) {
        printf(
            NCORE_LOG_PREFIX NCORE_LOG_YELLOW
            " [Device] WARNING: %d GPU devices detected; execution is "
            "limited to NCORE_COMPILE_TIME_MAX_GPUS ordinals." NCORE_LOG_RESET
            "\n",
            count);
      }
      detected = true;
      atomic_store_explicit(&device_snapshot.done, detected,
                            memory_order_release);
    }
  }
  MTX_UNLOCK(&runtime_flags_mtx);

  if (detected && verbose) {
    (void)print_device_info(kDeviceGPU, true);
  }
}

/**
 * @brief Check whether a GPU device backend is available.
 *
 * @details
 * Forces detection once, then answers from the cached backend kind.
 * The verbose flag only affects the first successful probe, which can
 * print device information to @c stdout.
 *
 * @param[in] kind     Requested backend kind.
 * @param[in] verbose  If @c true, print information after detection.
 * @return @c true when the requested backend has an available device.
 *
 * @see is_cuda_available()          Convenience wrapper for @c CUDA_DEVICE.
 * @see is_hip_available()           Convenience wrapper for @c HIP_DEVICE.
 * @see get_device_count()           Number of detected devices.
 */
bool is_device_available(DeviceKind kind, bool verbose) {
  ensure_device_detection(verbose);
  if (!atomic_load_explicit(&device_snapshot.done, memory_order_acquire)) {
    return false;
  }
  return (kind == device_snapshot.kind);
}

/**
 * @brief Check whether CUDA has an available device.
 *
 * @return @c true when detection selected CUDA.
 *
 * @see is_device_available()
 * @see is_hip_available()
 */
bool is_cuda_available() { return is_device_available(CUDA_DEVICE, false); }

/**
 * @brief Check whether HIP has an available device.
 *
 * @return @c true when detection selected HIP.
 *
 * @see is_device_available()
 * @see is_cuda_available()
 */
bool is_hip_available() { return is_device_available(HIP_DEVICE, false); }

/**
 * @brief Transfer memory between device backends.
 *
 * @details
 * Looks up the @ref TransferKind from @ref transf_dispatch with the
 * (src, dst) pair as indices, then forwards the request to
 * @c deviceTransfer() (declared in @ref ffi.hpp).
 *
 * @param[in]  src      Source device placement.
 * @param[in]  dst      Target device placement.
 * @param[in]  src_buf  Pointer to the source buffer, valid for at
 *                      least @p bytes in the source memory space.
 * @param[out] dst_buf  Pointer to the destination buffer, valid for
 *                      at least @p bytes in the destination memory
 *                      space.
 * @param[in]  bytes        Number of bytes to transfer.  Must be > 0.
 * @param[in]  non_blocking Skip the host wait on host-involving copies.
 *
 * @return @ref novaStatus_t with @c err set to @ref novaSuccess on
 *         success, or an error status with a descriptive @c message on
 *         failure.
 *
 * @pre  Both buffers must point to memory regions of at least
 *       @p bytes in their respective address spaces.
 * @pre  @p src and @p dst must be @c DeviceCPU or @c DeviceGPU.
 *       Host-to-host pairs are rejected with
 *       @ref novaInvalidTransfDirection; use @c memcpy() for those.
 *
 * @see deviceTransfer()  Low-level C-callable copy wrapper.
 * @see transf_dispatch   Lookup table mapping device pairs to
 *                        transfer directions.
 */
novaStatus_t transfer_to(Device_ src, Device_ dst, const void *src_buf,
                         void *dst_buf, size_t bytes, bool non_blocking) {
  if (device_tag_equal(src, kDeviceCPU) && device_tag_equal(dst, kDeviceCPU)) {
    novaStatus_t status;
    status.err = novaInvalidTransfDirection;
    status.message = "Cannot transfer data between host and host; use "
                     "memcpy() instead\n";
    return status;
  }
  if (src.tag > DeviceMeta || dst.tag > DeviceMeta) {
    novaStatus_t status;
    status.err = novaInvalidTransfDirection;
    status.message = "Cannot transfer data from/to an unknown device; only "
                     "DeviceCPU/DeviceGPU are supported here.\n";
    return status;
  }
  if (src.tag != DeviceCPU && src.tag != DeviceGPU) {
    return (novaStatus_t){
        .err = novaInvalidTransfDirection,
        .message = "Transfers support only CPU and GPU memory.\n",
    };
  }
  if (dst.tag != DeviceCPU && dst.tag != DeviceGPU) {
    return (novaStatus_t){
        .err = novaInvalidTransfDirection,
        .message = "Transfers support only CPU and GPU memory.\n",
    };
  }
  if (src.tag == DeviceGPU) {
    const novaStatus_t status = normalize_device(&src);
    if (status.err != novaSuccess) {
      return status;
    }
  }
  if (dst.tag == DeviceGPU) {
    const novaStatus_t status = normalize_device(&dst);
    if (status.err != novaSuccess) {
      return status;
    }
  }

  const TransferKind kind = transf_dispatch[src.tag][dst.tag];
  if (kind == deviceMemcpyDeviceToDevice && src.id != dst.id) {
    return devicePeerTransfer(src_buf, dst_buf, bytes, src.id, dst.id);
  }
  int32_t device_id = -1;
  if (kind == deviceMemcpyDeviceToHost) {
    device_id = src.id;
  } else if (kind == deviceMemcpyHostToDevice) {
    device_id = dst.id;
  } else if (kind == deviceMemcpyDeviceToDevice && src.tag == DeviceGPU) {
    device_id = src.id;
  }
  return deviceTransfer(src_buf, dst_buf, kind, bytes, nullptr, non_blocking,
                        device_id);
}

/**
 * @brief Return the number of detected GPU devices.
 *
 * @details
 * Forces detection on the first call. A runtime that answers with no
 * device, a failed probe and a build without a GPU backend all yield
 * zero. A successful probe is cached, so later calls are cheap.
 *
 * @return Detected device count, or zero when no device is usable.
 */
int32_t get_device_count() {
  ensure_device_detection(false);
  if (!atomic_load_explicit(&device_snapshot.done, memory_order_acquire)) {
    return 0;
  }
  return device_snapshot.count;
}

/**
 * @brief Select the current GPU device for the calling host thread.
 *
 * @details
 * Validates @p device_id against the detected count and
 * @ref NCORE_COMPILE_TIME_MAX_GPUS, then calls the backend. The current
 * device is thread-local; other host threads are unaffected. Does not
 * synchronize.
 *
 * @param[in] device_id  Runtime ordinal to select.
 * @return @ref novaStatus_t: @ref novaSuccess on success,
 *         @ref novaInvalidDeviceId when out of range,
 *         @ref novaDeviceNotAvailable when no GPU is detected, or
 *         @ref novaBackendNotCompiled.
 */
novaStatus_t set_device(int32_t device_id) {
  const int32_t count = get_device_count();
  if (count == 0) {
    return (novaStatus_t){
        .err = novaDeviceNotAvailable,
        .message = nova_get_error_msg(novaDeviceNotAvailable, nullptr),
    };
  }
  if (device_id < 0 || device_id >= count) {
    return (novaStatus_t){
        .err = novaInvalidDeviceId,
        .message = "GPU ordinal is outside the detected device range\n",
    };
  }
  if (device_id >= NCORE_COMPILE_TIME_MAX_GPUS) {
    return (novaStatus_t){
        .err = novaInvalidDeviceId,
        .message = "The ordinal exceeds the executable limit "
                   "NCORE_COMPILE_TIME_MAX_GPUS in this build\n",
    };
  }

  novaStatus_t status;
  switch (get_detected_device_kind()) {
  case CUDA_DEVICE:
#ifdef NOVA_HAS_CUDA
    status = setCudaDeviceId(device_id);
#else
    status = (novaStatus_t){
        .err = novaBackendNotCompiled,
        .message = nova_get_error_msg(novaBackendNotCompiled, nullptr),
    };
#endif
    break;
  case HIP_DEVICE:
#ifdef NOVA_HAS_HIP
    status = setHipDeviceId(device_id);
#else
    status = (novaStatus_t){
        .err = novaBackendNotCompiled,
        .message = nova_get_error_msg(novaBackendNotCompiled, nullptr),
    };
#endif
    break;
  default:
    status = (novaStatus_t){
        .err = novaDeviceNotAvailable,
        .message = nova_get_error_msg(novaDeviceNotAvailable, nullptr),
    };
    break;
  }
  if (status.err != novaSuccess) {
    return status;
  }

  return (novaStatus_t){
      .err = novaSuccess,
      .message = nova_get_error_msg(novaSuccess, nullptr),
  };
}

/**
 * @brief Return the calling thread's current runtime GPU ordinal.
 *
 * @details
 * Delegates to @c cudaGetDevice or @c hipGetDevice after ensuring
 * detection. The process snapshot's @c default_id is only a fallback
 * for repr and is not updated by @ref set_device(). Returns @c -1 when
 * no GPU is available or the query fails.
 *
 * @return Current runtime ordinal, or @c -1 when no GPU is available.
 */
int32_t get_device_id() {
  if (!atomic_load_explicit(&device_snapshot.done, memory_order_acquire)) {
    ensure_device_detection(false);
  }
  if (!atomic_load_explicit(&device_snapshot.done, memory_order_acquire)) {
    return -1;
  }
  int32_t id = -1;
  switch (device_snapshot.kind) {
  case CUDA_DEVICE:
#ifdef NOVA_HAS_CUDA
    if (getCudaDeviceId(&id).err != novaSuccess) {
      return -1;
    }
#endif
    return id;
  case HIP_DEVICE:
#ifdef NOVA_HAS_HIP
    if (getHipDeviceId(&id).err != novaSuccess) {
      return -1;
    }
#endif
    return id;
  default:
    return -1;
  }
}

/**
 * @brief Resolve a device value to a place this process can use.
 *
 * @details
 * CPU and meta values get ordinal zero. A GPU sentinel takes the
 * calling thread's current id; a concrete ordinal is first checked against
 * the detected count and then against the executable cap. The two
 * checks are ordered so an ordinal beyond the cap but inside the
 * detected range names the executable limit, while an ordinal beyond
 * detection gets the generic error. Inspection of a second device is
 * deliberately not routed through here.
 *
 * @param[in,out] device  Device to normalize in place.
 * @return Status with @c novaSuccess on success.
 */
novaStatus_t normalize_device(Device_ *device) {
  if (device == nullptr) {
    return (novaStatus_t){
        .err = novaInvalidPointer,
        .message = "Device normalization needs a live value\n",
    };
  }
  if (device->tag == DeviceCPU || device->tag == DeviceMeta) {
    device->id = 0;
    return (novaStatus_t){
        .err = novaSuccess,
        .message = nova_get_error_msg(novaSuccess, nullptr),
    };
  }
  if (device->tag != DeviceGPU) {
    return (novaStatus_t){
        .err = novaInvalidDevice,
        .message = "Unknown device tag; only CPU, GPU and meta are valid\n",
    };
  }
  if (device->id < -1) {
    return (novaStatus_t){
        .err = novaInvalidDeviceId,
        .message = "Only -1 is a valid GPU device sentinel\n",
    };
  }

  const int32_t count = get_device_count();
  if (count == 0) {
    return (novaStatus_t){
        .err = novaDeviceNotAvailable,
        .message = nova_get_error_msg(novaDeviceNotAvailable, nullptr),
    };
  }
  if (device->id == -1) {
    device->id = get_device_id();
  }
  if (device->id < 0) {
    return (novaStatus_t){
        .err = novaDeviceNotAvailable,
        .message = "The current GPU ordinal could not be resolved\n",
    };
  }
  if (device->id >= count) {
    return (novaStatus_t){
        .err = novaInvalidDeviceId,
        .message = "GPU ordinal is outside the detected device range\n",
    };
  }
  if (device->id >= NCORE_COMPILE_TIME_MAX_GPUS) {
    return (novaStatus_t){
        .err = novaInvalidDeviceId,
        .message = "The ordinal exceeds the executable limit "
                   "NCORE_COMPILE_TIME_MAX_GPUS in this build\n",
    };
  }
  return (novaStatus_t){
      .err = novaSuccess,
      .message = nova_get_error_msg(novaSuccess, nullptr),
  };
}

/**
 * @brief Print detailed or concise information about one GPU device.
 *
 * @details
 * Only the GPU tag can be queried. The ordinal is checked against the
 * detected count and may be above the executable cap, because
 * inspecting a second device must stay possible while placement there
 * is refused. A sentinel selects the calling thread's current device.
 *
 * @param[in] device   Device whose ordinal selects the device.
 * @param[in] verbose  If @c true, print the detailed block.
 * @return Status with @c novaSuccess when the backend printed the
 *         device information.
 */
novaStatus_t print_device_info(Device_ device, bool verbose) {
  if (!device_tag_equal(device, kDeviceGPU)) {
    static thread_local char msg[128];
    const char *gpu_name =
        GPU_DEVICE_PREFIX != nullptr ? GPU_DEVICE_PREFIX : "cuda/hip";
    snprintf(msg, sizeof(msg),
             "Only %s GPU devices can be queried for device information\n",
             gpu_name);
    return (novaStatus_t){
        .err = novaInvalidValue,
        .message = msg,
    };
  }
  if (device.id < -1) {
    return (novaStatus_t){
        .err = novaInvalidDeviceId,
        .message = "Only -1 is a valid GPU device sentinel\n",
    };
  }
  const int32_t count = get_device_count();
  if (count == 0) {
    return (novaStatus_t){
        .err = novaDeviceNotAvailable,
        .message = nova_get_error_msg(novaDeviceNotAvailable, nullptr),
    };
  }
  int32_t id = device.id;
  if (id == -1) {
    id = get_device_id();
  }
  if (id < 0) {
    return (novaStatus_t){
        .err = novaDeviceNotAvailable,
        .message = "The current GPU ordinal could not be resolved\n",
    };
  }
  if (id >= count) {
    return (novaStatus_t){
        .err = novaInvalidDeviceId,
        .message = "GPU ordinal is outside the detected device range\n",
    };
  }

  switch (get_detected_device_kind()) {
  case CUDA_DEVICE:
#ifdef NOVA_HAS_CUDA
    return printCudaDeviceInfo(id, verbose);
#endif
    break;
  case HIP_DEVICE:
#ifdef NOVA_HAS_HIP
    return printHipDeviceInfo(id, verbose);
#endif
    break;
  case NULL_DEVICE:
  default:
    break;
  }
  return (novaStatus_t){
      .err = novaDeviceNotAvailable,
      .message = nova_get_error_msg(novaDeviceNotAvailable, nullptr),
  };
}

/**
 * @brief Return the cached device kind from the last detection.
 *
 * @details
 * Returns the @ref DeviceKind value stored by the first call to
 * @ref is_device_available(), @ref is_cuda_available(), or
 * @ref is_hip_available().  If detection has not been performed
 * yet, returns @c NULL_DEVICE.
 *
 * @return The detected @ref DeviceKind, or @c NULL_DEVICE if no
 *         detection has occurred.
 *
 * @see is_device_detection_done()
 * @see is_device_available()
 */
DeviceKind get_detected_device_kind() {
  if (!atomic_load_explicit(&device_snapshot.done, memory_order_acquire)) {
    return NULL_DEVICE;
  }
  return device_snapshot.kind;
}

/**
 * @brief Check whether device detection has already been performed.
 *
 * @details
 * Returns @c true only when the first detection call found a device
 * (i.e., @ref device_snapshot.done is published).  A probe that finds no
 * device leaves the flag unset.  Useful for guarding one-time
 * initialization that depends on a detected backend.
 *
 * @return @c true if a device was found by a detection call,
 *         @c false otherwise.
 *
 * @see get_detected_device_kind()
 * @see is_device_available()
 */
bool is_device_detection_done() {
  return atomic_load_explicit(&device_snapshot.done, memory_order_acquire);
}

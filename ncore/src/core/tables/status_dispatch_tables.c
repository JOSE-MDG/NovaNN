/**
 * @file status_dispatch_tables.c
 * @brief Initialization of the global error message dispatch table.
 *
 * @details
 * Populates the @c status_msg_dispatch array that maps each @ref novaError_t
 * code to its corresponding human-readable message, once at program
 * load time via an INITIALIZE(init_status_msg_dispatch) function.
 * The core status logic stays decoupled from the message strings,
 * following the same pattern as other dispatch tables in the runtime.
 *
 * @c INITIALIZE(init_status_msg_dispatch) runs at program load time.
 * Because this file only writes to the @c status_msg_dispatch array
 * (no other globals depend on it), there are no inter-file ordering
 * constraints.
 *
 * @see status.h  @ref novaError_t enumeration and reporting API.
 */

#include <ncore/core/status.h>
#include <ncore/headeronly/macros.h>

/**
 * @var status_msg_dispatch
 * @brief Global lookup table for human-readable error messages.
 *
 * @details
 * Maps each @ref novaError_t value to its corresponding human-readable
 * string. The strings include a newline character for consistent
 * console logging.
 *
 * The table is zero-initialized and fully populated by
 * @ref init_status_msg_dispatch() at program load time.
 *
 * @see init_status_msg_dispatch()
 */
const char *status_msg_dispatch[NUM_ERRORS] = {};

/**
 * @brief Populate every entry in @c status_msg_dispatch.
 *
 * @details
 * Called automatically at library initialization time via @c INITIALIZE(init_status_msg_dispatch).
 * Assigns a descriptive string to each valid error code defined in
 * the @ref novaError_t enumeration.
 *
 * @post All entries in @ref status_msg_dispatch are set to valid
 *       string pointers.
 */
INITIALIZE(init_status_msg_dispatch) {
  /* Success */
  status_msg_dispatch[novaSuccess] = "Success\n";

  /* Invalid parameters */
  status_msg_dispatch[novaInvalidValue] =
      "One or more input values are invalid or out of range\n";
  status_msg_dispatch[novaInvalidTensor] =
      "Tensor object is invalid or in an inconsistent state\n";
  status_msg_dispatch[novaInvalidPointer] =
      "Null or invalid pointer provided where a valid address is required\n";
  status_msg_dispatch[novaInvalidDtype] =
      "Data type is not recognized or not valid for this operation\n";
  status_msg_dispatch[novaInvalidDevice] =
      "Device identifier is not valid or not supported\n";
  status_msg_dispatch[novaInvalidNdims] =
      "Number of dimensions is not valid or not supported\n";
  status_msg_dispatch[novaInvalidAlignment] =
      "Memory alignment requirement not met for the target device\n";
  status_msg_dispatch[novaInvalidMemoryLayout] =
      "The requested memory layout is invalid\n";
  status_msg_dispatch[novaInvalidShape] =
      "Tensor shape is invalid or violates operation constraints\n";
  status_msg_dispatch[novaInvalidIndex] =
      "Index is out of bounds for the given tensor dimensions\n";
  status_msg_dispatch[novaInvalidNumThreads] =
      "Thread numbers is out of a valid range \n";
  status_msg_dispatch[novaInvalidParallelGroup] =
      "Thread group is invalid or not recognized\n";
  status_msg_dispatch[novaInvalidHandle] =
      "The handle is invalid or has expired\n";

  /* Memory */
  status_msg_dispatch[novaBufferOverflow] =
      "Buffer overflow: access exceeds allocated memory bounds\n";
  status_msg_dispatch[novaOutOfMemory] =
      "Out of memory: allocation request could not be satisfied\n";
  status_msg_dispatch[novaReserveError] =
      "Failed to reserve memory through the underlying allocator\n";
  status_msg_dispatch[novaReleaseError] =
      "Failed to release memory allocation\n";
  status_msg_dispatch[novaResizeError] = "Failed to resize memory allocation\n";

  /* Data transfer */
  status_msg_dispatch[novaTransferError] =
      "Memory transfer between devices failed\n";
  status_msg_dispatch[novaTransferH2DError] =
      "Host-to-device memory transfer failed\n";
  status_msg_dispatch[novaTransferD2HError] =
      "Device-to-host memory transfer failed\n";
  status_msg_dispatch[novaInvalidTransfDirection] =
      "Invalid transfer direction specified for the operation\n";

  /* Device/Backend */
  status_msg_dispatch[novaExternalDeviceError] =
      "An error occurred on an external device while executing a resource or "
      "an external operation \n";
  status_msg_dispatch[novaDeviceNotAvailable] =
      "No compatible compute device is available\n";
  status_msg_dispatch[novaDeviceNotInitialized] =
      "Compute device has not been initialized\n";
  status_msg_dispatch[novaBackendNotCompiled] =
      "Requested backend was not compiled into this build\n";
  status_msg_dispatch[novaBackendNotSupported] =
      "Requested backend is not supported on this platform\n";

  /* OS/Platform */
  status_msg_dispatch[novaOsPlatformNotSupported] =
      "Requested OS platform type is not currently supported\n";

  /* Dtype/Cast */
  status_msg_dispatch[novaDtypeNotSupported] =
      "Data type is not supported by the requested operation\n";
  status_msg_dispatch[novaCastNotSupported] =
      "Cast between the specified data types is not supported\n";
  status_msg_dispatch[novaShapeMismatch] =
      "Tensor shape mismatch: dimensions are incompatible for the operation\n";

  /* GPU-specific */
  status_msg_dispatch[novaKernelLaunchError] = "GPU kernel launch failed\n";
  status_msg_dispatch[novaInvalidResourceHandle] =
      "Internal GPU resource handle is invalid or corrupted\n";

  /* Internal */
  status_msg_dispatch[novaNotImplemented] =
      "Requested functionality is not yet implemented\n";
  status_msg_dispatch[novaInternalError] =
      "An unexpected internal failure occurred\n";

  /* General */
  status_msg_dispatch[novaRuntimeError] =
      "A runtime error occurred during operation execution\n";

  /* Threads */
  status_msg_dispatch[novaThreadNotInitialized] =
      "Thread configuration has not been initialized\n";

  /* Resource state */
  status_msg_dispatch[novaInvalidDeviceId] =
      "GPU device ID is outside the runtime or configured device range\n";
  status_msg_dispatch[novaResourceBusy] =
      "Resource is busy or unavailable for the requested operation\n";

  /* Memory pools */
  status_msg_dispatch[novaMemoryPoolsNotNativelySupported] =
      "The device does not natively support memory pools\n";

  /* Backend runtime mapping */
  status_msg_dispatch[novaDriverNotAvailable] =
      "The backend driver is unavailable or installed as a stub\n";
  status_msg_dispatch[novaDriverVersionMismatch] =
      "The installed driver version is incompatible with the runtime request\n";
  status_msg_dispatch[novaOperatingSystemError] =
      "The operating system reported a failure during the operation\n";
  status_msg_dispatch[novaPermissionDenied] =
      "The operation is not permitted by process or device policy\n";
  status_msg_dispatch[novaInvalidContext] =
      "The runtime context is invalid, destroyed, or incompatible\n";
  status_msg_dispatch[novaKernelExecutionError] =
      "GPU kernel execution failed\n";
  status_msg_dispatch[novaStreamCaptureError] =
      "A stream-capture constraint was violated\n";
  status_msg_dispatch[novaNotReady] =
      "An asynchronous operation has not completed yet\n";
  status_msg_dispatch[novaIllegalState] =
      "A resource is not in a valid state for the requested operation\n";
  status_msg_dispatch[novaNotFound] =
      "A requested symbol, file, or object was not found\n";
  status_msg_dispatch[novaTimeout] =
      "The operation exceeded its allowed time\n";
  status_msg_dispatch[novaStepDown] =
      "The rung declines this problem and the dispatch steps down\n";
}

---
name: native-library-integration
description: "Common lifecycle contract for integrating vendor libraries into NovaNN native code: cuDNN, cuBLAS/cuBLASLt, cuRAND, oneDNN, OpenBLAS, MIOpen, hipBLAS/rocBLAS, hipBLASLt, hipRAND/rocRAND or a future library. Use before adding or changing a vendor call, handle, plan, workspace, cache, stream binding, capability probe, cleanup path or status mapping. Defines the shared rules that the CPU, NVIDIA and ROCm library skills require; per-library API details belong in those skills, not here."
---

# Native Library Integration

A vendor library is another execution backend behind NovaNN's contracts. The
library may own plans, handles and workspaces, but it does not own the
project's memory, threads, streams, device lifetime or error contract.

Read this before the matching vendor skill:
`cpu-library-integration`, `nvidia-library-integration` or
`rocm-library-integration`.

## Version and capability first

1. Identify the library version that will actually build: check the pinned
   dependency, `CMakeCache.txt`, the found include directory, the runtime
   version query and the installed toolkit. Do not use latest-branch docs for
   an older pin.
2. Read the official documentation and headers for that version. Record the
   URL and version in the design or review. Never write an API call from
   memory.
3. Probe capability at the level the library requires: compiled version,
   runtime version, platform or hardware generation, dtype or algorithm
   support, and device availability. A compile-time header does not prove the
   runtime library supports the call.
4. Capability refusal is a step-down: return `novaStepDown` so the dispatcher
   can try the next rung. An actual call failure from a selected rung is a
   runtime error and propagates. Do not silently turn it into a fallback.
5. Adding or enabling a dependency is an owner decision. Do not edit
   `vcpkg.json`, presets or CI dependencies as part of an operation change.

## CPU libraries

- **Process state.** An engine, context or global configuration that must be
  shared process-wide owns one initialization point. Protect first creation;
  do not duplicate it in each operation.
- **Per-thread objects.** oneDNN primitives and similar plans belong in the
  existing per-thread CPU cache pattern
  (`ncore/include/ncore/native/cpu/cache.h` and the oneDNN layer in
  `ncore/include/ncore/native/dnnl/cache.h`). The cache owns a copied opaque
  key and a creator-built value; callers borrow entries while the table stays
  valid. Drain reaches every registered thread table. Do not replace this with
  a lock-protected global map unless the library object is genuinely shared
  and safe under concurrent use.
- **Scratchpads and workspaces.** Prefer a caller-supplied buffer from the
  project allocator over library-internal scratchpad allocation on a hot path.
  Query the required size, own it explicitly and release it with its plan.
  If library-managed scratch is required, document the ownership and bound
  its lifetime.
- **Threading.** The library may create its own threads. Choose and document
  the relationship with NovaNN's worker pools; avoid two thread systems
  oversubscribing the same cores. A library thread count controlled by an
  environment variable is not a project API until the project sets and
  documents it.
- **Cache keys.** Include every input that changes the compiled plan or
  execution: operation kind, effective dtype and accumulator, shape/layout,
  attributes and algorithm choice, plus any library policy that changes the
  selected implementation. A key missing a field is a correctness bug; an
  over-specific key is only a miss cost.

## GPU libraries

### Per-device state

Each device owns its library handles, streams and plans. Use one handle per
device, created lazily and destroyed in an orderly teardown. Bind the handle
to the device engine stream; never use the null stream. When the library
requires the current runtime device to match the handle, switch and restore
through the project's device guard rather than assuming the caller's current
device.

Existing examples: `ncore/native/cudnn/DeviceState.hh` and
`ncore/native/miopen/DeviceState.hh`. Follow their pattern only after checking
that the new library has the same stream and context requirements.

### Shared per-device object cache

Use `ncore/native/device/DeviceObjectCache.hh` for handles, plans,
descriptors and similar objects shared by threads on one device. Its model:

- one synchronized table per device, keyed by an owned opaque byte string;
- creator and use callbacks run under the device lock, so an object cannot
  be evicted while a call uses it;
- a miss builds one entry; capacity pressure evicts least-recently-used;
- eviction and explicit drain call the quiescer before destruction. The
  default quiescer drains the device engine stream;
- the cache lives for process lifetime where required to avoid static
  destruction after the runtime has shut down. Do not add exit-time CUDA or
  HIP calls through a destructor without proving runtime order.

The creator must not call back into the same cache or assume it can run
concurrently for that device. Build values to a local object first and publish
them only after success; a failed creation must leave no half-valid entry.
Do not cache capability refusals as successful plans.

### Workspaces and buffers

- Persistent device workspace is a `device::DeviceWorkspace` in
  `ncore/native/device/DeviceWorkspace.hh`: it reserves through the Rust
  memory FFI on the device engine stream and releases on the same stream.
- Every GPU buffer comes from the Rust allocator or a library-owned object
  whose allocation is bounded and documented. Never call `cudaMalloc`,
  `hipMalloc` or a private pool for a NovaNN workspace.
- A zero-byte workspace keeps no reservation. A release failure keeps
  ownership so it can be retried or reported; do not drop the handle and leak.
- A buffer allocated on one stream cannot be released or resized from another
  without the event dependency. Mixed-stream pipelines are not supported by
  default. Workspaces and plan handles share the engine stream.

### Teardown order

Quiesce the engine stream, then destroy plans and workspaces, then handles,
then per-device state. A queued free or plan use must not race destruction.
Do not synchronize inside a launcher to avoid this ordering; draining is
explicit at eviction or cache teardown. Existing cache entries and handles
survive until their drain hook runs.

## Errors and cleanup

- Map vendor status codes at a thin boundary to the closest `novaError_t`.
  Preserve an error's origin when adding context; do not replace an OOM with a
  generic internal error.
- Capability refusal, unsupported dtype/layout and "implementation not found"
  map to step-down only when the dispatcher is expected to try another rung.
  Everything else propagates from the selected rung.
- Cleanup must not mask the primary failure. Existing code often records or
  returns the primary status while keeping ownership state consistent for a
  later retry. Follow that pattern rather than swallowing cleanup errors.
- A cache hit path returns the execution status. Do not return success from
  the cache layer before the selected library call actually succeeds.

## Verification checklist

- The exact library version and official docs were recorded.
- Cold creation, warm hit, eviction, explicit drain and concurrent calls are
  covered by tests at the relevant layer.
- The device stream is the engine stream everywhere; no null-stream call and
  no implicit host synchronization were added.
- Workspace ownership and release occur on the same stream through the Rust
  allocator.
- Capability refusal falls back; selected-rung failure does not.
- Build and test presets relevant to the backend are run through the project
  scripts. Do not use `HIP_LAUNCH_BLOCKING=1` to hide ordering defects.

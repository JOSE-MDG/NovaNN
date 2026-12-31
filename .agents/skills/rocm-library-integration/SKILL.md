---
name: rocm-library-integration
description: "Expert integration of AMD ROCm/HIP libraries into NovaNN: MIOpen, hipBLAS/rocBLAS, hipBLASLt and hipRAND/rocRAND. Use when planning or implementing ROCm library calls, per-device handles, convolution or matmul plans, RNG generators, caches, workspaces, stream binding, capability gates, fallbacks or HIP-specific review. Requires reading native-library-integration first and fixing every API statement to the installed ROCm version's official documentation."
---

# ROCm Library Integration

Read `native-library-integration` first. The stream, per-device cache,
workspace, status and teardown rules apply unchanged. This skill adds the
ROCm-specific library choices and the differences from NVIDIA integrations.

ROCm is a separate backend, not a renamed CUDA path. HIP kernels and ROCm
libraries have different architectures, wave/warp behavior, libraries,
versioning and capability sets. Check the actual ROCm version and target GPUs
from the build tree and device query before designing a call.

Never write a MIOpen, hipBLAS, rocBLAS, hipBLASLt, hipRAND or rocRAND call from
memory. Identify the installed ROCm version, read the matching official
documentation and installed headers, and record the version and URL in the
design or review. ROCm is Linux-only in this project.

## Official documentation

- MIOpen: https://rocm.docs.amd.com/projects/MIOpen/en/latest/
- hipBLAS: https://rocm.docs.amd.com/projects/hipBLAS/en/latest/
- rocBLAS: https://rocm.docs.amd.com/projects/rocBLAS/en/latest/
- hipBLASLt: https://rocm.docs.amd.com/projects/hipBLASLt/en/latest/
- hipRAND: https://rocm.docs.amd.com/projects/hipRAND/en/latest/
- rocRAND: https://rocm.docs.amd.com/projects/rocRAND/en/latest/

Use the version selector or versioned path for the installed ROCm release.
The project configure requires ROCm 7.0 or newer; a machine can have a newer
toolkit, as the local verification environment does. Verify the actual toolkit
version (`ROCM_PATH`, its version file, CMake cache and headers) rather than
assuming the latest online guide or the minimum version matches.

## Current ROCm integration

- MIOpen has per-device state in `ncore/native/miopen/DeviceState.hh`, a
  reduction cache bridge in `ncore/native/miopen/Cache.cpp`, error mapping in
  `Errors.hh`, and reduction plans under `ncore/native/miopen/reduction/`.
- These use the shared `DeviceObjectCache` and `DeviceWorkspace`.
- hipBLAS, rocBLAS, hipBLASLt, hipRAND and rocRAND have no NovaNN module,
  cache or CMake wiring at authoring time. Inspect the installed ROCm
  distribution and propose the module, link wiring and dependency changes;
  wait for owner approval before adding them.
- MIOpen and HIP libraries are not CUDA compatibility wrappers for NovaNN's
  purposes. Do not conditionally reuse CUDA handle types or assume a
  one-to-one API mapping.

## Common ROCm integration questions

For every library:

1. **Probe the real target.** Check the ROCm runtime and library version,
   compiled GPU targets (`gfx...`), device features and the selected
   library operation. A binary that builds for one target can report a plan
   unsupported on another.
2. **Keep the engine stream.** Create the handle on the device engine stream
   and pass that stream to every library execution and workspace allocation.
   The default HIP stream is not a safe substitute. HIP errors and stream
   ordering are asynchronous; do not add a host synchronization to make a
   cache look correct.
3. **Use one state per library and device.** A handle is bound to a device
   and its stream. Keep handles in the per-device cache/state rather than
   globals; separate libraries have separate handle types and caches even
   when they target the same device.
4. **Key the plan completely.** Include operation kind, input/output dtypes,
   layout and strides, algorithm or find mode, workspace policy, target
   properties and any call attribute that changes the selected kernel.
   Device-local caches isolate device properties but do not make dtype,
   layout and algorithm fields optional.
5. **Own workspaces through NovaNN.** Use `device::DeviceWorkspace` through
   the Rust memory FFI. Do not call `hipMalloc` or a library-private pool for
   persistent workspace. Verify whether the library requires a workspace
   initialized or sized before the first call, and query it through the
   documented API.
6. **Map errors without guessing.** Distinguish capability refusal or
   unsupported plan from execution, OOM, stream and invalid-handle failures.
   Only the former may step down. Preserve the origin of a MIOpen/HIP error
   in the status mapping.
7. **Drain before destruction.** Eviction and drain quiesce the device engine
   stream before destroying plans, workspaces and handles. Explicit drain is
   part of the cache contract; do not synchronize in a launcher.

## MIOpen

The existing MIOpen reduction backend uses per-device plans and workspaces.
Read its cache and plan code before adding another operation.

- MIOpen has multiple ways to obtain a convolution plan. Determine which
  find mode, plan cache or immediate mode fits the operation's latency and
  determinism requirements from the installed version's documentation.
- Record the full operation description in the key: convolution mode, spatial
  and channel dimensions, padding, stride, dilation, groups, input/filter/
  output layouts, dtype and compute type, plus the algorithm or find-mode
  choice. Do not assume a reduction key shape transfers unchanged.
- Workspace size is plan- and device-dependent. Query it and publish the
  plan and workspace only after both are valid. A failed find or build must
  not leave a partially cached entry.
- MIOpen's offline kernel database and runtime compilation/cache behavior can
  affect cold-start time and the user's filesystem. Check the installed
  version's docs and environment before treating a cold miss as a kernel
  performance problem.
- If a plan is not safe for concurrent execution on the same handle, the
  device cache's serialized use is part of the correctness argument; do not
  move a plan pointer out of that scope without a documented guarantee.

## HIP BLAS and hipBLASLt

Choose between hipBLAS, rocBLAS and hipBLASLt from measured support and
integration cost, not from the name.

- **hipBLAS** is a portable BLAS interface over the ROCm stack. It may be the
  smallest integration for straightforward GEMM. Verify its mapping to the
  selected backend and the supported dtype/layout set for the installed
  ROCm version.
- **rocBLAS** exposes the ROCm-native BLAS library. It may offer controls or
  performance not exposed through hipBLAS, but it is a separate dependency
  and API to maintain. Do not add it alongside hipBLAS without a measured
  reason and an owner decision.
- **hipBLASLt** is the lightweight matmul interface with extended epilogue
  or algorithm selection. Treat heuristic and algorithm selection like a
  cuBLASLt plan: query according to the version's docs, record workspace
  requirements, and key the cached algorithm by the full operation
  description, epilogue, dtype, layout/transpose, alignment and device. Do
  not assume CUDA cuBLASLt parameters or behavior transfer.
- Verify row/column-major conventions, leading dimensions, pointer mode and
  host scalar synchronization from the chosen library's docs. Map NovaNN
  shapes through tests rather than by memory.
- A BLAS library may already keep internal kernel or plan caches. Avoid
  duplicating its cache; cache only the NovaNN plan or heuristic result whose
  construction cost you measured.

## hipRAND and rocRAND

RNG selection is part of observable behavior.

- Decide whether hipRAND's portable interface or rocRAND's native generators
  are required by the installed version and the dtype/distribution coverage.
  They are not interchangeable in state layout or sequence without checking
  the docs.
- Generator state, offset/ordering and reproducibility must be stated in the
  design. Do not assume the same seed produces the same sequence as a CUDA
  generator or the native CPU RNG. If the existing generator contract requires
  cross-backend sequence identity, define how it is met or report the
  incompatibility to the owner.
- A generator used on a device stream is device state. It must not be shared
  across streams without a documented ordering rule or an event dependency.
  Snapshot and restore must include the exact state fields from the installed
  API and must not race in-flight generation.
- A generator handle or distribution plan belongs in a per-device cache only
  if the API has a reusable object with a clear key and lifetime. Filling a
  flat buffer may need no plan cache.

## Verification

- Test cold/warm paths, plan failure, eviction, drain, concurrent callers and
  device switching on the supported gfx targets you can access.
- Compare numerics and RNG snapshots against the project references, including
  zero-size, misaligned, non-contiguous and unsupported-capability cases.
- Confirm no null/default stream use, host sync or raw allocation entered the
  path, and that the Rust allocator owns every buffer.
- Run the HIP presets through the project scripts. Do not use
  `HIP_LAUNCH_BLOCKING=1` to diagnose or pass suite results; it hides stream
  ordering defects.

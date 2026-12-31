---
name: cpu-library-integration
description: "Expert integration of CPU vendor libraries into NovaNN, currently oneDNN and OpenBLAS. Use when planning or implementing a oneDNN primitive, reduction, matmul, layout or scratchpad path, when adding an OpenBLAS GEMM backend, or when reviewing their thread control, ISA dispatch, caches, buffer ownership, capability gates and fallbacks. Requires reading native-library-integration first and fixing every API statement to the built library version's official documentation."
---

# CPU Library Integration

Read `native-library-integration` first. It defines the common version,
capability, status, ownership, cache and teardown rules. This skill adds the
CPU-specific library map and the questions that differ between oneDNN,
OpenBLAS and hand-written SIMD kernels.

For choosing whether to use a vendor library at all, use
`cpu-simd-backend` and its vendor evaluation protocol first. That protocol
compares native SIMD, the vendor library and a hybrid using measured
evidence. This skill starts after the owner accepts the library direction.

Never write a oneDNN or OpenBLAS call from memory. Identify the dependency
version that builds, read that version's official documentation and installed
headers, and record the version and URL in the design or review.

## Official documentation

- oneDNN documentation index: https://uxlfoundation.github.io/oneDNN/
  The vcpkg port used by the project at authoring time is oneDNN 3.12; use
  the versioned documentation under
  https://uxlfoundation.github.io/oneDNN/v3.12/ when that is what builds.
- oneDNN C API reference:
  https://uxlfoundation.github.io/oneDNN/group_dnnl_api_c.html
  Check the version selector or versioned path for the installed version.
- OpenBLAS documentation: https://www.openmathlib.org/OpenBLAS/docs/
  OpenBLAS is not a current manifest dependency in this tree. A vcpkg overlay
  port exists under `ports/openblas` (0.3.33 at authoring time); it is not
  wired into CMake or `vcpkg.json`. If the owner approves adding it, pin the
  version actually selected and read its matching documentation and build
  configuration before designing the integration.

## Current oneDNN integration

The oneDNN backend lives under `ncore/native/dnnl/`:

- `Cache.c` and `ncore/include/ncore/native/dnnl/cache.h` own the process-wide
  engine/stream and the per-thread primitive cache;
- `Dtypes.h` and `Errors.h` translate dtypes and statuses;
- `reduction/` contains the current reduction primitive path and cache.

Read those files before adding an operation. In particular, the generic CPU
cache in `ncore/native/cpu/` is the pattern for per-thread tables, while the
oneDNN cache adds the shared engine and stream.

## oneDNN integration questions

### Primitive and cache

- Build the primitive from the operation description, not from a name or an
  assumed default. The descriptor includes shape, strides/layout, dtype,
  attributes and algorithm; missing any capability-changing field produces a
  wrong cached primitive.
- Know what oneDNN caches internally and what NovaNN caches around it. The
  existing wrapper caches the created primitive and skips descriptor creation
  on a hit; do not create a second cache around the same object.
- Thread-local tables are appropriate for primitives that are safe to reuse
  on the calling thread. A primitive shared across threads needs a verified
  guarantee from the version's docs and a deliberate synchronization design.
- Cache capacity and eviction follow the existing fixed-capacity LRU tables.
  Do not make a global unbounded map.
- A cache key must include the algorithm/kind, effective input and output
  dtypes, shapes and strides, layout assumptions, attributes and any
  scratchpad policy that changes the created primitive. Test that two keys
  differing only in a new field do not collide.

### Scratchpad and buffers

- Decide whether the library or the caller owns scratchpad memory, and record
  the choice in the plan. The existing documentation distinguishes library
  scratchpad from user-provided scratchpad; use the mode that fits NovaNN's
  ownership rule rather than accepting a hidden hot-path allocation.
- If user-provided scratchpad is used, query its size for that primitive and
  own it with a clearly documented lifetime. Do not assume a previous
  operation's scratchpad size is sufficient.
- Input and output tensors remain NovaNN tensors. Handle blocked or padded
  oneDNN formats explicitly; a reorder or a layout conversion belongs in the
  plan, not in a reinterpreted pointer.
- The engine and execution stream are process-wide in the current backend.
  Verify a new operation's stream expectations against that shared state.

### Threading and ISA

- oneDNN can use its own thread runtime while NovaNN has worker pools and
  optional OpenMP. Resolve the threading model before writing the op: do not
  accidentally create two competing pools or link a second OpenMP runtime.
- The library selects its own ISA-specific implementation. Check whether its
  runtime dispatch agrees with NovaNN's ISA decisions and whether any
  environment or one-time limit control is set. Do not set a global limit
  without an owner decision.
- Measure with the same thread counts and hardware as the target use. A
  vendor library that wins single-threaded can oversubscribe in a service.

### Status and fallback

Map oneDNN failure statuses at the thin boundary using the existing error
module. Unsupported/unimplemented cases that the dispatcher may replace with
the native rung return `novaStepDown`; allocation, execution and invalid
runtime state propagate. A failed primitive creation must not enter the
cache.

## OpenBLAS integration questions

OpenBLAS is greenfield in this tree. No backend, CMake module or manifest
feature enables it at authoring time. A vcpkg overlay port exists under
`ports/openblas`; inspect that port and its version before proposing build
wiring. Do not add the dependency, presets or CI wiring without the owner's
decision.

If approved, settle these before writing the call:

- **Build configuration.** OpenBLAS behavior depends on its threading build
  and architecture selection, including multi-target builds. Record the
  version and build options from the actual dependency. Do not assume a
  prebuilt system library matches the project's vcpkg build.
- **Threading.** OpenBLAS has its own thread controls and environment
  behavior. Decide how they interact with NovaNN's worker pools and OpenMP;
  verify the precedence rules in the matching OpenBLAS README/docs. A
  per-call thread count or environment mutation is global state, not a local
  optimization.
- **Data layout and ownership.** Map NovaNN strides and dtype to the C BLAS
  interface explicitly, including row/column-major and leading-dimension
  conventions. Wrap NovaNN buffers without changing their owner; do not copy
  into a private OpenBLAS buffer unless the design proves the copy is bounded
  and owns it.
- **State and cache.** Most GEMM calls do not need a per-shape plan cache; do
  not add one without a measured setup cost. Cache any handle or workspace
  only if the library actually has such an object and its lifetime is clear.
- **Capability and fallback.** Gate dtype, integer width, architecture and
  threading build support before the call. If OpenBLAS cannot serve a case,
  step down to whose native rung or return unsupported according to the
  operation's dispatcher contract. A runtime BLAS failure propagates.

## Verification

- Use the CPU evaluation and benchmarking protocol in `cpu-simd-backend` for
  baseline, warmup, thread count and stop condition.
- Pin cache-key behavior, dtype/layout coverage, fallback and failure mapping
  with tests at the layer that owns them.
- Check that no vendor call bypasses NovaNN's buffer ownership or thread
  budget, and that the build is warning-clean in the relevant presets.
- Record the exact library version, build options, compiler and benchmark
  environment in the design evidence.

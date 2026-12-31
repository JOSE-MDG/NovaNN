---
name: nvidia-library-integration
description: "Expert integration of NVIDIA libraries into NovaNN: cuDNN, cuBLAS, cuBLASLt and cuRAND. Use when planning or implementing cuDNN execution/graph plans, cuBLAS or cuBLASLt matrix multiplication or epilogues, cuRAND generators and states, or when reviewing their handles, caches, workspaces, streams, capability gates and fallbacks. Covers library calls and their boundary with hand-written CUDA kernels. Requires reading native-library-integration first and fixing every API statement to the installed CUDA/cuDNN version's official documentation."
---

# NVIDIA Library Integration

Read `native-library-integration` first. It owns the shared rules for versions,
status mapping, per-device caches, workspaces, engine streams, drain order
and fallback. This skill adds the NVIDIA-specific library map and review
questions.

Never write a cuDNN, cuBLAS, cuBLASLt or cuRAND call from memory. Identify the
installed toolkit and library version, read the matching official documentation
and headers, and record the version and URL in the design or review.

## Official documentation

- cuDNN overview, with the version selector:
  https://docs.nvidia.com/cudnn/overview
- CUDA cuBLAS and cuBLASLt API guide:
  https://docs.nvidia.com/cuda/cublas/index.html
- CUDA cuRAND API guide:
  https://docs.nvidia.com/cuda/curand/index.html

The project configure requires CUDA 13.0 or newer, and the cuDNN path checks
for cuDNN 9 or newer. The installed toolkit, cuDNN headers, `CMakeCache.txt`
and runtime version query are the source of truth; do not apply a newer guide
to an older installed library.
Major-version changes in cuDNN or a CUDA library can change handles, plan
semantics, graph support or workspace rules.

## What exists in this tree

- cuDNN has a per-device handle in
  `ncore/native/cudnn/DeviceState.hh`, a reduction cache bridge in
  `ncore/native/cudnn/Cache.cpp`, and reduction plans in
  `ncore/native/cudnn/reduction/`. They use the shared
  `DeviceObjectCache` and `DeviceWorkspace`.
- cuDNN status mapping lives in `ncore/native/cudnn/Errors.hh`.
- cuBLAS, cuBLASLt and cuRAND have no NovaNN module, cache or CMake wiring at
  authoring time. Treat them as new integrations: inspect the installed
  toolkit headers and libraries, propose the CMake and dependency changes,
  and wait for owner approval before adding them.
- The device-agnostic kernel launcher and launch heuristics are separate from
  vendor backends. A hand-written CUDA kernel follows
  `cuda-hip-kernels` and `cuda-hip-code-optimizations`; this skill covers
  vendor calls and the dispatch decision between them.

## Shared NVIDIA integration questions

For every library:

1. **Capability gate.** Check compiled and runtime versions, device
   architecture, dtype/algorithm support and workspace limits before creating
   a plan or selecting a library rung. Return `novaStepDown` when the library
   declines the case; do not mask an execution failure as a decline.
2. **Handle ownership.** Use one device-state handle per library and device,
   bound to that device's engine stream. Do not create a handle per call or
   share a handle across devices. Verify from the version's documentation
   whether calls on one handle are thread-safe; `DeviceObjectCache` serializes
   cached use under the device lock, and a handle taken outside that lock
   needs explicit proof and synchronization.
3. **Plan and key.** Build the plan through the shared device cache. Include
   every input that can change the selected implementation or execution:
   operation and API path, effective dtypes and accumulators, shapes,
   layouts/strides, attributes, algorithm or engine policy, and library
   version-sensitive choices. Keep false dependencies out only when a checked
   source says they do not change the plan.
4. **Workspace.** Query the required size for the selected algorithm and
   shape. Own it with `device::DeviceWorkspace` through the Rust allocator,
   or use library-managed workspace only when the library's contract makes
   that safe and bounded. Never allocate a persistent workspace with
   `cudaMalloc`.
5. **Stream and ordering.** Bind every execution and workspace to the engine
   stream. Do not add a host wait to make a cached object safe; drain before
   eviction and teardown. If CUDA Graph capture is considered, verify capture
   and replay constraints for the chosen handle, plan and workspace, and do
   not create or destroy resources during capture.
6. **Failure and cleanup.** Map every library status through a thin error
   translator. Keep capability decline separate from OOM, execution, stream,
   descriptor and plan failures. Destroy in reverse ownership order after
   quiescence.

## cuDNN

Use cuDNN for deep-learning primitives where a library plan beats a native
kernel on the target shapes. The tree's reduction backend already has a
hybrid Legacy/Graph policy; read `Policy.hh`, `LegacyPlan`, `GraphPlan` and
`CacheReduce` before extending it.

- Decide Legacy versus Graph per operation and version capability, not by
  assuming one API is always faster. Keep the policy explicit and cache the
  choice with the plan.
- A cuDNN plan, descriptor and execution graph can have different ownership
  and reuse rules. Query the version's docs for which object is mutable,
  which can be reused across executions, and what must be rebuilt when
  shape, layout, dtype, workspace or stream changes.
- Record the memory layout the plan expects. A blocked or transformed cuDNN
  layout is not a NovaNN logical stride layout; a reorder or explicit layout
  contract belongs in the design.
- For convolution, include padding, stride, dilation, groups, cross-correlation
  mode, data/filter/output layouts, compute type, math/engine policy and
  workspace limit in the key. For reduction, preserve the existing canonical
  geometry and kind fields and verify additions do not collide.
- Workspace ownership follows the shared rule. If the library mutates a
  workspace or requires a temporary buffer per execution, state that in the
  plan and test concurrent uses.

## cuBLAS and cuBLASLt

Use cuBLAS for the classic BLAS operation set when it fits. Use cuBLASLt when
its lightweight matrix-multiply contract, algorithm selection, epilogue or
workspace support is required; do not add both for the same op without a
measured reason.

- Determine from the version's docs whether the operation needs a handle
  workspace configuration, pointer-mode setting for scalar epilogues, and
  which calls are host-synchronous. Any host scalar or synchronization path
  must be explicit in the design, not hidden inside a hot operation.
- cuBLASLt algorithm selection is a query/choice result, not a constant. Its
  cache key must cover the operation description, epilogue, dtypes, layouts,
  transpose modes, alignment, device and heuristic policy. Record whether a
  returned algorithm has a workspace requirement and whether determinism or
  numerical constraints apply.
- A cached algorithm must be rebuilt if a field in its description changes.
  Store the chosen algorithm and its prerequisite metadata with the plan;
  do not re-query heuristics on every call unless measurement shows the
  query is cheap and intentionally uncached.
- A transposed or strided tensor maps to the library's own column-major
  convention and leading dimensions. Verify the mapping from the version's
  docs and tests; do not pass NovaNN row-major shapes by assumption.
- A vendor matmul is a rung behind the operation's capability and fallback
  policy. Native CPU/CUDA kernels remain eligible for unsupported dtypes,
  layouts or shapes.

## cuRAND

cuRAND is a generator and distribution library, not merely a kernel to fill a
buffer. Generator choice and state semantics are part of the public behavior.

- Identify which generator families the installed version supports, whether
  the API is host-side generation, device-side generation or both, and how
  state and offset/ordering are advanced. Cite the version's guide.
- Decide where generator state lives. A shared global cuRAND state cannot be
  mutated concurrently without a defined synchronization and reproducibility
  contract. Keep state with the existing generator object or in a deliberate
  per-device cache entry; do not add an implicit global.
- Preserve the project's reproducibility contract. A different generator or
  backend may produce a different sequence; if the existing API promises a
  sequence across device or backend switches, that promise needs an explicit
  design decision and tests. If it does not, document the difference.
- Bind device-side generation to the engine stream. Snapshot/restore must
  include exactly the state and offset the version's docs define, and must
  not race in-flight generation.
- A generator handle or plan may be cached only with a key that includes the
  generator family, seed/offset semantics and any distribution state that
  affects output. Filling a buffer does not need a plan cache when the
  library has no expensive plan object.

## Verification

- Test cold creation and warm cache hits, eviction, concurrent callers and
  explicit drain on the relevant CUDA devices.
- Compare numerics to the project reference for supported dtypes and edge
  shapes, including non-contiguous inputs, misaligned pointers, zero-size
  work and unsupported capability fallback.
- Check that no new null-stream call, host synchronization or raw allocation
  entered the path.
- Run the CUDA presets through the project scripts. Confirm the build tree's
  compiler, CUDA version and linked library before attributing a failure.

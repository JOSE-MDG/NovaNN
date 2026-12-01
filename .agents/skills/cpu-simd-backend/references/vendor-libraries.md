# Vendor library evaluation protocol

This protocol works for oneDNN, OpenBLAS, MKL, ACL or any library the owner names. It never assumes a library is available or preferable. The output is a decision matrix, not a recommendation made from memory.

## 1. Pin the version

Find the version that would actually be built: `vcpkg.json`, a submodule commit, a pinned wheel or the system package. Fetch documentation for that exact version. Do not use the latest online docs when the dependency is older.

Worked example: the vcpkg `onednn` port is 3.12 and x64-only (https://raw.githubusercontent.com/microsoft/vcpkg/master/ports/onednn/vcpkg.json), while the default online docs show 3.15. Use https://uxlfoundation.github.io/oneDNN/v3.12/ for that build.

## 2. Extract facts from primary docs only

For the chosen version, record with a URL per claim:

- the primitive or kernel family that implements the operation;
- memory descriptors, supported layouts and any required reorder;
- supported dtypes on the target ISA, including which are native and which are emulated;
- accumulator type, rounding and saturation behavior;
- scratchpad or workspace ownership and size query;
- threading runtime and its interaction with the host application;
- build options, dependency footprint, platform support and license.

Never fill a gap with an assumption. If the docs do not say it, write "unknown, verify with a probe or the owner".

## 3. Layout and conversion

Vendor libraries may use blocked or padded layouts for performance. oneDNN documents nChw8c and nChw16c with zero padding, and warns that a user elementwise loop over such a buffer is incorrect when `op(0) != 0` (https://uxlfoundation.github.io/oneDNN/dev_guide_understanding_memory_formats.html). A reorder or explicit format handling is part of the design, not an afterthought. NovaNN tensors carry logical shape, strides and packing; map them explicitly to the vendor descriptor.

## 4. Memory ownership

Rust owns every buffer in NovaNN. Prefer wrapping an existing pointer over letting the library allocate. If the library allocates internally, state it and decide whether a user-managed buffer is required.

Worked example: oneDNN `scratchpad_mode::library` allocates internally and primitives are not thread-safe by default; `scratchpad_mode::user` lets the caller supply memory, reuse it and make execution thread-safe (https://uxlfoundation.github.io/oneDNN/v3.12/dev_guide_attributes_scratchpad.html). That mode fits the Rust allocator rule better, but it requires querying `scratchpad_desc()` and passing `DNNL_ARG_SCRATCHPAD`.

## 5. Threading

Resolve this before writing code. oneDNN CPU runtime defaults to OpenMP and warns that linking two OpenMP runtimes in one executable can cause incorrect results or crashes; `THREADPOOL` mode requires implementing `dnnl::threadpool_iface`, and TBB has functional limits (https://uxlfoundation.github.io/oneDNN/dev_guide_build_options.html). NovaNN already has optional OpenMP behind `NOVA_OPENMP` and its own stratified worker pools (`ncore/src/core/threading/decide.c`). Choose one model, state why, and test oversubscription.

OpenBLAS has its own thread controls (`OPENBLAS_NUM_THREADS`, `GOTO_NUM_THREADS`, `OMP_NUM_THREADS`, `openblas_set_num_threads`) and ignores some of them when built with `USE_OPENMP=1` (https://raw.githubusercontent.com/OpenMathLib/OpenBLAS/develop/README.md).

## 6. ISA dispatch

A vendor library may JIT-select ISAs independently of NovaNN's CPUID/XCR0 dispatcher. Check whether the library exposes controls and whether they can be set once, early, without conflicting with the project's `simd_isa_supported()` decisions.

Worked example: oneDNN offers `ONEDNN_MAX_CPU_ISA`, `dnnl::set_max_cpu_isa` (once only, before other API calls) and `dnnl::get_effective_cpu_isa` (https://uxlfoundation.github.io/oneDNN/v3.12/dev_guide_cpu_dispatcher_control.html). Document whether the two dispatchers are aligned or intentionally divergent.

## 7. Cost and risk

Adding a dependency touches `vcpkg.json`, presets, CI, Windows and Linux support, binary size and license compatibility. It is an owner decision. The planner reports the cost, never applies it.

## 8. Decision matrix

Compare exactly three options:

1. Native SIMD using NovaNN's dispatch, helpers and codegen.
2. The vendor library, with version, layout, scratchpad and threading resolved.
3. A hybrid, with the boundary stated precisely.

For each option, list dtype coverage, ISA coverage, memory ownership, threading, build cost and measured baseline. Mark unknowns explicitly. The owner chooses.

## Worked examples, not prescriptions

- **oneDNN**: binary or eltwise for elementwise ops, matmul for GEMM, reorder for layout changes; dtype support depends on ISA and can be emulated through wider types.
- **OpenBLAS**: cblas GEMM for f32 and f64, `DYNAMIC_ARCH` for multi-target binaries; it is not an elementwise library.
- **MKL / ACL**: run the same protocol with their exact version docs. Do not transfer conclusions from one library to another.

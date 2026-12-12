# NovaNN: Deep Learning Ecosystem

## What is NovaNN?

NovaNN is a deep learning ecosystem built from scratch. Its goal is to be a unified tool that integrates all the capabilities needed for the model lifecycle: architecture definition, pretraining, fine-tuning (SFT, DPO), quantization, PEFT (LoRA/QLoRA), inference and deployment.

API design inspired by PyTorch. The ecosystem NovaNN aims to become is something like this: *torch + torchvision + transformers + datasets + PEFT + bitsandbytes + TRL*, NovaNN aims to provide everything in a single tool with a modern design, leveraging C23, C++23 and Rust for the high-performance core, with Cython as a bridge to a clean Python API.

```mermaid
---
config:
  theme: base
  themeVariables:
    fontSize: 0.8em
  flowchart:
    nodeSpacing: 25
    rankSpacing: 30
    wrappingWidth: 220
---
flowchart TB
    DATA["DATA PIPELINE<br/>Datasets · Tokenizers<br/>Preprocessing"]
    PT["PRETRAINING<br/>Base model training"]
    FT["FINE-TUNING<br/>SFT<br/>DPO / preference training"]
    FULL["FULL FINE-TUNING<br/>All parameters"]
    PEFT["PEFT<br/>LoRA / QLoRA"]
    OPT["MODEL OPTIMIZATION<br/>Quantization<br/>INT8 / FP4<br/>Weight conversion"]
    INF["INFERENCE<br/>Forward · Generation<br/>KV cache · Sampling"]
    DEP["DEPLOYMENT"]

    DATA --> PT --> FT
    FT --> FULL
    FT --> PEFT
    FULL --> OPT
    PEFT --> OPT
    OPT --> INF --> DEP
```

---

## Tech Stack

| Language | Role | Purpose |
|----------|------|---------|
| **C23** | Numerical core | Simplicity, low overhead, ABI compatible with other languages. All fundamental logic lives here: tensor, storage, device, dtype, dispatch, tensor repr and CPU backends. |
| **C++23** | Components that require it | Autograd engine (automatic differentiation) and CUDA/HIP kernels. Only where C is not sufficient. |
| **Rust** | Memory management | Absolute owner of memory: allocation, deallocation, ref-counting. The entire buffer lifecycle goes through Rust. |
| **Cython** | C → Python binding | Bridge between the native core and Python. C functions always export a `novaStatus_t`; Cython validates arguments and translates errors to Python exceptions with near-zero overhead. |
| **Python** | High-level API | Final interface for the user. |

## Call Flow (v5.0.0): target design, not current state

> The three flows below describe the **target** pipeline of the API once complete. **They do not reflect the current state of the code**: as of today there are no Cython bindings to the native core (`nova/` is still v4.0.4 Python+NumPy), there are no matmul arithmetic ops in any backend, and the autograd engine in C++23 is paused without implementation. See "Project Status" below for the actual state.

### 1. Tensor Creation

```
    X = nova.rand(M, N)
    Y = nova.rand(N, K)

    ┌── Python calls nova.rand()
    │
    ├── Cython validates arguments (shape, dtype, device)
    │     │
    │     └── C creates the tensor:
    │           ├── calculates size in bytes
    │           ├── allocates memory
    │           │     ├── CPU  → Rust allocates via the system
    │           │     └── GPU  → Rust → C++ bridge → cudaMalloc()/hipMalloc() (or their Async variants if supported)
    │           ├── creates structure (shape, dtype, strides)
    │           ├── writes random values into the buffer
    │           └── returns status
    │
    └── Cython translates the status:
          ├── success → returns Tensor to Python
          └── error → raises Python exception
```

### 2. Tensor Operation (planned: matmul not yet implemented in any backend)

```
    Z = nova.matmul(X, Y)

    ┌── Python calls nova.matmul()
    │
    ├── Cython validates arguments (types, compatible shapes)
    │     │
    │     └── C executes the operation:
    │           ├── calculates result shape
    │           ├── allocates memory for the result
    │           ├── executes kernel according to device:
    │           │     ├── CPU  → C code with SIMD
    │           │     ├── CUDA → C++/CUDA kernel
    │           │     └── HIP  → C++/HIP kernel
    │           ├── if gradient required:
    │           │     autograd registers the operation in the graph
    │           └── returns status
    │
    └── Cython translates the status:
          ├── success → returns Tensor Z
          └── error → raises Python exception
```

### 3. Backward (planned: autograd engine paused)

```
    loss = nova.mean(Z)
    loss.backward()

    ┌── Python calls backward()
    │
    ├── Cython initiates the backward pass
    │     │
    │     └── C++ (autograd engine):
    │           ├── traverses the graph in reverse order
    │           ├── for each operation:
    │           │     ├── computes gradients
    │           │     ├── allocates memory for new gradients
    │           │     ├── executes backward kernel (CPU/CUDA/HIP)
    │           │     └── accumulates into tensor's .grad
    │           ├── frees intermediate tensors (Rust releases memory)
    │           └── returns status
    │
    └── Cython translates the status:
          ├── success → None
          └── error → raises Python exception
```

---

## Core Subsystems (ncore)

### Core Runtime
Manages the complete tensor lifecycle:
- **Tensor**: N-dimensional structure with shape, strides, dtype and device.
- **Storage**: memory buffers with reference counting (delegated to Rust).
- **Device**: device detection and selection (CPU, CUDA, HIP, Meta).
- **DType**: system of 22 types (32/64-bit floats, low precision FP4/FP8/FP16/BF16, signed/unsigned/quantized integers).
- **Dispatch**: selects the correct implementation based on dtype and backend.
- **Copy**: copy between devices (CPU ↔ GPU).
- **Threading**: stratified worker pools (compute, autograd, dtloader) split by dynastrat; manual per-group assignment and automatic distribution are mutually exclusive, with oversubscription warnings.

### Representation (Repr)
Pipeline for serializing tensors to readable strings: scans data to determine a uniform format, formats each element according to its dtype, renders the N-dimensional structure with per-dimension truncation, and adds metadata (dtype, shape, device). Every entry point reports through `novaStatus_t`.

#### **Example:**
```
tensor([[-0.1367, -1.3516, -3.4062, ..., -3.3906, -3.8750, -4.6875],
        [-3.4062, -3.5781,  0.3418, ..., -4.0625,  0.8008, -4.4688],
        [-1.8125,  3.0469, -1.2891, ...,  2.6719, -1.7891, -4.0312],
        ...,
        [-1.6875, -2.5781, -2.6562, ..., -4.2500,  2.4531, -2.5625],
        [ 2.6406,  1.1875,  1.6406, ..., -1.1641, -3.0000,  0.5469],
        [ 4.0938, -2.0625,  0.1660, ..., -0.8906, -2.1406, -3.3438]],
       dtype=nova.bfloat16, shape=(32, 32), device='cuda:0', requires_grad=False)
```

### Dtypes (Reduced Types)
Soft-float implementation for low-precision types (FP4 E2M1, FP8 E4M3/E5M2/E8M0, FP16, BF16) with conversions to float32 and native compiler support when available (`_Float16`, `__bf16`).

### Launch Heuristics
GPU grid/block sizing in `ncore/include/ncore/headeronly/heuristics/kernels/`: one strictly-typed parameter struct per execution pattern (element-wise, reduction, layout, scan, sort/histogram, stencil, GEMM, gather/scatter, fused) inheriting `LaunchParamsBase`, resolved through `resolveLaunchConfig()`.

### Autograd (paused)
Reverse-mode automatic differentiation engine.
---

## Hardware Backends

| Backend | Status | Current Capabilities |
|---------|--------|---------------------|
| **CPU** | Active | SIMD for dtype casting (SSE4.2 to AVX10.2). Layouts: contiguous implemented, others in progress. Arithmetic ops pending. |
| **CUDA** | Active | Device detection, GPU allocator, host↔device transfers, CUDA kernels. |
| **HIP** | Active (Linux only) | Parallel to CUDA: detection, allocator, transfers, HIP kernels. Not available on Windows: RDNA 2/3 and CDNA consumer GPUs lack official Windows driver support. |
| **cuDNN** | Placeholder | No implementation. |
| **MIOpen** | Placeholder | No implementation. |
| **oneDNN** | Placeholder | No implementation. |
| **Quantized** | Placeholder | No implementation. |
| **Transformers** | Placeholder | No implementation. |

The three main backends (CPU, CUDA, HIP) are developed in parallel. CUDA and HIP are mutually exclusive at compile time (`-DUSE_CUDA=ON` or `-DUSE_HIP=ON`, not both). HIP is Linux-only; attempting `-DUSE_HIP=ON` on Windows produces a configure-time error.

Each GPU device owns one engine stream: a non-blocking stream created before any device work runs and reused by every allocation, transfer, and kernel launch the device performs. The null stream is never used for device work, because ROCm drops a pending null-stream kernel when the next null-stream operation waits host side for milliseconds. Launchers resolve the engine stream internally and never synchronize it, so a pipeline keeps its ordering without blocking the host. Draining is explicit and happens before a device pool is destroyed, because a free still queued on the engine stream keeps that pool alive. Never run the suites with `HIP_LAUNCH_BLOCKING=1`: it serializes every launch, hides the null-stream drop, and makes the gates meaningless.

The stream handle of each runtime is declared once, in `ncore/include/ncore/headeronly/stream_types.h`. A module that names a stream in a signature includes that file instead of redeclaring the opaque runtime type: the runtime definition is used when the runtime header is reachable, and an opaque forward declaration covers the translation units compiled without the runtime include path. Both spellings denote the same pointer type. The file is C-compatible because the kernel headers that name a stream are shared with C translation units, and the fallback spells the alias with `using` under C++ and with `typedef` under C.

---

## Memory Management (Rust)

`ncore_memory` is the Rust crate acting as the official memory allocator. All buffer allocation and deallocation goes through Rust.

```mermaid
---
config:
  theme: base
  themeVariables:
    fontSize: 0.8em
  flowchart:
    nodeSpacing: 25
    rankSpacing: 30
    wrappingWidth: 220
---
flowchart TB
    CALL["C / C++ core<br/>reserve() · retain() · release()<br/>resize() · empty_cache()"]
    FFI["ncore_memory · ffi/<br/>extern &quot;C&quot; exports"]
    MGR["manager<br/>HashMap&lt;ID, RustStorage&gt; + Mutex"]
    HANDLE["RustHandle<br/>id · size · align · repr(C)"]
    STORAGE["storage<br/>allocate() / deallocate()"]
    CPU["CPU heap<br/>std::alloc"]
    BUF["memorycsrc<br/>deviceReserve() / deviceRelease() / deviceResize()"]
    COPY["memorycsrc<br/>deviceTransfer()<br/>src → dst · stream · non_blocking"]
    API["Backend runtime API<br/>CUDA / HIP · detected at runtime"]
    GPU["GPU pool<br/>CUDA / HIP"]

    CALL --> FFI --> MGR
    MGR --> HANDLE
    MGR --> STORAGE
    STORAGE --> CPU
    STORAGE --> BUF
    STORAGE --> COPY
    BUF --> API
    COPY --> API
    API --> GPU
```

`empty_cache(device_id, min_bytes_to_keep)` returns the reclaimable backing of the device pool to the runtime. The memory that live allocations hold stays reserved, so the trim never invalidates a buffer. The Rust layer reaches the backend through the same bridge, and the backend drains the device engine stream first: a free still queued there keeps its block counted as used.

Backend primitives (`cudaReserve/Release/Resize/Transfer` and HIP mirrors) are the only place where a stream handle crosses the native border, as a trailing nullable argument. Null selects the device engine stream; a given stream enqueues without synchronizing so allocations, copies, and kernels chain in stream order. The caller owns ordering across streams. Every buffer remembers the stream its allocation ran on, and releasing or resizing it on a different stream is rejected: crossing streams requires an explicit event dependency. `deviceEventRecord`, `deviceEventWait`, and `deviceEventDestroy` expose backend-neutral events for local multi-GPU dependencies. Peer copies query both device directions and enable access both ways. They record readiness on the source engine stream, make the destination engine stream wait, enqueue the peer copy there, then record destination completion and make the source engine stream wait before returning. This keeps a later source release behind the peer read. Unsupported peer links return `novaBackendNotSupported` without moving data.

The Rust-facing allocator ABI takes no stream: `reserve`, `release`, and `resize` are Rust exports with no stream argument, and `launchContiguousKernel(src, dst)` resolves the engine stream of the active device before dispatching. The C++ FFI in `ffi.hpp` does accept an opaque stream on `deviceReserve`, `deviceRelease`, `deviceResize`, and `deviceTransfer`; null selects the device engine stream. `deviceTransfer` also takes `non_blocking`: host-involving copies wait on the stream when false and only enqueue when true, while device-to-device copies never wait and rely on stream order. Cross-ordinal device copies use `devicePeerTransfer` with source and destination ordinals. On HIP/ROCm, async H2D into a freshly pool-allocated buffer is not always observed by a subsequent kernel on the same stream, so callers that mix H2D with dependent device work must synchronize the stream at that boundary; CUDA does not require it. Mixing the engine stream with a caller stream in one pipeline breaks ordering and is not supported.

---

## Build System (CMake)

| Aspect | Detail |
|---------|--------|
| **Standards** | C23 and C++23 |
| **Compilers** | GCC ≥ 15.0 (Linux), Clang ≥ 20.1 (Linux and Windows, including clang-cl). MSVC `cl.exe` is not a project compiler, but CUDA on Windows requires it as nvcc's host compiler via `CUDA_HOST_COMPILER`. |
| **GPU Backends** | `-DUSE_CUDA=ON` (Windows/Linux) or `-DUSE_HIP=ON` (Linux only, mutually exclusive with CUDA) |
| **SIMD** | Automatic detection: SSE4.2, AVX/AVX2, AVX-512, AVX10, AMX |
| **Optimizations** | LTO enabled by default, hardening linker flags |
| **Sanitizers** | ASan and UBSan (Linux-only) (`-DUSE_ASAN=ON` / `-DUSE_UBSAN=ON`) |
| **Tests** | GoogleTest + CTest (C/C++), pytest (Python) |

### Main Targets

| Target (alias) | Type | Content |
|--------|------|---------|
| `nova` | SHARED | Main native core library |
| `ncore_obj` (`ncore::obj::core`) | OBJECT | C core |
| `autograd_obj` (`ncore::obj::autograd`) | OBJECT | C++ autograd |
| `dtypes_obj` (`ncore::obj::dtypes`) | OBJECT | C++ reduced types |
| `native` (`ncore::native`) | STATIC | Aggregates all backends (cpu, cuda, hip, kernels) |
| `ncore_memory` (`ncore::memory`) | IMPORTED STATIC | Rust crate |
| `memorycsrc` (`ncore::memory::csrc`) | STATIC | C++ bridge for GPU memory |

### Building the Project

Prerequisites: CMake ≥ 3.27 and Ninja. vcpkg arrives as a git submodule at `thirdParty/vcpkg`; the preset scripts point `VCPKG_ROOT` at it and every preset loads `$env{VCPKG_ROOT}/scripts/buildsystems/vcpkg.cmake`. The build scripts initialize and bootstrap it on demand through `scripts/lib/vcpkg-env.sh`, so a from-source build needs no separate setup step; `scripts/update-vcpkg.sh --remote` is the maintainer bump. The registry baseline is gone: vcpkg resolves against the submodule commit pinned by the repository. Every preset builds out-of-source into `build/<preset-name>/`; list them all with `cmake --list-presets`.

#### Preset Naming Convention

Visible presets follow `<backend>[-<sanitizer>][-test]-<config>-<os]`:

| Component | Values | Notes |
|-----------|--------|-------|
| `<backend>` | `cpu`, `cuda`, `hip` | `hip` presets are Linux-only |
| `<sanitizer>` | `asan`, `ubsan` | Optional. UBSan presets are Linux-only |
| `-test` | (optional) | Optional. Enables GoogleTest + CTest (`BUILD_TESTING=ON`) |
| `<config>` | `release`, `debug` | Sets `CMAKE_BUILD_TYPE` |
| `-os` | `linux`, `windows` | Compilers: Linux → gcc/g++, Windows → clang-cl + lld-link. HIP forces clang and disables LTO |

Examples: `cpu-release-linux`, `cpu-asan-test-debug-linux`, `cuda-test-release-windows`, `hip-ubsan-test-debug-linux`.

#### Option 1: Workflow Presets

Chain configure → build (→ test for `-test-*` presets) with the helper scripts:

```bash
scripts/build-presets.sh cpu-release-linux && scripts/compile-presets.sh -j $(nproc) cpu-release-linux  # configure + build
scripts/build-presets.sh cpu-test-debug-linux && scripts/compile-presets.sh -j $(nproc) cpu-test-debug-linux && scripts/run-tests.sh cpu-test-debug-linux  # configure + build + test
```

#### Option 2: Step by Step

```bash
scripts/build-presets.sh cpu-test-debug-linux                # 1. configure → build/cpu-test-debug-linux/
scripts/compile-presets.sh -j $(nproc) cpu-test-debug-linux  # 2. compile
scripts/run-tests.sh cpu-test-debug-linux                    # 3. run tests (-test-* presets only)
```

Test presets print output on failure and error out when no tests are registered.

#### Option 3: Helper Scripts (bulk operations)

Configure or build many presets at once. Both scripts print one summary line per preset (with a live progress spinner on a TTY) and write full output to `build/logs/<preset>.log`.

| Script (bash / pwsh) | Purpose | Options |
|----------------------|---------|---------|
| `scripts/build-presets.sh` / `.ps1` | Configure matching presets (`cmake --preset`) | `-c/--continue`, `-l/--list` |
| `scripts/compile-presets.sh` / `.ps1` | Build already-configured presets (`cmake --build`) | `-C/--config Release\|Debug`, `-j/--jobs N`, `-c/--continue`, `-l/--list` |
| `scripts/run-tests.sh` / `.ps1` | Run matching `*-test-*` presets with ctest | `--force-stop-on-failure`, `-l/--list`, `-- CTEST_ARGS...` |
| `scripts/update-vcpkg.sh` / `.ps1` | Initialize or move the vcpkg submodule (maintainer bump) | `-r/--remote`, `-h/--help` |
| `clean.sh` / `.ps1` | Clean one CMake tree, logs, or the complete `build/` directory | `--target`, `-n/--dry-run`, `-y/--yes` |

The four preset/test runners share colors, error handling, elapsed-time
formatting, preset discovery, and progress rendering from
`scripts/lib/common.sh` and `scripts/lib/common.psm1`. `build-presets`
and `compile-presets` select the pinned vcpkg through
`scripts/lib/vcpkg-env.sh` and `scripts/lib/vcpkg-env.psm1`, so a
reconfigure triggered by the build uses the same toolchain as the
configure step. `run-tests` continues
after a failing preset by default; `--force-stop-on-failure` changes that to
fail-fast. Arguments after `--` are forwarded to ctest, and each preset's
complete output is saved under `build/logs/tests/`.

`clean --target <build-directory>` invokes `cmake --build <dir> --target
clean`, preserving the configured tree. Since the codegen outputs live in
the source tree but are Ninja-tracked build outputs, the script snapshots
them beforehand and restores them afterwards, byte for byte. `--target logs`, `test-logs`, and
`build-logs` remove the corresponding log scope. Running `clean` without a
target removes the whole `build/` directory and requires confirmation unless
`--yes` is supplied.

```bash
scripts/build-presets.sh                  # configure every preset
scripts/build-presets.sh cpu              # configure cpu-* presets
scripts/compile-presets.sh cpu            # build configured cpu-* presets
scripts/compile-presets.sh -c -j $(nproc) cuda  # build cuda-* presets, N jobs, keep going on failure
scripts/run-tests.sh cuda -- -R 'MemoryAllocator.*'  # run a filtered test set
./clean.sh --target logs                   # remove all build and test logs
```

- Filters match a backend prefix (`cpu`, `cuda`, `hip`) or an exact preset name. `build-presets` takes a single filter; `compile-presets` accepts multiple filters.
- `--config` defaults to the value derived from the preset name (`*-debug*` → Debug, otherwise Release).
- Both scripts abort on the first failure unless `--continue` is given. Exit status: `0` success · `1` failure · `2` usage error.
- On Windows, configuring `cuda-*` presets requires the `CUDA_HOST_COMPILER` environment variable (e.g., pointing to MSVC's `cl.exe`); otherwise those presets are skipped.
- Typical verification loop: `scripts/build-presets.sh <preset>` → `scripts/compile-presets.sh <preset>` → `scripts/run-tests.sh <preset>`.
- CI uses the same scripts and presets. `ci.yml` pins `ubuntu-26.04` and `windows-2025`; `gpu-sim.yml` stays on `ubuntu-24.04` because setup-pantheonsim supports only the 24.04 and 22.04 images.
- The Windows job runs `scripts/ci/install-llvm-windows.ps1` before configure: the VS 2026 STL requires Clang 22+, while `windows-2025` ships LLVM 20.1.8. The installer is pinned to an official LLVM release and checked against its published SHA256.
- Every job that configures a preset installs uv first: `NovaNNRuntime.cmake` calls `uv run` at configure time to list codegen outputs.
- Required checks are the single aggregate job `ci` and `branch-origin`. Keep job names unique across workflows: GitHub requires that for required checks.
- Logs are uploaded as artifacts on failure. A cache of `build/` is deliberately not used because logs accumulate and can hide the origin of a failure.

---

## Project Status

- **v5.0.0** in active development: complete core rewrite with C23/C++23/Rust.
- **v4.0.4**: stable legacy version (Python + NumPy) published on PyPI. The current Python code in `nova/` belongs to this version and will be replaced by Cython bindings to the native core.
- Core runtime (tensor, storage, device, dtype, repr) is advanced. CPU backends with complete SIMD for dtype casting. GPU backends with base infrastructure plus tiered launch heuristics. Threading runs stratified worker pools with manual/auto modes; repr reports through `novaStatus_t`.
- CI is active in `.github/workflows/`. `ci.yml` is the required gate for every PR into `dev` or `main`; `branch-policy.yml` requires PRs into `main` to come from `dev`; `gpu-sim.yml` adds optional CUDA/HIP coverage on simulated GPUs; `nightly.yml` sweeps all CPU presets. CD is not implemented yet.

---

## Agent Guidelines

Working practices for any agent operating in this repository. Each rule
exists because skipping it caused a concrete failure during development.

### Verify, never assume

- Compiler and linkage facts come from the build tree, never from memory:
  `CMakeCache.txt` for compilers, `build.ninja` for flags and libraries,
  `ldd` of the actual test binaries for runtime linkage. Example: CUDA
  presets build host code exclusively with GCC/G++ (`nvcc` handles device
  code); HIP presets use Clang. Assuming the opposite misattributes bugs to
  the wrong toolchain.
- Before implementing anything that depends on documented semantics
  (intrinsics, ISA behavior, compiler flags, sanitizer options, etc), fetch the
  official source online: Intel SDM / Intrinsics Guide, GCC and Clang
  manuals, LLVM sanitizer documentation, etc. Memorized semantics have been
  wrong here; cited references are part of the deliverable.

### Investigate before designing

- When a case looks unsupported (e.g: a dtype the API rejects, a device without
  storage, an edge the current code refuses, etc), the first move is to find out
  how it *should* work: read the tree for the established convention, and
  when the behavior is defined outside this project (IEEE-754 rounding,
  ABI rules, driver contracts), fetch the official source. Rejecting a
  valid case instead of designing it is the same failure as guessing
  semantics that could have been looked up: both ship a private opinion
  as code.
- Know the API before writing one. Grep for existing helpers and call
  patterns first; the codebase already has conventions for views, shapes
  in storage units vs logical units, error reporting and refcount
  ownership. Reimplementing what a function already does splits the
  convention in two, and the review will make you delete one of them.

### Working flow (scale it to the task)

One pass that fits most work, heavier or lighter as the change demands:

1. **Investigate.** Read the code under change and write the facts down
   with file:line. Mark what is verified and what is still an assumption.
2. **Propose.** A short plan with the owner's decision points called out.
   No code before the plan is approved; a silent scope expansion is how
   trust gets spent.
3. **Implement the minimal delta.** Docs updated in the same pass, in the
   tree's voice. One convention per concept: extract the helper rather
   than copy the pattern a third time.
4. **Test through the test-creator agent**, following the standards of
   the existing tests. Pin every semantic that was decided; a changed
   behavior without a pin will drift back.
5. **Verify with the preset scripts**, then re-run the relevant suites
   independently before reporting. Never pass along only a subagent's
   summary; stale binaries and old logs have lied here before.
6. **Review.** The implementation-review agent gives the verdict.
   Iterate on its findings until green; findings that are pre-existing
   defects get reported with file:line and the owner decides.
7. **Keep session memory.** A folder under `agents/memory/` per working
   session (context, plan, evidence, state) so an auto-compact resumes
   from the repository, not from chat.

### Audit your own work

- Re-read your own spec and diffs looking for the errors you would flag
  in someone else's code. Incompatible example shapes, a doc line that
  contradicts the paragraph next to it, a predicate that answers true
  for a live object: catching these before presenting costs minutes;
  after, it costs a build cycle each.
- Incoherences found along the way (dead computations, comments that
  promise checks the code never performs) are reported with file:line.
  Neither silently folded into the task nor silently dropped: the owner
  decides what becomes scope.
- A fix that does not explain why the tree was built the other way is
  not understood yet. Understand first, then change.

### Generated code

- Files whose banner reads "DO NOT EDIT THIS FILE – GENERATED CODE" (for example
  `ncore/native/cpu/dtype/DTypeCasting.c`) are produced by the codegen
  pipeline under `tools/codegen/`. Never edit them directly: edit the Jinja
  template and JSON rules, then regenerate:

      uv run tools/codegen/generate.py gen --all --keep-going --run-formatters

- All Python tooling in this repository runs through `uv`.

### SIMD and numeric invariants

- Loop invariant for every vectorized kernel: bytes loaded per iteration
  must equal source element size times the loop step. Watch width traps
  (`_mm_loadl_epi64` loads 8 bytes while `_mm_cvtepi8_epi32` consumes only
  the low 4).
- Splitting a wide body into two narrow stores requires raising the loop
  step to the SOURCE lane count; otherwise odd sizes trade an over-read for
  an overlapping write.
- Read the Intel Intrinsics Guide before writing or modifying intrinsics.
  Always.

### Editing discipline

- Manual edits with unique anchors; re-read after multi-line replacements.
  Do not use `sed -i`.
- Comments state rationale, never narration. Banned: em-dash "--" separators in
  comments or documentation (use something else).
- Headers shared with C++ cast through `STATIC_CAST` from
  `ncore/include/ncore/headeronly/macros.h`. A C-style cast in a C header
  raises `-Wold-style-cast` in every C++ translation unit that includes it.
- The documentation voice lives in
  `.agents/skills/doxygen-c-cxx-documentation/SKILL.md`: one-line briefs,
  details only for a non-obvious why, and deletion of what the signature
  already says.
- Struct and table aggregates use designated initializers with one member
  per line (`{.name = ..., .pattern = ...}`). Plain scalar arrays remain
  positional.
- Header suffixes: test-tree utilities `.hpp`, C `.h`,
  header-only C++ `.hh`.
- Kernel defects are reported and pinned by tests; kernel semantics are
  never changed unilaterally. Propose the change and await the owner's
  decision.

### Build and test hygiene

- Use the `--help` option to learn how to use scripts in [`scripts/`](scripts/)
- A failed Ninja compile deletes object files, so a subsequent ctest runs a
  stale binary silently. Confirm builds succeeded before interpreting test
  results; grep `build/logs/<preset>.log` for `error:`.
- Build logs accumulate: the preset scripts append to
  `build/logs/<preset>.log`, so a hit there can come from an older run.
  Check the hit against the last build line in the same log, or move the log
  aside before a run whose output has to be read.
- Incremental builds hide warnings in the translation units they skip. To
  measure warnings, clean the tree first (`./clean.sh --target
  build/<preset>`) and rebuild: the build must come out warning free.
- Moving the vcpkg submodule re-resolves the ports, since the submodule
  commit is the registry baseline. Re-run the gates after a bump.
- Save full command output to files and grep them; truncated pipes have
  hidden hundreds of failures.
- Intentional GTEST_SKIPs carry reason strings and are part of the spec;
  never widen or remove them without cause.
- Sanitizer presets configure their runtime environment through
  `NOVA_SANITIZER_ENV` in `ncore/tests/CMakeLists.txt` and `suppr.txt` at
  the repository root. Leave this wiring intact.

---

## TL;DR

NovaNN combines **C23** (portable numerical core), **C++23** (autograd and GPU kernels), **Rust** (safe memory), **Cython** (efficient bindings) and **Python** (API). It is in active development of its version 5.0.0, where the native core completely replaces NumPy. It supports CPU, CUDA and HIP, with a modular architecture aimed at being a complete "PyTorch + transformers + PEFT + datasets" ecosystem in a single tool.

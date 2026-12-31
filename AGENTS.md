# NovaNN: Deep Learning Ecosystem

## What is NovaNN

NovaNN is a deep learning ecosystem built from scratch. Its goal is to be a
unified tool that integrates all the capabilities needed for the model
lifecycle: architecture definition, pretraining, mid-training, fine-tuning,
post-training (SFT, DPO, GRPO), quantization, PEFT (LoRA/QLoRA), inference and
deployment.

API design inspired by PyTorch. The target ecosystem is roughly *torch +
torchvision + transformers + datasets + PEFT + bitsandbytes + TRL* in a single
tool, with a modern design that uses C23, C++23 and Rust for the
high-performance core and Cython as the bridge to a clean Python API.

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
    MID["MID-TRAINING<br/>Continued pretraining<br/>Domain adaptation"]
    FT["FINE-TUNING<br/>Task adaptation"]
    FULL["FULL FINE-TUNING<br/>All parameters"]
    PEFT["PEFT<br/>LoRA / QLoRA"]
    POST["POST-TRAINING<br/>SFT · DPO · GRPO<br/>Preference / RL alignment"]
    OPT["MODEL OPTIMIZATION<br/>Quantization<br/>FP8 / NF4<br/>Conversion"]
    INF["INFERENCE<br/>Forward · Generation<br/>KV cache · Sampling"]
    DEP["DEPLOYMENT"]

    DATA --> PT --> MID --> FT
    FT --> FULL
    FT --> PEFT
    FULL --> POST
    PEFT --> POST
    POST --> OPT --> INF --> DEP
```

---

## Tech Stack

| Language | Role | Purpose |
|----------|------|---------|
| **C23** | Core | Tensor, storage, device, dtype, dispatch, repr, CPU kernels, RNG and operations. |
| **C++23** | Components | Operation dispatch, vendor adapters, GPU launch layer, C++ wrappers; autograd engine paused. |
| **CUDA C++20 / HIP C++23** | Device code | Native GPU kernels; most HIP kernels are generated from CUDA at build time. |
| **Rust** | Memory | Allocation, deallocation, reference counting, GPU pools, transfers, streams and events. |
| **Cython** | Binding | Target bridge for the native core; not implemented yet. |
| **Python** | High-level API | `nova/` is currently the legacy v4.0.4 Python+NumPy package. |

---

## Current Call Flows (v5 native core)

> The native core is not yet bound to Python: `nova/` is still v4.0.4
> Python+NumPy and there is no Cython layer yet. The flows below describe the
> native C/C++ API that exists today. Target Python entry points such as
> `nova.matmul` and `nova.Tensor.backward()` are not implemented in `ncore`.

### 1. Tensor Creation and Storage

```
    create_tensor() / create_scalar_tensor()
      ├── validates shape, dtype, device; computes strides and storage shape
      ├── meta device → metadata only, storage = nullptr
      └── CPU / GPU → safe_allocator()
            └── reserve() Rust FFI
                  ├── CPU heap or pinned host memory
                  └── CUDA / HIP memory pool on the device engine stream
```

### 2. Dispatched Operation (current: sum reduction)

```
    sum_op(&params)
      ├── sum_validate_params()          nulls, axes, output shape/dtype
      ├── make_sum_config()              traversal_build() normalizes layouts
      │                                  and resolves the compute dtype
      └── run(kSumOp, &cfg)
            ├── meta_impl              success no-op
            ├── cpu_dispatch           oneDNN rung → native CPU sum leaf
            └── gpu_dispatch           cuDNN / MIOpen rung → native CUDA/HIP sum
```

Each rung that cannot serve the call returns `novaStepDown` and the ladder
descends to the next available rung; the native rung always closes the ladder.

### 3. Direct Kernel Paths

- **Fill**: `fill()` selects meta / host / device. Host calls
  `fill_cpu_impl()`; device calls `launchFillKernel()` on the engine stream.
- **Dtype cast**: `cast()` uses the CPU `cast_dispatch` table on host or
  `launchDtypeCastingKernel()` on device.
- **Layout and copy**: `contiguous()` uses the CPU contiguous leaf or
  `launchContiguousKernel()`; `copy_strided_elements()` uses the host strided
  copier or `launchStridedCopyKernel()`. `deepcopy()` copies within one device.
- **Uniform**: `uniform()` validates dtype, layout, placement, generator and
  range once, classifies the layout once, plans the generator transition, then
  calls `uniform_cpu_impl()` or launches `launchUniformKernel()`. The GPU host
  path commits the generator only after a successful launch; parked lanes are
  written by the kernel. The shared version handle advances once in `uniform()`.
- **Raw RNG fill**: `generator_fill_u32/u64()` and `default_fill_u32/u64()`
  advance a handle. CPU fills use Xoshiro or Philox loops; GPU fills plan the
  Philox transition, call `launchRngFillU32/U64Kernel()`, then commit.

### 4. Representation

`tensor_repr()` / `tensor_repr_debug()` / `tensor_repr_with_options()` build a
`ReprContext` (bounded scan for column width and notation), render the layout
with truncation, append metadata, and return a heap string; `tensor_print()`
wraps the same pipeline. GPU tensors are shadowed to host through the transfer
API.

### 5. Future Binding Layer

The intended Python path is Python → Cython validation → C API. It does not
exist yet; the Python code under `nova/` belongs to v4.0.4 and still executes
on NumPy.

---

## Core Subsystems (ncore)

### Tensor, Storage and Layouts

- **Tensor**: N-dimensional array with `shape`, byte `strides`, byte `offset`,
  `dtype`, `device`, `item_size`, `size`, `logical_size`, a shared
  `VersionHandle version`, autograd placeholders and quantization fields
  (`scale_`, `zero_point_`). Views retain the same version handle, so an
  advance performed through one alias is visible through every other alias.
  `NOVA_MAX_DIMS` is 64; `NUM_DTYPES` is 22.
- **Packed dtypes**: FP4 E2M1 (`float4_e2m1fn_x2`) stores two logical values
  per byte. Tensor shape and strides count storage units; `logical_size` and
  `dtype_packing_factor()` track unpacked values. Packed types may not move the
  innermost dimension in transpose/permute, and broadcast cannot stretch the
  packed innermost dimension.
- **Storage**: reference-counted `TensorStorage` backed by Rust `RustHandle`.
  `create_view()` shares storage via `retain()`; `collect()` releases it.
  Views require a contiguous source; `contiguous()` returns a view when already
  contiguous or materializes a copy otherwise.
- **Views and layout**: `transpose()` and `permute()` produce storage-sharing
  views; `broadcast()` produces zero-stride views with a shared broadcast shape.
  `deepcopy()` refuses broadcast views (the backing storage is smaller than the
  logical shape); call `contiguous()` first to materialize one.
- **Copies**: `deepcopy()` copies metadata, data and gradient chains within one
  device; host copies use SIMD unaligned vector spans; device copies use the
  transfer API. `copy_strided_elements()` copies between arbitrary strided
  layouts on host or device.
- **Devices**: `DeviceCPU`, `DeviceGPU`, `DeviceMeta`. A GPU sentinel (`id = -1`)
  resolves through the calling thread's current device. Meta tensors carry no
  storage and are valid inputs for shape/validation flows.
- **Status**: every API reports through `novaStatus_t` (`err` + `message`).
  `novaStepDown` is the internal rung-fallback signal; it is not a user-facing
  failure when a lower rung serves the call.
- **C++ wrappers**: `ncore/include/ncore/headeronly/wrappers/tensor.hh` exposes
  RAII `TensorCXX`; `generator.hh` exposes `GeneratorCXX`.

### DTypes, Classification and Casting

- **22 tags** in `DTypeTag`: Float32, Float64, Float16, BFloat16, FP8 E4M3fn,
  FP8 E5M2, FP8 E8M0fnu, FP4 E2M1fn (packed pairs), signed/unsigned integers
  (8/16/32/64-bit) and their quantized signed/unsigned variants.
- **Reduced types**: C++ soft-float implementations live under
  `ncore/src/dtypes/` and `ncore/include/ncore/headeronly/dtypes/`; native
  `_Float16`/`__bf16` are used when the compiler provides them. FP8 E8M0 is a
  storage-only scale format and defines no arithmetic.
- **Classification and promotion**: `dtype_tables` classify floating, integer,
  signed/unsigned and quantized tags. `promote_dtypes()` and
  `dtype_result_type()` follow project-wide rules: widen within families, lift
  low-precision floats to BF16 with integers, reject E8M0 mixed pairs, mixed
  quantized pairs and Signed64/UnSigned64 folds.
- **Casting**: `cast()` dispatches 212 non-diagonal conversion pairs among the
  16 storage-form tags (quantized tags have no cast pairs; E8M0 interconverts
  only with Float32). CPU kernels are generated with scalar and SIMD variants
  (SSE4.2, AVX/AVX2, AVX-512F/extensions including FP16/BF16, AVX10.1/2);
  GPU kernels cover the same pairs, including packed FP4 unpack/pack paths and
  soft-float helpers shared with the host semantics.
- **Quantized tensors**: tags, scale/zero-point fields and repr formatting
  exist, but quantized arithmetic, fill, sum and random kernels are not
  implemented.

### Operation Layer, Traversal and Dispatch

- **Operations**: `ncore/include/ncore/ops/ops.h` currently registers one
  `OpKind`: `kSumOp` (sum reduction). There is no matmul or general binary
  arithmetic kernel yet.
- **Traversal**: `TensorTraversalConfig` mirrors PyTorch's iterator policy:
  operands are normalized onto a common broadcast shape with byte strides,
  dtype promotion flags, same-device checks, overlap checks, optional output
  resize and CPU-scalar exceptions. `traversal_build()` validates and resolves
  the common dtype; consuming operations own any cast/output mutation.
- **Dispatch** (`ncore/include/ncore/core/backend.h`,
  `ncore/src/core/backend.c`): each `BackendTag` names an implementation rung:
  native CPU/GPU, oneDNN, OpenBLAS (`kBLAS`), cuDNN, cuBLAS, MIOpen, hipBLAS.
  Native rungs carry priority 20 and run last; vendor rungs carry priority 10.
  `backend_ladder_for()` builds an ascending rung ladder; a thread-local
  64-slot decision cache maps `DispatchKey` to the selected rung.
- **Per-placement entry points**: operations register a `DispatchVariant` with
  meta, CPU and GPU paths via `INITIALIZE(...)` constructors and route through
  `run()` by input placement. Rung leaves return `novaStepDown` to descend.
- **Sum reduction**: `sum_op()` supports meta, host and device placements,
  arbitrary axes, `keepdim`, optional compute-dtype casting (`has_dtype`) and
  strided layouts. Shared header-only helpers in
  `ncore/include/ncore/headeronly/ops/reduction/` build the canonical reduction
  form, cast views, keys, ladders and validation. Native CPU and GPU leaves
  support Float64, Float32, Float16, BFloat16, FP8 E4M3fn and FP8 E5M2.
- **Vendor reduction rungs**: oneDNN (CPU; Float32, BFloat16, Float16,
  Signed32, Signed8, UnSigned8; thread-local primitive cache), cuDNN (CUDA;
  Float32, Float64; input rank ≤ 8; per-device plan cache) and MIOpen (HIP;
  Float32, Float64, Float16, Signed8, Signed32; input rank ≤ 6; per-device
  plan cache). Vendor rungs are compiled only when their build option is on
  and fall back to native on unsupported shapes/dtypes.
- **BLAS rungs**: `kBLAS`, `kCuBLAS`, `kHipBLAS` are reserved descriptors that
  report unavailable; no BLAS integration exists yet.

### Random Subsystem

- **Engines**: Philox4x32-10 (`philox.h`) is counter-based, works on host and
  device, and is the only engine allowed for GPU fills. Xoshiro256++ is host
  only and supports jump, long-jump and arbitrary jump-to (`xoshiro256.h`).
  SplitMix64 (`splitmix64.h`) seeds both engines.
- **Generator handle** (`ncore/include/ncore/rand/generator.h`): `Generator_`
  is plain value state (`seed`, `subsequence`, `offset`, `device`, `engine`,
  live state union, parked-lane cache), so copying forks a stream. APIs cover
  `generator_init`, `generator_fill_u32/u64`, `generator_clone`,
  `generator_get_state`/`generator_set_state` (snapshots are 5 entries for
  Xoshiro and 7 for Philox; parked mid-block lanes are not serialized),
  `generator_u32/u64_stream_at` (CPU stream positioning), `manual_seed`,
  `default_generator`, `default_fill_u32/u64`, and the default-generator lease
  (`default_generator_lease`/`default_generator_return`).
- **Defaults**: CPU default uses Xoshiro256; each GPU ordinal owns a Philox
  default with its own mutex. Copies of a default are frozen snapshots; shared
  consumption goes through default fills or a lease, which holds the mutex for a
  multi-step fill.
- **Generation plan/commit**: GPU fills plan from parked lanes plus whole
  Philox blocks, launch the native RNG kernel, and commit only on success;
  offset and lane cache stay continuous across split fills, and zero demand is
  a no-op.
- **Uniform distribution** (`ncore/include/ncore/rand/uniform.h`): public
  `uniform(const UniformParams *params)` with `UniformParams { ten, low, high,
  generator }`. Supports CPU, CUDA, HIP and meta destinations; sampleable dtypes
  are Float32, Float64, Float16, BFloat16, FP8 E4M3fn and FP8 E5M2. Rejects
  storage-only FP4/E8M0, non-floating dtypes, expanded stride-zero layouts and
  overlapping strides; supports non-overlapping strided/offset views. Shared
  math lives in `ncore/include/ncore/headeronly/rand/uniform_math.h`; parked
  lanes are written in the kernel, and the public entry owns validation and the
  single shared version handle advance. No cuRAND/hipRAND is used.

### Threading and Parallel Decisions

- **Thread budget** (`ncore/include/ncore/threading/threads.h`): a process-wide
  logical thread budget may be set once; it is stratified across
  `ParallelComputeGroup`, `ParallelAutogradGroup` and `ParallelDTLoaderGroup`.
  Direct per-group assignment and automatic stratification are mutually
  exclusive per process; oversubscription prints an advisory warning.
  `DYNASTRAT.md` documents the stratification policy.
- **CPU parallel decisions** (`ncore/include/ncore/threading/parallel/`): O(1)
  decision predicates per work pattern (elementwise, layout, reduction, GEMM,
  stencil, scan, gather, sort, RNG, serial, fused) return whether to fork and
  the effective thread count from grain/traffic facts. CPU copy, layout, fill
  and RNG paths consume these decisions under `NOVA_OPENMP`; the autograd and
  dtloader budgets are wired into the API for their future engines.

### Representation (Repr)

Pipeline for serializing tensors to readable strings: scans bounded head/tail
data to determine column width and notation, formats each element according to
its dtype (float, int, quantized with optional dequantized display), renders the
N-dimensional structure with per-dimension truncation, and adds metadata
(dtype, shape, device, autograd state) according to normal or debug mode. Every
entry point reports through `novaStatus_t`; output strings are heap-allocated
and owned by the caller.

#### Example

```
tensor([[-0.1367, -1.3516, -3.4062, ..., -3.3906, -3.8750, -4.6875],
        [-3.4062, -3.5781,  0.3418, ..., -4.0625,  0.8008, -4.4688],
        [-1.8125,  3.0469, -1.2891, ...,  2.6719, -1.7891, -4.0312],
        ...,
        [-1.6875, -2.5781, -2.6562, ..., -4.2500,  2.4531, -2.5625],
        [ 2.6406,  1.1875,  1.6406, ..., -1.1641, -3.0000,  0.5469],
        [ 4.0938, -2.0625,  0.1660, ..., -0.8906, -2.1406, -3.3438]],
       dtype=nova.bfloat16, shape=(32,32), device='cuda:0')
```

### Launch Heuristics

GPU grid/block sizing lives in
`ncore/include/ncore/headeronly/heuristics/kernels/`. `LaunchParamsBase` is
extended by one strictly-typed parameter struct per execution pattern
(element-wise, reduction, layout transformation, parallel scan, sort/histogram,
spatial neighborhood/stencil, GEMM, gather/scatter, fused operator) and resolved
through `resolveLaunchConfig()`. A cheap `Fast` tier uses fixed geometry; the
`Full` tier runs the pattern analysis and caches recent configs in an advisory
64-entry table. `ncore/include/ncore/headeronly/magic_division.hh` supplies
reciprocal tables used by coordinate-decoding kernels.

Local multi-GPU planning lives in `ncore/include/ncore/heuristics/distribution.h`:
`resolveDevicesFor()` applies an opt-in roofline cost model and fails closed to
a one-device plan when facts, residency, grain, peer access or predicted gain
do not justify sharding. It only records shard descriptors; it does not
allocate or launch work.

### Autograd (paused)

The native autograd engine is paused: `ncore/src/autograd/engine.cpp` contains
only the scheduler design notes, and no backward execution is implemented in
`ncore`. Tensor structs still carry `grad`, `grad_fn_`, `requires_grad_`,
`retain_grad_` and a `VersionHandle version`, and `deepcopy()`/`collect()`
traverse gradient metadata. The legacy Python autograd under `nova/autograd/` belongs to v4.0.4.

---

## Hardware Backends

| Backend | Status | Current Capabilities |
|---------|--------|---------------------|
| **CPU** | Active | Runtime SIMD dispatch; 212 dtype-cast conversions; fill; contiguous/strided copy; sum reduction; uniform fill; Philox/Xoshiro RNG; OpenMP-parallel loops via threading decisions. |
| **CUDA** | Active | Detection, engine stream, allocator, transfers, events, peer copies; dtype casting; fill; contiguous/strided copy; RNG fill; uniform; native sum; optional cuDNN sum rung. |
| **HIP** | Active (Linux) | Same native surface as CUDA; most kernels generated from CUDA at build time; manual HIP casting and sum kernels; optional MIOpen sum rung. |
| **oneDNN** | Active (optional) | CPU sum reduction primitive with thread-local LRU primitive cache; enabled by `-DUSE_DNNL=ON`. |
| **cuDNN** | Active (optional) | CUDA sum reduction plan cache; requires `-DUSE_CUDA=ON -DUSE_CUDNN=ON`. |
| **MIOpen** | Active (optional) | HIP sum reduction plan cache; requires `-DUSE_HIP=ON -DUSE_MIOPEN=ON`; MIOpen comes from ROCm, not vcpkg. |
| **OpenBLAS / cuBLAS / hipBLAS** | Reserved | `kBLAS`, `kCuBLAS`, `kHipBLAS` rungs exist but report unavailable; no implementation yet. |

Quantized compute and transformer layers are not implemented in the native
core. Vendor rungs are off by default and no preset or CI job currently enables
them.

The three main backends (CPU, CUDA, HIP) are developed in parallel. CUDA and
HIP are mutually exclusive at compile time (`-DUSE_CUDA=ON` or
`-DUSE_HIP=ON`, not both). HIP is Linux-only; Polaris/Vega/RDNA1 architectures
are rejected at configure time, and `-DUSE_HIP=ON` on Windows fails at configure
time. CUDA targets SM 75 and newer (default list `75;80;86;89;90;100;103;110;
120;121`); the HIP default list covers CDNA1–4 and RDNA2–4
(`gfx908;gfx90a;gfx942;gfx950` and `gfx1030`–`gfx1201` subsets).

HIP kernels are generated from CUDA sources at build time by
`tools/hipify/hipify_kernel.py` (which invokes `hipify-perl` and project
renames). Generated currently: `ContiguousLayoutKernel`, `FillKernel`,
`StridedCopyKernel`, `RngFillKernel`, `UniformKernel`. Hand-written HIP files:
`DtypeCastingKernel.hip` and `reduction/SumKernel.hip`. `hipify-perl` must be on
the PATH when configuring HIP.

Each GPU device owns one engine stream: a non-blocking stream created before
any device work runs and reused by every allocation, transfer, and kernel
launch the device performs. The null stream is never used for device work,
because ROCm drops a pending null-stream kernel when the next null-stream
operation waits host side for milliseconds. Launchers resolve the engine stream
internally through `deviceEngineStream()` and never synchronize it, so a
pipeline keeps its ordering without blocking the host. Draining is explicit and
happens before a device pool is destroyed, because a free still queued on the
engine stream keeps that pool alive. Never run the suites with
`HIP_LAUNCH_BLOCKING=1`: it serializes every launch, hides the null-stream drop,
and makes the gates meaningless.

The stream handle of each runtime is declared once, in
`ncore/include/ncore/headeronly/stream_types.h`. A module that names a stream
in a signature includes that file instead of redeclaring the opaque runtime
type: the runtime definition is used when the runtime header is reachable, and
an opaque forward declaration covers the translation units compiled without
the runtime include path. Both spellings denote the same pointer type. The file
is C-compatible because the kernel headers that name a stream are shared with
C translation units, and the fallback spells the alias with `using` under C++
and with `typedef` under C.

Multi-GPU support covers per-ordinal device selection and engine streams,
peer-to-peer copies, backend-neutral events (`device_event_record`,
`device_event_wait`, `device_event_destroy`), and the cost-based
`resolveDevicesFor` planner. Collective distributed training is outside the
current scope.

---

## Memory Management (Rust)

`ncore_memory` (crate in `ncore/memory/`) is the official memory allocator. All
buffer allocation and deallocation goes through Rust. CPU memory uses the system
allocator; pinned host memory and GPU memory use the CUDA/HIP backend via
`cudarc`/`rocmrc` (dynamic loading, selected by Cargo feature from CMake).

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
    CALL["C/C++ core<br/>reserve · retain<br/>release · resize<br/>empty_cache"]
    FFI["ncore_memory · ffi/<br/>extern &quot;C&quot; exports"]
    MGR["manager<br/>HashMap&lt;ID, RustStorage&gt; + Mutex"]
    HANDLE["RustHandle<br/>id · size · align · repr(C)"]
    STORAGE["storage<br/>allocate() / deallocate()"]
    CPU["CPU heap<br/>std::alloc"]
    BUF["backend<br/>deviceReserve() / deviceRelease() / deviceResize()"]
    COPY["backend<br/>deviceTransfer()<br/>src → dst · stream/non_blocking"]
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

- **Storage registry**: `manager` guards live allocations in a mutex-protected
  map; reference counts are atomic; each `RustStorage` keeps the backend used
  for its allocation so resize/release dispatch correctly. API errors return
  `NovaStatus` with a thread-local message valid until the next storage
  operation on that thread.
- **Rounding**: device reservations round to 512-byte steps up to 10 MiB and
  2 MiB steps above; pinned host reservations round to 4096-byte steps up to
  16 KiB and geometric classes (1x/1.25x/1.5x/1.75x power-of-two) above; plain
  host keeps the requested size. Rounding applies only while a device backend
  is active.
- **`empty_cache(device_id, min_bytes_to_keep)`** trims reclaimable device pool
  backing. Live allocations stay reserved and valid. The backend drains the
  device engine stream first because a queued free still counts as used.
- **Stream-aware lifetime**: the Rust backend primitives are the only place
  where an opaque stream handle crosses the C ABI, as a trailing nullable
  argument. Null selects the device engine stream; a given stream enqueues
  without synchronizing so allocations, copies and kernels chain in stream
  order. Every buffer remembers the stream its allocation ran on, and releasing
  or resizing it on a different stream is rejected: crossing streams requires an
  explicit event dependency.
- **Events and peer copies**: `device_event_record`, `device_event_wait` and
  `device_event_destroy` expose backend-neutral events for local multi-GPU
  dependencies. Peer copies query
  both device directions and enable access both ways, record readiness on the
  source engine stream, make the destination stream wait, enqueue the peer copy
  there, then record destination completion and make the source stream wait
  before returning, so a later source release stays behind the peer read.
  Unsupported peer links return `novaBackendNotSupported` without moving data.
- **C ABI split**: storage exports (`reserve`, `retain`, `release`, `resize`,
  `empty_cache`, query functions) take no stream. The device ABI declared in
  `ncore/include/ncore/memory/ffi.hpp` accepts an opaque stream on
  `deviceReserve`, `deviceRelease`, `deviceResize` and `deviceTransfer`, plus
  `devicePeerTransfer`, pool stats/threshold/destroy, and
  `deviceEngineStream`/`deviceEngineStreamDrain`; the event helpers declared in
  `ncore/include/ncore/core/device.h` wrap the Rust event exports.
  `deviceTransfer` takes
  `non_blocking`: host-involving copies wait on the stream when false and only
  enqueue when true; device-to-device copies never wait and rely on stream
  order. On HIP/ROCm, async H2D into a fresh pool allocation is not always
  observed by a dependent kernel on the same stream, so callers mixing H2D with
  dependent device work must synchronize the stream at that boundary; CUDA does
  not require it. Mixing the engine stream with a caller stream in one pipeline
  breaks ordering and is not supported.
- **Kernel dispatch**: the C++ dispatchers in `ncore/native/kernels/`
  (`ContiguousDispatchImpl.cpp`, `FillDispatchImpl.cpp`, `StridedCopyDispatchImpl.cpp`,
  `RngDispatchImpl.cpp`, `UniformDispatchImpl.cpp`, `CastingDispatchImpl.cpp`,
  `SumDispatchImpl.cpp`) resolve the device engine stream and forward to the
  selected backend launcher without synchronizing it. `KernelDispatcher.hpp`
  centralizes device-kind probing and optional ordinal switching.

---

## Build System (CMake)

| Aspect | Detail |
|--------|--------|
| **Standards** | C23 and C++23; CUDA C++20; HIP C++23 |
| **Compilers** | GCC ≥ 15.0 or Clang ≥ 20.1 on Linux; clang-cl ≥ 20.1 on Windows; MSVC `cl.exe` is only the nvcc host compiler on Windows via `CUDA_HOST_COMPILER` |
| **GPU Backends** | `-DUSE_CUDA=ON` or `-DUSE_HIP=ON` (Linux only, mutually exclusive) |
| **Vendor Backends** | `-DUSE_DNNL=ON`, `-DUSE_CUDNN=ON`, `-DUSE_MIOPEN=ON` (all default OFF) |
| **SIMD** | Runtime detection: SSE4.2, AVX/AVX2, FMA3, F16C, VNNI, AVX-512F/BW/DQ/VL/FP16/BF16, AVX10.1/2, AMX capability flags; kernels use the ISA tiers they implement with scalar fallback |
| **Optimizations** | LTO enabled by default (`USE_LTO=ON`; HIP preset disables it), hardening linker flags, optional ccache (`USE_CCACHE=ON`) |
| **Sanitizers** | ASan/UBSan (Linux): `-DUSE_ASAN=ON`, `-DUSE_UBSAN=ON` |
| **Tests** | GoogleTest + CTest (C/C++); pytest for legacy v4 Python |

### Build Options

| Option | Default | Notes |
|--------|---------|-------|
| `USE_CUDA` | `OFF` | Enables CUDA, vcpkg `cuda` feature, and CUDA language support. |
| `USE_HIP` | `OFF` | Enables HIP on Linux, vcpkg `rocm` feature; requires a ROCm toolchain and `hipify-perl` (CI tests ROCm 7.2). |
| `USE_DNNL` | `OFF` | Enables oneDNN CPU rung, vcpkg `onednn` feature. |
| `USE_CUDNN` | `OFF` | Requires `USE_CUDA`; enables vcpkg `cudnn` feature and cuDNN rung. |
| `USE_MIOPEN` | `OFF` | Requires `USE_HIP`; finds MIOpen from ROCm (`ROCM_PATH`/`/opt/rocm`), not vcpkg. |
| `USE_LTO` | `ON` | Link-time optimization; disabled by `hip` preset. |
| `USE_CCACHE` | `ON` | Uses ccache as launcher when installed; optional. |
| `USE_ASAN` / `USE_UBSAN` | `OFF` | Sanitizer builds (UBSan Linux only). |
| `NCORE_MAX_GPUS` | `16` | Compile-time GPU ordinal cap exposed as `NCORE_COMPILE_TIME_MAX_GPUS`. |

Rust bindings are pinned by `NOVA_CUDA_BINDINGS` (default `cuda-13040`) and
`NOVA_HIP_BINDINGS` (default `rocm-07023`) in `ncore/memory/CMakeLists.txt`.
Both `USE_CUDA` and `USE_HIP` are rejected together; invalid combinations such
as `USE_CUDNN` without CUDA or HIP on Windows fail at configure time.

### Main Targets

| Target (alias) | Type | Content |
|----------------|------|---------|
| `nova` | SHARED | Main native library: core object libs + whole-archived memory/native libs. |
| `ncore_obj` (`ncore::obj::core`) | OBJECT | C core: runtime, repr, heuristics, ops (C23). |
| `autograd_obj` (`ncore::obj::autograd`) | OBJECT | C++ autograd object library (engine currently placeholder). |
| `dtypes_obj` (`ncore::obj::dtypes`) | OBJECT | C++ reduced-precision dtype implementations. |
| `native` (`ncore::native`) | STATIC | Aggregates backend object libraries and kernels. |
| `ncore_memory` (`ncore::memory`) | IMPORTED STATIC | Rust crate `ncore_memory` library. |
| `memory_cargo` | custom target | Runs Cargo to build `ncore_memory` with the active backend feature. |
| `nova_codegen` (`nova::codegen`) | custom target | Generates and formats tracked codegen outputs. |

Backend object subtargets created conditionally: `cpu_obj`, `kernels_obj`,
`dnnl_obj`, `cuda_obj`, `cuda_kernels_obj`, `cudnn_obj`, `hip_obj`,
`hip_kernels_obj`, `miopen_obj`. Test targets are listed under Testing.

### Building the Project

Prerequisites: CMake ≥ 3.27, Ninja, `uv`, a Rust/Cargo toolchain, and a git
submodule checkout for `thirdParty/vcpkg`. vcpkg is project-local: no global
`VCPKG_ROOT` checkout is used. The preset toolchain file points vcpkg at
`thirdParty/vcpkg`, and the build scripts bootstrap the submodule on demand
through `scripts/lib/vcpkg-env.sh`; `scripts/update-vcpkg.sh --remote` is the
maintainer bump. Every preset builds out-of-source into
`build/<preset-name>/`; list them with `cmake --list-presets`.

At configure time `Runtime.cmake` runs `uv run --frozen -q
tools/codegen/generate.py gen --all --list-outputs`, so `uv` and the project
environment must be available. The build also needs `clang-format 23.1.5` for
codegen formatting, and HIP needs `hipify-perl` from ROCm. The Rust crate is
built in Debug (`opt-level=0`, debuginfo) or Release
(`opt-level=3`, `target-cpu=x86-64-v2`, `panic=abort`).

#### Preset Naming Convention

Visible presets follow `<backend>[-<sanitizer>][-test]-<config>-<os>`:

| Component | Values | Notes |
|-----------|--------|-------|
| `<backend>` | `cpu`, `cuda`, `hip` | `hip` presets are Linux-only and set Clang host compilers. |
| `<sanitizer>` | `asan`, `ubsan` | Optional. UBSan presets are Linux-only. |
| `-test` | (optional) | Enables GoogleTest + CTest (`BUILD_TESTING=ON`). |
| `<config>` | `release`, `debug` | Sets `CMAKE_BUILD_TYPE` |
| `-os` | `linux`, `windows` | Linux GCC/G++ (HIP: Clang); Windows clang-cl + lld-link. |

On Windows the toolchain is clang-cl + lld-link; HIP forces Clang and disables
LTO. Vendor backend options are not preset axes; pass them with
`build-presets.sh -D USE_DNNL=ON` (repeatable `-D`).

Examples: `cpu-release-linux`, `cpu-asan-test-debug-linux`,
`cuda-test-release-windows`, `hip-ubsan-test-debug-linux`.

#### Option 1: Workflow Presets

Chain configure → build (→ test for `-test-*` presets) with the helper scripts:

```bash
# CPU configure + build
bash scripts/build-presets.sh cpu-release-linux
bash scripts/compile-presets.sh -j 4 cpu-release-linux

# CPU configure + build + test
bash scripts/build-presets.sh cpu-test-debug-linux
bash scripts/compile-presets.sh -j 4 cpu-test-debug-linux
bash scripts/run-tests.sh cpu-test-debug-linux

# CUDA/HIP: cap jobs and run presets sequentially
bash scripts/build-presets.sh cuda-test-debug-linux
bash scripts/compile-presets.sh -j 2 cuda-test-debug-linux
bash scripts/run-tests.sh cuda-test-debug-linux
```

#### Option 2: Step by Step

```bash
bash scripts/build-presets.sh cpu-test-debug-linux    # configure
bash scripts/compile-presets.sh -j 4 cpu-test-debug-linux  # compile
bash scripts/run-tests.sh cpu-test-debug-linux    # run tests
```

Test presets print output on failure and error out when no tests are registered.

#### Option 3: Helper Scripts (bulk operations)

Configure or build many presets at once. Both scripts print one summary line
per preset (with a live progress spinner on a TTY) and write full output to
`build/logs/<preset>.log`.

| Script | Purpose | Options |
|--------|---------|---------|
| `build-presets.sh` | Configure | `-c/--continue`, `-l/--list`, `-D/--define KEY=VAL`, `-h/--help` |
| `compile-presets.sh` | Compile | `-C/--config`, `-j/--jobs`, `-c/--continue`, `-l/--list`, `-h/--help` |
| `run-tests.sh` | Test | `--force-stop-on-failure`, `-l/--list`, `-- CTEST_ARGS...`, `-h/--help` |
| `update-vcpkg.sh` | Update vcpkg | `-r/--remote`, `-h/--help` |
| `format.sh` | clang-format/ruff | `-t/--type`, `--all-c-cxx-h-sources`, `--all-python-sources`, `-f/--formatter`, `--check`, `--clang-format-bin`, `--ruff-bin`, `--exclude`, `-v`, `-h` |

Each script has a PowerShell (`.ps1`) counterpart. The runners share colors,
error handling, elapsed-time formatting, preset discovery and progress
rendering from `scripts/lib/common.sh` / `common.psm1`. `build-presets` and
`compile-presets` select the pinned vcpkg through `scripts/lib/vcpkg-env.sh` /
`vcpkg-env.psm1`, so a reconfigure triggered by the build uses the same
toolchain as the configure step. `run-tests` continues after a failing preset
by default; `--force-stop-on-failure` makes it fail-fast. Arguments after `--`
are forwarded to ctest, and each preset's complete output is saved under
`build/logs/tests/`.

```bash
bash scripts/build-presets.sh                  # configure every preset
bash scripts/build-presets.sh cpu              # configure cpu-* presets
bash scripts/compile-presets.sh cpu            # build configured cpu-* presets
# build cuda-* presets, limited jobs, keep going after failure
bash scripts/compile-presets.sh -c -j 2 cuda
bash scripts/run-tests.sh cuda -- -R 'RngUniform.*'  # filtered test set
bash scripts/format.sh --all-c-cxx-h-sources --check # formatting check
```

- Filters match a backend prefix (`cpu`, `cuda`, `hip`) or an exact preset
  name. `build-presets` takes a single filter; `compile-presets` accepts
  multiple filters; `run-tests` lists only `*-test-*` presets.
- `--config` defaults to the value derived from the preset name (`*-debug*` →
  Debug, otherwise Release).
- Both build scripts abort on the first failure unless `--continue` is given.
  Exit status: `0` success · `1` failure · `2` usage error.
- On Windows, configuring `cuda-*` presets requires `CUDA_HOST_COMPILER` (for
  example pointing to MSVC `cl.exe`); otherwise those presets are skipped.
- There is no `clean.sh` script. To clean, remove `build/<preset>` (or `build/`)
  and reconfigure; codegen outputs under the source tree are tracked build
  outputs and regenerate on the next build.
- Typical verification loop: `scripts/build-presets.sh <preset>` →
  `scripts/compile-presets.sh <preset>` → `scripts/run-tests.sh <preset>`.

### CI

CI lives in `.github/workflows/`:

- `ci.yml` is the required gate for every PR into `dev` or `main` and pushes to
  both. Jobs: `cpu-linux` (Release tests), `cpu-linux-asan`, `cpu-linux-ubsan`,
  `cpu-windows` (clang-cl + lld-link on `windows-2025`), and `codegen`
  (regenerate with `--run-formatters` and assert `git diff --exit-code`). The
  aggregate `ci` job requires all five.
- `branch-policy.yml` provides the required `branch-origin` check: PRs into
  `main` must come from `dev`.
- `gpu-sim.yml` is optional and path-filtered/scheduled: builds and runs
  device tests on simulated NVIDIA H100 (CUDA 13.0) and AMD MI300X (ROCm 7.2)
  on `ubuntu-24.04` via PantheonSim.
- `multi-gpu-sim.yml` is optional and path-filtered: exercises multi-GPU
  ordinal, stream, transfer, event and peer-copy tests on simulated CUDA racks
  (2–16 devices) and HIP racks (2–8 devices).
- `nightly.yml` sweeps all six Linux CPU test presets (Release/Debug ×
  normal/ASan/UBSan) from `dev` on a weekly schedule.

All configure-installing jobs install `uv` first; CPU jobs use
`ubuntu-26.04` and the Windows job runs `scripts/ci/install-llvm-windows.ps1`
to get Clang 22+ (VS 2026 STL requirement). GPU simulator jobs stay on
`ubuntu-24.04` because setup-pantheonsim supports only 24.04/22.04. Logs upload
as artifacts on failure; `build/` is deliberately not cached because logs
accumulate and can hide failure origins. Keep job names unique across workflows
because required-check names must be unique.

---

## Testing

GoogleTest suites are discovered with `gtest_discover_tests` when
`BUILD_TESTING=ON` and GTest is available. Targets:

| Target (alias) | Directory | Scope |
|----------------|-----------|-------|
| `ncore_core_tests` (`ncore::tests::native::core`) | `ncore/tests/core/` | Device detection/distribution/struct pin, dtype promotion, magic division, memory allocator/pools, storage rounding, multi-GPU and engine-stream behavior, tensor broadcast/copies/transfers/error paths/repr metadata, runtime SIMD caps. |
| `ncore_rng_tests` (`ncore::tests::native::rng`) | `ncore/tests/rng/` | Generator handles, defaults, leases, manual seed sequencing, fill continuity, state snapshots, stream positioning, Xoshiro jumps, GPU parity. |
| `ncore_rand_tests` (`ncore::tests::native::rand`) | `ncore/tests/rand/` | Uniform fill: CPU/GPU/meta validation, parity, continuity, strided/offset/unaligned views, scale invariants, split fills, parked lanes, default generator integration. |
| `ncore_engine_stream_tests` (`ncore::tests::native::engine_stream`) | `ncore/tests/engineStream/` | Engine-stream ordering/chaining, cross-stream and same-stream reuse, ROCm null-stream orphan, pool destroy guard. |
| `ncore_memory_pool_terminal_tests` (`ncore::tests::native::memory_pool_terminal`) | `ncore/tests/memoryPoolTerminal/` | Terminal pool destruction state; separate executable because destroying a pool closes its process-local slot. |
| `ncore_dtype_casting_tests` (`ncore::tests::native::dtype_casting`) | `ncore/tests/dtypeCasting/` | CPU cast dispatch, scalar/SIMD oracle equivalence, saturation and special-value invariants. |
| `ncore_dtype_casting_gpu_tests` (`ncore::tests::native::dtype_casting_gpu`) | `ncore/tests/dtypeCastingGpu/` | GPU cast dispatch, bitwise parity with CPU oracle, saturation, special values. |
| `ncore_dtypes_tests` (`ncore::tests::native::dtypes`) | `ncore/tests/dtypes/` | Reduced-type ABI, soft-float semantics, packed pairs, ranges/density, special classes, bit-pattern identity suites. |
| `ncore_heuristics_tests` (`ncore::tests::native::heuristics`) | `ncore/tests/heuristics/` | Launch heuristics tiers/routing/geometry, caps units, parallel/RNG decisions on host stubs. |

Shared test support headers live in `ncore/include/tests/{common,gpu,heuristics,memory,oracle,rng,tensor}/`
(device fixtures, dtype helpers, GPU guards, casting oracle, fill/device-mirror
helpers). Legacy v4 Python tests live under `tests/` and run with pytest.

### Running Tests

```bash
# Entire suite for a preset
bash scripts/run-tests.sh cpu-test-debug-linux

# Filter one or more GoogleTest cases
bash scripts/run-tests.sh cuda-test-debug-linux -- -R 'RngUniform|RngGpuParity'
ctest --test-dir build/hip-test-debug-linux -R 'RngUniform' --output-on-failure
```

Sanitizer presets configure their runtime environment through
`NOVA_SANITIZER_ENV` in `ncore/tests/CMakeLists.txt` and `suppr.txt` at the
repository root. Leave this wiring intact. Device-only cases use
`GTEST_SKIP` with explicit reason strings on CPU builds; they are part of the
spec and must not be widened or removed without cause.

---

## Project Status

- **v5.0.0** is in active development: native core rewrite in C23/C++23/Rust,
  not yet released or bound to Python.
- **v4.0.4** is the stable release on PyPI (Python + NumPy). The `nova/`
  package in this repository is still v4.0.4; Cython bindings to `ncore` are
  not present yet. The `.nv` format, transformers, datasets, PEFT,
  quantization workflows, serving and distributed training are target design,
  not implemented native features.
- **Implemented native runtime**: tensor/storage/device/layout views and
  broadcast, 22 dtype tags with soft-float low precision, runtime SIMD
  dispatch, repr (normal/debug/options), status propagation, traversal
  normalization.
- **Implemented kernels and operations**: 212 dtype-cast pairs on CPU and GPU;
  fill on CPU/GPU; contiguous/strided copy; broadcast; sum reduction with
  traversal/dispatch and optional oneDNN/cuDNN/MIOpen rungs; Philox4x32-10,
  Xoshiro256++, SplitMix64; generator API with defaults/leases/snapshots/stream
  cursors; native RNG fill kernels; public `uniform()` fill on CPU/GPU/meta.
- **Implemented infrastructure**: Rust memory allocator with per-device pools,
  pinned host support, stream-aware allocation/release, engine streams, events,
  peer copies, pool trimming/stats/terminal guards; CPU thread budget and
  parallelization decisions; GPU launch heuristics including advisory config
  cache; opt-in multi-GPU roofline planner; HIP kernel hipification pipeline.
- **Paused / not implemented**: native autograd engine (tensor gradient fields
  and copy/free exist, no backward); matmul and general arithmetic ops; BLAS
  rungs; quantized compute and quantization workflows; vendor rungs are not
  covered by presets or CI; Cython/Python bindings; CD.
- **CI**: active with the required `ci` and `branch-origin` checks, optional
  GPU and multi-GPU simulator workflows, and a weekly CPU preset sweep.

---

## Agent Guidelines

Working practices for any agent operating in this repository. Each rule exists
because skipping it caused a concrete failure during development.

### Verify, never assume

- Compiler and linkage facts come from the build tree, never from memory:
  `CMakeCache.txt` for compilers, `build.ninja` for flags and libraries, `ldd`
  of the actual test binaries for runtime linkage. Example: CUDA presets build
  host code exclusively with GCC/G++ (`nvcc` handles device code); local HIP
  presets use Clang host compilers while the GPU simulator workflow builds host
  code with GCC 15 and uses ROCm's Clang as `CMAKE_HIP_COMPILER`. Assuming the
  opposite misattributes bugs to the wrong toolchain.
- Before implementing anything that depends on documented semantics
  (intrinsics, ISA behavior, compiler flags, sanitizer options, API contracts,
  driver/library behavior), fetch the official source online: Intel SDM /
  Intrinsics Guide, GCC and Clang manuals, LLVM sanitizer documentation, CUDA /
  ROCm / oneDNN / cuDNN / MIOpen docs. Memorized semantics have been wrong
  here; cited references are part of the deliverable.

### Investigate before designing

- When a case looks unsupported (e.g., a dtype the API rejects, a device
  without storage, an edge the current code refuses, a vendor rung that steps
  down), the first move is to find out how it *should* work: read the tree for
  the established convention, and when the behavior is defined outside this
  project (IEEE-754 rounding, ABI rules, driver contracts, library APIs), fetch
  the official source. Rejecting a valid case instead of designing it is the
  same failure as guessing semantics that could have been looked up: both ship
  a private opinion as code.
- Know the API before writing one. Grep for existing helpers and call patterns
  first; the codebase already has conventions for views, shapes in storage
  units vs logical units, error reporting, preconditions, dispatch ladders and
  refcount ownership. Reimplementing what a function already does splits the
  convention in two, and the review will make you delete one of them.

### Working flow (scale it to the task)

Size the work with the `delivery-workflow` skill before you plan it. The lane it
assigns (trivial, one-session, epic-sized, project-sized) sets how much ceremony
runs, and the ticket it writes is the session memory below. One pass that fits
most work, heavier or lighter as the change demands:

1. **Investigate.** Read the code under change and write the facts down with
   file:line. Mark what is verified and what is still an assumption.
1. **Propose.** A short plan with the owner's decision points called out. No
   code before the plan is approved; a silent scope expansion is how trust
   gets spent.
1. **Implement the minimal delta.** Docs updated in the same pass, in the
   tree's voice. One convention per concept: extract the helper rather than
   copy the pattern a third time.
1. **Test through the test-creator agent**, following the standards of the
   existing tests. Pin every semantic that was decided; a changed behavior
   without a pin will drift back.
1. **Verify with the preset scripts**, then re-run the relevant suites
   independently before reporting. Never pass along only a subagent's summary;
   stale binaries and old logs have lied here before.
1. **Review.** The implementation-review agent gives the verdict. Iterate on
   its findings until green; findings that are pre-existing defects get
   reported with file:line and the owner decides.
1. **Keep session memory.** A folder under `agents/memory/` per working session
   (context, plan, evidence, state), shaped by the `delivery-workflow` ticket
   schema, so an auto-compact resumes from the repository, not from chat.

### Audit your own work

- Re-read your own spec and diffs looking for the errors you would flag in
  someone else's code. Incompatible example shapes, a doc line that contradicts
  the paragraph next to it, a predicate that answers true for a live object:
  catching these before presenting costs minutes; after, it costs a build cycle
  each.
- Incoherences found along the way (dead computations, comments that promise
  checks the code never performs, docs out of sync with the implementation) are
  reported with file:line. Neither silently folded into the task nor silently
  dropped: the owner decides what becomes scope.
- A fix that does not explain why the tree was built the other way is not
  understood yet. Understand first, then change.

### Generated code

- Files whose banner reads "DO NOT EDIT THIS FILE – GENERATED CODE" are produced
  by the codegen pipeline under `tools/codegen/`. Current generated outputs:
  `ncore/native/cpu/dtype/DTypeCasting.c`,
  `ncore/include/ncore/native/cpu/dtype/casting.h`,
  `ncore/src/core/tables/cast_tables.c`,
  `ncore/include/ncore/tables/cast_tables.h`,
  `ncore/include/ncore/headeronly/cast.h`, and
  `ncore/native/cpu/layout/Fill.c`. Never edit them directly: edit the Jinja
  template, JSON rules and Python generator, then regenerate:

      uv run --frozen tools/codegen/generate.py gen --all --keep-going --run-formatters

- All Python tooling in this repository runs through `uv` (use
  `uv run --frozen` in commands and scripts).
- HIP kernels generated from CUDA are produced at build time by
  `tools/hipify/hipify_kernel.py`; do not add hand-written `.hip` mirrors for
  CUDA sources that hipify cleanly. Check with `hipify-perl`/`hipify-clang`
  before deciding a kernel must stay hand-written.

### SIMD and numeric invariants

- Loop invariant for every vectorized kernel: bytes loaded per iteration must
  equal source element size times the loop step. Watch width traps
  (`_mm_loadl_epi64` loads 8 bytes while `_mm_cvtepi8_epi32` consumes only the
  low 4).
- Splitting a wide body into two narrow stores requires raising the loop step
  to the SOURCE lane count; otherwise odd sizes trade an over-read for an
  overlapping write.
- Read the Intel Intrinsics Guide before writing or modifying intrinsics.
  Always. Runtime dispatch uses `SimdIsa` masks and `simd_select()`; every
  table ends with a `SimdIsaNone` scalar fallback so any supported CPU has a
  path. OS state for vector instructions is checked at dispatch time.
- Never place an OpenMP parallel region inside a function carrying
  `target(...)`. Clang outlines the region without the function's target
  features, so the outlined body can fail instruction selection when the ISA
  is not part of the global build baseline. Keep the parallel loop in a
  baseline function and call a target-attributed `*_run_*` helper from it.

### Editing discipline

- Manual edits with unique anchors; re-read after multi-line replacements. Do
  not use `sed -i`.
- Comments state rationale, never narration. Banned: em-dash `"--"` separators
  in comments or documentation (use something else).
- Headers shared with C++ cast through `STATIC_CAST` from
  `ncore/include/ncore/headeronly/macros.h`. A C-style cast in a C header
  raises `-Wold-style-cast` in every C++ translation unit that includes it.
- The documentation voice lives in
  `.agents/skills/doxygen-c-cxx-documentation/SKILL.md`: one-line briefs,
  details only for a non-obvious why, and deletion of what the signature
  already says.
- Struct and table aggregates use designated initializers with one member per
  line (`{.name = ..., .pattern = ...}`). Plain scalar arrays remain
  positional.
- Header suffixes: test-tree utilities `.hpp`, C `.h`, header-only C++ `.hh`.
- Use `nullptr` in C23 and C++23 sources, headers, and tests; never use the
  legacy C null macro.
- Public operation parameter structs live with the operation in
  `ncore/include/ncore/<domain>/<op>.h`; random operations follow
  `UniformParams` in `ncore/include/ncore/rand/uniform.h`.
- The public operation owns parameter, dtype, layout, placement and range
  validation. Execution leaves receive validated/resolved values, keep only
  essential dispatch and runtime error checks, and record assumptions as
  `@pre`. Public entry points accept caller-owned non-null parameters as
  `@pre`, not as runtime checks repeated in every leaf.
- Keep public headers declarative: private validation/status helpers belong in
  the source module, not as inline functions in the public header. Shared
  header-only math/utility helpers belong under `ncore/include/ncore/headeronly/`.
- Kernel entry naming is `launch<Op>Kernel()` in `ncore/native/kernels/` and
  `launchCuda<Op>Kernel()` / `launchHip<Op>Kernel()` in backend leaves. Do not
  add `_gpu_impl` wrappers or `#ifdef __cplusplus` default-argument tricks; keep
  C and C++ signatures identical.
- Backend launchers resolve the engine stream internally and never synchronize
  it; keep host-side planning/commit around kernels so failed launches do not
  advance generator state.
- Document both header declarations and source definitions with Doxygen in the
  project voice. Tests also document interesting helpers, fixture types,
  constants and test cases with `/// @brief`.
- Kernel defects are reported and pinned by tests; kernel semantics are never
  changed unilaterally. Propose the change and await the owner's decision.

### Build and test hygiene

- Use the `--help` option to learn how to use scripts in [`scripts/`](scripts/).
- A failed Ninja compile deletes object files, so a subsequent ctest runs a
  stale binary silently. Confirm builds succeeded before interpreting test
  results; grep `build/logs/<preset>.log` for `error:`.
- Build logs accumulate: the preset scripts append to
  `build/logs/<preset>.log`, so a hit there can come from an older run. Check
  the hit against the last build line in the same log, or move the log aside
  before a run whose output has to be read.
- Incremental builds hide warnings in the translation units they skip. To
  measure warnings, clean the tree first (remove `build/<preset>` and
  reconfigure) and rebuild: the build must come out warning free.
- Moving the vcpkg submodule re-resolves the ports, since the submodule commit
  is the registry baseline. Re-run the gates after a bump.
- Save full command output to files and grep them; truncated pipes have hidden
  hundreds of failures.
- Intentional `GTEST_SKIP`s carry reason strings and are part of the spec; never
  widen or remove them without cause.
- Sanitizer presets configure their runtime environment through
  `NOVA_SANITIZER_ENV` in `ncore/tests/CMakeLists.txt` and `suppr.txt` at the
  repository root. Leave this wiring intact.
- Run HIP test commands with `AMD_OPT_FLUSH=0` to work around ROCm bug #13469
  (dirty L2 writes lost after GPU idle); never use `HIP_LAUNCH_BLOCKING=1` to
  hide ordering defects.
- Build one preset at a time and cap jobs when memory is limited. CUDA/HIP
  debug test targets with LTO/lld can spawn enough parallel jobs to exhaust a
  14 GB machine and fill swap; use a small `-j` (for example `-j 2`) for those
  builds and run presets sequentially.
- Random distribution tests live under `ncore/tests/rand/` with target
  `ncore_rand_tests`; generator/stream tests remain under `ncore/tests/rng/`
  with target `ncore_rng_tests`.
- Use `scripts/format.sh --check` (clang-format 23.1.5 / ruff) before closing a
  change; codegen runs its own formatters.

---

## TL;DR

NovaNN combines **C23** (portable numerical core and CPU kernels), **C++23**
(operation dispatch, vendor adapters, GPU launch layer, wrappers; autograd
paused), **Rust** (safe stream-aware memory and device backend), **CUDA C++20 /
HIP C++23** (GPU kernels) and a planned **Cython** binding over a legacy v4.0.4
**Python** package. The native core currently implements tensor/layout/copy/
broadcast/cast/fill/repr, RNG generators with GPU fills, uniform distribution
fills, and sum reduction with optional oneDNN/cuDNN/MIOpen rungs, plus engine
streams, events, peer copies, launch heuristics and local multi-GPU planning.
The project is in active v5.0.0 development toward a complete "PyTorch +
transformers + PEFT + datasets" ecosystem in a single tool.

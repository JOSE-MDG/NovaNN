![Banner](./images/NovaNN%20Oficial%20Banner.png)

![version](https://img.shields.io/badge/version-5.0.0-blue)
![C23](https://img.shields.io/badge/C23-numerical_core-blue)
![C++23](https://img.shields.io/badge/C%2B%2B23-kernels_and_autograd-blueviolet)
![Rust](https://img.shields.io/badge/Rust-memory_management-dea584)
![CMake](https://img.shields.io/badge/CMake-3.27%2B-green)
![Python](https://img.shields.io/badge/Python-3.14-brightgreen)
![Backends](https://img.shields.io/badge/backends-CPU_CUDA_HIP-lightgrey)
![license](https://img.shields.io/badge/license-MIT-blue)

# NovaNN

> **NovaNN v5.0.0 is in active development.** This README describes the
> project, its concepts, how to build the native core today, and the target
> Python API of v5. The code tour shows the intended v5 experience; it is not
> a claim that every interface shown is implemented yet. The stable release
> you can install today is still v4.0.4, documented in
> [v4-notes.md](./v4-notes.md). The full vision document is
> [v5-pipelines.md](./v5-pipelines.md), and [v5-notes.md](./v5-notes.md)
> summarizes what changes from v4 to v5.

## Available Languages

- [English](README.md)
- [Español](README.es.md)

## Table of Contents

- [NovaNN](#novann)
  - [Available Languages](#available-languages)
  - [Table of Contents](#table-of-contents)
  - [What is NovaNN?](#what-is-novann)
  - [The problem: a fragmented stack](#the-problem-a-fragmented-stack)
  - [Pipelines covered by NovaNN](#pipelines-covered-by-novann)
  - [Concepts](#concepts)
    - [One tensor system, one runtime](#one-tensor-system-one-runtime)
    - [Devices, dtypes, and precision](#devices-dtypes-and-precision)
    - [CPU thread pools](#cpu-thread-pools)
    - [Memory, streams, and the native core](#memory-streams-and-the-native-core)
    - [Serialization: the .nv format](#serialization-the-nv-format)
    - [Core subsystems in `ncore`](#core-subsystems-in-ncore)
    - [Intended package layout](#intended-package-layout)
  - [Code tour: target v5 Python API](#code-tour-target-v5-python-api)
    - [1. Configure threads and create tensors](#1-configure-threads-and-create-tensors)
    - [2. Train a small network by hand](#2-train-a-small-network-by-hand)
    - [3. Load a pretrained Transformer](#3-load-a-pretrained-transformer)
    - [4. Save and load with .nv](#4-save-and-load-with-nv)
  - [Distributed training status](#distributed-training-status)
  - [Build from source](#build-from-source)
    - [Prerequisites](#prerequisites)
    - [Clone the repository](#clone-the-repository)
    - [Configure, build, and test on Linux](#configure-build-and-test-on-linux)
    - [Configure, build, and test on Windows](#configure-build-and-test-on-windows)
    - [Preset naming](#preset-naming)
    - [Useful script options](#useful-script-options)
    - [Code generation](#code-generation)
    - [Build outputs and logs](#build-outputs-and-logs)
  - [Project structure](#project-structure)
  - [Current state and roadmap](#current-state-and-roadmap)
  - [Installation status](#installation-status)
  - [Contributing](#contributing)
  - [License](#license)
  - [Author and maintainer](#author-and-maintainer)

## What is NovaNN?

**NovaNN** is a deep learning ecosystem built from scratch. Its goal is to be
a unified tool that integrates all the capabilities needed for the model
lifecycle: architecture definition, pretraining, mid-training,
post-training, quantization, inference, and deployment.

The API design is inspired by PyTorch, but the goal is broader than a tensor
framework. NovaNN aims to become something like
*torch + torchvision + transformers + datasets + PEFT + bitsandbytes + TRL*
in a single tool, with a modern design: C23 for the portable numerical core,
C++23 where the core needs it (autograd and CUDA/HIP kernels), Rust as the
owner of memory, Cython as the bridge to a clean Python API, and Python as
the final interface for the user.

NovaNN does not try to replace the existing frameworks by cloning one of
them. It composes the capabilities currently spread across many tools into
one ecosystem whose components share the same tensor abstraction, device
model, memory system, and execution runtime instead of forcing repeated
conversions between unrelated runtimes.

## The problem: a fragmented stack

Training and serving a model today usually means gluing together many
libraries, each one specialized and each one with its own conventions:

```text
torch torchvision datasets tokenizers transformers triton
accelerate wandb peft evaluate trl bitsandbytes
```

One library owns tensors, another owns datasets, another tokenizers, another
transformers, another trainers, another experiment tracking, another
quantization. None of them specializes in your complete workflow, so you pay
the integration cost yourself: conversions, incompatible conventions, and
pipelines assembled from pieces that were never designed to work together.

NovaNN is the answer to that fragmentation: the same set of capabilities,
integrated in a single tool, from data preparation to deployment.

| Fragmented stack today | NovaNN target area |
| --- | --- |
| `torch` | Tensors, `nn`, `optim` on the native core |
| `torchvision`, `datasets` | `utils.data`: datasets, `DataLoader`, transforms, streaming |
| `tokenizers` | `transforms` and `AutoTokenizer` |
| `transformers` | `transformers`: configurations, pretrained models, generation |
| `accelerate` | `trainers`: `Trainer`, `TrainingConfig`, device placement, callbacks; SFT lives in its own module, `nova.sft` |
| `wandb` | Experiment tracking (`nova.experiment`): runs, parameters, metrics, artifacts |
| `peft` | `peft`: LoRA, QLoRA, adapters |
| `evaluate` | `metrics` and model `evaluate()` workflows |
| `trl` | `trl` (Transformers Reinforcement Learning): DPO, GRPO, and other reinforcement-learning trainers |
| `bitsandbytes` | `quant`: quantization formats and calibration workflows |

This table describes the intended coverage of the ecosystem. It is not a
claim that every row is implemented today, see
[Current state and roadmap](#current-state-and-roadmap).

## Pipelines covered by NovaNN

NovaNN is designed to cover training pipelines across the whole model
lifecycle:

- **pre-training**: training a base model so it learns general capabilities
  from large-scale data.
- **mid-training**: the intermediate stage between pre-training and
  post-training, where a base model continues training on targeted or
  curated data before final specialization.
- **post-training**: adapting a trained model to concrete behavior, such as
  instruction following and preference alignment, through workflows such as
  SFT, DPO, and parameter-efficient fine-tuning.

Around those stages, NovaNN also covers data pipelines (datasets,
tokenization, preprocessing and batching), model optimization (mixed
precision and quantization), evaluation, checkpointing, inference and
generation, and deployment. Training is one step among many, not the whole
story: that is the conceptual difference from v4, which ended when a small
classifier finished training on CPU.

## Concepts

### One tensor system, one runtime

Every high-level component should operate on the same NovaNN tensor
abstraction. Moving between neural-network layers, Transformer models,
quantization, and inference should not require conversions between
incompatible tensor runtimes. CPU, CUDA/HIP execution share coherent
device, memory, stream, dispatch, and error-handling conventions, and
higher-level packages delegate execution to the native runtime instead of
implementing independent device-management systems.

### Devices, dtypes, and precision

Device placement and numerical precision are first-class parts of the tensor
API. A tensor declares where it lives (`cpu`, `cuda`, `hip`) and how its
values are represented (float32, float16, bfloat16, float8 variants, float4,
integers, quantized types). The same high-level code targets the backends
supported by the selected build and hardware, and unsupported
device/dtype combinations should fail clearly instead of silently changing
performance or numerical semantics.

### CPU thread pools

CPU concurrency is managed centrally through three runtime pools:

- **Compute**: numerical operations and CPU-side tensor kernels.
- **Autograd**: execution of independent nodes in the differentiation graph.
- **DTLoader**: data loading and preparation.

The thread policy is process-wide and must be established once, before
constructing components that may initialize the pools, especially
`DataLoader`s. `None` requests automatic stratification of the available
thread budget across the pools; omitting a pool leaves it at its default of
one thread. In the target v5 Python API, a `DataLoader`'s `num_workers`
participates in the same configuration lifecycle: if it establishes the
configuration first, a later incompatible `set_num_threads` call is rejected.

### Memory, streams, and the native core

Rust owns memory. Every buffer allocation and deallocation goes through the
`ncore_memory` crate: the C/C++ core reserves, retains, releases, and resizes
buffers, and Rust manages the CPU heap and the GPU pools behind a C++ bridge
to the CUDA/HIP runtime APIs. Each GPU device owns one engine stream, reused
by allocations, transfers, and kernel launches, so a pipeline keeps its
ordering without blocking the host. In the target v5 Python API, native
errors travel back to Python as normal exceptions through the Cython
bridge: C functions report a `novaStatus_t`, and Cython validates arguments
and translates the status.

### Serialization: the .nv format

NovaNN's own serialization format uses the `.nv` extension. It will be
implemented in Rust, in the same crate that owns memory, and designed in the
spirit of safetensors: a small metadata header describing each tensor (name,
dtype, shape, and storage offset) followed by the raw tensor buffers, so a
file can be loaded by mapping its tensors without executing code from it.
The format is NovaNN's own: defined, versioned, and owned by this project,
not a pickle-based `.pt` file. In v5, `nova.save` and `nova.load` (and model
artifacts written with `save_pretrained`) use `.nv` files. This is target
design for v5.0.0 and is not implemented yet.

### Core subsystems in `ncore`

The native core under `ncore/` manages the complete tensor lifecycle:

| Subsystem | Responsibility |
| --- | --- |
| Tensor / storage | N-dimensional tensors with shape, strides, dtype, and device over reference-counted storage owned by Rust |
| Device | Detection and selection of CPU, CUDA, HIP, and meta devices |
| Dtype | 22 types, including low-precision FP4, FP8 (E4M3/E5M2/E8M0), FP16, and BF16 with soft-float conversions |
| Dispatch | Selection of the correct kernel implementation by dtype and backend |
| Copy | Transfers between devices (CPU to GPU and back, peer copies) |
| Repr | Tensor-to-string rendering with per-dimension truncation and dtype/shape/device metadata, reported through `novaStatus_t` |
| Threading | Stratified worker pools (compute, autograd, dtloader) with manual and automatic modes |
| Launch heuristics (native kernels) | GPU grid/block sizing per execution pattern (element-wise, reduction, layout, scan, sort, GEMM, gather/scatter, fused), resolved through `resolveLaunchConfig()` |
| Autograd | Reverse-mode automatic differentiation engine (C++23; see current state) |

### Intended package layout

The public Python package should stay discoverable and consistent, so a user
can move from a small tensor experiment to a pretrained language model
without learning a new programming model at each step:

| Package | Intended responsibility |
| --- | --- |
| `nova.nn` | Modules, layers, losses, functional operations |
| `nova.optim` | Optimizers and learning-rate schedulers |
| `nova.utils.data` | Datasets, `DataLoader`, transforms, streaming |
| `nova.transforms` | Tokenizers and preprocessing utilities |
| `nova.transformers` | Model configurations, pretrained models, generation |
| `nova.quant` | Quantization, calibration, precision conversion |
| `nova.peft` | LoRA, QLoRA, and adapters |
| `nova.trainers` | General-purpose training abstractions |
| `nova.callbacks` | Training callbacks: progress, checkpoints, early stopping |
| `nova.experiment` | Experiment tracking: runs, parameters, metrics, artifacts |
| `nova.sft` | Supervised fine-tuning: `SFTConfig`, `SFTTrainer`, sequence packing |
| `nova.trl` | Transformers Reinforcement Learning: DPO, GRPO, and other reinforcement-learning and preference workflows |
| `nova.metrics` | Evaluation metrics |
| `nova.inference` | Generation and inference runtimes |
| `nova.serve` | Model serving and deployment interfaces |
| `nova.hub` | Model and artifact discovery and sharing |
| `nova.distributed` | Distributed execution design (declared, out of the v5 implementation scope) |

## Code tour: target v5 Python API

This README is a cover letter, so it shows only four short extracts.
The **complete code pipelines** (data pipelines, `Trainer`, LoRA, SFT,
DPO, GRPO, quantization, inference, experiment tracking, and the
distributed design) live in [v5-pipelines.md](./v5-pipelines.md), one
pipeline per area. The examples below are sequential and illustrative
short extracts, each linked to its full pipeline below.

### 1. Configure threads and create tensors

```python
import nova

nova.set_num_threads(compute=None, autograd=None, dtloader=None)
device = nova.device("cuda:0")

features = nova.randn(128, 32, dtype=nova.float32, device=device)
weights = nova.randn(32, 16, dtype=nova.float32, device=device)
predictions = nova.matmul(features, weights)
print(predictions.shape, predictions.dtype, predictions.device)
```

Thread policy first, before any `DataLoader` is built: `None` requests
automatic distribution across the compute, autograd, and dtloader pools.

*Full pipeline: [Pipeline 01](./v5-pipelines.md#pipeline-01-configure-the-runtime-and-create-tensors)*

### 2. Train a small network by hand

```python
import nova
import nova.nn as nn
from nova.optim import AdamW
from nova.utils.data import DataLoader, TensorDataset

model = nn.Sequential(
    nn.Linear(32, 256),
    nn.GELU(),
    nn.Dropout(0.15),
    nn.Linear(256, 5),
).to(device=nova.device("cuda"))

loader = DataLoader(
    TensorDataset(nova.randn(4096, 32), nova.randint(0, 5, (4096,))),
    batch_size=64,
    shuffle=True,
    num_workers=4,
)
criterion = nn.CrossEntropyLoss()
optimizer = AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)

for batch_features, batch_labels in loader:
    optimizer.zero_grad(set_to_none=True)
    loss = criterion(model(batch_features.cuda()), batch_labels.cuda())
    loss.backward()
    optimizer.step()
```

The low-level path stays explicit: modules, optimizer, your own loop.
Choose `num_workers` consistently with the DTLoader policy established in
example 1.

*Full pipeline: [Pipeline 02](./v5-pipelines.md#pipeline-02-build-and-train-a-neural-network)*

### 3. Load a pretrained Transformer

```python
import nova
from nova.transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("organization/model-name")
model = AutoModelForCausalLM.from_pretrained(
    "organization/model-name", dtype=nova.bfloat16, device_map="auto"
)

batch = tokenizer(["Explain how automatic differentiation works."],
                  padding=True, truncation=True, return_tensors="nova").to(model.device)
loss = model(input_ids=batch.input_ids, attention_mask=batch.attention_mask,
             labels=batch.input_ids).loss
loss.backward()
```

*Full pipeline: [Pipeline 05](./v5-pipelines.md#pipeline-05-load-and-fine-tune-a-pretrained-transformer)*

### 4. Save and load with .nv

Files use NovaNN's own `.nv` format (implemented in Rust, in the spirit of
safetensors) instead of PyTorch's `.pt`:

```python
import nova
import nova.nn as nn

model = nn.Sequential(
    nn.Linear(10, 64),
    nn.ReLU(),
    nn.Linear(64, 10),
)

nova.save(model, "model.nv")
nova.save(model.state_dict(), "model_weights.nv")

loaded_model = nova.load("model.nv")

new_model = nn.Sequential(
    nn.Linear(10, 64),
    nn.ReLU(),
    nn.Linear(64, 10),
)
new_model.load_state_dict(nova.load("model_weights.nv"))
```

*Full pipeline: [Pipeline 11](./v5-pipelines.md#pipeline-11-save-and-load-with-nv)*

The remaining pipelines cover data (Pipeline 03), `Trainer` (Pipeline 04),
LoRA (Pipeline 06), SFT/DPO/GRPO (Pipeline 07), quantization and inference
(Pipelines 08–09), experiment tracking, and the distributed design
(Pipeline 10), and are complete in [v5-pipelines.md](./v5-pipelines.md).

## Distributed training status

Distributed training is part of the declared design: users should be able to
choose a parallelism strategy while the runtime manages process groups,
device assignment, communication, and synchronization. It is **not
implemented during v5**, because there is currently no hardware available to
test real distributed implementations. When such hardware exists, the design
can be implemented and validated. The illustrative configuration lives in
[v5-pipelines.md](./v5-pipelines.md) (Pipeline 10) as design material, not
as a runnable laboratory for v5.0.0.

## Build from source

The native core is built today with CMake presets and the helper scripts in
`scripts/`. This section describes the current, real build process for
`ncore/`; the Python API tour above describes where the project is heading.

### Prerequisites

| Tool | Requirement | Notes |
| --- | --- | --- |
| Git | With submodule support | `thirdParty/vcpkg` is pinned by commit |
| CMake | ≥ 3.27 | Presets are defined in `CMakePresets.json` |
| Ninja | Required | Generator used by the presets and scripts |
| GCC / G++ | ≥ 15.0 (Linux) | CUDA presets compile host code with GCC/G++ |
| Clang | ≥ 20.1 (Linux and Windows, including `clang-cl` + `lld-link`) | HIP presets force Clang and disable LTO; MSVC `cl.exe` is not a project compiler, only nvcc's host compiler for CUDA on Windows via `CUDA_HOST_COMPILER` |
| Rust | Stable toolchain | Builds the `ncore_memory` allocator crate in `ncore/memory/` |
| Python + `uv` | Python ≥ 3.12, with `uv` | `.python-version` pins 3.14.4; configure runs `uv run` to list codegen outputs, so `uv` is needed even for a pure C++ build |
| CUDA (optional) | Toolkit for CUDA presets | Mutually exclusive with HIP at configure time |
| HIP (optional) | ROCm, Linux only | Not available on Windows: RDNA 2/3 and CDNA consumer GPUs lack official Windows driver support |

vcpkg is **not** installed by hand. It arrives as the pinned submodule at
`thirdParty/vcpkg`, and `scripts/lib/vcpkg-env.sh` (or its PowerShell
counterpart) initializes and bootstraps it on demand, so a plain clone also
works.

### Clone the repository

```bash
git clone --recurse-submodules https://github.com/JOSE-MDG/NovaNN.git
cd NovaNN
```

### Configure, build, and test on Linux

```bash
# 1. Configure a test preset into build/cpu-test-release-linux/
bash scripts/build-presets.sh cpu-test-release-linux

# 2. Compile it, using every available core as an example
bash scripts/compile-presets.sh -j $(nproc) cpu-test-release-linux

# 3. Run its test suite
bash scripts/run-tests.sh cpu-test-release-linux
```

Forward extra flags to ctest after a literal `--`:

```bash
bash scripts/run-tests.sh cpu-test-release-linux -- -V
bash scripts/run-tests.sh hip -- -R 'BitPatternIdentity.*' -V
```

### Configure, build, and test on Windows

```powershell
pwsh .\scripts\build-presets.ps1 cpu-test-release-windows
pwsh .\scripts\compile-presets.ps1 -j $env:NUMBER_OF_PROCESSORS cpu-test-release-windows
pwsh .\scripts\run-tests.ps1 --force-stop-on-failure cpu-test-release-windows
```

Tip: configuring `cuda-*` presets on Windows requires the
`CUDA_HOST_COMPILER` environment variable pointing to MSVC's `cl.exe`;
otherwise those presets are skipped.

### Preset naming

Visible presets follow `<backend>[-<sanitizer>][-test]-<config>-<os]`:

| Component | Values | Notes |
| --- | --- | --- |
| `<backend>` | `cpu`, `cuda`, `hip` | `hip` presets are Linux-only |
| `<sanitizer>` | `asan`, `ubsan` | Optional; UBSan presets are Linux-only |
| `-test` | (optional) | Optional; enables GoogleTest + CTest (`BUILD_TESTING=ON`) |
| `<config>` | `release`, `debug` | Sets `CMAKE_BUILD_TYPE` |
| `-os` | `linux`, `windows` | Linux uses GCC/G++; Windows uses clang-cl + lld-link. HIP presets force Clang and disable LTO |

Examples: `cpu-release-linux`, `cpu-asan-test-debug-linux`,
`cuda-test-release-windows`, `hip-ubsan-test-debug-linux`. List them all
with `cmake --list-presets`, or chain configure and build (plus the test
step for `-test-` workflow presets) in one command with
`cmake --workflow --preset <preset>`.

### Useful script options

| Script | Purpose | Useful options |
| --- | --- | --- |
| `scripts/build-presets.sh` / `.ps1` | Configure matching presets | `-l` list, `-c` continue on failure (default: stop at the first failure) |
| `scripts/compile-presets.sh` / `.ps1` | Build configured presets | `-j N` jobs, `-C Release\|Debug`, `-c` continue, `-l` list |
| `scripts/run-tests.sh` / `.ps1` | Run `*-test-*` presets with ctest | `--force-stop-on-failure`, `-l` list, extra ctest args after `--` |
| `scripts/update-vcpkg.sh` / `.ps1` | Initialize or bump the vcpkg submodule (maintainers) | `-r` track the remote |
| `clean.sh` / `.ps1` | Clean one build tree, the logs, or all of `build/` | `--target`, `-n` dry run, `-y` skip confirmation |

Filters match a backend prefix (`cpu`, `cuda`, `hip`) or an exact preset
name; `compile-presets` accepts several filters, the others take one. Exit
status: `0` success, `1` failure, `2` usage error. Run any script with
`--help` for its full options.

### Code generation

Files whose banner reads "DO NOT EDIT THIS FILE – GENERATED CODE" (for example
`ncore/native/cpu/dtype/DTypeCasting.c`) are produced by the pipeline under
`tools/codegen/`. Edit the Jinja template and JSON rules there, then
regenerate:

```bash
uv run tools/codegen/generate.py gen --all --keep-going --run-formatters
```

All Python tooling in this repository runs through `uv`.

### Build outputs and logs

Every preset builds out-of-source into `build/<preset-name>/`. The helper
scripts print one summary line per preset and write full output to
`build/logs/<preset>.log` (test runs to `build/logs/tests/`). A test preset
with no registered tests is an error, not a silent pass.

## Project structure

```text
NovaNN/
├── ncore/
│   ├── include/           # Public C and header-only C++ headers
│   ├── src/               # C23 core, C++23 autograd and dtypes
│   ├── native/            # CPU, CUDA, HIP backends and dispatch kernels
│   ├── memory/            # Rust allocator (ncore_memory) and C++ GPU bridge
│   └── tests/             # GoogleTest suites registered with CTest
├── cmake/                 # CMake modules: detection, flags, CPU/CUDA/HIP setup
├── scripts/               # Preset configure/build/test helpers (sh and ps1)
├── tools/codegen/         # Templates, rules, and generator for generated sources
├── nova/                  # Legacy v4.0.4 Python package (Python + NumPy)
├── tests/                 # Legacy pytest suite for v4
├── examples/              # Example scripts
└── benchmarks/            # Performance benchmarks
```

Where does each thing go? New core types and operations belong in
`ncore/include/` and `ncore/src/`; new backend kernels in `ncore/native/`
with their test in `ncore/tests/`; new memory primitives in `ncore/memory/`;
new generated tables as a template and rule under `tools/codegen/`. Changes
to `nova/` and `tests/` are legacy v4 maintenance.

## Current state and roadmap

v4.0.4 remains the stable release on PyPI. v5 replaces the NumPy backend with
a native core being built next to it, backend by backend, and takes over
completely when ready. The Python package in `nova/` is still v4 code today.

| Area | Today in the tree | Target for v5.0.0 |
| --- | --- | --- |
| Core runtime | Tensor, storage, device, dtype, repr, threading, and dispatch implemented in `ncore` | Python exposure through Cython bindings |
| Memory | Rust allocator (`ncore_memory`) with CPU heap and GPU pools | Unchanged ownership model behind the Python API |
| CPU backend | SIMD dtype casting (SSE4.2 to AVX10.2/AMX detection), contiguous layout; arithmetic ops pending | Arithmetic kernels on the same dispatch path |
| CUDA backend | Device detection, GPU allocator, host/device transfers, base kernels, launch heuristics | Full kernel coverage for the API operations |
| HIP backend | Same base infrastructure as CUDA, Linux only | Same |
| Autograd | Engine paused, without implementation | C++23 reverse-mode engine behind `backward()` |
| Python API | v4.0.4 in `nova/` (Python + NumPy) | Target shown in the code tour above |
| Placeholders | cuDNN, MIOpen, oneDNN: no implementation | Out of the initial scope |

| Backend | Build flag | Notes |
| --- | --- | --- |
| CPU | Default | Always available |
| CUDA | `-DUSE_CUDA=ON` (Windows/Linux) | Mutually exclusive with HIP |
| HIP | `-DUSE_HIP=ON` (Linux only) | Configuring HIP on Windows is a configure-time error |

The roadmap goes through a native core alpha (runtimes, backends, types,
memory), a beta with bindings and autograd (native Python API and math
operations), and the full v5.0.0 with transformers, quantization, adapters,
trainers, and hub support. CI is active in `.github/workflows/`: `ci.yml` is
the required gate for every PR into `dev` or `main`, and
`branch-policy.yml` requires PRs into `main` to come from `dev`. CD is not
implemented yet.

## Installation status

NovaNN v5.0.0 is not published yet. The version you can install today is the
stable v4.0.4:

```bash
pip install novann
```

See [v4-notes.md](./v4-notes.md) for its full installation instructions,
system requirements, and troubleshooting. When the v5 implementation is
complete, the package version will be bumped to 5.0.0 and published to PyPI
as a new release; the published 4.0.4 release is not modified by this
transition. Until then, building v5 means compiling the native core from
source as described in [Build from source](#build-from-source).

## Contributing

To contribute, follow the [Contribution Guide](./CONTRIBUTING.md): fork,
clone with submodules, branch with `feat/`, `fix/`, `infra/`, `ci/`, etc, and
open pull requests against `dev` (direct PRs to `main` are rejected).
Humans and AI agents follow the same rules, documented in
[AGENTS.md](./AGENTS.md). Feature specs are written before implementation,
generated files are regenerated from templates, and commits follow
Conventional Commits (drafted in `commits.md`, as described in CONTRIBUTING).

## License

This project is under the **MIT License**. See the [LICENCE](./LICENCE) file
for more details.

## Author and maintainer

**Juan José**, Machine Learning Engineer

- GitHub: [https://github.com/JOSE-MDG](https://github.com/JOSE-MDG)
- Email: josepemlengineer@gmail.com

**About the project:** NovaNN began as an educational project to understand
how modern deep learning frameworks work internally, implemented from
scratch. v5 keeps that spirit and grows it into a single ecosystem for the
complete model lifecycle, from pre-training to deployment.

**Acknowledgments:**

- Inspired by PyTorch and other deep learning frameworks
- Open source community for shared tools and knowledge
- Research papers that form the basis of implementations

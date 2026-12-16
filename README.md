![Banner](./images/NovaNN%20Oficial%20Banner.png)

![version](https://img.shields.io/badge/version-5.0.0-blue)
![C23](https://img.shields.io/badge/C23-numerical_core-blue)
![C++23](https://img.shields.io/badge/C%2B%2B23-kernels_and_autograd-blueviolet)
![Rust](https://img.shields.io/badge/Rust-memory_management-dea584)
![CMake](https://img.shields.io/badge/CMake-3.27%2B-green)
![Python](https://img.shields.io/badge/Python-3.12%2B-brightgreen)
![Backends](https://img.shields.io/badge/backends-CPU_CUDA_HIP-lightgrey)
![license](https://img.shields.io/badge/license-MIT-blue)

# NovaNN

> **NovaNN v5.0.0 is in active development.** This README is the project
> overview. The stable release available today is v4.0.4, documented in
> [v4-notes.md](./v4-notes.md). [v5-notes.md](./v5-notes.md) summarizes what
> changes from v4 to v5, and [v5-pipelines.md](./v5-pipelines.md) collects the
> target v5 code pipelines. The examples shown there are illustrative and not
> all interfaces are implemented yet.

## Available Languages

- [English](README.md)
- [Español](README.es.md)

## Table of Contents

- [NovaNN](#novann)
  - [Available Languages](#available-languages)
  - [Table of Contents](#table-of-contents)
  - [What is NovaNN](#what-is-novann)
  - [Model lifecycle](#model-lifecycle)
  - [Target package layout](#target-package-layout)
  - [Core concepts](#core-concepts)
    - [One tensor system](#one-tensor-system)
    - [Devices, dtypes, and precision](#devices-dtypes-and-precision)
    - [CPU thread pools](#cpu-thread-pools)
    - [Serialization: the .nv format](#serialization-the-nv-format)
  - [Quick example](#quick-example)
  - [Project status](#project-status)
  - [Installation](#installation)
  - [Building from source](#building-from-source)
  - [Contributing](#contributing)
  - [License](#license)
  - [Author and maintainer](#author-and-maintainer)

## What is NovaNN

**NovaNN** is a deep learning ecosystem built from scratch. It aims to be a
single tool for the complete model lifecycle: data preparation, pretraining,
mid-training, post-training, quantization, inference, and deployment.

The API is inspired by PyTorch, but the scope is broader than a tensor
framework. NovaNN aims to bring together the capabilities usually scattered
across libraries such as PyTorch, torchvision, Transformers, Datasets, PEFT,
bitsandbytes, and TRL. Its components share one tensor abstraction, device
model, memory system, and execution runtime, so moving from a small tensor
program to a pretrained language model does not require converting between
unrelated runtimes.

NovaNN does not try to replace existing frameworks by cloning one of them. It
builds the pieces needed by the complete workflow on a common foundation. The
native core is written in C23, C++23, and Rust, exposed to Python through
Cython, with Python as the final user interface.

## Model lifecycle

NovaNN is designed around the stages of model development:

- **Pre-training**: train a base model from large-scale data.
- **Mid-training**: continue training a base model on targeted or curated data
  before final specialization.
- **Post-training**: adapt a trained model to specific behavior, for example
  with SFT, DPO, and parameter-efficient fine-tuning.

Around those stages, NovaNN also covers data pipelines (datasets, tokenization,
preprocessing, and batching), model optimization (mixed precision and
quantization), evaluation, checkpointing, inference and generation, and
deployment. Training is one step in the lifecycle, not the whole story. This is
the main conceptual difference from v4, which ended when a classifier finished
training on CPU.

## Target package layout

| Package | Intended responsibility |
| --- | --- |
| `nova.nn` | Modules, layers, losses, functional operations |
| `nova.optim` | Optimizers and learning-rate schedulers |
| `nova.utils.data` | Datasets, `DataLoader`, batching, streaming |
| `nova.transforms` | Data transforms and preprocessing |
| `nova.transformers` | Configs, tokenizers, models, generation |
| `nova.quant` | Quantization, calibration, precision conversion |
| `nova.peft` | LoRA, QLoRA, and adapters |
| `nova.trainers` | General-purpose training abstractions |
| `nova.callbacks` | Progress, checkpoints, early stopping |
| `nova.experiment` | Runs, parameters, metrics, artifacts |
| `nova.sft` | Supervised fine-tuning: `SFTConfig`, `SFTTrainer` |
| `nova.trl` | Preference and reinforcement-learning workflows: DPO, GRPO |
| `nova.metrics` | Evaluation metrics |
| `nova.inference` | Generation and inference runtimes |
| `nova.serve` | Model serving and deployment interfaces |
| `nova.hub` | Model and artifact discovery and sharing |
| `nova.distributed` | Distributed design (out of v5 scope) |

## Core concepts

### One tensor system

Every high-level component operates on the same NovaNN tensor abstraction.
Moving between layers, Transformer models, quantization, and inference does not
require conversions between incompatible tensor runtimes. CPU, CUDA, and HIP
share the same tensor, device, and memory semantics, with consistent error
handling.

### Devices, dtypes, and precision

Device placement and numerical precision are part of the tensor API. A tensor
declares where it lives (`cpu`, `cuda`, `hip`) and how its values are
represented (float32, float16, bfloat16, float8 variants, float4, integers, and
quantized types). The same high-level code targets the backends supported by
the build and hardware, and unsupported device or dtype combinations fail
clearly instead of silently changing performance or numerical semantics.

### CPU thread pools

CPU concurrency is managed centrally through three runtime pools: **compute**
for numerical operations and CPU tensor kernels, **autograd** for independent
nodes in the differentiation graph, and **dtloader** for data loading and
preparation.

The thread policy is process-wide and is established once, before constructing
components that may initialize the pools, especially `DataLoader`s. Passing
`None` requests automatic distribution of the available thread budget across
the pools; omitting a pool leaves it at its default of one thread. A
`DataLoader`'s `num_workers` participates in the same configuration lifecycle:
if the `DataLoader` establishes the configuration first, a later incompatible
`set_num_threads` call is rejected.

### Serialization: the .nv format

NovaNN's planned serialization format uses the `.nv` extension. It is designed
in the spirit of safetensors: a small metadata header describing each tensor
(name, dtype, shape, and storage offset) followed by raw tensor buffers, so a
file can be loaded without executing code from it. The format is versioned and
owned by NovaNN, unlike pickle-based `.pt` files.

The `.nv` format stores tensors, not executable model classes. Model artifacts
combine configuration and weights through `save_pretrained` and helper APIs.
This is target design for v5.0.0 and is not implemented yet.

## Quick example

The following is a short illustration of the target v5 API, not a runnable v4
program:

```python
import nova

device = nova.device("cuda:0")
features = nova.randn(128, 32, dtype=nova.float32, device=device)
weights = nova.randn(32, 16, dtype=nova.float32, device=device)

predictions = nova.matmul(features, weights)
print(predictions.shape, predictions.dtype, predictions.device)
```

The complete set of target code pipelines lives in
[v5-pipelines.md](./v5-pipelines.md). It covers data loading, training,
Transformers, LoRA, SFT, preference optimization, quantization, inference,
experiment tracking, and the distributed design.

## Project status

v4.0.4 remains the stable release on PyPI, and the Python package in `nova/` is
still v4 code. v5 is being built as a native core next to it and will replace
the NumPy backend when ready.

The work moves through three phases: the native core, Python bindings and
autograd, and the full v5.0.0 ecosystem (Transformers, quantization, adapters,
trainers, and hub support). See [v5-notes.md](./v5-notes.md) for the high-level
differences.

Distributed training is part of the declared design but is not implemented
during v5, because there is no hardware available to validate real distributed
execution. Its illustrative configuration is kept in
[v5-pipelines.md](./v5-pipelines.md) as design material.

## Installation

NovaNN v5.0.0 is not published yet. The version available on PyPI today is the
stable v4.0.4:

```bash
pip install novann
```

See [v4-notes.md](./v4-notes.md) for installation details, system
requirements, and troubleshooting. When v5 is ready, it will be published as a
new release without modifying the existing v4.0.4 release.

## Building from source

The native core is built with CMake presets and the helper scripts in
`scripts/`. A short Linux example:

```bash
git clone --recurse-submodules https://github.com/JOSE-MDG/NovaNN.git
cd NovaNN
bash scripts/build-presets.sh cpu-test-release-linux
bash scripts/compile-presets.sh -j $(nproc) cpu-test-release-linux
bash scripts/run-tests.sh cpu-test-release-linux
```

See [CONTRIBUTING.md](./CONTRIBUTING.md) for prerequisites, Windows
instructions, preset naming, code generation, build logs, and the full
contributor workflow. `bash scripts/build-presets.sh --help` and the other scripts
also document their options.

## Contributing

To contribute, follow the [Contribution Guide](./CONTRIBUTING.md) for the
development setup, branch naming, commit conventions, and pull request process.
Direct pull requests to `main` are rejected.

## License

This project is under the **MIT License**. See the [LICENCE](./LICENCE) file for
more details.

## Author and maintainer

**Juan José**, Machine Learning Engineer

- <img src="https://cdn.simpleicons.org/github/808080" alt="" width="16"> GitHub: [JOSE-MDG](https://github.com/JOSE-MDG)
- <img src="https://cdn.simpleicons.org/gmail/EA4335" alt="" width="16"> Email: [josepemlengineer@gmail.com](mailto:josepemlengineer@gmail.com)

**About the project:** NovaNN began as an educational project to understand
how modern deep learning frameworks work internally, implemented from scratch.
v5 keeps that spirit and grows it into a single ecosystem for the complete model
lifecycle, from pre-training to deployment.

**Acknowledgments:**

- Inspired by PyTorch and other deep learning frameworks
- Open source community for shared tools and knowledge
- Research papers that form the basis of implementations

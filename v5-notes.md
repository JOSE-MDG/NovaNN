# NovaNN v5

> **NovaNN v5.0.0 is under active development.** This note explains what v5
> changes compared to the stable v4.0.4. For the stable release docs, see
> [v4-notes.md](./v4-notes.md). For the project overview and build
> instructions, see [README.md](./README.md). For the target code pipelines,
> see [v5-pipelines.md](./v5-pipelines.md).

## What is NovaNN v5

v5 is NovaNN rewritten from scratch. The v4 code is being replaced rather than
upgraded incrementally. A new native core is built next to it and will take
over when it is ready. Until then, v4.0.4 remains the stable release on PyPI,
and the Python package in this repository is still v4 code.

NovaNN v4 is a Python framework on top of NumPy. It runs on CPU and covers the
usual pieces: tensors, autograd, layers, optimizers, and metrics. It was built
to understand how frameworks such as PyTorch work inside, not to compete with
them on performance.

v5 keeps the same Python API and the same educational spirit, but replaces the
implementation underneath and extends the project from a training framework to
a tool for the whole model lifecycle.

## What changes

### A native core instead of NumPy

v4 sends every operation through NumPy on CPU. That is convenient for learning,
but it limits performance, memory control, and device support. v5 computes
natively on CPU and GPU, with memory managed outside Python.

The user-facing result is direct control over where work runs (CPU, CUDA, or
HIP on Linux) and the precision types modern models need (FP16, BF16, FP8, and
FP4 alongside the classic types). These options appear as new arguments on the
tensors and modules you already use. Published v5 releases are intended to
install normally through Python packaging; building from source is the
contributor path and requires the toolchain described in
[CONTRIBUTING.md](./CONTRIBUTING.md).

### A wider scope

v4 stops when a classifier finishes training. v5 treats training as one step in
the model lifecycle and adds:

- Transformer architectures and dataset handling.
- Tokenization, preprocessing, and reproducible data pipelines.
- Quantization workflows such as FP8 and NF4.
- Efficient fine-tuning with adapters such as LoRA and QLoRA.
- SFT, DPO, GRPO, and other post-training workflows.
- Experiment tracking, evaluation, inference, deployment, and a model hub.

The work arrives in stages, but the direction is fixed: everything covered by
v4 becomes the base of v5, not its limit.

### Compatibility with v4

The Python API remains familiar. Tensor operations, `nn.Module`, `functional`,
`optim`, and `metrics` keep their usual shape, and the forward, backward, and
optimizer-step loop works the same way. Calls go to native code instead of
NumPy, and native errors surface as normal Python exceptions.

New APIs appear only for capabilities that did not exist in v4: devices, low
precision types, quantization, adapters, trainers, experiment tracking, and hub
access.

Saved files change format. v4 writes pickle-based `.pt` files; v5 uses the
versioned `.nv` tensor format. Model configuration and weights are stored
through `save_pretrained` and related helpers.

## Development status

v4.0.4 remains the stable release on PyPI. Development moves through three
phases:

1. Native core: runtime, memory, devices, dtypes, dispatch, and backends.
1. Python bindings and autograd: the native Python API and math operations.
1. Full v5.0.0: Transformers, quantization, adapters, trainers, and hub support.

The Python package in `nova/` is still v4 code, and the native core is being
built backend by backend. Read this note as the plan, not as a description of
what is already available.

Distributed training is part of the declared design but outside the v5
implementation scope, because no hardware is available to test real distributed
execution.

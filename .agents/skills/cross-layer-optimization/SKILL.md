---
name: cross-layer-optimization
description: "Analyze and reduce performance overhead that lives between layers in NovaNN: C public APIs, header-only dispatch, C++ leaves, Rust memory and FFI, CUDA/HIP host code, caches, streams and vendor libraries. Use when a hot path is slow and the cause is not obviously inside a SIMD or GPU kernel, when work repeats across abstraction levels, when allocations/copies/locks/FFI crossings/synchronization are suspected, or before approving a cross-language refactor. Always trace the executed path, measure the cost, and obtain approval before changing semantics or ownership."
---

# Cross-Layer Optimization

NovaNN pays for an operation in many places before a kernel runs: validation
and normalization, dispatch selection, key construction, cache lookup, handle
or plan creation, allocation across FFI, stream work, and result bookkeeping.
Optimizing only the leaf leaves that overhead in place.

This skill audits that whole path, separates compulsory work from waste, and
turns the result into an approved, measurable refactor. Kernel tuning belongs
to `cpu-simd-backend`, `cuda-hip-kernels` or `cuda-hip-code-optimizations`.
Library lifecycle belongs to `native-library-integration` and the matching
vendor skill.

## Start from an executed path

1. Write the scope: operation, backend, input shape/dtype/layout, cold or warm
   state, thread count, and the metric that matters. A small-tensor latency
   problem and a throughput problem have different baselines.
2. Use `implementation-trace` to map the actual call path to the primitive.
   Do not optimize a branch the workload does not execute; record the other
   branches as regression risks.
3. Mark each step as compulsory for the operation or overhead. Compulsory is
   the minimum work the semantics require: the bytes that must move, the
   allocation the result needs, the kernel launch, the plan the library
   requires. Everything else is a candidate.

## Cost model

Build a table before proposing code. For each layer record:

- what work happens and where (`file:line`);
- how often per call, including cold versus steady state;
- whether it allocates, copies, locks, synchronizes or crosses an FFI boundary;
- the evidence: measurement, call count, bytes, or a verified control-flow
  fact;
- confidence and the measurement that would confirm it.

The model should explain the measured total, not merely list suspicious code.
An estimate without a measurement is a hypothesis and must be labelled as one.

## Surfaces to inspect

### Boundary and normalization

- Validation repeated in a public entry and an internal leaf, or shape, dtype
  and layout normalization done more than once.
- Copies made to obtain contiguity, shadows or uniform dtype when a strided
  or typed path exists.
- Error-message construction on the success path, temporary strings, arrays or
  containers created per call.

Removing a check is not an optimization permission. Use
`transitive-trust-audit` and keep environment, driver and resource checks.

### Dispatch and cache

- The same dispatch key built in more than one layer, or a key that hashes
  fields the cache cannot distinguish or omits a field that changes the plan.
- Queue or rung construction on every call for a decision the cache already
  holds, and cache misses caused by unstable keys or capacity pressure.
- Hit-path locking, allocation or copying; thread-local versus shared cache
  behavior; eviction and drain costs hidden in the measured steady state.
- First-call JIT or plan construction charged to every call by a benchmark
  that never reaches steady state. Measure cold and warm separately.

### Memory and language boundaries

- A C/C++ call that enters Rust more than once for one logical operation, or
  a Rust callback that calls back into C++ and repeats validation.
- Per-call allocation of handles, vectors, maps, temporary buffers or status
  objects, especially across `extern "C"` boundaries.
- Ownership copies, refcount traffic, lock scope, hash-map lookup and cloning
  that can be removed without changing lifetime rules.
- Rust allocations and transfers must still go through the project allocator.
  Do not replace them with `malloc`, a raw driver allocation or a private pool.

### Concurrency, streams and synchronization

- A lock held across a vendor call, a device operation or an allocation;
  lock contention that grows with threads but not with work.
- A host wait, stream drain, event wait or synchronous copy on a path that is
  supposed to stay asynchronous. Verify stream ordering before removing any
  synchronization.
- Work queued on a stream that later code cannot observe because a caller or
  vendor path switched streams. Ordering is a correctness contract, not a
  performance knob.

### Vendor and generated layers

- Descriptor or plan creation on every call, workspace allocation, handle
  initialization, and query calls that are invariant after creation. The
  matching vendor skill and `native-library-integration` own those caches.
- Generated kernels and tables: read the template and rules when a change
  belongs to codegen. Never hand-edit generated output.
- Compiler inlining, LTO and call overhead are facts from the build tree
  (`CMakeCache.txt`, `build.ninja`, the actual binary), not assumptions.

### Inner primitives

Once the host path is accounted for, compare the leaf against its roofline or
instruction-level bottleneck. Hand that part to the CPU or GPU optimization
skill. Do not mix a host refactor and a kernel rewrite in one unmeasured
change.

## Measure before proposing

- Reproduce with a release build when the question is production cost. Confirm
  the compiler, flags and linked libraries from the build tree.
- Record hardware, driver/runtime versions, thread count, environment controls
  and input shapes. Separate cold start, first call and steady state.
- Warm up, repeat enough times to see variance, and report the distribution or
  median with spread rather than a single timing. Alternate baseline and
  candidate runs when frequency or thermal drift is plausible.
- Use sampling or instrumentation to attribute cost to frames when available.
  Count allocations and FFI crossings when those are the suspected cost.
  Sanitizers and debug builds find defects; they do not establish speed.
- Save raw output. Compare against a baseline binary built from the same tree
  with only the intended delta.

## Propose a bounded refactor

For every candidate, state the layer and scope:

1. a local change inside one function;
2. a shared helper or key/normalization ownership move across modules;
3. a cache or lifecycle change;
4. a thread, stream or ownership-model change.

Only the first is cheap to reverse. A proposal that crosses a layer must name
the call sites, invariants preserved, expected metric delta and rollback
boundary. Obtain the owner's approval before changing ownership, synchronization,
public contracts or validation. Do not add dependencies to make a measurement
or optimization easier.

If a hypothesis cannot be measured yet, propose the measurement first. Do not
ship a refactor whose benefit is only a code-reading impression.

## Implement and verify

- Pin the intended semantics with tests before the refactor when behavior is
  not already covered. A performance change that alters a result is a defect.
- Make the smallest delta at the chosen layer. Keep unrelated cleanup out of
  the measurement patch.
- Rebuild from the relevant preset, confirm the build succeeded, then rerun
  correctness and the same benchmark. Check other backends, zero-size and
  fallback paths that share the changed code.
- Report before and after numbers with the same environment and a statement of
  noise. If the change is inside measurement noise or moves cost to another
  layer, do not call it a win.

## Handoffs

| Finding | Route |
| --- | --- |
| Missing execution facts | `implementation-trace` |
| Check that may be redundant | `transitive-trust-audit` |
| Cache, handle, workspace or stream lifecycle | `native-library-integration` |
| CPU vector loop or ISA variant | `cpu-simd-backend` |
| CUDA/HIP kernel or launch geometry | `cuda-hip-kernels`, `cuda-hip-code-optimizations` |
| Vendor API integration | matching CPU, NVIDIA or ROCm library skill |
| Delivery, tests and review | `delivery-workflow` |

Official semantics for language, runtime and library features must be checked
against the version actually built. Cite the source; never optimize from an
assumed API or memory-model rule.

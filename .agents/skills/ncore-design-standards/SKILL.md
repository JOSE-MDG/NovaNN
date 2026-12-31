---
name: ncore-design-standards
description: "Choose where and how a NovaNN native change belongs before writing it. Use for any new or moved ncore code: tensor API, operation wrapper, dispatch, CPU leaf, CUDA/HIP kernel, vendor backend, Rust memory path, cache, header, test or codegen change. Routes to the existing project documentation and specialist skills, chooses between simple placement branches and keyed multi-rung dispatch, and fixes ownership, validation and lifecycle boundaries without restating AGENTS.md or the specialist references."
---

# ncore Design Standards

This skill decides placement and shape. It does not replace the repository
rules or specialist references; it routes to them at the moment a decision
is needed.

Read `AGENTS.md` for the project-wide editing, build and verification rules.
For any nontrivial change, size and record the work through
`delivery-workflow`.

Before choosing a design:

1. Use `implementation-trace` on the closest existing path.
2. Use `ncore-utility-search` for existing helpers and contracts.
3. Read the existing module you intend to extend; the tree is the convention
   unless the owner decides to change it.

## Layer map

Verify paths in the current tree before editing; the map is stable, exact
files move.

| Responsibility | Usual home | Owner skill |
| --- | --- | --- |
| Public C contract and value types | `ncore/include/ncore/` and `ncore/src/core/` | this skill, Doxygen voice |
| Operation parameters and public operation entry | `ncore/include/ncore/ops/`, `ncore/src/ops/` | this skill |
| Config, normalization, capability gates, keys and ladders | `ncore/include/ncore/headeronly/ops/` | this skill, `implementation-trace` |
| Placement dispatch and rung selection | `ncore/src/ops/dispatch/` | this skill |
| Device-agnostic kernel launcher | `ncore/native/kernels/` and public header | this skill, GPU skills |
| CPU kernel, variant table and CPU cache | `ncore/native/cpu/` | `cpu-simd-backend`, `cpu-library-integration` |
| CUDA/HIP device leaf | `ncore/native/cuda/`, `ncore/native/hip/` | `cuda-hip-kernels`, `cuda-hip-code-optimizations` |
| Vendor backend and its cache bridge | `ncore/native/<vendor>/` | `native-library-integration` plus vendor skill |
| Rust allocation, release, transfer and FFI ABI | `ncore/memory/` | `native-library-integration`, `cross-layer-optimization` |
| Generated tables and code | output under `ncore/` from `tools/codegen/` | `implementation-trace`; edit the template/rules, never output |
| Tests | `ncore/tests/<feature>/` | `gtest-cpp23`, `delivery-workflow` |

A header shared by C and C++ follows the cast and linkage rules in
`AGENTS.md`. Doxygen content follows `doxygen-c-cxx-documentation`. C and C++
language choices follow `c23-features` and `cpp23-features`; check the target
compiler from the build tree before using a modern construct in shared code.

## Choose the dispatch shape

Use the smallest shape that carries the real variability.

**Simple two-path operation.** If the only decision is host versus device and
the operation has one implementation per side, use the direct predicate branch
used by core tensor operations such as `contiguous()`. Do not introduce a
keyed dispatcher, ladder, cache or generic `run()` for two fixed paths.

**Multiple placements or capability rungs.** If CPU and GPU both have several
implementations, vendor libraries can decline a case, or selection depends on
dtype, layout, ISA or hardware capability, use the existing per-operation
dispatcher pattern: normalized traversal/config, a key that includes every
capability-changing field, rung gates, and selection with caching where the
decision is repeated. Follow the reduction and layout dispatchers in the
current tree rather than designing a new framework. Capability refusal steps
down; runtime failure from a selected rung propagates.

**CPU variants.** If the only variability is SIMD capability within one CPU
implementation, use the variant tables and runtime ISA dispatch in
`cpu-simd-backend`. Do not encode ISA tests inside the operation loop.

**GPU launch geometry.** If the kernel is real but launch dimensions vary by
hardware or shape, use the matching launch heuristic under
`ncore/include/ncore/headeronly/heuristics/kernels/`. Do not hard-code a
block size because it looked good on one device.

**Vendor library.** A vendor path is a rung, not a replacement for the
operation contract. It needs a capability gate, a status-mapped leaf, a cache
with a complete key and a native fallback policy. Follow
`native-library-integration` and the matching library skill. Adding the
dependency is an owner decision.

## Fix contracts before code

### Validation

Decide which layer owns each argument check. Public argument validation may
be assigned to the future binding; a precondition in a lower layer needs an
explicit `@pre` and a caller or binding that enforces it. Driver, device,
allocation and runtime failures stay in the core. Use
`transitive-trust-audit` for every removal or move, and regenerate the
contract ledger from Doxygen tags.

### Ownership

Buffers belong to the Rust allocator. GPU buffers remember their stream and
are released through the same stream; host buffers follow the core storage
rules. Do not add a vendor allocator, raw driver allocation or private pool
to simplify an operation. C++ wrappers may add RAII, but they must not change
the underlying lifetime contract.

### Errors and fallback

Return `novaStatus_t` through public and backend boundaries. Preserve the
origin of external errors. Use `novaStepDown` only when the rung declines a
capability or unsupported case; do not use it for OOM, invalid state, launch
failure or another runtime error. Cleanup failure must not silently replace
the primary error.

### State, caches and streams

Decide whether state is per call, per thread, per process, per device or per
cache entry before writing storage. CPU plans use the CPU cache model; GPU
handles, plans and workspaces use the per-device cache and engine stream.
No null-stream device work and no launcher-side synchronization. Use
`native-library-integration` for lifecycle details.

## Code and generated boundaries

- Check whether the file is generated before editing. If its banner says
  generated, change the template or rule and regenerate.
- Keep a helper in the layer that owns its invariant. Use the header suffix
  convention and Doxygen contract already used by that layer.
- Keep C ABI boundaries free of leaked C++ exceptions; map failures into the
  project status at the boundary.
- Use the current build tree to choose compiler, flags and linkage. Do not
  add a compiler-specific facility to shared code without checking every
  target that includes it.
- Do not change kernel semantics or a public operation contract as a side
  effect of cleanup. Report the defect and propose the change.

## Before implementation

The design note should answer:

- Which layer owns each new behavior and contract?
- Which dispatch shape was chosen and why is the next larger shape not
  needed?
- Who validates each argument, and which runtime failures remain?
- Who owns every buffer, handle, plan and workspace, and on which stream?
- What is cached, keyed by what, and drained when?
- Which existing helper or convention is reused instead of copied?
- Which skills and verification presets apply?

Then follow `delivery-workflow`: tests and review go through the project
agents, and kernels or new operations are pinned by tests before or with the
implementation.

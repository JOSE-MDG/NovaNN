---
name: implementation-trace
description: "Trace how an implementation actually executes before changing it. Produces an evidence-backed workflow with file:line references across C, C++, Rust, CUDA/HIP, dispatch tables, generated code and vendor libraries: entry point, every hop, branches, ownership, caches, streams, status paths and execution primitives. Use whenever asked how code works, what an operation calls, where a cost or check comes from, or to investigate before a plan, bugfix, optimization or validation cleanup. Read-only: it traces the code, it does not redesign or modify it."
---

# Implementation Trace

Build the execution map first. A plan built on guessed hops spends its budget
on the wrong layer. The trace is evidence for planning, optimization and
contract audits; it is not a design document.

The output answers one scoped question: for a named entry and stated runtime
conditions, which code runs, in what order, and which branches, state and
failures are involved? Every claim points at the current source with
`file:line`.

## Output

Write the trace to `agents/memory/<session>/trace.md` when it supports a
delivery workflow. For a quick question, answer inline with the same sections.
Use [references/trace-template.md](references/trace-template.md).

Required sections:

1. Question, scope and runtime conditions.
2. Tree state: branch or commit and whether the touched paths are dirty.
3. Execution map: one row per hop.
4. Branch matrix: alternatives, selection condition and where they rejoin.
5. State and side effects: allocations, locks, caches, streams, copies,
   version counters and ownership transfers.
6. Failure paths: which status returns where and whether a caller falls back.
7. Primitives reached: SIMD loop, kernel launch, Rust allocation or transfer,
   or vendor library call.
8. Open questions, each with the evidence still missing.

Do not flatten distinct paths into one chain. CPU and GPU, cache hit and miss,
zero-size and dense, first call and steady state are separate rows or branches.

## Procedure

1. **Fix the scope before searching.** Name the public entry, the backend or
   backends, and the input conditions that select a path (device, layout,
   dtype, size, cold or warm cache). If the question spans many cases, trace
   the representative branches and list the rest explicitly as out of scope.

2. **Record the tree state.** Note the commit and dirty paths under the scope.
   Line numbers describe the working tree, not `HEAD`, when files are modified.
   Never copy a line number from session memory without checking it now.

3. **Locate the entry, then follow definitions.** Search declarations first,
   then definitions and call sites. A name match is only a lead. Confirm the
   symbol signature, linkage and actual call before adding a hop.

4. **Resolve indirect execution.** Dispatch may go through function pointer
   tables, generated tables, macros, C++ wrappers, FFI declarations, backend
   registries or runtime selection. Follow the table initializer and the
   selection predicate to the leaf that can actually run. Do not stop at the
   table name.

5. **Walk one hop at a time.** For every hop record:
   - symbol and `file:line`;
   - source language and translation-unit role when it crosses C, C++, Rust,
     device code or FFI;
   - the direct call or selection mechanism;
   - the input and output contract, including ownership;
   - side effects such as allocation, locking, caching, stream selection,
     synchronization, copy, dtype conversion or version increment.

6. **Name the transformation.** Record shape, stride, dtype, layout, key or
   handle changes between hops. A wrapper that only binds a stream is still a
   hop; an operation that changes pointer ownership or layout is a significant
   one.

7. **Expand branches that matter to the question.** At minimum check:
   - host, device and meta placement;
   - CPU, CUDA, HIP and vendor rungs;
   - cache hit, cache miss, eviction and first-use initialization;
   - steady state versus plan or handle creation;
   - fallback on capability refusal versus propagation of a runtime error;
   - zero-size and empty inputs when the entry accepts them.

   Follow the condition to its source instead of inferring it from the error
   message or function name.

8. **Stop at executed primitives.** A primitive is the last NovaNN frame:
   a vector loop, a CUDA/HIP kernel launch, a call into a vendor library, or
   a Rust allocation, release, resize, transfer or event operation. Record
   the frame that calls it and the handle or buffer ownership at the boundary.

9. **Record failures where they originate.** Name the status, the mapping
   layer and the caller's response. A `novaStepDown` refusal may advance to
   another rung. A runtime failure from a selected rung normally propagates.
   Driver, allocator and device failures are runtime evidence, not capability
   results.

10. **Leave unknowns visible.** If a macro expansion, generated initializer,
    build condition or runtime value cannot be confirmed from the tree, write
    the exact missing fact and how to verify it. Do not fill it from memory.

## Generated and shared code

- For a generated file, cite both the generated line and the template or rule
  that owns it. The template is the place a change belongs.
- Shared C headers can be included from C++ translation units. Check the cast
  and linkage macros at the boundary before attributing behavior to the
  header alone.
- A CUDA/HIP pair may share a host interface while owning separate device
  implementations. Trace each backend's leaf separately.

## From trace to an execution plan

When the trace exists to prepare a change, derive the smallest execution
surface from the map instead of from a file name guess:

- the hops that must change and the owner of each contract;
- helpers already called on this path that should be reused or extended;
- branches and tests that must stay green, including fallbacks and zero-size
  cases;
- generated templates or rules that own any hop that cannot be edited
  directly;
- the verification preset that covers the affected backend.

Keep this as a proposal with `file:line` evidence. Approval, implementation
and tests belong to the planning and delivery flow, not to the trace.

## Handoff

- To planning: cite the trace's facts with `file:line`; assumptions stay in
  open questions, and the change surface above is the candidate scope.
- To optimization: pass the steady-state path, cache branch and primitive.
  The trace locates cost; it does not claim a cost without measurement.
- To contract or redundancy work: pass each check's location and the layer
  that already guarantees its invariant.

Do not edit source while tracing. Do not propose a refactor in the trace
unless the question asks for one; finish the map first.

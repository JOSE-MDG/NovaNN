---
name: ncore-utility-search
description: "Find and reuse existing NovaNN helpers before writing new ones. Use when you need shape, stride, dtype, device, status, cache, memory, stream, dispatch, heuristic, tensor or CUDA/HIP helper code, or whenever a local function might duplicate something in ncore. Runs a live signature search over the current tree instead of relying on a stale helper list, then checks contracts and call sites before recommending reuse or extraction."
---

# ncore Utility Search

Search the current tree first. A helper written last month may already cover
the case, and a copied helper becomes a second convention that later work has
to reconcile.

The lookup tool is a script, not a maintained list. It scans current
declarations and definitions every time it runs, so new files, renames and
generated code do not leave the answer stale.

## Search

From the repository root:

```bash
uv run python -B .agents/skills/ncore-utility-search/scripts/find_signature.py <words>
```

The query words match names, signatures, nearby documentation and paths.
Results print `file:line`, kind, symbol, signature and the nearby brief.
Useful options:

- `--kind function|macro|type|all` narrows the result;
- `--any` matches any word instead of every word;
- `--path <file-or-dir>` searches one area or adds a path;
- `--limit <n>` changes the result cap;
- `--root <dir>` points at another checkout.

The script defaults to `ncore/include`, `ncore/native` and `ncore/src` under
the repository. It reads C, C++, CUDA and HIP sources. It is a lookup aid,
not a semantic compiler index: confirm a candidate in its header and with a
compiler or grep when the signature is ambiguous.

When editing the script, keep it Ruff-clean. The repository configuration
excludes `.agents` from a plain `ruff check .`, so pass the script explicitly:

```bash
uv run ruff format <script-path>
uv run ruff check <script-path>
```

Search by the concept and by likely naming fragments. For example, search the
operation and ownership terms together, then repeat with the shorter name
fragment likely to appear in the code. When zero results appear, do not
conclude that nothing exists; search synonyms, related types and the owning
module by path.

## Evaluate a hit

For every candidate:

1. Read the declaration, its Doxygen contract (`@pre`, ownership, return
   status), and the implementation or generated source.
2. Check the actual call sites with `rg`. Are callers using it in the same
   layer and under the same device, dtype, layout and lifetime assumptions?
3. Check whether it is public, header-only, internal static, generated, or
   limited to tests. A test helper is not automatically a production helper.
4. Check the target layer's conventions. A C helper, a C++ RAII wrapper and a
   Rust allocator operation may solve similar-looking problems at different
   levels. Do not route a device allocation around the Rust memory layer to
   reuse a convenient signature.
5. Prefer the existing owner and contract. Extending a helper is appropriate
   only when the new caller fits that contract or the owner agrees to widen
   it. Do not change a shared helper's semantics for one caller without a
   plan and tests.

When a helper is generated, find and read its template or rule. Change the
template, not the generated file. Generated helpers may repeat the same
contract across hundreds of functions; that repetition is not a reason to
write a parallel generator.

## If nothing fits

Report the closest candidates and why they are insufficient. Then decide by
the project's design conventions:

- keep it local if one caller needs it;
- extract a shared helper when the pattern is stable enough to own a contract
  and the second or third caller would otherwise copy it;
- put the helper in the layer that owns the invariant, with the correct
  header suffix and Doxygen contract;
- do not create a generic abstraction over one implementation with no second
  caller.

Use `ncore-design-standards` to choose the layer and header. After adding or
renaming a helper, rerun the script and check that the result now finds it.

## Handoff

- For an execution path that uses the helper, use `implementation-trace`.
- For a duplicated validation check, use `transitive-trust-audit`.
- For performance work, use `cross-layer-optimization`; a helper lookup is not
  evidence that a version of the helper is faster.
- For vendor-library wrappers, read `native-library-integration` first; do
  not treat a raw vendor helper as project policy.

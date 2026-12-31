---
name: transitive-trust-audit
description: "Audit redundant validation in NovaNN across abstraction layers and assign each check to its real owner. Use when removing checks before or during Cython binding work, when the same shape/dtype/device/pointer validation appears at several layers, when a leaf relies on caller guarantees, or when deciding what belongs in @pre contracts versus must remain a runtime check. Distinguishes upper-layer preconditions from environment, driver, device, allocation and resource failures, which always stay in the native core. Keeps Doxygen @pre as the declaration-level contract."
---

# Transitive Trust Audit

A check earns its place only when its layer owns the promise it protects. The
project moves caller validation toward Cython, which lets `ncore` expose
direct operations instead of repeating shape, dtype, device and dimension
checks. This is transitive trust: the binding enforces the contract, the core
executes under it.

That trust is not permission to delete runtime protection. A failed allocation,
an unavailable driver, an incompatible runtime, an unsupported device and a
vendor call that fails are facts about the world. `ncore` detects and
propagates them through `novaStatus_t` regardless of what a higher layer
validated.

## Two kinds of checks

**Preconditions** are caller obligations. The caller must satisfy them before
entering the function: non-null operands, valid axes, compatible shapes,
dtype equality, live handles, exclusive ownership, correct alignment. A
precondition may be enforced by the caller, by an intermediate layer, or by
the binding later. It is documented with Doxygen `@pre`. It may be a temporary
C boundary check today and move to Cython later.

**Runtime outcomes** are facts the core must discover and report:
- allocation, resize, pool and transfer failures;
- device detection, availability, capability and peer-link results;
- driver/runtime version and ABI compatibility;
- handle, descriptor, plan or workspace creation failure;
- kernel launch, synchronization, stream and vendor library errors;
- queries whose result cannot be assumed from an argument.

Runtime outcomes never become preconditions and are never removed because an
upper layer "already validated". Capability refusal that selects another rung
is `novaStepDown`; an execution failure from the selected rung propagates.

## Check classification

Read the executed path with `implementation-trace`, then classify every check:

| Class | Owner | Action |
| --- | --- | --- |
| Public argument validation not yet assigned to a binding | current public entry | Keep until the design assigns it to the binding layer. |
| Precondition already guaranteed by an immediate caller or construction invariant | upper layer plus declaration contract | May move to `@pre` and be deleted at the lower layer after proof. |
| Precondition assigned by design to Cython | binding layer, even before Cython exists | Document as `@pre`, record it, and delete only after owner approval. Direct C callers then carry the obligation. |
| Duplicate check with one agreed owner | the owning layer | Keep the owner, remove the duplicate at the other layer. |
| Environment, driver, resource or external-call result | native core | Always keep and propagate. |
| Capability test that picks a rung | dispatcher | Not a validation check; keep the refusal and fallback semantics. |

A check does not become redundant because a comment says it is guaranteed, or
because the happy-path test never reaches it. Exported C symbols remain entry
points unless the design explicitly assigns the contract to a binding.

## Evidence before removal

For each candidate, write down:

1. the exact check and its `file:line`;
2. the value or invariant it protects and what happens if violated;
3. who guarantees it today: type, constructor, immediate caller branch,
   public boundary, or a future binding contract;
4. every reachable caller, including exported C entry points, generated code,
   callbacks and error/fallback paths;
5. whether an external call can still fail there; if yes, the check stays;
6. the change needed to the declaration contract and any callers that must
   enforce it.

Use `rg` for call sites and tests. Read the real branch that produces the
value, not only the function name or error string. Git history of earlier
removals can show the project's precedent, but it is not proof for a new path.

When Cython does not exist yet, deletion is allowed only when the design
explicitly assigns the obligation to the binding layer and the contract is
recorded. Otherwise the public boundary still owns the check. Never claim
that a binding enforces something that has no implementation.

## Precondition contract

Doxygen `@pre` in the declaration is the single source of truth. Document the
condition at the function or symbol that assumes it:
- state the obligation and its unit (shape, storage bytes, dtype, device,
  ownership, lifetime, thread exclusivity);
- state any condition that makes it valid, for example "only when
  `create_storage` is true";
- do not put runtime failures, library errors or implementation notes in
  `@pre`;
- update the Doxygen block and keep the matching obligation in the audit
  record until the owner and tests settle it.

A deferred contract is an obligation on the future binding. The binding must
validate and raise before calling the native function, not catch a native
failure afterward. Keep this obligation visible in the audit record until the
binding exists and a test exercises the violation.

## Audit and change procedure

1. Trace the path and list every check, including lower-layer checks reached
   only on fallback or cache-miss paths.
2. Classify each check with the table above. Mark unknowns as unknowns.
3. Propose the removal set, the contract edits, and the layer that will own
   each remaining check. Obtain owner approval before deleting anything,
   especially before assigning a check to a binding that is not implemented.
4. Update `@pre` first, then remove the redundant check. Keep runtime checks
   intact unless the owner explicitly approves a separate change with proof
   they are not runtime outcomes.
5. If a check moves rather than disappears, make sure the new owner runs
   before the native call and returns the right status or exception. Pin the
   behavior with the layer's tests.
6. Verify with the relevant presets. Do not remove a check while another
   in-flight refactor changes the same call path; diff against the traced
   state.

## Output record

For an audit, report a table with: check, location, class, current owner,
guarantee evidence, decision (keep, move, remove, defer to binding), contract
text, and required caller or binding action. Include a second list of runtime
checks deliberately kept. This record is the approval artifact; a bare list of
deletions is not enough.

## Handoffs

| Need | Skill |
| --- | --- |
| Prove the executed path and callers | `implementation-trace` |
| Measure what a check costs | `cross-layer-optimization` |
| Write or review `@pre` style | `doxygen-c-cxx-documentation` |
| Place the change in the right layer | `ncore-design-standards` |
| Vendor state, cache or handle assumptions | `native-library-integration` |

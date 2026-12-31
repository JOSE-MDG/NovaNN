# Trace: <question>

## Scope

- Entry:
- Runtime conditions:
- Backends or branches in scope:
- Explicitly out of scope:

## Tree state

- Commit:
- Dirty paths under scope:
- Evidence commands run:

## Execution map

| # | Symbol | Location | Language / TU | Invoked by | Contract and transformation | Side effects |
|---|--------|----------|---------------|------------|-----------------------------|--------------|
| 1 | | `path:line` | | direct / table / FFI / macro | | none / allocate / lock / cache / stream / copy |

## Branches

| Condition | Where selected | Path | Rejoins at | Evidence |
|-----------|----------------|------|------------|----------|
| | `path:line` | | `path:line` | |

## State and ownership

- Buffers:
- Handles and plans:
- Caches and keys:
- Streams and ordering:
- Version counters and metadata:

## Failure paths

| Origin | Status and mapping | Caller response | Evidence |
|--------|--------------------|-----------------|----------|
| | | propagate / step down / retry | |

## Primitives

- CPU:
- GPU:
- Rust memory or runtime:
- Vendor library:

## Open questions

| Missing fact | Why it matters | How to verify |
|--------------|----------------|---------------|
| | | |

## Change surface

Only when the trace prepares a change; otherwise omit this section.

- Hops and owners to change:
- Existing helpers to reuse or extend:
- Generated owners (template/rule):
- Branches and tests that must stay green:
- Verification preset:

## Handoff

- Planning facts:
- Measurement targets:
- Contract or precondition candidates:

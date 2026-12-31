# Ticket schema

The ticket is the source of truth for a working session. It is what an
auto-compact resumes from, so it carries the decisions, not the chat. One
folder per session under `agents/memory/`.

## Layout

```
agents/memory/<session-slug>/
  ticket.md        # the spec: requirements, constraints, done, out-of-scope
  evidence.md      # verification results, build logs, test output
  state.md         # in-progress / blocked / done, plus open questions
```

The existing convention in `AGENTS.md` asks for context, plan, evidence and
state per session. This schema gives those four a fixed shape so they do not
drift between sessions.

## ticket.md

```markdown
# <one-line intent>

Lane: <trivial | one-session | epic-sized | project-sized>
Status: <draft | approved | building | blocked | done>

## Requirements (numbered, each independently verifiable)
- R1: <what must be true after this work>
- R2: ...

## Constraints (what must not change, everywhere)
- C1: <invariant, contract, or rule this work must obey>

## Done criteria (what "done" looks like, verifiable)
- D1: <observable, testable outcome>

## Out of scope
- <explicitly not part of this change>

## Facts and assumptions (from Investigate)
- <file:line fact, marked verified or assumed>

## Open questions (owner decisions)
- <the decision points, resolved or pending>
```

Number the requirements so a later session can reference R2 without re-reading
the whole ticket. Mark every fact as verified or assumed; an assumption left
unmarked is the drift this schema exists to prevent.

## evidence.md

Append, do not rewrite. Each entry records the gate run, the command, the
timestamp, and the result. This is the record that verification actually
happened, not that it was claimed.

## state.md

Keep it current. A build stops at "built"; only the owner, or an explicitly
directed session, marks it done. Record blocked reasons and the open question
that unblocks them, so the next session resumes without re-deriving the context.

---
name: delivery-workflow
description: "NovaNN delivery loop. Size the work into a lane (trivial, one-session, epic-sized, project-sized), then run the matching slice of brainstorm, approved plan, red/green TDD, subagent execution with per-task review, verification, finish, and retro. Use when starting any feature, bugfix, or refactor, when sizing how much planning a change needs, when writing the plan or ticket before code, or when closing work out. Orchestrates the existing test-creator, implementation-review, test-integrity and commit-creator agents and the gtest-cpp23 skill; it does not replace them."
---

# Delivery Workflow

One loop for getting work through NovaNN, right-sized to the task. It is the
hybrid of two public methodologies: Superpowers' brainstorm to plan to TDD to
subagent execution to verify to finish loop, and BMAD's ticket-is-the-spec
sizing. It does not reimplement anything in this tree. It routes to the agents
and skills that already exist here.

## How to use this skill

1. Size the intent into a lane before writing any code. The lane decides how
   much ceremony runs. See `references/sizing.md`.
2. Write the ticket first. It is the source of truth for the session and the
   thing an auto-compact resumes from. See `references/ticket-schema.md`.
   Before proposing behavior changes, map the executed path with
   `implementation-trace`; the trace facts, not memory, feed the ticket.
3. Get the owner's approval on the plan before code. A silent scope expansion
   is how trust gets spent.
4. Run the loop for the lane: implement under red/green TDD, dispatch a
   subagent per task, review each, verify, finish, retro.
5. Close out with a retro that writes any new rule back into `AGENTS.md`.

## The loop

Every lane runs the same skeleton; the lane sets how many units repeat and how
much planning sits in front. The steps mirror the "Working flow" section of
`AGENTS.md`; this skill adds the sizing and the written ticket.

| Step | What happens | Who does it here |
| --- | --- | --- |
| Clarify | Draw out intent, constraints, out-of-scope | you, with the owner |
| Plan | Write the ticket: numbered requirements, done criteria | you, into `agents/memory/` |
| Implement | Red/green TDD, minimal delta | `test-creator`, `gtest-cpp23` |
| Execute | One subagent per task, review after each | `implementation-review`, `test-integrity` |
| Verify | Prove it works, no stale artifacts | preset scripts, `references/verification.md` |
| Finish | Merge, PR, or keep; clean the worktree | `commit-creator` |
| Retro | Learn and adjust, feed rules back | you, into `AGENTS.md` |

## Hard rules

- Size before you build. A one-line fix does not get an epic's ceremony; a
  cross-repo feature does not get a one-session's.
- Ticket before code. The plan the owner approves is written, not chatted.
- Red before green. A test that never failed proves nothing.
- Verify independently. Never pass along only a subagent's summary; stale
  binaries and old logs have lied here before.
- Retro is mandatory. A finished unit of work either teaches a new rule or
  confirms the old ones held.

## References

| Need | File |
| --- | --- |
| Lane definitions, sizing judgment, entry and exit criteria | `references/sizing.md` |
| Ticket schema for `agents/memory/<session>/` | `references/ticket-schema.md` |
| Verification-before-completion gate | `references/verification.md` |

Agents and skills this loop routes to, all already in this tree:
`test-creator`, `implementation-review`, `test-integrity`, `build-integrity`,
`commit-creator`, `cpu-op-planner`, `gpu-op-planner`, and the `gtest-cpp23`,
`cpu-simd-backend`, `cuda-hip-kernels` skills.

Repository map verified 2026-12-19.

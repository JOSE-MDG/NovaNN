# Verification before completion

The gate that separates "I think it works" from "it works". `AGENTS.md`
already warns that stale binaries and old logs have lied here before; its
"Build and test hygiene" section is the source of truth. This checklist is the
actionable form of those rules, run before you report done.

## The gate

1. Confirm the build actually succeeded. A failed Ninja compile deletes the
   object file, so a later ctest runs a stale binary silently. Grep
   `build/logs/<preset>.log` for `error:` and check the hit against the last
   build line in the same log, or move the log aside before a run whose output
   has to be read.
2. Measure warnings on a clean tree. Incremental builds hide warnings in the
   translation units they skip. `./clean.sh --target build/<preset>` then
   rebuild; the build must come out warning free.
3. Re-run the relevant suites independently through the preset scripts
   (`scripts/run-tests.sh <preset>`), not through a subagent's summary.
4. Save full command output to files and grep them; truncated pipes have hidden
   hundreds of failures here.
5. For GPU work, never run the suites with `HIP_LAUNCH_BLOCKING=1`: it
   serializes every launch, hides the null-stream drop, and makes the gates
   meaningless.

## Evidence is the record

Append the gate, the command, and the result to `evidence.md` in the session
folder. Verification that is not written down did not happen for the next
session that resumes from the repository.

## Pre-existing defects

A finding that predates this change is reported with file:line and handed to
the owner. It is not silently folded into the task, and it is not silently
dropped.

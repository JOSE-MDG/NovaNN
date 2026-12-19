# Sizing: the four lanes

BMAD's insight: scope and coupling decide how much ceremony a change gets, and
one delivery pattern runs four ways. Size the work before you plan it. Two
axes drive the call: scope (how many bounded units) and stakes (how much risk a
mistake carries). High stakes pull work into more planning even when the diff
is small.

## The lanes

| Lane | When | Ceremony | Exit |
| --- | --- | --- | --- |
| Trivial | Obvious, low-risk: typo, rename, formatting | Edit, verify. No ticket. | Verified green |
| One-session | One coherent implementation unit | Intent, build plan, build, review, result. One ticket. | Reviewed and verified |
| Epic-sized | One outcome, several build units | Spec, stories, build per story, integrate, retro. Ticket tree. | Epic integrated and retroed |
| Project-sized | Several epics, roughly 20+ sessions | Shared contracts, epic path per epic, integrate. | Integrated product |

## Sizing judgment

- Scope decides units. If the work uses "and" to glue two independent outcomes
  together, it is two units, not one.
- Stakes decide ceremony. A small change to a load-bearing surface (dtype
  layout, allocator ABI, launch heuristics, the device engine stream) gets more
  planning than a large change to an isolated leaf.
- When in doubt between two lanes, take the heavier one and let the owner trim
  it. Under-planning a risky change is the expensive failure here.

## Lane routing

- Trivial: you already know the fix and it cannot break a contract. Edit, run
  the gate, done. Do not open a ticket.
- One-session: one feature or fix that fits one focused pass (roughly a few
  hundred changed lines, a handful of files). Write one ticket, run the loop
  once.
- Epic-sized: one user-visible or owner-visible capability that needs several
  passes. Write a spec and stories; repeat build per story; then integrate and
  retro.
- Project-sized: a set of epics toward one outcome. Define the shared contracts
  (dtype, device, ABI) first, then run the epic path per epic.

## Where tickets live

One folder per working session under `agents/memory/`. See
`references/ticket-schema.md` for the layout. A lane upgrade (a one-session
becoming epic-sized mid-flight) adds a story, it does not restart.

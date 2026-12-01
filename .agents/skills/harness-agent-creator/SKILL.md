---
name: harness-agent-creator
description: Create and maintain project-level subagents for Claude Code (.claude/agents/*.md), OpenCode (.opencode/agents/*.md), Codex (.codex/agents/*.toml) and GitHub (.github/agents/*.agent.md) from a single spec. Use when the user wants to create a new agent, add a subagent, scaffold an assistant for a harness, convert an agent to another harness, or asks about .claude/agents, .opencode/agents, .codex/agents, .github/agents, subagents, custom agents, or agent frontmatter/TOML. Also use when the user says create agent, new agent, agente, or subagente.
---

# Harness Agent Creator

One spec → four project agents. Fill the spec, verify against the official docs, then generate the native files under `.claude/agents/`, `.opencode/agents/`, `.codex/agents/` and `.github/agents/`.

## When to use

- New agent or subagent, or porting one across harnesses.
- Anything about `.claude/agents`, `.opencode/agents`, `.codex/agents`, `.github/agents` or agent frontmatter/TOML.

Not for a one-off prompt that doesn't need a file.

## Workflow

### 1. Discover

Check existing agents in the repo and `AGENTS.md` / `CLAUDE.md` if needed. Watch for name collisions.

### 2. Spec

Copy `references/spec-template.yaml` to `.agents/agent-specs/<name>.yaml` and fill it. Keep it minimal: `name`, `description`, `tools_needed`, `opencode_mode` and `body`. The body is the only place where the agent's rules live. Do not duplicate it into `purpose`, `examples` or `success_criteria`; that creates a second source of truth that drifts. Ask only for what is missing: trigger, scope and the checks that matter.

One spec per agent. These specs are the source of truth; all four files are generated from them.

### 3. Verify against official docs

Fetch the current docs for each harness you target. Don't rely on memory.

- Claude Code: `https://code.claude.com/docs/en/sub-agents`
- OpenCode: `https://opencode.ai/docs/agents`
- Codex: `https://developers.openai.com/codex/agent-configuration/subagents/`
- GitHub: `https://docs.github.com/en/copilot/reference/custom-agents-configuration`

Note what you checked. The docs change. If a field is marked as ignored for a scope, don't use it.

### 4. Propose

Show the filled spec as a short proposal and wait for approval: name, one-line purpose, triggers, scope, one example, files you will create, docs you checked.

Don't write files before approval.

### 5. Generate

Render the native files from the spec.

- Claude Code: `references/claude-code.md` (tools allowlist)
- OpenCode: `references/opencode.md` (V2 `permissions` list, `mode`)
- Codex: `references/codex.md` (TOML with `name`, `description`, `developer_instructions`)
- GitHub: `references/github.md` (tools allowlist, short `argument-hint`, `user-invocable`)

Keep `name` matching the filename. Generate every spec in one pass with `uv run --with pyyaml --with typer scripts/generate_agent.py --spec-dir .agents/agent-specs`. Use `--spec <file>` when iterating on a single agent.

If you created a new `agents/` directory, a restart may be needed for the watcher.

### 6. Validate

Run `scripts/validate_agent.py <path>` or the equivalent checks (`claude plugin validate .claude/agents`, `tomllib` for Codex). Fix and recheck before reporting. Then summarize what you created and how to verify it loads.

## References

| Need | File |
| --- | --- |
| Claude Code fields | `references/claude-code.md` |
| OpenCode fields | `references/opencode.md` |
| Codex fields | `references/codex.md` |
| GitHub fields | `references/github.md` |
| How the four map | `references/adapter-matrix.md` |
| Spec template | `references/spec-template.yaml` |

Only open what you need.

## Body: compact and enforceable

The `description` only triggers delegation. The `body` (or `developer_instructions`) is the system prompt that changes behavior. Length is not the goal: every line must change a decision the agent makes. Delete anything that merely sounds thorough.

Write the body in this order:

1. One sentence of identity and scope: exact job, paths in and out, what is read-only.
2. Four to seven hard rules: evidence before claims, source and official docs over memory, the defect classes that matter, and the stop conditions.
3. The output shape: what the report contains, with `file:line` citations.
4. A final line of hard prohibitions: no edits, no invented claims, no weakened tests, no scope creep.

Bad: a long essay that restates `AGENTS.md`, lists skills in a table, or explains generic advice such as "be thorough" or "memory lies, citations don't". Those lines consume context and are ignored.

Good: a short body that names the exact checks, the paths, the report format and the boundaries. A developer reading only the body should know how to do the job.

Rules:
- The `description` says when to delegate, in at most 25 words. The body says what to do.
- Never duplicate `AGENTS.md`, skill contents or code snippets into an agent. Point to the file or skill, then verify the API in source.
- Prefer one concrete rule over three motivational sentences. If a rule cannot be enforced by permissions or a check, say so plainly instead of pretending it is guaranteed.
- Keep each body unique. Do not copy boilerplate across agents, and do not mandate parallel subagents by default; use them only when the work is large.

## Notes

- One agent, one job. Split it if the scope creeps.
- Least privilege: reviewers are read-only; add `edit` or `shell` only when the job needs them, and use `ask` for commands with side effects.
- OpenCode agents use the native V2 `permissions` list. Do not emit deprecated V1 `permission`, `temperature` or `color`.
- Codex custom agents inherit parent permissions; the file cannot tighten them. Do not emit `sandbox_mode` as if it did.
- Use only fields that appear in the official docs.

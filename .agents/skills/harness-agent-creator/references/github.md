# GitHub Copilot

Docs checked 2026-11-30: https://docs.github.com/en/copilot/reference/custom-agents-configuration

Project agents live in `.github/agents/<name>.agent.md` (frontmatter plus body). The filename stem without `.agent` is the `name`. Only `description` is required; this skill always sets `name` for deduplication. The body is the prompt, limited to 30,000 characters.

```md
---
name: code-reviewer
description: Reviews changed files for correctness. Use after code changes.
argument-hint: A file or diff to review
tools: [read, search, web]
user-invocable: true
---

Review the changed files. Cite file:line for every finding. Do not edit.
```

`tools` is an allowlist: `read`, `search`, `edit`, `execute`, `web`, `agent` or `*`. Omit it to inherit every tool; an empty list disables them. Use `[read, search, web]` for read-only reviewers and add `edit`/`execute` only when the job needs them.

`argument-hint` is VS Code specific and ignored for Copilot in the cloud; keep it short. `infer` is retired, use `disable-model-invocation` and `user-invocable`. Other optional fields: `target`, `model`, `mcp-servers`, `metadata`, `handoffs`.

Agent files are picked up on the next assignment; no restart is needed. GitHub instantiates the agent from the latest commit on the target branch.

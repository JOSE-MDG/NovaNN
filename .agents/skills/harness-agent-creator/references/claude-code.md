# Claude Code

Docs checked 2026-11-30: https://code.claude.com/docs/en/sub-agents and https://code.claude.com/docs/en/best-practices

Project agents live in `.claude/agents/<name>.md` (frontmatter plus body). Only `name` and `description` are required. The body becomes the system prompt; the agent sees it plus basic environment details.

```md
---
name: code-reviewer
description: Reviews changed files for correctness. Use after code changes.
tools: Read, Grep, Glob
---

Review the changed files. Cite file:line for every finding. Do not edit.
```

Descriptions are loaded into every session and drive delegation. Keep them short and put the actual behavior in the body. `tools` is an allowlist; omitted means every subagent tool. `Bash(git status *)` style specifiers are accepted. `Task` remains an alias of `Agent` in agent definitions.

Other fields: `disallowedTools`, `model`, `permissionMode`, `maxTurns`, `effort`, `skills`, `mcpServers`, `hooks`, `memory`, `isolation: worktree`, `omitClaudeMd`. Full list in the official docs.

Hard enforcement belongs in deny rules or hooks, not in prompt text. A prompt rule can be ignored; a deny rule cannot. Custom subagents receive project instructions (`CLAUDE.md` or, when there is none, `AGENTS.md`); built-in Explore and Plan do not.

Changes in `.claude/agents/` are picked up live. A restart is needed only when the directory did not exist when the session started.

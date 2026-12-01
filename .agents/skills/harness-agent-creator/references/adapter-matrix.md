# How one spec maps to four harnesses

One spec per agent in `.agents/agent-specs/<name>.yaml`. The `body` is written once and rendered verbatim into all four files. Only frontmatter differs.

| Concept | Claude Code `.claude/agents/<name>.md` | OpenCode `.opencode/agents/<name>.md` | Codex `.codex/agents/<name>.toml` | GitHub `.github/agents/<name>.agent.md` |
| --- | --- | --- | --- | --- |
| Name | `name:` frontmatter | filename | `name =` | `name:` frontmatter (stem without `.agent`) |
| Trigger | `description:` | `description:` | `description =` | `description:` |
| Behavior | body | body | `developer_instructions = """..."""` | body |
| Scope | `tools:` allowlist | ordered V2 `permissions:` list plus `mode:` | parent permissions; reduce with `[features]` | `tools:` allowlist |
| Docs | https://code.claude.com/docs/en/sub-agents | https://opencode.ai/docs/agents | https://developers.openai.com/codex/agent-configuration/subagents | https://docs.github.com/en/copilot/reference/custom-agents-configuration |

Docs checked 2026-11-30. Fields ignored by a harness are not emitted. `sandbox_mode` in a Codex custom agent does not override parent config; V1 `permission` in OpenCode is deprecated; GitHub `argument-hint` is ignored in the cloud.

## Example spec

```yaml
name: code-reviewer
description: "Reviews changed files for correctness. Use after code changes."
tools_needed:
  claude: [Read, Grep, Glob]
  opencode_permissions:
    - {action: "*", resource: "*", effect: deny}
    - {action: read, resource: "*", effect: allow}
    - {action: glob, resource: "*", effect: allow}
    - {action: grep, resource: "*", effect: allow}
  github: [read, search, web]
opencode_mode: subagent
github_argument_hint: "A file or diff to review"
body: |
  Review recent changes under `src/`. Read the whole diff before judging.
  Verify signatures against source, cite file:line for every claim and
  report a merge verdict with a severity table. No edits, no speculation.
```

Rendered OpenCode frontmatter:

```md
---
description: "Reviews changed files for correctness. Use after code changes."
mode: subagent
permissions:
  - action: "*"
    resource: "*"
    effect: deny
  - action: "read"
    resource: "*"
    effect: allow
  - action: "glob"
    resource: "*"
    effect: allow
  - action: "grep"
    resource: "*"
    effect: allow
---
```

## Permissions map

| Intent | Claude Code | OpenCode | Codex | GitHub |
| --- | --- | --- | --- | --- |
| Read-only | `tools: Read, Grep, Glob` | deny all, then allow `read`, `glob`, `grep`, `webfetch`, `websearch` | parent permissions plus read-only instruction | `tools: [read, search, web]` |
| Read-write | add `Edit`, `Write` | allow `edit` | parent permissions | add `edit` |
| Commands | `Bash(...)` entries | allow `shell` with `ask` or a narrow resource | parent approval policy | add `execute` |
| Delegation | `Task` or `Agent` | allow `subagent` for a named agent | parent subagent settings | add `agent` |

OpenCode rules are ordered and the last match wins: put the deny-all rule first. Codex cannot tighten parent permissions from the agent file, so never promise read-only as an enforced guarantee there.

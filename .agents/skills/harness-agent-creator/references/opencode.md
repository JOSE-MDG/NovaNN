# OpenCode

Docs checked 2026-11-30: https://opencode.ai/docs/agents/ and https://opencode.ai/docs/migrate-v1/

Project agents: `.opencode/agents/<name>.md`. The filename is the agent ID. Frontmatter plus a Markdown body that becomes the system prompt.

```md
---
description: "Reviews changes for correctness. Use after code changes."
mode: subagent
permissions:
  - action: "*"
    resource: "*"
    effect: deny
  - action: read
    resource: "*"
    effect: allow
  - action: glob
    resource: "*"
    effect: allow
  - action: grep
    resource: "*"
    effect: allow
---

Review the current changes. Cite file:line for every finding.
```

V2 uses an ordered `permissions` list. Last matching rule wins, so broad rules go first and exceptions after. Actions include `shell`, `subagent`, `read`, `edit`, `glob`, `grep`, `external_directory`, `webfetch`, `websearch` and `skill`. V1 `bash` became `shell`; V1 `task` became `subagent`.

Legacy V1 fields (`permission`, `temperature`, `top_p`, `prompt`) are deprecated. V1 files are translated for compatibility, but `request.body` values such as `temperature` are no longer sent to the model. Do not emit them.

`mode` accepts `primary` (default), `subagent` and `all`. Subagents run in fresh child sessions. Parent permissions control which agents may be launched; the child's own permissions control what it can do. Project instructions (`AGENTS.md`) and skills still load for the agent; the body replaces only the provider base prompt.

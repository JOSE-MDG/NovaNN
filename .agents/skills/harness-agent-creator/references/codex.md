# Codex

Docs checked 2026-11-30: https://developers.openai.com/codex/agent-configuration/subagents/

Project agents: `.codex/agents/<name>.toml`, one file per agent. Required fields are `name`, `description` and `developer_instructions`. A file missing any of them is not loaded.

```toml
name = "reviewer"
description = "PR reviewer focused on correctness and missing tests."
developer_instructions = """
Review like an owner. Prioritize correctness and test gaps.
Cite file:line. Do not edit files.
"""
```

Custom agents inherit the parent's permissions, provider and MCP servers. A custom agent file cannot tighten them. Fields such as `sandbox_mode`, `approval_policy`, `model_provider` and `mcp_servers` placed in the file do not override parent configuration, so do not emit `sandbox_mode` here. To reduce capabilities use `[features]` keys such as `shell_tool = false`, `skills.config` or `skills.bundled.enabled = false`.

Optional model fields: `model`, `model_reasoning_effort`, `model_reasoning_summary`, `model_verbosity`. Project-wide subagent settings live in `.codex/config.toml` under `[agents]`.

Do not confuse `.codex/agents/*.toml` with `AGENTS.md`, which is project instruction discovery (nearest file wins, 32 KiB default cap).

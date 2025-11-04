# Agent Laboratory – Upgrade Log

This document summarizes the upgrades added to Agent Laboratory in this session. It focuses on model/runtime integrations (Claude Code CLI and Codex), safer routing, tools, and documentation.

## Highlights
- Forward‑compatible model routing (OpenAI/Anthropic/Google/DeepSeek) with safe fallbacks.
- Claude Code (CLI) integration with per‑phase sessions, Agent Skills, and auto `@skill` mapping.
- Codex integration via Python OpenAI Agents SDK:
  - Plain SDK runner with optional workspace tools (FS/search/shell/http).
  - MCP pattern runner that launches `npx codex mcp` and orchestrates Codex via SDK (mirrors OpenAI guide).
- OpenRouter bridge and YAML/config hardening.
- Documentation: new sections in README covering Claude/Codex, SDK, MCP, tools, and examples.

---

## Model Routing + Config
- inference.py
  - Accepts new model names (e.g., `gpt-5`, `claude-4.5-sonnet`) and routes appropriately.
  - Robust token/cost counters (unknown models default to $0 instead of error).
  - OpenRouter bridge: if `OPENROUTER_API_KEY` is set, sets `OPENAI_BASE_URL=https://openrouter.ai/api/v1`.
- ai_lab_repo.py
  - YAML keys: `anthropic-api-key`, `gemini-api-key`, `deepseek-api-key`, `codex-api-key`.
  - Auto-loads env and propagates to process for downstream libraries.
- experiment_configs
  - Added `experiment_configs/OPENROUTER_agentlab.yaml` demonstrating `openai/gpt-5-codex` + `anthropic/claude-sonnet-4.5` via OpenRouter.

## Claude Code (CLI)
- inference.py
  - Headless mode: `claude --print --output-format json` (returns `.result`).
  - Per‑phase sessions (resume + turn cap via `CLAUDE_MAX_TURNS`).
  - Full access by default (bypass permissions), overridable via env flags.
  - Auto‑mention `@skill` per phase; auto‑load `claude_agents.json` if present.
- claude_agents.json
  - Six Agent Lab roles mapped to Claude skills: `professor`, `postdoc`, `ml_engineer`, `sw_engineer`, `phd_student`, `reviewers`.
- README.md
  - “Claude CLI (Anthropic coding agent)” section with env toggles for skills, tools, MCP, sessions, and permissions.

## Codex – Python OpenAI Agents SDK
- scripts/codex_agents_runner.py (Plain SDK)
  - Reads `{ system, user, model, phase }` via stdin; prints JSON `{ type: "result", final }`.
  - Phase→agent mapping (mirrors Agent Lab roles) via `codex_agents.json`.
  - Tools (opt‑in, workspace‑scoped):
    - FS: `fs_read`, `list_files` (on by default; size/limit caps).
    - Search: `repo_search` (on by default; size/limit caps).
    - Shell: `local_shell` (off by default; opt‑in; timeout/cap).
    - HTTP: `http_get` (off by default; host allowlist / `CODEX_FULL_ACCESS`).
- scripts/codex_mcp_agent_runner.py (MCP pattern)
  - Launches `npx codex mcp` with `MCPServerStdio` and runs a single Agent with `mcp_servers=[...]`.
  - Instructions include Agent Lab fenced‑command protocol note and phase context.
  - Mirrors the “Use Codex with the Agents SDK” guide while keeping Agent Lab as the top‑level orchestrator.
- inference.py routing
  - `USE_CODEX_SDK=1` swaps Codex calls to the Python SDK runner.
  - `USE_CODEX_MCP=1` selects the MCP pattern runner.
  - Falls back to Codex CLI or OpenAI chat completions if SDK flags are unset.
- codex_agents.json
  - Six Agent Lab roles for phase‑aware instructions, analogous to Claude skills.
- README.md
  - “Codex Agents SDK (Python)” section explains plain SDK and MCP patterns, env toggles, tools, and usage.

## Codex – CLI (kept as fallback)
- inference.py (CLI path retained for compatibility)
  - Streams `codex exec --json`; per‑phase session caching (resume + cap).
  - Defaults: model `gpt‑5`, reasoning effort `high`, sandbox `danger‑full‑access` (overridable via env).

## Safety + Protocol Adherence
- Runners inject a line to “strictly follow Agent Lab fenced command protocol” so generated outputs parse cleanly.
- SDK tools default to safe workspace behaviors; “full access” is opt‑in via env flags.
- Phase‑scoped session hygiene to avoid runaway context.

## Files Added
- `claude_agents.json` — Agent Lab roles as Claude Agent Skills.
- `codex_agents.json` — Agent Lab roles for Codex SDK.
- `scripts/codex_agents_runner.py` — Python Agents SDK runner (tools).
- `scripts/codex_mcp_agent_runner.py` — Python MCP pattern runner (Codex CLI + SDK).
- `UPGRADE_LOG.md` — this document.

## Files Updated (selected)
- `inference.py` — routing, sessions, cost map, Claude/Codex/SDK/MCP integration.
- `ai_lab_repo.py` — YAML/env configuration for multiple providers.
- `experiment_configs/OPENROUTER_agentlab.yaml` — example config.
- `README.md` — new sections: Claude CLI, Codex SDK (Python), Codex MCP pattern; tool toggles; aggregators; examples.

## Removed / Deprecated
- Node Agents SDK path disabled in routing and removed from README. (Legacy Node runner file may be removed to avoid confusion.)

## Env Reference (abbrev.)
- Claude CLI: `USE_CLAUDE_CLI`, `CLAUDE_MODEL`, `CLAUDE_DANGEROUS`, `CLAUDE_MAX_TURNS`, `CLAUDE_AUTOMAP_SKILLS`, `CLAUDE_AGENTS_FILE/JSON`, `CLAUDE_MCP_CONFIG`
- Codex SDK (Python): `USE_CODEX_SDK=1`, `OPENAI_API_KEY`, `OPENAI_DEFAULT_MODEL`/`CODEX_MODEL`, `CODEX_SDK_MAX_TURNS`, `CODEX_AUTOMAP_AGENTS`, `CODEX_AGENTS_FILE/JSON`
- Codex SDK tools: `CODEX_TOOL_FS`, `CODEX_TOOL_SEARCH`, `CODEX_TOOL_SHELL`, `CODEX_TOOL_HTTP`, `CODEX_FULL_ACCESS`, `CODEX_HTTP_ALLOW`, caps (`CODEX_TOOL_MAX_*`)
- Codex MCP: `USE_CODEX_MCP=1` (requires `npx codex mcp`)
- OpenRouter: `OPENROUTER_API_KEY` (+ auto `OPENAI_BASE_URL`)

## Notes on Context
- Agent Lab preserves its design: top‑level orchestration, artifacts (plan/code/results/report), small sliding history, per‑phase resets.
- SDK runners run per step; if you want to persist SDK conversation state across steps, we can add `previous_response_id` persistence per phase.

---

## Next Steps (optional)
- Add structured outputs (zod/Pydantic schemas) to enforce fenced commands at the SDK layer.
- Extend MCP examples (multi‑agent handoffs) as sample scripts without changing Agent Lab orchestration.
- Per‑phase tool policies (e.g., enable shell only during “running experiments”).


#!/usr/bin/env python3
"""
Codex MCP Agent Runner (Python)

Launches Codex CLI as an MCP server (npx codex mcp) and orchestrates a single
Agent using the OpenAI Agents SDK. Reads JSON from stdin:
  { "system": str, "user": str, "phase": str, "model": str }
Prints a single JSON line:
  { "type": "result", "final": str }

Prereqs:
  - Python 3.10+
  - pip install --upgrade openai openai-agents python-dotenv
  - Codex CLI installed (npx codex works)
  - OPENAI_API_KEY set (dotenv supported)
"""
from __future__ import annotations

import os, sys, json, asyncio
from typing import Optional

# Avoid naming conflict with this repo's agents.py by removing CWD from sys.path
try:
    if '' in sys.path:
        sys.path.remove('')
    # Also remove repo root if present
    from pathlib import Path
    REPO_ROOT = str(Path(__file__).resolve().parents[1])
    if REPO_ROOT in sys.path:
        sys.path.remove(REPO_ROOT)
except Exception:
    pass

try:
    from dotenv import load_dotenv
except Exception:
    def load_dotenv(*args, **kwargs):
        return False

try:
    from agents import Agent, Runner, set_default_openai_api
    from agents.mcp import MCPServerStdio
except Exception as e:
    print(json.dumps({"type": "error", "message": f"Missing openai-agents. pip install openai-agents. Err: {e}"}))
    sys.exit(1)


def _read_stdin_json() -> dict:
    data = sys.stdin.read()
    try:
        return json.loads(data or '{}')
    except Exception:
        return {}


def _map_phase_to_prompt(phase: str) -> str:
    mp = {
        'literature review': 'You are a PhD student who conducts literature reviews and adds relevant papers to the review.',
        'plan formulation': 'You are a postdoc co-developing an innovative, scoped experimental plan grounded in literature.',
        'data preparation': 'You are a software engineer preparing datasets and glue code to support experiments.',
        'running experiments': 'You are an ML engineer producing simple, correct code to run experiments and print metrics.',
        'results interpretation': 'You are a postdoc interpreting results rigorously and suggesting next steps.',
        'report writing': 'You are a professor turning artifacts into a clear, rigorous report with accurate numbers.',
        'report refinement': 'You are a panel of three harsh but fair reviewers producing concise, structured feedback.',
    }
    return mp.get((phase or '').lower(), '')


async def main() -> None:
    load_dotenv(override=True)
    payload = _read_stdin_json()
    system = payload.get('system') or ''
    user = payload.get('user') or ''
    phase = payload.get('phase') or ''
    model = payload.get('model') or os.getenv('OPENAI_DEFAULT_MODEL') or os.getenv('CODEX_MODEL') or 'gpt-5'

    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        print(json.dumps({"type": "error", "message": "OPENAI_API_KEY not set"}))
        sys.exit(1)
    set_default_openai_api(api_key)

    # Build instructions with phase context and Agent Lab protocol note.
    phase_prompt = _map_phase_to_prompt(phase)
    instructions = "\n".join([
        phase_prompt,
        system or 'You are a helpful coding assistant.',
        'When the caller expects a specific fenced command protocol (e.g., ```PLAN, ```DIALOGUE, ```python), produce outputs that strictly follow that protocol.',
        'When creating or editing files, always call Codex MCP with {"approval-policy":"never","sandbox":"workspace-write"}.',
    ]).strip()

    # Start Codex CLI as MCP server (long timeout to keep session alive during the run)
    async with MCPServerStdio(
        name="Codex CLI",
        params={"command": "npx", "args": ["-y", "codex", "mcp"]},
        client_session_timeout_seconds=360000,
    ) as codex_mcp_server:
        agent = Agent(
            name="AgentLab-Codex-MCP",
            instructions=instructions,
            model=model,
            mcp_servers=[codex_mcp_server],
        )
        try:
            result = await Runner.run(agent, user)
            print(json.dumps({"type": "result", "final": result.final_output or ''}))
        except Exception as e:
            print(json.dumps({"type": "error", "message": str(e)}))
            sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())

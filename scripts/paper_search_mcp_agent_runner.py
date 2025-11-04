#!/usr/bin/env python3
"""
Paper Search MCP Agent Runner (Python, OpenAI Agents SDK)

Launches the Smithery-hosted Paper Search MCP server and orchestrates a single
Agent to perform a literature fetch for a given query. Prints one JSON line:
  { "type": "result", "final": "..." }

Input (stdin JSON):
  { "system": str, "user": str, "query": str, "model": str }

Prereqs:
  - pip install --upgrade openai openai-agents python-dotenv
  - OPENAI_API_KEY set (for the Agent orchestrator)
  - SMITHERY_KEY set (or pass --key in env var) OR use the baked mcp config via Claude CLI

Note: This runner launches MCP directly via subprocess; it does not read the
JSON file in mcp/. For Claude CLI workflows, prefer passing:
  CLAUDE_MCP_CONFIG=mcp/paper_search_mcp_openai.json
and run the Agent Lab normally.
"""
from __future__ import annotations

import os, sys, json, asyncio
from typing import Optional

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


def _build_instructions(phase_hint: str, system: str) -> str:
    note = (
        "Use available MCP tools from the Paper Search server to: "
        "(1) find recent and relevant papers across arXiv/PubMed/Scholar-like sources, "
        "(2) include identifiers (arXiv IDs, DOIs, or PMIDs) and brief summaries, "
        "(3) output concise, implementation-friendly findings."
    )
    return "\n".join([system or "You are a helpful research assistant.", note]).strip()


async def main() -> None:
    load_dotenv(override=True)
    payload = _read_stdin_json()
    system = payload.get('system') or ''
    user = payload.get('user') or ''
    query = payload.get('query') or user or ''
    model = payload.get('model') or os.getenv('OPENAI_DEFAULT_MODEL') or 'gpt-5'

    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        print(json.dumps({"type": "error", "message": "OPENAI_API_KEY not set"}))
        sys.exit(1)
    set_default_openai_api(api_key)

    smithery_key = os.getenv('SMITHERY_KEY') or os.getenv('PAPER_SEARCH_MCP_KEY')
    args = [
        "-y",
        "@smithery/cli@latest",
        "run",
        "@adamamer20/paper-search-mcp-openai",
    ]
    if smithery_key:
        args += ["--key", smithery_key]

    instructions = _build_instructions('', system)

    async with MCPServerStdio(
        name="Paper Search MCP",
        params={"command": "npx", "args": args},
        client_session_timeout_seconds=360000,
    ) as paper_mcp_server:
        agent = Agent(
            name="AgentLab-Paper-Search",
            instructions=instructions,
            model=model,
            mcp_servers=[paper_mcp_server],
        )
        try:
            result = await Runner.run(agent, query)
            print(json.dumps({"type": "result", "final": result.final_output or ''}))
        except Exception as e:
            print(json.dumps({"type": "error", "message": str(e)}))
            sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())


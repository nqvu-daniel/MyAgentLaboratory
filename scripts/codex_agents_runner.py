#!/usr/bin/env python3
"""
Python runner for OpenAI Agents SDK (openai-agents) to mirror the Node runner.
Reads JSON from stdin: { system, user, model, phase } and prints a single JSON
line: { "type": "result", "final": "..." }.

Prereqs:
  pip install --upgrade openai openai-agents pydantic

Env:
  OPENAI_API_KEY                required
  OPENAI_DEFAULT_MODEL / CODEX_MODEL  (e.g., gpt-5-codex)
  CODEX_SDK_MAX_TURNS          int (default 8)
  CODEX_AGENTS_FILE / CODEX_AGENTS_JSON  skills JSON
  CODEX_AUTOMAP_AGENTS         1/0 (default 1)

Tools (opt-in):
  CODEX_FULL_ACCESS            1 enables shell+http by default
  CODEX_TOOL_FS                1/0 (default 1)
  CODEX_TOOL_SEARCH            1/0 (default 1)
  CODEX_TOOL_SHELL             1/0 (default 0 unless FULL)
  CODEX_TOOL_HTTP              1/0 (default 0 unless FULL)
  CODEX_HTTP_ALLOW             comma-separated host allowlist ("*" for all)
  CODEX_TOOL_MAX_FILE_BYTES    default 1048576
  CODEX_TOOL_MAX_FILES         default 200
  CODEX_TOOL_MAX_RESULTS       default 200
  CODEX_TOOL_SHELL_TIMEOUT     ms (default 20000)
"""
from __future__ import annotations

import os, sys, json, asyncio, time, re
from typing import Annotated, Optional, List
from pathlib import Path
from pydantic import BaseModel, Field

# Avoid naming conflict with this repo's agents.py by removing CWD from sys.path
try:
    if '' in sys.path:
        sys.path.remove('')
    # Also remove repo root if present
    REPO_ROOT = str(Path(__file__).resolve().parents[1])
    if REPO_ROOT in sys.path:
        sys.path.remove(REPO_ROOT)
except Exception:
    pass

try:
    from agents import Agent, Runner, function_tool
except Exception as e:
    print(json.dumps({"type": "error", "message": f"Missing openai-agents. pip install openai-agents. Err: {e}"}))
    sys.exit(1)

WORKDIR = Path(os.getcwd())

def _read_stdin_json() -> dict:
    data = sys.stdin.read()
    try:
        return json.loads(data or '{}')
    except Exception:
        return {}

def _in_workspace(p: Path) -> bool:
    try:
        return str(p.resolve()).startswith(str(WORKDIR.resolve()))
    except Exception:
        return False

def _list_files_recursive(root: Path, out: List[Path], limit: int):
    if len(out) >= limit:
        return
    try:
        for entry in root.iterdir():
            if len(out) >= limit:
                break
            if entry.name in {'.git', 'venv', 'node_modules'}:
                continue
            if entry.is_dir():
                _list_files_recursive(entry, out, limit)
            elif entry.is_file():
                out.append(entry)
    except Exception:
        return

# ------------------ Tools ------------------
class ReadParams(BaseModel):
    path: str
    maxBytes: Optional[int] = None

class ListParams(BaseModel):
    dir: Optional[str] = '.'
    limit: Optional[int] = None

class SearchParams(BaseModel):
    query: str
    maxFiles: Optional[int] = None
    maxResults: Optional[int] = None

class ShellParams(BaseModel):
    command: str

class HttpParams(BaseModel):
    url: str

def build_tools():
    tools = []
    FULL = str(os.getenv('CODEX_FULL_ACCESS', '0')).lower() in {'1', 'true'}
    enable_fs = str(os.getenv('CODEX_TOOL_FS', '1')).lower() in {'1', 'true'}
    enable_search = str(os.getenv('CODEX_TOOL_SEARCH', '1')).lower() in {'1', 'true'}
    enable_shell = FULL or (str(os.getenv('CODEX_TOOL_SHELL', '0')).lower() in {'1', 'true'})
    enable_http = FULL or (str(os.getenv('CODEX_TOOL_HTTP', '0')).lower() in {'1', 'true'})

    MAX_FILE_BYTES = int(os.getenv('CODEX_TOOL_MAX_FILE_BYTES', '1048576'))
    MAX_FILES = int(os.getenv('CODEX_TOOL_MAX_FILES', '200'))
    MAX_RESULTS = int(os.getenv('CODEX_TOOL_MAX_RESULTS', '200'))
    SHELL_TIMEOUT = int(os.getenv('CODEX_TOOL_SHELL_TIMEOUT', '20000'))
    HTTP_ALLOWED = [h.strip() for h in os.getenv('CODEX_HTTP_ALLOW', '').split(',') if h.strip()]
    if FULL and not HTTP_ALLOWED:
        HTTP_ALLOWED = ['*']

    if enable_fs:
        @function_tool
        def fs_read(params: ReadParams) -> str:
            """Read a UTF‑8 text file from the workspace (size-limited)."""
            p = (WORKDIR / params.path)
            if not _in_workspace(p):
                return 'Path escapes workspace'
            try:
                size = p.stat().st_size
                cap = min(params.maxBytes or MAX_FILE_BYTES, MAX_FILE_BYTES)
                if size > cap:
                    with open(p, 'rb') as f:
                        data = f.read(cap)
                    return f"[[TRUNCATED to {cap} bytes]]\n" + data.decode('utf-8', errors='ignore')
                return p.read_text(encoding='utf-8', errors='ignore')
            except Exception as e:
                return f'fs_read error: {e}'

        @function_tool
        def list_files(params: ListParams) -> str:
            """List files under a directory (recursively, size-limited)."""
            d = (WORKDIR / (params.dir or '.'))
            if not _in_workspace(d):
                return 'Path escapes workspace'
            out: List[Path] = []
            _list_files_recursive(d, out, min(params.limit or MAX_FILES, MAX_FILES))
            rels = [str(p.relative_to(WORKDIR)) for p in out]
            return '\n'.join(rels)

        tools.extend([fs_read, list_files])

    if enable_search:
        @function_tool
        def repo_search(params: SearchParams) -> str:
            """Search for a string across workspace text files. Returns file:line:snippet."""
            files: List[Path] = []
            _list_files_recursive(WORKDIR, files, min(params.maxFiles or MAX_FILES, MAX_FILES))
            out = []
            q = params.query
            for f in files:
                if len(out) >= (params.maxResults or MAX_RESULTS):
                    break
                try:
                    if f.stat().st_size > MAX_FILE_BYTES:
                        continue
                    text = f.read_text(encoding='utf-8', errors='ignore')
                except Exception:
                    continue
                for i, line in enumerate(text.splitlines()):
                    if len(out) >= (params.maxResults or MAX_RESULTS):
                        break
                    if q in line:
                        out.append(f"{f.relative_to(WORKDIR)}:{i+1}: {line[:300]}")
            return '\n'.join(out)

        tools.append(repo_search)

    if enable_shell:
        @function_tool
        def local_shell(params: ShellParams) -> str:
            """Execute a local shell command in the workspace (time-limited)."""
            import subprocess
            try:
                res = subprocess.run(params.command, shell=True, cwd=str(WORKDIR), capture_output=True, text=True, timeout=SHELL_TIMEOUT)
                out = (res.stdout or '') + (f"\n[stderr]\n{res.stderr}" if res.stderr else '')
                return out[:10000]
            except Exception as e:
                return f'shell error: {e}'

        tools.append(local_shell)

    if enable_http:
        @function_tool
        def http_get(params: HttpParams) -> str:
            """Fetch a URL over HTTP GET (host allowlist only)."""
            import urllib.request
            try:
                u = urllib.request.urlopen(params.url, timeout=15)
                host = re.sub(r'^https?://', '', params.url).split('/')[0]
                if HTTP_ALLOWED and ('*' not in HTTP_ALLOWED) and (host not in HTTP_ALLOWED):
                    return 'Host not allowed'
                data = u.read(20000)
                return data.decode('utf-8', errors='ignore')
            except Exception as e:
                return f'HTTP error: {e}'

        tools.append(http_get)

    return tools

def _load_agents_config() -> Optional[dict]:
    agents = os.getenv('CODEX_AGENTS_JSON')
    if agents:
        try:
            return json.loads(agents)
        except Exception:
            pass
    f = os.getenv('CODEX_AGENTS_FILE')
    if f and Path(f).exists():
        try:
            return json.loads(Path(f).read_text(encoding='utf-8'))
        except Exception:
            pass
    if Path('codex_agents.json').exists():
        try:
            return json.loads(Path('codex_agents.json').read_text(encoding='utf-8'))
        except Exception:
            pass
    return None

def _map_phase_to_agent(phase: str) -> str:
    mp = {
        'literature review': 'phd_student',
        'plan formulation': 'postdoc',
        'data preparation': 'sw_engineer',
        'running experiments': 'ml_engineer',
        'results interpretation': 'postdoc',
        'report writing': 'professor',
        'report refinement': 'reviewers',
        'paper refinement': 'reviewers',
    }
    return mp.get((phase or '').lower(), '')

async def main():
    payload = _read_stdin_json()
    system = payload.get('system') or os.getenv('CODEX_SDK_SYSTEM') or ''
    user = payload.get('user') or os.getenv('CODEX_SDK_USER') or ''
    phase = payload.get('phase') or os.getenv('CODEX_SDK_PHASE') or ''
    model = payload.get('model') or os.getenv('OPENAI_DEFAULT_MODEL') or os.getenv('CODEX_MODEL') or 'gpt-5-codex'

    os.environ['OPENAI_DEFAULT_MODEL'] = model
    max_turns = int(os.getenv('CODEX_SDK_MAX_TURNS', '8'))

    agents_config = _load_agents_config()
    automap = str(os.getenv('CODEX_AUTOMAP_AGENTS', '1')).lower() in {'1', 'true'}
    chosen_prompt = ''
    if automap and agents_config:
        key = _map_phase_to_agent(phase)
        if key and key in agents_config:
            chosen_prompt = agents_config[key].get('prompt', '')

    instructions = '\n'.join([p for p in [
        chosen_prompt,
        system or 'You are a helpful coding assistant.',
        'When the caller expects a specific fenced command protocol (e.g., ```PLAN, ```DIALOGUE, ```python), produce outputs that strictly follow that protocol.',
    ] if p])

    tools = build_tools()

    agent = Agent(
        name='AgentLab-Codex',
        instructions=instructions,
        tools=tools,
    )

    try:
        result = await Runner.run(agent, input=user, max_turns=max_turns)
        out = {'type': 'result', 'final': result.final_output or ''}
        print(json.dumps(out))
    except Exception as e:
        print(json.dumps({'type': 'error', 'message': str(e)}))
        sys.exit(1)

if __name__ == '__main__':
    asyncio.run(main())

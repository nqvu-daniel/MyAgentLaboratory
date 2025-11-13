import openai
import subprocess, shutil, hashlib
import time, tiktoken
from openai import OpenAI
import os, anthropic, json
import google.generativeai as genai

TOKENS_IN = dict()
TOKENS_OUT = dict()
CODEX_SESSION_STATE = dict()   # session_key -> { 'thread_id': str, 'turns': int }
CLAUDE_SESSION_STATE = dict()  # session_key -> { 'session_id': str, 'turns': int }

encoding = tiktoken.get_encoding("cl100k_base")

def _maybe_configure_openrouter_env():
    try:
        if os.getenv('OPENROUTER_API_KEY') and not os.getenv('OPENAI_BASE_URL'):
            os.environ['OPENAI_BASE_URL'] = 'https://openrouter.ai/api/v1'
            # Only set OPENAI_API_KEY from OPENROUTER_API_KEY if none present
            if not os.getenv('OPENAI_API_KEY'):
                os.environ['OPENAI_API_KEY'] = os.getenv('OPENROUTER_API_KEY')
    except Exception:
        pass

def _normalize_alias(model_str: str) -> str:
    """Map friendly aliases to concrete provider model IDs when possible.
    Currently supports Codex shortcuts.
    """
    if not model_str:
        return model_str
    m = model_str.strip().lower()
    # OpenAI Codex aliases
    if m in {"codex", "gpt-5-codex", "openai-codex"}:
        base = os.getenv('OPENAI_BASE_URL', '')
        if 'openrouter.ai' in base:
            return 'openai/gpt-5-codex'
        return 'gpt-4o'  # safe fallback if direct OpenAI endpoint lacks codex
    return model_str

def curr_cost_est():
    costmap_in = {
        "gpt-4o": 2.50 / 1000000,
        "gpt-4o-mini": 0.150 / 1000000,
        "o1-preview": 15.00 / 1000000,
        "o1-mini": 3.00 / 1000000,
        "claude-3.5-sonnet": 3.00 / 1000000,
        "deepseek-chat": 1.00 / 1000000,
        "o1": 15.00 / 1000000,
        "o3-mini": 1.10 / 1000000,
    }
    costmap_out = {
        "gpt-4o": 10.00/ 1000000,
        "gpt-4o-mini": 0.6 / 1000000,
        "o1-preview": 60.00 / 1000000,
        "o1-mini": 12.00 / 1000000,
        "claude-3.5-sonnet": 12.00 / 1000000,
        "deepseek-chat": 5.00 / 1000000,
        "o1": 60.00 / 1000000,
        "o3-mini": 4.40 / 1000000,
    }
    return sum([costmap_in.get(_, 0.0)*TOKENS_IN[_] for _ in TOKENS_IN]) + \
           sum([costmap_out.get(_, 0.0)*TOKENS_OUT[_] for _ in TOKENS_OUT])

def query_model(model_str, prompt, system_prompt, openai_api_key=None, gemini_api_key=None,  anthropic_api_key=None, tries=5, timeout=5.0, temp=None, print_cost=True, version="1.5"):
    _maybe_configure_openrouter_env()
    preloaded_openai = os.getenv('OPENAI_API_KEY')
    preloaded_anthropic = os.getenv('ANTHROPIC_API_KEY')
    preloaded_gemini = os.getenv('GEMINI_API_KEY')
    if openai_api_key is None and preloaded_openai is not None:
        openai_api_key = preloaded_openai
    if anthropic_api_key is None and preloaded_anthropic is not None:
        anthropic_api_key = preloaded_anthropic
    if gemini_api_key is None and preloaded_gemini is not None:
        gemini_api_key = preloaded_gemini

    # Check if using CLI-based backends that don't require API keys
    model_lower = (model_str or "").lower()
    is_cli_backend = (
        model_str in ("claude", "claude-cli", "anthropic-cli") or
        os.getenv('USE_CLAUDE_CLI') or
        os.getenv('USE_CODEX_CLI') or
        os.getenv('USE_CODEX_SDK') or
        ('codex' in model_lower and (os.getenv('CODEX_API_KEY') or os.getenv('USE_CODEX_CLI')))
    )

    # Only require API keys if not using CLI backends
    if (not is_cli_backend and
        openai_api_key is None and anthropic_api_key is None and gemini_api_key is None
        and not os.getenv('DEEPSEEK_API_KEY')):
        raise Exception("No API key provided in query_model function")
    if openai_api_key is not None:
        openai.api_key = openai_api_key
        os.environ["OPENAI_API_KEY"] = openai_api_key
    if anthropic_api_key is not None:
        os.environ["ANTHROPIC_API_KEY"] = anthropic_api_key
    if gemini_api_key is not None:
        os.environ["GEMINI_API_KEY"] = gemini_api_key

    def _extract_phase_from_user_prompt(user_prompt: str) -> str:
        try:
            # Look for patterns like "Phase: X" up to comma or end of line
            import re
            m = re.search(r"Phase:\s*([^,\n]+)", user_prompt)
            return m.group(1).strip() if m else ""
        except Exception:
            return ""

    def _codex_session_key(model_name: str, system_prompt: str, phase: str) -> str:
        try:
            h = hashlib.sha1(system_prompt.encode('utf-8')).hexdigest()[:10]
        except Exception:
            h = 'nohash'
        phase_tag = (phase or "").replace("|", ":")
        return f"{model_name}|{h}|{phase_tag}"

    def _query_via_codex_cli(model_name: str, system_prompt: str, user_prompt: str) -> str:
        # Requires `codex` binary. Prefer CODEX_API_KEY if set; otherwise, relies on logged-in session.
        if shutil.which('codex') is None:
            raise RuntimeError("codex CLI not found. Install with `npm i -g @openai/codex` or `brew install --cask codex`.")
        # Build exec command; use JSON streaming to extract the last agent_message.
        cmd = ['codex', 'exec', '--json', '--skip-git-repo-check']
        # Choose model for Codex CLI. Default to GPT‑5 unless explicitly overridden.
        codex_model = os.getenv('CODEX_MODEL') or (model_name if model_name and 'codex' not in (model_name or '').lower() else 'gpt-5')
        cmd += ['--model', codex_model]
        # Keep it read-only by default. Allow callers to override via env if needed.
        sandbox = os.getenv('CODEX_SANDBOX', 'danger-full-access')
        cmd += ['--sandbox', sandbox]
        # Optional config knobs via env → --config key=value pairs
        cfg_effort = os.getenv('CODEX_REASONING_EFFORT') or 'high'  # minimal|low|medium|high
        if cfg_effort:
            cmd += ['--config', f'model_reasoning_effort={cfg_effort}']
        cfg_summary = os.getenv('CODEX_REASONING_SUMMARY')  # none|concise|detailed|auto
        if cfg_summary:
            cmd += ['--config', f'model_reasoning_summary={cfg_summary}']
        cfg_max_out = os.getenv('CODEX_MAX_OUTPUT_TOKENS')
        if cfg_max_out:
            cmd += ['--config', f'model_max_output_tokens={cfg_max_out}']
        cfg_hide_reason = os.getenv('CODEX_HIDE_AGENT_REASONING')
        if cfg_hide_reason in ('1','true','True'):
            cmd += ['--config', 'hide_agent_reasoning=true']
        # Compose prompt with system and user content.
        combined = f"System:\n{system_prompt}\n\nUser:\n{user_prompt}"
        # Resume previous session if available and not explicitly reset
        phase = _extract_phase_from_user_prompt(user_prompt)
        session_key = _codex_session_key(model_name, system_prompt, phase)
        reset = os.getenv('CODEX_RESET_SESSION', '0') in ('1', 'true', 'True')
        disable_resume = os.getenv('CODEX_DISABLE_RESUME', '0') in ('1','true','True')
        max_turns = int(os.getenv('CODEX_MAX_TURNS', '15'))

        sess_state = CODEX_SESSION_STATE.get(session_key)
        sess_id = sess_state.get('thread_id') if isinstance(sess_state, dict) else None
        turns = sess_state.get('turns', 0) if isinstance(sess_state, dict) else 0

        if (not reset) and (not disable_resume) and sess_id and (turns < max_turns):
            cmd += ['resume', sess_id, combined]
        else:
            cmd.append(combined)

        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        last_agent_msg = None
        found_thread_id = None
        # Parse JSONL stream, fall back to last stdout line if parsing fails
        try:
            for line in proc.stdout:
                line = line.strip()
                if not line:
                    continue
                if line.startswith('{') and '"type"' in line:
                    try:
                        obj = json.loads(line)
                        if obj.get('type') == 'thread.started' and obj.get('thread_id'):
                            found_thread_id = obj.get('thread_id')
                        if obj.get('type') == 'item.completed' and obj.get('item', {}).get('type') == 'agent_message':
                            last_agent_msg = obj['item'].get('text')
                    except Exception:
                        # ignore JSON parse errors, continue
                        pass
            proc.wait(timeout=120)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        # Cache session id and increment turns for continuity
        if found_thread_id:
            prev_turns = CODEX_SESSION_STATE.get(session_key, {}).get('turns', 0)
            CODEX_SESSION_STATE[session_key] = {
                'thread_id': found_thread_id,
                'turns': prev_turns + 1
            }
        if last_agent_msg:
            return last_agent_msg
        # Fallback: gather remaining stderr/stdout
        out, err = proc.communicate(timeout=5)
        if out and out.strip():
            return out.strip()
        if err and err.strip():
            return err.strip()
        return ""

    def _query_via_codex_sdk(model_name: str, system_prompt: str, user_prompt: str) -> str:
        env = os.environ.copy()
        if model_name:
            env['OPENAI_DEFAULT_MODEL'] = model_name
        phase = _extract_phase_from_user_prompt(user_prompt)
        payload = json.dumps({
            'system': system_prompt,
            'user': user_prompt,
            'model': env.get('OPENAI_DEFAULT_MODEL', 'gpt-5-codex'),
            'phase': phase,
        })
        # If explicitly using MCP pattern, run the Codex MCP agent runner
        if os.getenv('USE_CODEX_MCP') in ('1','true','True'):
            runner = 'scripts/codex_mcp_agent_runner.py'
            if not os.path.exists(runner):
                raise RuntimeError("codex_mcp_agent_runner.py not found. Ensure scripts/codex_mcp_agent_runner.py exists and dependencies installed.")
            proc = subprocess.Popen(['python', runner], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
            out, err = proc.communicate(payload, timeout=3600)
            if proc.returncode != 0:
                raise RuntimeError(f"Codex MCP runner error: {err or out}")
            try:
                obj = json.loads(out.strip().splitlines()[-1])
                if obj.get('type') == 'result':
                    return obj.get('final') or ''
            except Exception:
                pass
            return out.strip()
        # Python Agents SDK runner (Node path removed by request)
        runner = 'scripts/codex_agents_runner.py'
        if not os.path.exists(runner):
            raise RuntimeError("codex_agents_runner.py not found. Ensure scripts/codex_agents_runner.py exists and dependencies installed.")
        proc = subprocess.Popen(['python', runner], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
        out, err = proc.communicate(payload, timeout=240)
        if proc.returncode != 0:
            raise RuntimeError(f"Codex SDK runner error: {err or out}")
        try:
            obj = json.loads(out.strip().splitlines()[-1])
            if obj.get('type') == 'result':
                return obj.get('final') or ''
        except Exception:
            pass
        return out.strip()


    def _claude_session_key(model_name: str, system_prompt: str, phase: str) -> str:
        try:
            h = hashlib.sha1(system_prompt.encode('utf-8')).hexdigest()[:10]
        except Exception:
            h = 'nohash'
        phase_tag = (phase or "").replace("|", ":")
        return f"{model_name}|{h}|{phase_tag}"

    def _query_via_claude_cli(model_name: str, system_prompt: str, user_prompt: str) -> str:
        if shutil.which('claude') is None:
            raise RuntimeError("claude CLI not found. Install via the official installer or package manager.")
        def _map_phase_to_skill(phase: str) -> str:
            if not phase:
                return ""
            p = phase.strip().lower()
            mapping = {
                "literature review": "phd_student",
                "plan formulation": "postdoc",
                "data preparation": "sw_engineer",
                "running experiments": "ml_engineer",
                "results interpretation": "postdoc",
                "report writing": "professor",
                "report refinement": "reviewers",
                "paper refinement": "reviewers",
            }
            return mapping.get(p, "")
        # Build command: non-interactive JSON output, with system prompt
        cmd = ['claude', '--print']
        if os.getenv('CLAUDE_STREAM_JSON') in ('1','true','True'):
            cmd += ['--output-format', 'stream-json']
        else:
            cmd += ['--output-format', 'json']
        # Full access by default (override with CLAUDE_PERMISSIONS or CLAUDE_DANGEROUS=0)
        dangerous = os.getenv('CLAUDE_DANGEROUS', '1')
        if dangerous in ('1','true','True'):
            cmd += ['--dangerously-skip-permissions']
            cmd += ['--permission-mode', 'bypassPermissions']
        # Model selection: allow alias 'sonnet' by default unless overridden
        claude_model = os.getenv('CLAUDE_MODEL') or model_name or 'sonnet'
        cmd += ['--model', claude_model]
        # System prompt
        if system_prompt:
            cmd += ['--system-prompt', system_prompt]

        # Optional Agent Skills and tool controls
        agents_json = os.getenv('CLAUDE_AGENTS_JSON')
        agents_file = os.getenv('CLAUDE_AGENTS_FILE')
        if not agents_json and agents_file and os.path.exists(agents_file):
            try:
                agents_json = open(agents_file, 'r', encoding='utf-8').read()
            except Exception:
                pass
        # Auto-load local claude_agents.json if present and nothing specified
        if not agents_json and not agents_file and os.path.exists('claude_agents.json'):
            try:
                agents_json = open('claude_agents.json', 'r', encoding='utf-8').read()
            except Exception:
                pass
        if agents_json:
            cmd += ['--agents', agents_json]

        tools = os.getenv('CLAUDE_TOOLS')  # e.g., "default" or comma-separated names
        if tools is not None:
            cmd += ['--tools', tools]
        allowed_tools = os.getenv('CLAUDE_ALLOWED_TOOLS')
        if allowed_tools:
            cmd += ['--allowed-tools', allowed_tools]
        disallowed_tools = os.getenv('CLAUDE_DISALLOWED_TOOLS')
        if disallowed_tools:
            cmd += ['--disallowed-tools', disallowed_tools]

        # MCP servers configuration (file paths or JSON strings, space-separated)
        mcp_cfg = os.getenv('CLAUDE_MCP_CONFIG')
        if mcp_cfg:
            for cfg in mcp_cfg.split():
                cmd += ['--mcp-config', cfg]

        # Optional settings JSON/file
        settings = os.getenv('CLAUDE_SETTINGS')
        if settings:
            cmd += ['--settings', settings]

        # Permission mode control
        perm_mode = os.getenv('CLAUDE_PERMISSION_MODE')  # default|plan|acceptEdits|bypassPermissions
        if perm_mode:
            cmd += ['--permission-mode', perm_mode]

        # Resume support
        phase = _extract_phase_from_user_prompt(user_prompt)
        session_key = _claude_session_key(claude_model, system_prompt, phase)
        reset = os.getenv('CLAUDE_RESET_SESSION', '0') in ('1','true','True')
        disable_resume = os.getenv('CLAUDE_DISABLE_RESUME', '0') in ('1','true','True')
        max_turns = int(os.getenv('CLAUDE_MAX_TURNS', '15'))
        # Allow overriding with explicit session id
        explicit_session = os.getenv('CLAUDE_SESSION_ID')
        sess_state = CLAUDE_SESSION_STATE.get(session_key)
        sess_id = sess_state.get('session_id') if isinstance(sess_state, dict) else None
        turns = sess_state.get('turns', 0) if isinstance(sess_state, dict) else 0
        if explicit_session and (not reset):
            # honor explicit session id; optionally fork
            cmd += ['--resume', explicit_session]
            if os.getenv('CLAUDE_FORK_SESSION') in ('1','true','True'):
                cmd += ['--fork-session']
        elif (not reset) and (not disable_resume) and sess_id and (turns < max_turns):
            cmd += ['--resume', sess_id]
            if os.getenv('CLAUDE_FORK_SESSION') in ('1','true','True'):
                cmd += ['--fork-session']

        # Append the user prompt last
        # Optional auto-mention of a Claude Agent Skill based on Phase
        try:
            automap = os.getenv('CLAUDE_AUTOMAP_SKILLS', '1') in ('1','true','True')
            phase = _extract_phase_from_user_prompt(user_prompt)
            skill = _map_phase_to_skill(phase)
            if automap and skill and (f"@{skill}" not in user_prompt):
                user_prompt = f"@{skill}\n" + user_prompt
        except Exception:
            pass
        cmd.append(user_prompt)

        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        out, err = proc.communicate(timeout=240)
        text = out.strip() if out and out.strip() else (err.strip() if err and err.strip() else '')
        # Expect a single JSON object with fields including result and session_id
        try:
            obj = json.loads(text)
            if obj.get('type') == 'result':
                if obj.get('session_id'):
                    CLAUDE_SESSION_STATE[session_key] = {
                        'session_id': obj.get('session_id'),
                        'turns': (turns + 1)
                    }
                # Update token counters approximately
                try:
                    usage = obj.get('usage', {}) or {}
                    in_tokens = int(usage.get('input_tokens') or 0)
                    out_tokens = int(usage.get('output_tokens') or 0)
                    model_key = f"{claude_model}"
                    if model_key not in TOKENS_IN:
                        TOKENS_IN[model_key] = 0
                        TOKENS_OUT[model_key] = 0
                    TOKENS_IN[model_key] += in_tokens
                    TOKENS_OUT[model_key] += out_tokens
                except Exception:
                    pass
                return obj.get('result') or ''
        except Exception:
            pass
        return text
    # Normalize possible aliases (e.g., "gpt-5-codex")
    model_str = _normalize_alias(model_str)
    for _ in range(tries):
        try:
            used_cli = False
            if model_str == "gpt-4o-mini" or model_str == "gpt4omini" or model_str == "gpt-4omini" or model_str == "gpt4o-mini":
                model_str = "gpt-4o-mini"
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt}]
                if version == "0.28":
                    if temp is None:
                        completion = openai.ChatCompletion.create(
                            model=f"{model_str}",  # engine = "deployment_name".
                            messages=messages
                        )
                    else:
                        completion = openai.ChatCompletion.create(
                            model=f"{model_str}",  # engine = "deployment_name".
                            messages=messages, temperature=temp
                        )
                else:
                    client = OpenAI()
                    if temp is None:
                        completion = client.chat.completions.create(
                            model="gpt-4o-mini-2024-07-18", messages=messages, )
                    else:
                        completion = client.chat.completions.create(
                            model="gpt-4o-mini-2024-07-18", messages=messages, temperature=temp)
                answer = completion.choices[0].message.content

            elif model_str == "gemini-2.0-pro":
                genai.configure(api_key=gemini_api_key)
                model = genai.GenerativeModel(model_name="gemini-2.0-pro-exp-02-05", system_instruction=system_prompt)
                answer = model.generate_content(prompt).text
            elif model_str == "gemini-1.5-pro":
                genai.configure(api_key=gemini_api_key)
                model = genai.GenerativeModel(model_name="gemini-1.5-pro", system_instruction=system_prompt)
                answer = model.generate_content(prompt).text
            elif model_str == "o3-mini":
                model_str = "o3-mini"
                messages = [
                    {"role": "user", "content": system_prompt + prompt}]
                if version == "0.28":
                    completion = openai.ChatCompletion.create(
                        model=f"{model_str}",  messages=messages)
                else:
                    client = OpenAI()
                    completion = client.chat.completions.create(
                        model="o3-mini-2025-01-31", messages=messages)
                answer = completion.choices[0].message.content

            elif model_str == "claude" or model_str == "claude-cli" or model_str == "anthropic-cli" or os.getenv('USE_CLAUDE_CLI'):
                # Route to Anthropic's Claude CLI (coding agent)
                answer = _query_via_claude_cli(model_name=os.getenv('CLAUDE_MODEL') or 'sonnet', system_prompt=system_prompt, user_prompt=prompt)
                used_cli = True
            elif model_str == "claude-3.5-sonnet":
                client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
                message = client.messages.create(
                    model="claude-3-5-sonnet-latest",
                    system=system_prompt,
                    messages=[{"role": "user", "content": prompt}])
                answer = json.loads(message.to_json())["content"][0]["text"]
            elif model_str == "gpt4o" or model_str == "gpt-4o":
                model_str = "gpt-4o"
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt}]
                if version == "0.28":
                    if temp is None:
                        completion = openai.ChatCompletion.create(
                            model=f"{model_str}",  # engine = "deployment_name".
                            messages=messages
                        )
                    else:
                        completion = openai.ChatCompletion.create(
                            model=f"{model_str}",  # engine = "deployment_name".
                            messages=messages, temperature=temp)
                else:
                    client = OpenAI()
                    if temp is None:
                        completion = client.chat.completions.create(
                            model="gpt-4o-2024-08-06", messages=messages, )
                    else:
                        completion = client.chat.completions.create(
                            model="gpt-4o-2024-08-06", messages=messages, temperature=temp)
                answer = completion.choices[0].message.content
            elif model_str == "deepseek-chat":
                model_str = "deepseek-chat"
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt}]
                if version == "0.28":
                    raise Exception("Please upgrade your OpenAI version to use DeepSeek client")
                else:
                    deepseek_client = OpenAI(
                        api_key=os.getenv('DEEPSEEK_API_KEY'),
                        base_url="https://api.deepseek.com/v1"
                    )
                    if temp is None:
                        completion = deepseek_client.chat.completions.create(
                            model="deepseek-chat",
                            messages=messages)
                    else:
                        completion = deepseek_client.chat.completions.create(
                            model="deepseek-chat",
                            messages=messages,
                            temperature=temp)
                answer = completion.choices[0].message.content
            elif model_str == "o1-mini":
                model_str = "o1-mini"
                messages = [
                    {"role": "user", "content": system_prompt + prompt}]
                if version == "0.28":
                    completion = openai.ChatCompletion.create(
                        model=f"{model_str}",  # engine = "deployment_name".
                        messages=messages)
                else:
                    client = OpenAI()
                    completion = client.chat.completions.create(
                        model="o1-mini-2024-09-12", messages=messages)
                answer = completion.choices[0].message.content
            elif model_str == "o1":
                model_str = "o1"
                messages = [
                    {"role": "user", "content": system_prompt + prompt}]
                if version == "0.28":
                    completion = openai.ChatCompletion.create(
                        model="o1-2024-12-17",  # engine = "deployment_name".
                        messages=messages)
                else:
                    client = OpenAI()
                    completion = client.chat.completions.create(
                        model="o1-2024-12-17", messages=messages)
                answer = completion.choices[0].message.content
            elif model_str == "o1-preview":
                model_str = "o1-preview"
                messages = [
                    {"role": "user", "content": system_prompt + prompt}]
                if version == "0.28":
                    completion = openai.ChatCompletion.create(
                        model=f"{model_str}",  # engine = "deployment_name".
                        messages=messages)
                else:
                    client = OpenAI()
                    completion = client.chat.completions.create(
                        model="o1-preview", messages=messages)
                answer = completion.choices[0].message.content

            else:
                # Forward-compatible routing for unknown/new model names
                m = (model_str or "").lower()
                # Prefer Codex Agents SDK or CLI for codex-like models when requested
                if ('codex' in m or m.startswith('openai/codex')):
                    if os.getenv('USE_CODEX_SDK') in ('1','true','True'):
                        answer = _query_via_codex_sdk(model_str, system_prompt, prompt)
                    elif (os.getenv('CODEX_API_KEY') or os.getenv('USE_CODEX_CLI')):
                        answer = _query_via_codex_cli(model_str, system_prompt, prompt)
                    else:
                        # Fallback to OpenAI chat completions path
                        messages = [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": prompt}
                        ]
                        client = OpenAI(base_url=os.getenv("OPENAI_BASE_URL")) if os.getenv("OPENAI_BASE_URL") else OpenAI()
                        completion = client.chat.completions.create(model=model_str, messages=messages)
                        answer = completion.choices[0].message.content
                elif m.startswith("claude"):
                    if os.getenv('USE_CLAUDE_CLI'):
                        answer = _query_via_claude_cli(model_name=model_str, system_prompt=system_prompt, user_prompt=prompt)
                        used_cli = True
                    else:
                        client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
                        message = client.messages.create(
                            model=model_str,
                            system=system_prompt,
                            messages=[{"role": "user", "content": prompt}]
                        )
                        answer = json.loads(message.to_json())["content"][0]["text"]
                elif m.startswith("gemini"):
                    genai.configure(api_key=os.environ.get("GEMINI_API_KEY"))
                    model = genai.GenerativeModel(model_name=model_str, system_instruction=system_prompt)
                    answer = model.generate_content(prompt).text
                else:
                    # Default to OpenAI-style chat completions
                    messages = [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt}
                    ]
                    if version == "0.28":
                        if temp is None:
                            completion = openai.ChatCompletion.create(
                                model=f"{model_str}", messages=messages
                            )
                        else:
                            completion = openai.ChatCompletion.create(
                                model=f"{model_str}", messages=messages, temperature=temp
                            )
                    else:
                        _base = os.getenv("OPENAI_BASE_URL")
                        client = OpenAI(base_url=_base) if _base else OpenAI()
                        if temp is None:
                            completion = client.chat.completions.create(
                                model=model_str, messages=messages
                            )
                        else:
                            completion = client.chat.completions.create(
                                model=model_str, messages=messages, temperature=temp
                            )
                    answer = completion.choices[0].message.content

            try:
                if used_cli:
                    return answer
                if model_str in ["o1-preview", "o1-mini", "claude-3.5-sonnet", "o1", "o3-mini"]:
                    encoding = tiktoken.encoding_for_model("gpt-4o")
                elif model_str in ["deepseek-chat"]:
                    encoding = tiktoken.encoding_for_model("cl100k_base")
                else:
                    encoding = tiktoken.encoding_for_model(model_str)
                if model_str not in TOKENS_IN:
                    TOKENS_IN[model_str] = 0
                    TOKENS_OUT[model_str] = 0
                TOKENS_IN[model_str] += len(encoding.encode(system_prompt + prompt))
                TOKENS_OUT[model_str] += len(encoding.encode(answer))
                if print_cost:
                    print(f"Current experiment cost = ${curr_cost_est()}, ** Approximate values, may not reflect true cost")
            except Exception as e:
                if print_cost: print(f"Cost approximation has an error? {e}")
            return answer
        except Exception as e:
            print("Inference Exception:", e)
            time.sleep(timeout)
            continue
    raise Exception("Max retries: timeout")


#print(query_model(model_str="o1-mini", prompt="hi", system_prompt="hey"))

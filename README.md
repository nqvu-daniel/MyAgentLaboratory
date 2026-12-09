# Agent Laboratory: Using LLM Agents as Research Assistants

This repository contains an experimental adaptation of [Agent Laboratory](https://agentlaboratory.github.io/), originally developed by Samuel Schmidgall and collaborators. The local work adds Claude Code and Codex integrations, runtime configuration, experiment status tracking, and literature-search tooling. The [upgrade log](UPGRADE_LOG.md) details those changes.

The setup notes below cover multiple runtimes. Each has its own prerequisites, and the agent workflows were not run end to end for this README.

<p align="center">
  <img src="media/AgentLabLogo.png" alt="Demonstration of the flow of AgentClinic" style="width: 99%;">
</p>

<p align="center">
    【English | <a href="readme/README-chinese.md">中文</a> | <a href="readme/README-japanese.md">日本語</a> | <a href="readme/README-korean.md">한국어</a> | <a href="readme/README-filipino.md">Filipino</a> | <a href="readme/README-french.md">Français</a> | <a href="readme/README-slovak.md">Slovenčina</a> | <a href="readme/README-portugese.md">Português</a> | <a href="readme/README-spanish.md">Español</a> | <a href="readme/README-turkish.md">Türkçe</a> | <a href="readme/README-hindi.md">हिंदी</a> | <a href="readme/README-bengali.md">বাংলা</a> | <a href="readme/README-vietnamese.md">Tiếng Việt</a> | <a href="readme/README-russian.md">Русский</a> | <a href="readme/README-arabic.md">العربية</a> | <a href="readme/README-farsi.md">فارسی</a> | <a href="readme/README-italian.md">Italiano</a>】
</p>

<p align="center">
    【📝 <a href="https://arxiv.org/pdf/2501.04227">Paper</a> | 🌐 <a href="https://agentlaboratory.github.io/">Website</a> | 🌐 <a href="https://agentrxiv.github.io/">AgentRxiv Website</a> | 💻 <a href="https://github.com/SamuelSchmidgall/AgentLaboratory">Software</a> | 📰 <a href="https://agentlaboratory.github.io/#citation-ref">Citation</a>】
</p>

### News 
* [March/24/2025] 🎉 🎊 🎉 Now introducing **AgentRxiv**, a framework where autonomous research agents can upload, retrieve, and build on each other’s research. This allows agents to make cumulative progress on their research.

## 📖 Overview

- **Agent Laboratory** is an end-to-end autonomous research workflow meant to assist **you** as the human researcher toward **implementing your research ideas**. Agent Laboratory consists of specialized agents driven by large language models to support you through the entire research workflow—from conducting literature reviews and formulating plans to executing experiments and writing comprehensive reports. 
- This system is not designed to replace your creativity but to complement it, enabling you to focus on ideation and critical thinking while automating repetitive and time-intensive tasks like coding and documentation. By accommodating varying levels of computational resources and human involvement, Agent Laboratory aims to accelerate scientific discovery and optimize your research productivity.
<p align="center">
  <img src="media/AgentLab.png" alt="Demonstration of the flow of AgentClinic" style="width: 99%;">
</p>

- Agent Laboratory also supports **AgentRxiv**, a framework where autonomous research agents can upload, retrieve, and build on each other’s research. This allows agents to make cumulative progress on their research.

<p align="center">
  <img src="media/agentrxiv.png" alt="Demonstration of the flow of AgentClinic" style="width: 99%;">
</p>


### 🔬 How does Agent Laboratory work?

- Agent Laboratory consists of three primary phases that systematically guide the research process: (1) Literature Review, (2) Experimentation, and (3) Report Writing. During each phase, specialized agents driven by LLMs collaborate to accomplish distinct objectives, integrating external tools like arXiv, Hugging Face, Python, and LaTeX to optimize outcomes. This structured workflow begins with the independent collection and analysis of relevant research papers, progresses through collaborative planning and data preparation, and results in automated experimentation and comprehensive report generation. Details on specific agent roles and their contributions across these phases are discussed in the paper.

<p align="center">
  <img src="media/AgentLabWF.png" alt="Demonstration of the flow of AgentClinic" style="width: 99%;">
</p>


### 👾 Currently supported models

* **OpenAI**: o1, o1-preview, o1-mini, gpt-4o, o3-mini
* **Anthropic**: claude-3.5-sonnet
* **Google**: gemini-1.5-pro, gemini-2.0-pro-exp
* **DeepSeek**: deepseek-chat (deepseek-v3)

To select a specific LLM set the flag `--llm-backend="<model_name>"` (e.g., `--llm-backend="gpt-4o"`, `--llm-backend="claude-3.5-sonnet"`, or `--llm-backend="deepseek-chat"`). Please feel free to add a PR supporting new models according to your needs!

Note: If you intended OpenAI Codex (code-davinci), that model is deprecated. For coding and reasoning tasks, prefer `o3-mini` or `gpt-4o`.

#### Using Claude

- Provide your Anthropic API key via either:
  - Environment variable: `export ANTHROPIC_API_KEY=...`
  - YAML config: add `anthropic-api-key: "YOUR-KEY"`
- Select the model: `--llm-backend="claude-3.5-sonnet"`

#### Forward-Compatible Model Names

- You can pass newer model names directly, e.g. `--llm-backend="claude-4.5-sonnet"` or `--llm-backend="gpt-5-high"`.
- The router sends any `claude-*` to Anthropic and any `gpt*`/`o*` to OpenAI; `gemini-*` routes to Google.
- Cost estimates for unknown models default to 0 unless you add rates in code.

Tip: To route OpenAI calls to a compatible gateway (e.g., OpenRouter or your proxy), set `OPENAI_BASE_URL` in your environment.

## 🖥️ Installation

### Python venv option

* We recommend using python 3.12

1. **Clone the GitHub Repository**: Begin by cloning the repository using the command:
```bash
git clone git@github.com:SamuelSchmidgall/AgentLaboratory.git
```

2. **Set up and Activate Python Environment**
```bash
python -m venv venv_agent_lab
```
- Now activate this environment:
```bash
source venv_agent_lab/bin/activate
```

3. **Install required libraries**
```bash
pip install -r requirements.txt
```

4. **Install pdflatex [OPTIONAL]**
```bash
sudo apt install pdflatex
```
- This enables latex source to be compiled by the agents.
- **[IMPORTANT]** If this step cannot be run due to not having sudo access, pdf compiling can be turned off via running Agent Laboratory via setting the `--compile-latex` flag to false: `--compile-latex "false"`



5. **Now run Agent Laboratory!**

`python ai_lab_repo.py --yaml-location "experiment_configs/MATH_agentlab.yaml"`

#### PyTorch/Torchvision compatibility

If running `ai_lab_repo.py` crashes with `operator torchvision::nms does not exist` while importing `sentence_transformers` or `transformers`, it means the versions of `torch` and `torchvision` in your environment were built separately and ended up missing a core operator. The easiest fix is to reinstall both packages from the official PyTorch wheel index so they share the same build:

```bash
pip install --upgrade --force-reinstall \
  --index-url https://download.pytorch.org/whl/cpu \
  torch==2.5.1 torchvision==0.22.1 torchaudio==2.7.1
```

After the reinstall finishes, rerun `pip install -r requirements.txt` (inside your `venv`) and confirm the versions with:

```bash
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__)"
```

The problem should disappear once both packages report the versions above and the CPU wheels share the same binaries.


### Co-Pilot mode

To run Agent Laboratory in copilot mode, simply set the copilot-mode flag in your yaml config to `"true"`

-----
## Tips for better research outcomes


#### [Tip #1] 📝 Make sure to write extensive notes! 📝

**Writing extensive notes is important** for helping your agent understand what you're looking to accomplish in your project, as well as any style preferences. Notes can include any experiments you want the agents to perform, providing API keys, certain plots or figures you want included, or anything you want the agent to know when performing research.

This is also your opportunity to let the agent know **what compute resources it has access to**, e.g. GPUs (how many, what type of GPU, how many GBs), CPUs (how many cores, what type of CPUs), storage limitations, and hardware specs.

In order to add notes, you must modify the task_notes_LLM structure inside of `ai_lab_repo.py`. Provided below is an example set of notes used for some of our experiments. 


```
task-notes:
  plan-formulation:
    - 'You should come up with a plan for only ONE experiment aimed at maximizing performance on the test set of MATH using prompting techniques.'
    - 'Please use gpt-4o-mini for your experiments'
    - 'You must evaluate on the entire 500 test questions of MATH'
  data-preparation:
    - 'Please use gpt-4o-mini for your experiments'
    - 'You must evaluate on the entire 500 test questions of MATH'
    - 'Here is a sample code you can use to load MATH\nfrom datasets import load_dataset\nMATH_test_set = load_dataset("HuggingFaceH4/MATH-500")["test"]'
...
```

--------

#### [Tip #2] 🚀 Using more powerful models generally leads to better research 🚀

When conducting research, **the choice of model can significantly impact the quality of results**. More powerful models tend to have higher accuracy, better reasoning capabilities, and better report generation. If computational resources allow, prioritize the use of advanced models such as o1-(mini/preview) or similar state-of-the-art large language models.

However, **it’s important to balance performance and cost-effectiveness**. While powerful models may yield better results, they are often more expensive and time-consuming to run. Consider using them selectively—for instance, for key experiments or final analyses—while relying on smaller, more efficient models for iterative tasks or initial prototyping.

When resources are limited, **optimize by fine-tuning smaller models** on your specific dataset or combining pre-trained models with task-specific prompts to achieve the desired balance between performance and computational efficiency.

-----

#### [Tip #3] ✅ You can load previous saves from checkpoints ✅

**If you lose progress, internet connection, or if a subtask fails, you can always load from a previous state.** All of your progress is saved by default in the `state_saves` variable, which stores each individual checkpoint. 

-----


#### [Tip #4] 🈯 If you are running in a language other than English 🈲

If you are running Agent Laboratory in a language other than English, no problem, just make sure to provide a language flag to the agents to perform research in your preferred language. Note that we have not extensively studied running Agent Laboratory in other languages, so be sure to report any problems you encounter.

For example, if you are running in Chinese set the language in the yaml:

`language:  "中文"`

----


#### [Tip #5] 🌟 There is a lot of room for improvement 🌟

There is a lot of room to improve this codebase, so if you end up making changes and want to help the community, please feel free to share the changes you've made! We hope this tool helps you!


## 📜 License

Source Code Licensing: Our project's source code is licensed under the MIT License. This license permits the use, modification, and distribution of the code, subject to certain conditions outlined in the MIT License.

## 📬 Contact

If you would like to get in touch, feel free to reach out to [sschmi46@jhu.edu](mailto:sschmi46@jhu.edu)

## Reference / Bibtex


### Agent Laboratory
```bibtex
@misc{schmidgall2025agentlaboratoryusingllm,
      title={Agent Laboratory: Using LLM Agents as Research Assistants}, 
      author={Samuel Schmidgall and Yusheng Su and Ze Wang and Ximeng Sun and Jialian Wu and Xiaodong Yu and Jiang Liu and Michael Moor and Zicheng Liu and Emad Barsoum},
      year={2025},
      eprint={2501.04227},
      archivePrefix={arXiv},
      primaryClass={cs.HC},
      url={https://arxiv.org/abs/2501.04227}, 
}
```

### AgentRxiv
```bibtex
@misc{schmidgall2025agentrxiv,
      title={AgentRxiv: Towards Collaborative Autonomous Research}, 
      author={Samuel Schmidgall and Michael Moor},
      year={2025},
      eprint={2503.18102},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2503.18102}, 
}
```
### Subscriptions and Aggregators

- OpenRouter (recommended for accessing new models like GPT‑5, Claude Sonnet 4.5, Codex):
  - `export OPENROUTER_API_KEY=sk-or-...`
  - Optional: `export OPENAI_BASE_URL=https://openrouter.ai/api/v1` (auto-set if not present)
  - Choose a model slug from OpenRouter, e.g. `openai/gpt-5-codex`, `anthropic/claude-sonnet-4.5`, `z-ai/glm-4.5`.
  - Example: `python ai_lab_repo.py --yaml-location experiment_configs/OPENROUTER_agentlab.yaml`

- Direct providers:
  - OpenAI: `OPENAI_API_KEY`, optional `OPENAI_BASE_URL` for enterprise gateways.
  - Anthropic: `ANTHROPIC_API_KEY`.
  - Google: `GEMINI_API_KEY`.

Aliases supported:
- `codex` / `gpt-5-codex` → `openai/gpt-5-codex` (via OpenRouter) or `gpt-4o` fallback.

### Codex CLI (subscription-based)

Use OpenAI’s Codex CLI in non-interactive mode to run a coding agent with your ChatGPT plan or a `CODEX_API_KEY`.

- Install: `npm i -g @openai/codex` or `brew install --cask codex`
- Auth: run `codex` and sign in with ChatGPT, or set `CODEX_API_KEY` for non-interactive use.
- Configure Agent Lab:
  - In YAML: set `llm-backend: "codex"` (or `openai/gpt-5-codex`).
  - Optional: add `codex-api-key: "YOUR-CODEX-API-KEY"`.
  - Optional: set `CODEX_SANDBOX=read-only` (default), `danger-full-access`, or `workspace-write`.
- Execution: Agent Lab shells out to `codex exec --json` and parses the final agent message.
- Defaults for Agent Lab’s Codex runs:
  - Model: `gpt-5` (override with `CODEX_MODEL` or YAML backend)
  - Reasoning effort: `high` (override with `CODEX_REASONING_EFFORT`)
  - Sandbox: `danger-full-access` (override with `CODEX_SANDBOX`)

### Codex Agents SDK (Python)

Use the Python OpenAI Agents SDK to run Codex headlessly (no Node). Two modes:

1) Plain SDK agent (tools, no MCP)
- Install deps (inside your venv): `pip install --upgrade openai openai-agents pydantic python-dotenv`
- Runner: `scripts/codex_agents_runner.py` reads `{ system, user, model, phase }` and prints `{ type: "result", final }`.
- Env:
  - `OPENAI_API_KEY` (required)
  - `OPENAI_DEFAULT_MODEL` or `CODEX_MODEL` (e.g., `gpt-5-codex`)
  - `CODEX_SDK_MAX_TURNS` (default 8)
  - `CODEX_AGENTS_FILE` or `CODEX_AGENTS_JSON` (auto-loads `./codex_agents.json`)
- Agent Lab integration: set `USE_CODEX_SDK=1` and choose a `llm-backend` containing `codex`.
- Tools (opt-in, safe defaults):
  - FS: `fs_read`, `list_files` (on by default) — toggle `CODEX_TOOL_FS=1|0`
  - Search: `repo_search` (on by default) — toggle `CODEX_TOOL_SEARCH=1|0`
  - Shell: `local_shell` (off by default) — `CODEX_TOOL_SHELL=1`, `CODEX_TOOL_SHELL_TIMEOUT`
  - HTTP: `http_get` (off by default) — `CODEX_TOOL_HTTP=1`, `CODEX_HTTP_ALLOW=host1,host2` (or `CODEX_FULL_ACCESS=1`)

2) MCP pattern (Codex CLI as MCP server; mirrors the guide)
- Runner: `scripts/codex_mcp_agent_runner.py` — launches `npx codex mcp` via `MCPServerStdio`.
- Enable: `USE_CODEX_SDK=1` and `USE_CODEX_MCP=1`
- Model: `OPENAI_DEFAULT_MODEL` or `CODEX_MODEL` (e.g., `gpt-5`)


Context persistence
- Agent Lab keeps a per-process Codex session so follow-up calls keep context using `codex exec resume <SESSION_ID>`.
- Session scope key is derived from the model, system prompt, and Phase (parsed from the prompt). This mirrors Agent Lab’s per-phase reset behavior.
- To force a fresh session, set `CODEX_RESET_SESSION=1`.
- Turns per Codex thread are capped by `CODEX_MAX_TURNS` (default 15). After that, a new thread starts on the next call. Disable resume with `CODEX_DISABLE_RESUME=1`.
- If you need cross-process persistence, we can extend this to write/read session IDs from `state_saves/`.

Note: Codex CLI requires a Git repo by default; we pass `--skip-git-repo-check` internally.

### Codex Agents SDK (Python)

Use the Python Agents SDK to run Codex without Node.

- Install deps (inside your venv):
  - `pip install --upgrade openai openai-agents pydantic python-dotenv`
- Runner: `scripts/codex_agents_runner.py` reads `{ system, user, model, phase }` from stdin and prints `{ type: "result", final }`.
- Env:
  - `OPENAI_API_KEY` (required)
  - `OPENAI_DEFAULT_MODEL` or `CODEX_MODEL` (e.g., `gpt-5-codex`)
  - `CODEX_SDK_MAX_TURNS` (default 8)
  - `CODEX_AGENTS_FILE` or `CODEX_AGENTS_JSON` (auto-loads `./codex_agents.json`)
- Agent Lab integration:
  - Set `USE_CODEX_SDK=1` and `USE_CODEX_PY_SDK=1` (or `CODEX_SDK_IMPL=python`) and choose a `llm-backend` containing `codex`.
  - For the Codex MCP pattern (Codex CLI as a long‑running MCP server), set `USE_CODEX_MCP=1` and ensure `npx codex mcp` works. Agent Lab will call `scripts/codex_mcp_agent_runner.py`.
  - Agent Lab passes system/user/phase to the Python runner and returns the final output.
- Tools: same env toggles as the Node runner (`CODEX_TOOL_*`, `CODEX_FULL_ACCESS`, `CODEX_HTTP_ALLOW`).

### Claude CLI (Anthropic coding agent)

Use Anthropic’s first‑party `claude` CLI (Claude Code) as an agent with full tool access.

- Install: follow Anthropic instructions (Homebrew/installer). Verify with `claude --version`.
- Quick test: `claude --print --output-format json 'Reply with exactly OK'`
- Configure Agent Lab:
  - In YAML: set `llm-backend: "claude-cli"` (or set env `USE_CLAUDE_CLI=1`).
  - Optional model: `CLAUDE_MODEL=sonnet` (aliases supported by the CLI), otherwise defaults to `sonnet`.
  - Full access: by default, Agent Lab runs with `--dangerously-skip-permissions --permission-mode bypassPermissions` for maximum autonomy. Override with:
    - `CLAUDE_DANGEROUS=0` to disable bypass
    - or pass your own permission flags via `settings`/CLI when running directly
  - Session management: per‑phase sessions with a turn cap
    - `CLAUDE_MAX_TURNS` (default 15), `CLAUDE_DISABLE_RESUME=1`, `CLAUDE_RESET_SESSION=1`.

- Headless/skills integration (env passthrough):
  - `CLAUDE_AGENTS_JSON` or `CLAUDE_AGENTS_FILE` → `--agents <json>` (Agent Skills)
  - `CLAUDE_TOOLS` → `--tools` (e.g., `default` or a list)
  - `CLAUDE_ALLOWED_TOOLS`, `CLAUDE_DISALLOWED_TOOLS` → tool allow/deny lists
  - `CLAUDE_MCP_CONFIG` → one or more values passed to `--mcp-config`
  - `CLAUDE_SETTINGS` → `--settings` (file path or JSON)
  - `CLAUDE_PERMISSION_MODE` → `--permission-mode` (default|plan|acceptEdits|bypassPermissions)
  - `CLAUDE_SESSION_ID` and `CLAUDE_FORK_SESSION=1` → explicit resume/fork control
  - `CLAUDE_STREAM_JSON=1` → use streaming JSON output mode
  - Auto skill mapping: Agent Lab injects `@skill` mentions per phase by default (disable with `CLAUDE_AUTOMAP_SKILLS=0`). Mapping:
    - literature review → @phd_student
    - plan formulation → @postdoc
    - data preparation → @sw_engineer
    - running experiments → @ml_engineer
    - results interpretation → @postdoc
    - report writing → @professor
    - report refinement → @reviewers
  - Auto agents file: If `CLAUDE_AGENTS_FILE`/`CLAUDE_AGENTS_JSON` are not set and `./claude_agents.json` exists, it is loaded automatically.

Sample Agent Skills file
- We provide `claude_agents.json` with six Agent Lab roles mapped to Claude Agent Skills: `professor`, `postdoc`, `ml_engineer`, `sw_engineer`, `phd_student`, `reviewers`.
- Use directly with Claude Code:
  - `claude --print --output-format json --agents "$(cat claude_agents.json)" 'Use the postdoc agent to draft a plan for Phase: plan formulation'`
  - or set `CLAUDE_AGENTS_FILE=./claude_agents.json` and let Agent Lab pass it through automatically.

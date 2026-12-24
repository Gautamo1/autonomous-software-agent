# Autonomous Software Agent
**Portfolio:** [gautamo1.github.io](https://gautamo1.github.io) — case studies, architecture diagrams and verification notes.

A small, bounded coding-agent CLI built on **LangGraph**, **Ollama**, and **MCP** (Model Context Protocol) tools. The agent reads a task, asks a local Ollama chat model what to do, executes MCP tools inside a workspace directory, and feeds the results back to the model until it produces a final answer.

> **Phase 2 remediation status**
> - **118 tests pass locally on Python 3.12** (LLM/MCP/Ollama network calls are replaced by fakes; no live Ollama or MCP server was available in the remediation environment).
> - Reliability and safety gaps fixed: documented launch command did nothing; only the first of multiple tool calls was executed; every tool-call ID was hardcoded to `call_0`; there was no step limit/timeout; tool errors were ignored; mutating tools ran without approval; the model name and Windows-only MCP commands were hardcoded; direct dependencies were missing from `pyproject.toml`.
> - **Phase 3 follow-up:** synchronous Ollama calls are offloaded so the runtime timeout can fire; Ollama requests use a bounded client timeout and `temperature: 0`; MCP connection setup shares the overall run deadline; invalid timeouts are rejected; the stray tracked root `__init__.py` was removed.
> - **Not verified locally:** a real Ollama generation and real `npx`/`uvx` MCP server connections (Ollama is not installed here and `npx.cmd`/`uvx` were not exercised). See [Unverified](#-not-verified-in-phase-2).

---

## Features

- **Runs an actual CLI** (`autonomous-software-agent` / `python -m agent.cli`), replacing the old README command `uv run python -m agent.llm` which only imported modules and exited silently.
- **Executes all tool calls** returned in a single LLM turn (old code executed only `tool_calls[0]`) and gives each call a unique ID (old code hardcoded `"call_0"`).
- **Bounded runs:** `--max-steps` (default 8) caps LLM turns and `--timeout` (default 120 s) enforces an overall run deadline. Hitting the step cap produces a clear stop message instead of looping forever.
- **Error-aware loop:** `ToolResult.is_error` is propagated as an error `ToolMessage`, and tool exceptions are turned into error tool messages so the model can recover; the loop no longer crashes on a single tool failure.
- **Approval gate:** read-only tools on an allowlist run automatically; every other tool (file writes, moves, git mutations, unknown tools) requires explicit approval. Without a handler, approval fails closed. `--yes` auto-approves (opt-in only).
- **Configurable model / runtime** via CLI flags and environment variables (`AGENT_OLLAMA_MODEL`, `AGENT_MAX_STEPS`, `AGENT_TIMEOUT_SECONDS`, `AGENT_MCP_CONFIG`).
- **Portable MCP config:** `mcp.json` uses `npx`/`uvx` instead of Windows-only `npx.cmd` and injects the resolved workspace path via `${MCP_WORKSPACE_PATH}` at load time (input file is never mutated).
- **Interactive approval prompt** for risky tools when stdin is available; EOF/other answers deny.

---

## Project structure

```text
.
├── mcp.json                     # MCP server definitions (npx filesystem server, uvx git server)
├── pyproject.toml               # Declared runtime + test dependencies, console script
├── uv.lock                      # Locked dependency resolution
├── src/agent/
│   ├── cli.py                   # argparse CLI, approval prompt, entry point `main`
│   ├── config.py                # AgentSettings from env, load_config / workspace injection
│   ├── llm.py                   # OllamaLLM adapter (chat <-> LLMResponse/ToolCall)
│   ├── agent_script.py          # LangGraph Agent loop + bounded AgentRuntime
│   ├── policy.py                # Read-only tool allowlist / is_risky_tool
│   ├── mcp_client.py            # FastMCP adapter implementing list_tools/call_tool
│   ├── mcp_protocol.py          # Tool / ToolResult / MCP abstract interface
│   └── mcp_inspect.py           # Utility: connect and print available MCP tools
├── src/workspace/               # Default workspace folder (used in examples)
├── tests/                       # pytest suite (118 tests, faked external services)
└── .github/workflows/ci.yml     # CI: uv sync --frozen, compileall, pytest
```

---

## Requirements

- Python **3.12+** (the repo's `.python-version` pins 3.12) and [uv](https://docs.astral.sh/uv/)
- A running **Ollama** server with a tool-calling chat model (default `qwen3.5:4b`)
- `npx` (Node.js) and `uvx` on `PATH` for the MCP servers in `mcp.json`
- The `@modelcontextprotocol/server-filesystem` and `mcp-server-git` servers are fetched/run by `npx`/`uvx` on first use.

---

## Setup

```bash
uv sync --frozen
```

`pyproject.toml` now directly declares the imports used by the package: `fastmcp`, `langchain-core`, `langgraph`, `ollama`, `pydantic`, and `typing-extensions` (previously `pydantic`, `langchain-core`, and `typing-extensions` were only transitive dependencies). Dev tests use `pytest` via the `dev` dependency group.

Start Ollama and pull a tool-capable model, e.g.:

```bash
ollama serve
ollama pull qwen3.5:4b
```

---

## Usage

```bash
# Interactive task prompt (risky tools ask for approval on stdin)
uv run autonomous-software-agent --workspace ./src/workspace

# Provide the task directly
uv run autonomous-software-agent --workspace ./src/workspace --task "Update hello.txt to say hello"
```

Equivalent module invocation:

```bash
uv run python -m agent.cli --workspace ./src/workspace --task "..."
```

### Options

| Flag | Env var | Default | Description |
|---|---|---|---|
| `--workspace PATH` | – (required) | – | Existing directory exposed to the MCP servers |
| `--model NAME` | `AGENT_OLLAMA_MODEL` | `qwen3.5:4b` | Ollama model name |
| `--max-steps N` | `AGENT_MAX_STEPS` | `8` | Maximum LLM turns (must be ≥ 1) |
| `--timeout SEC` | `AGENT_TIMEOUT_SECONDS` | `120` | Overall run timeout in seconds (must be > 0) |
| `--task TEXT` | – | prompt | Task text; prompts on stdin when omitted |
| `--yes` | – | off | Auto-approve **all** tool calls, including writes/git mutations |
| – | `AGENT_MCP_CONFIG` | `./mcp.json` | Alternative MCP config path |

Invalid or non-positive env values fall back to the defaults (CLI flags are validated strictly).

### Approval model

`src/agent/policy.py` allows these read-only tools without prompting:

- filesystem: `read_file`, `read_multiple_files`, `list_directory`, `directory_tree`, `search_files`, `get_file_info`, `list_allowed_directories`
- git: `git_status`, `git_diff`, `git_diff_staged`, `git_diff_unstaged`, `git_log`, `git_show`, `git_branch`

Everything else — `write_file`, `edit_file`, `create_directory`, `move_file`, `git_commit`, `git_add`, `git_checkout`, unknown/third-party tool names — **requires approval**. The prompt shows the tool name and arguments; only `y`/`yes` approves; EOF or any other answer denies. An approval handler that raises is treated as a denial (fail closed). `--yes` skips prompting only when explicitly passed.

CLI exit codes: `0` success, `1` runtime/config error (message on stderr), `130` interrupted.

### MCP tool inspection

```bash
uv run python -m agent.mcp_inspect --workspace ./src/workspace
```

Connects to the configured MCP servers and prints each tool's name, description, and input schema.

---

## Testing

```bash
uv sync --frozen
uv run pytest
```

Local result (Python 3.12.14, Windows, repo `.venv`): **118 passed in 5.19 s**. No network, Ollama daemon, or MCP server is contacted.

| Area | Test file | Coverage |
|---|---|---|
| Config & policy | `tests/test_config.py` | Default `mcp.json` portability, workspace injection, `AGENT_MCP_CONFIG` override, malformed config rejection, env settings parsing/fallbacks, read-only vs risky tools |
| LLM adapter | `tests/test_llm.py` | Tool schema conversion, message role/tool-call serialization, multiple tool calls parsed, deterministic options, timeout client and validation, no debug stdout noise |
| MCP adapter | `tests/test_mcp_client.py` | Idempotent connect, connect error wrapping/cleanup, disconnect, tool listing, text joining, `is_error` propagation, exception wrapping (FastMCP `Client` faked) |
| Agent loop | `tests/test_agent.py` | Single call roundtrip with unique IDs, multi-call execution, unique IDs across turns, error propagation, exceptions, approval allow/deny/fail-closed, blocking sync LLM offload, async chat awaiting, step cap, runtime timeout, recursion limit, content extraction |
| CLI | `tests/test_cli.py` | Argument parsing/validation, wiring of model/workspace/approval, LLM timeout wiring, MCP connect shared-deadline timeout and disconnect, interrupt/error exit codes, interactive prompt parsing, `--yes`, handler injection |

CI (`.github/workflows/ci.yml`) runs on Python 3.12 with `uv sync --frozen`, byte-compiles `src` and `tests`, then runs `uv run pytest`. It has not yet run on GitHub because nothing was pushed.

---

## Not verified in Phase 2

- **Live Ollama generation/tool-calling** — no Ollama daemon or model was installed; the adapter was tested with a fake `chat` function and fake `LLMResponse` objects.
- **Real MCP server connections** — `npx`/`uvx` were not available locally; `MCPClient` is tested against a fake FastMCP client. Whether `@modelcontextprotocol/server-filesystem` and `mcp-server-git` work with the configured command/args on your OS is unverified.
- **End-to-end task quality** on real repositories (how well `qwen3.5:4b` uses the tools) was not evaluated.
- **CI on GitHub** — workflow added, not executed.

---

## Security notes

- **Fail-closed approval:** missing/raising approval handler denies non-read-only tools. `--yes` is intentionally broad; use it only in trusted throwaway workspaces.
- **Workspace injection:** `load_config()` resolves the workspace to an absolute path and requires it to be an existing directory; the checked-in `mcp.json` uses `${MCP_WORKSPACE_PATH}` rather than a hardcoded machine path.
- **No secrets in the repo:** no API keys or tokens are stored; Ollama runs locally.
- **Prompt injection risk:** file contents and tool outputs are fed back to the model as tool messages, and a malicious file could try to instruct the model to take actions. The approval gate is the main control for mutating tools; avoid `--yes` on untrusted content.
- **Local model data flow:** task text, file contents read by tools, and tool arguments are sent to the local Ollama server. The MCP filesystem server is scoped to the `--workspace` directory; the git server to the resolved workspace path.
- **Residual limitations:** no sandboxing of spawned MCP processes beyond the configured commands; no audit log/persistence of approvals; loop state is in memory only.

---

## Limitations

- Single-process CLI; no persistence/resume, no multi-agent orchestration, no memory beyond the current run.
- No structured streaming output; the final answer is printed once at the end.
- Tool calls run sequentially in one turn and the loop stops at `--max-steps` with a message if the model hasn't produced a final answer.
- `mcp_inspect.py` defaults `--workspace` to `src/workspace`; pass an existing directory explicitly if you moved the repo layout.
- No license file is present.

---

## About

- **Author:** Gautam (`kumargautam802108@gmail.com`)
- **GitHub:** [Gautamo1](https://github.com/Gautamo1)

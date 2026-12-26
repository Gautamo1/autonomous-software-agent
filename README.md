# Autonomous Software Agent

**Portfolio:** [gautamo1.github.io](https://gautamo1.github.io) · **Starter workspace:** [`src/workspace/`](src/workspace/)

A small, bounded coding-agent CLI built on **LangGraph**, **Ollama** and **MCP** (Model Context Protocol) tools. The agent reads a task, asks a local Ollama chat model what to do, executes MCP tools inside a workspace directory, and feeds the results back to the model until it produces a final answer.

**The problem it addresses.** An LLM agent that can read and edit a real workspace is useful but risky: an unbounded loop can run forever, a single tool error can kill or confuse the run, multiple tool calls in one turn can be silently dropped, and a mutating tool can run without anyone agreeing to it. This project is a compact exercise in putting real bounds around that loop — a step cap, an overall deadline, unique tool-call IDs, error propagation, and a fail-closed approval gate for anything that is not read-only.

**What makes it technically interesting.**

- A LangGraph loop alternating between an LLM node and a tool node, with `max_steps`, an overall timeout, and a recursion limit.
- Every tool call in a turn is executed, each with a unique `call_<uuid>` ID; tool errors are returned as error `ToolMessage`s so the model can recover.
- Default-deny approval policy: a small allowlist of read-only filesystem and git tools runs unattended; everything else asks for explicit interactive approval and fails closed when approval is unavailable.
- MCP servers are configured portably: the workspace path is injected from the CLI at load time rather than hardcoded per machine.
- Tests fake the LLM, MCP and network boundaries so the loop, policy and error paths are exercised without a live model.

> **Not a sandbox.** The approval gate is an application-level control, not OS-level isolation. Approved MCP servers run as child processes with your user's permissions, and `--yes` disables prompting entirely. See [Security model](#security-model).

## Architecture

```mermaid
flowchart LR
  U["User task<br/>(--task or stdin)"] --> CLI["agent.cli<br/>config + approval handler"]
  CLI --> RT["AgentRuntime<br/>step cap + overall timeout"]
  RT --> G["LangGraph loop"]

  subgraph Loop["LangGraph StateGraph"]
    LLM["llm_node<br/>Ollama chat + tool schemas"]
    TOOL["tool_node<br/>execute every tool call"]
    LLM -->|"tool_calls"| TOOL
    TOOL -->|"tool messages"| LLM
  end

  G --> LLM
  LLM --> OLL["Ollama server<br/>local model"]
  TOOL --> P{"policy.is_risky_tool?"}
  P -->|"read-only allowlist"| MCP["MCP client<br/>filesystem / git servers"]
  P -->|"needs approval"| AP{"approval handler"}
  AP -->|"approved"| MCP
  AP -->|"denied / EOF / error"| ERR["error ToolMessage"]
  MCP --> TOOL
  ERR --> TOOL
```

### The loop

- `src/agent/agent_script.py` contains the LangGraph graph (`llm_node` → conditional edge → `tool_node` → `llm_node`) and `AgentRuntime`, which owns the step counter, the overall deadline and the approval handler.
- `src/agent/llm.py` adapts the Ollama client to a simple `LLMResponse` / `ToolCall` shape and converts MCP tool schemas for the model. Calls use a bounded client timeout and deterministic options (`temperature: 0`); blocking synchronous chat calls are offloaded so the runtime timeout can fire.
- On each turn the LLM either returns a final answer (the loop ends) or a list of tool calls. **All** calls are executed sequentially, each with a unique ID.
- A tool result carries `is_error`. Exceptions raised while executing a tool are converted into error tool messages; the loop does not crash on a single failed call.
- **Bounds:** `--max-steps` (default 8) caps LLM turns; `--timeout` (default 120 s) is an overall run deadline shared with MCP connection setup; the LangGraph recursion limit keeps repeated tool turns bounded. Hitting a bound produces a clear stop message instead of running forever.
- The CLI exits `0` on success, `1` on runtime/configuration error (message on stderr), and `130` when interrupted.

## Security model

- **Fail-closed approval.** `src/agent/policy.py` lists read-only tools that run without prompting. Any other tool — writes, moves, git mutations, unknown or third-party tool names — requires approval. The interactive prompt shows the tool name and arguments; only `y`/`yes` approves; EOF or any other answer denies. An approval handler that is missing or raises is treated as a denial. `--yes` auto-approves everything and is opt-in only.
- **Read-only allowlist:**
  - filesystem — `read_file`, `read_multiple_files`, `list_directory`, `directory_tree`, `search_files`, `get_file_info`, `list_allowed_directories`
  - git — `git_status`, `git_diff`, `git_diff_staged`, `git_diff_unstaged`, `git_log`, `git_show`, `git_branch`
- **Workspace containment is delegated to the MCP servers.** The filesystem server is configured with the resolved workspace path, and the git server with the workspace as its repository. The agent's own code does not enforce a filesystem boundary beyond requiring `--workspace` to be an existing directory.
- **Not sandboxed.** MCP server processes run with the invoking user's permissions and full reach of the commands they are launched with (`npx`, `uvx`). The git server can see the repository it is pointed at. There is no container, seccomp, filesystem jail or network isolation around the loop or the MCP servers.
- **Prompt injection.** File contents and tool outputs are fed back to the model as tool messages; a malicious file or web content can try to instruct the model to take actions. The approval gate is the main control for mutating tools — avoid `--yes` on untrusted content or unknown repositories.
- **Data flow.** Task text, tool arguments and tool results are sent to the configured Ollama server. Ollama runs locally by default.
- **No secrets in the repository.** No API keys or tokens are stored; configuration comes from `mcp.json` and environment variables.

## Stack

| Layer | Technology |
| --- | --- |
| Language / packaging | Python 3.12+, `uv`, `pyproject.toml` + `uv.lock`, console script `autonomous-software-agent` |
| Agent loop | LangGraph (`StateGraph`), `langchain-core` message types |
| Model access | `ollama` Python client against a local Ollama server |
| Tools | `fastmcp` client, MCP servers: `@modelcontextprotocol/server-filesystem` (via `npx -y`) and `mcp-server-git` (via `uvx`) |
| Validation | Pydantic models for settings and tool schemas |
| Tests / CI | pytest (faked LLM/MCP), GitHub Actions on Python 3.12 |

## Project structure

```text
.
├── mcp.json                     # MCP server definitions (npx filesystem, uvx git)
├── pyproject.toml               # Runtime + test dependencies, console script
├── uv.lock                      # Locked dependency resolution
├── src/agent/
│   ├── cli.py                   # argparse CLI, approval prompt, entry point `main`
│   ├── config.py                # AgentSettings from env, load_config / workspace injection
│   ├── llm.py                   # OllamaLLM adapter (chat <-> LLMResponse/ToolCall)
│   ├── agent_script.py          # LangGraph agent loop + bounded AgentRuntime
│   ├── policy.py                # Read-only tool allowlist / is_risky_tool
│   ├── mcp_client.py            # FastMCP adapter implementing list_tools/call_tool
│   ├── mcp_protocol.py          # Tool / ToolResult / MCP abstract interface
│   └── mcp_inspect.py           # Utility: connect and print available MCP tools
├── src/workspace/               # Default workspace folder used in examples
├── tests/                       # pytest suite with faked external services
└── .github/workflows/ci.yml     # CI: uv sync --frozen, compileall, pytest
```

## Requirements

- Python **3.12+** (the repository's `.python-version` pins 3.12) and [uv](https://docs.astral.sh/uv/)
- A running **Ollama** server with a tool-calling chat model (default `qwen3.5:4b`)
- `npx` (Node.js) and `uvx` on `PATH` for the MCP servers in `mcp.json`; the servers are fetched and run on first use

## Setup

```bash
uv sync --frozen
```

Start Ollama and pull a tool-capable model:

```bash
ollama serve
ollama pull qwen3.5:4b
```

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
| --- | --- | --- | --- |
| `--workspace PATH` | — (required) | — | Existing directory exposed to the MCP servers |
| `--model NAME` | `AGENT_OLLAMA_MODEL` | `qwen3.5:4b` | Ollama model name |
| `--max-steps N` | `AGENT_MAX_STEPS` | `8` | Maximum LLM turns (must be ≥ 1) |
| `--timeout SEC` | `AGENT_TIMEOUT_SECONDS` | `120` | Overall run timeout in seconds (must be > 0) |
| `--task TEXT` | — | prompt on stdin | Task text; prompts on stdin when omitted |
| `--yes` | — | off | Auto-approve **all** tool calls, including writes and git mutations |
| — | `AGENT_MCP_CONFIG` | `./mcp.json` | Alternative MCP config path |

Invalid or non-positive environment values fall back to defaults; CLI flags are validated strictly. `load_config()` resolves the workspace to an absolute path, requires an existing directory, and substitutes it for `${MCP_WORKSPACE_PATH}` in `mcp.json` without modifying the file on disk.

### MCP tool inspection

```bash
uv run python -m agent.mcp_inspect --workspace ./src/workspace
```

Connects to the configured MCP servers and prints each tool's name, description and input schema. The utility defaults `--workspace` to `src/workspace`; pass an existing directory explicitly if you run it from elsewhere.

## Testing

```bash
uv sync --frozen
uv run pytest
```

Recorded local run (Python 3.12, Windows): **118 passed** in ~31 s. No network, Ollama daemon or MCP server is contacted — the LLM, MCP client and network boundaries are faked.

| Area | Test file | Coverage |
| --- | --- | --- |
| Config and policy | `tests/test_config.py` | Default `mcp.json` portability, workspace injection, `AGENT_MCP_CONFIG` override, malformed config rejection, env parsing/fallbacks, read-only vs risky tools |
| LLM adapter | `tests/test_llm.py` | Tool schema conversion, message role/tool-call serialisation, multiple tool calls parsed, deterministic options, timeout validation |
| MCP adapter | `tests/test_mcp_client.py` | Idempotent connect, connect error wrapping and cleanup, disconnect, tool listing, text joining, `is_error` propagation, exception wrapping |
| Agent loop | `tests/test_agent.py` | Single-call round trip with unique IDs, multi-call execution, unique IDs across turns, error propagation, exception handling, approval allow/deny/fail-closed, blocking LLM offload, step cap, runtime timeout, recursion limit, content extraction |
| CLI | `tests/test_cli.py` | Argument parsing/validation, model/workspace/approval wiring, timeout wiring, MCP connect shared deadline and disconnect, interrupt/error exit codes, interactive prompt parsing, `--yes`, handler injection |

CI (`.github/workflows/ci.yml`) runs on Python 3.12: `uv sync --frozen`, byte-compiles `src` and `tests`, then runs `uv run pytest`.

**Not covered by the automated suite:** live Ollama generation and tool calling, real MCP server processes (`npx`/`uvx` launches), filesystem/git tool behaviour on real repositories, and end-to-end task quality.

## Limitations

- **Live execution is unverified by the tests.** Whether `@modelcontextprotocol/server-filesystem` and `mcp-server-git` work with the configured commands on every OS, and how well a given model uses the tools, were not exercised by the mocked suite.
- **Policy-level, not OS-level, safety.** No container or sandbox; approved tools and MCP servers run with your permissions. `--yes` should only be used in trusted, throwaway workspaces.
- **Prompt injection from file contents and tool output remains a risk.**
- **Single-process CLI with no persistence.** No resume, multi-agent orchestration, memory across runs, audit log of approvals, or structured streaming output. The final answer is printed once at the end.
- Tool calls run sequentially within a turn; no retries, batching or parallelism.
- No built-in model download management; the configured Ollama model must already be pulled.

## Future improvements

- Optional sandboxed execution (container or restricted user) for MCP servers and a workspace write-allowlist enforced in the agent itself.
- Persistent run transcripts and an approval audit log.
- Streaming model output and token/cost accounting.
- Configurable approval policies per tool/argument pattern (for example allow `git_commit` but never `write_file` outside a directory).
- Integration tests that launch the real MCP servers in CI and a small scripted task to measure model tool-use quality.

## License

MIT — see [`LICENSE`](LICENSE).

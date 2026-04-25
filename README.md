# Site Reliability Engineer & Incident Response AI Agent

An AI agent that ingests server logs, reasons about what's failing, summarizes likely root causes, and triggers incident alerts through external systems.

Built on **LangGraph** with **local LLMs** (Ollama) and **MCP** for external actions.

## Architecture

| Component | Choice | Role |
| --- | --- | --- |
| Agent framework | LangGraph (React agent, `AgentState` as working memory) | Plans and routes tool calls |
| Reasoning LLM | Qwen 2.5 7B via Ollama (local) | Decides which tool to call and when |
| Task-specific LLM | Llama 3.2 3B via Ollama (local) | Summarizes error logs → root-cause JSON |
| External actions | MCP (Slack) | Posts incident alerts |
| Log source | [Loghub BGL](https://github.com/logpai/loghub): Blue Gene/L supercomputer logs | 4.75M real log lines across 214 days |


## Roadmap

- [x] **Component 1: Data ingestion & processing** *(below)*
- [x] **Component 2: Custom LangGraph tools** *(below)*
- [x] **Component 3: LLM-driven stack-trace analysis** *(below)*
- [x] **Component 4: External alerting via MCP (Slack)** *(below)*

---

## Component 1: Data ingestion & processing

**Dataset.** [Loghub BGL](https://zenodo.org/records/8196385): ~709 MiB of raw text logs from the Blue Gene/L supercomputer at Lawrence Livermore National Labs, spanning 214.7 days and 4.75M lines. Chosen over the HDFS dataset for two reasons: BGL has genuine severity levels (`INFO / WARNING / ERROR / FATAL / SEVERE / FAILURE`) baked into the log format, which maps directly onto the agent's severity-filtering tool; and BGL's error messages are rich enough for an LLM to reason about per-line, whereas HDFS anomalies are session-sequence patterns where individual lines look normal in isolation.

Raw logs live in `data/raw/BGL.log` (gitignored: re-downloadable from the Zenodo link above).

**Parser.** [`parse_bgl.py`](./parse_bgl.py) streams the raw log line by line (constant memory, regardless of input size), extracts a structured record per line, optionally slices to a fixed time window, and writes `data/processed/system_logs.json`. Because BGL is chronologically sorted, the parser exits as soon as it passes the end of the window: no need to scan the remaining ~700 MiB.

**Output schema**: one JSON record per log line:

```json
{
  "timestamp":    "2005-06-04T00:24:32.398284",
  "severity":     "FATAL",
  "service_name": "APP",
  "message":      "ciod: failed to read message prefix on control stream (CioStream socket to 172.16.96.116:33399",
  "node":         "R23-M1-N8-I:J18-U11",
  "label":        "APPREAD"
}
```

| Field | Source in raw log | Purpose |
| --- | --- | --- |
| `timestamp` | Field 5 (microsecond precision, ISO 8601 normalized) | Drives `get_recent_logs` time-window queries |
| `severity` | Field 9 | Drives `get_logs_by_severity` filtering |
| `service_name` | Field 8 (BGL "Component": `KERNEL`, `APP`, `DISCOVERY`, etc.) | Identifies which subsystem raised the event |
| `message` | Field 10 onward (rest of line preserved intact) | Input to `analyze_stack_trace` and Slack alert body |
| `node` | Field 4 (rack–midplane–node–card identifier) | Makes alerts actionable: tells SRE *which node* to look at |
| `label` | Field 1 (`-` = normal, otherwise an alert category) | Ground-truth anomaly tag for validating Component 3 output during development |

I found malformed lines (roughly 10 out of 4.75M, where unusual whitespace inside a message broke field alignment). These are skipped rather than rescued: a 99.9998% yield is fine for this purpose.

**Running the parser.**

```bash
python parse_bgl.py                      # default: first 48 hours of the log
python parse_bgl.py --hours 24           # first 24 hours only
python parse_bgl.py --hours 168 --start 2005-06-04   # custom window
```

The script prints per-severity counts and the output file size when it's done, e.g.:

![Sample parsed log records from system_logs.json](./data-output.png)

Processed JSON lives in `data/processed/` (gitignored: reproducible from `parse_bgl.py`).

---

## Component 2: Custom LangGraph tools & agent scaffolding

Component 2 stands up the agent itself: a ReAct-style LangGraph with two custom tools the reasoning LLM can call to query the parsed log store.

**Tools**: [`tools.py`](./tools.py): each decorated with `@tool` so LangGraph exposes them to the model. The docstrings are the LLM's contract: they dictate when and how the model will choose each tool, so they are written precisely rather than decoratively.

| Tool | Signature | What it does |
| --- | --- | --- |
| `get_recent_logs` | `(time_window_mins: int) -> list[dict]` | Returns log entries from the most recent N minutes of the dataset. Because BGL is historical (2005), "recent" is measured relative to the latest timestamp in the parsed file, not wall-clock time. |
| `get_logs_by_severity` | `(severity: str, limit: int) -> list[dict]` | Returns up to `limit` entries matching a severity level (`INFO`, `WARNING`, `ERROR`, `FATAL`, `SEVERE`, `FAILURE`). Returns the most-recent matches, ordered oldest-to-newest for readability. |

The log file is loaded once and cached via `functools.lru_cache`; timestamps are pre-parsed to `datetime` objects on first load so filtering is a simple comparison rather than a re-parse per call.

**Agent**: [`agent.py`](./agent.py): a minimal LangGraph ReAct loop:

```
          ┌──────────────┐
START ──► │  assistant   │ ◄──┐
          │ (Qwen)  │    │
          └──────┬───────┘    │
                 │            │
          tools_condition     │
                 │            │
         ┌───────┴──────┐     │
         ▼              ▼     │
      ┌───────┐      (END)    │
      │ tools │               │
      └───┬───┘               │
          └───────────────────┘
```

- **`AgentState`**: a `TypedDict` with a single `messages` field (`Annotated[list[AnyMessage], add_messages]`) so each turn appends to the conversation. Extra state fields like `error_logs` or `root_cause` were considered but skipped: in a ReAct loop, tool outputs already flow between nodes via the `messages` list (as `ToolMessage` entries), so separate state fields would be redundant.
- **`assistant()` node**: prepends a system prompt describing the tools and their preferred uses, then invokes `ChatOllama(model="qwen2.5:7b", temperature=0)` with tools bound. `temperature=0` is deliberate: tool routing should be deterministic, not creative.
- **`build_graph()`**: wires `START → assistant → tools_condition → tools → assistant`. `tools_condition` (from `langgraph.prebuilt`) routes to the tools node when the LLM emits a tool call, or to `END` when it returns a final answer.

**Running the agent.**

```bash
ollama pull qwen2.5:7b      # ~4.7 GB
python agent.py
```

When this Component first stood up, `__main__` exercised a single tool call (*"Show me the 5 most recent FATAL log entries"*) to verify the loop end-to-end. Expected output shape for that original sanity-check prompt:

```
================================ Human Message =================================
Show me the 5 most recent FATAL log entries.
================================== Ai Message ==================================
Tool Calls:
  get_logs_by_severity
  Args:
    severity: FATAL
    limit: 5
================================= Tool Message =================================
[{"timestamp": "2005-06-05T15:...", "severity": "FATAL", ...}, ...]
================================== Ai Message ==================================
Here are the 5 most recent FATAL log entries: ...
```

Component 3 and 4 later extend `__main__` to chain multiple tools: see those sections below.

**First call is slow**: Ollama cold-starts the model on the first invocation. Subsequent calls are fast.

---

## Component 3: LLM-driven stack-trace analysis

Component 3 introduces a *second* LLM into the loop: a smaller, task-specific summarization model that converts a batch of raw error logs into a structured root-cause hypothesis. The reasoning model (Qwen 2.5 7B) decides *when* to escalate to root-cause analysis; the summarization model (Llama 3.2 3B) does the actual log → JSON translation.

This dual-LLM split mirrors a common production pattern: use a stronger general-purpose model for orchestration and a cheaper specialized model for repetitive narrow tasks: and keeps the reasoning LLM's context lean.

**New tool: [`analyze_stack_trace`](./tools.py)**, decorated with `@tool` so the agent can call it just like the Component 2 query tools:

| Field | Type | Source |
| --- | --- | --- |
| `RootCauseHypothesis` | `str` | LLM output (one-sentence guess at the underlying cause) |
| `RecommendedFix` | `str` | LLM output (one-sentence remediation) |
| `AffectedNodes` | `list[str]` | Computed locally from the input logs' `node` field: no LLM round-trip needed for a deterministic value |

The tool builds a strict-JSON prompt asking Llama 3.2 3B to return *only* `{"RootCauseHypothesis": "...", "RecommendedFix": "..."}`, then parses the response defensively:

1. Try `json.loads(text)`.
2. On failure, regex-extract the first `{...}` block and parse that.
3. On further failure, return `<parse failed>` sentinels rather than crashing the agent.

This mirrors the defensive pattern small local LLMs require: Llama 3.2 3B in particular emits stray markdown fences and explanatory prose around its JSON often enough that strict parsing alone is unreliable.

**Workflow chaining.** The reasoning LLM doesn't naturally know to chain `get_logs_by_severity → analyze_stack_trace`. The system prompt in `agent.py` includes an explicit two-step example showing the expected sequence, plus a "you MUST chain two tool calls" directive. Without this, smaller reasoning models stop after the first tool call and never invoke the analyzer.

**Model sizing: a real tradeoff.** This Component surfaced a concrete cost/capability curve on CPU-only hardware:

| Model | Chains tools reliably? | CPU latency per chain |
| --- | --- | --- |
| `qwen3:8b` | ✅ Yes | 20–40+ minutes (verbose `<think>` blocks) |
| `qwen2.5:7b` | ✅ Yes | 5–15 minutes |
| `qwen2.5:3b` | ❌ Stops after first tool call | 1–3 minutes |

`qwen2.5:7b` was chosen as the reasoning LLM for the right balance of chain-following reliability and inference speed without GPU acceleration.

**Sample output**: the agent successfully chained both tools and produced:

```json
{
  "RootCauseHypothesis": "The server experienced a panic in the kernel, likely due to an error in the system's memory management or register handling.",
  "RecommendedFix": "Run a thorough diagnostic test on the system's memory and registers to identify and fix any potential issues that may have led to the panic.",
  "AffectedNodes": ["R10-M0-N1-C:J14-U11"]
}
```

This is sensible analysis for the input logs: they contained kernel register dumps (`lr:00118244 cr:42424844 ...`) and a literal `"rts panic! - stopping execution"` line.

**Running Component 3.**

```bash
ollama pull qwen2.5:7b      # ~4.7 GB
ollama pull llama3.2:3b     # ~2 GB
python agent.py
```

The `__main__` block sends a two-step prompt and streams each message as it's produced, so progress is visible per node instead of blocking on the whole chain. (Component 4's MCP integration later promotes this to async `app.astream(...)`, since MCP tool discovery is async.)

---

## Component 4: External alerting via MCP

Component 4 wires the agent to an external incident-notification channel via the [Model Context Protocol](https://modelcontextprotocol.io/). **Slack** was chosen over GitHub Issues for a more realistic "ops channel" alerting aesthetic.

**Architecture.** The agent doesn't call the Slack API directly. Instead, it launches a Slack MCP server as a local subprocess and speaks the MCP stdio protocol to it. LangGraph's `MultiServerMCPClient` (from [`langchain-mcp-adapters`](https://github.com/langchain-ai/langchain-mcp-adapters)) discovers the server's tools and exposes them as regular LangChain tools the reasoning LLM can bind to alongside our custom ones.

**Slack app.** A minimal "SRE Agent" Slack app was created at [api.slack.com/apps](https://api.slack.com/apps) with the following bot token scopes:

- `chat:write`: post messages as the bot.
- `chat:write.public`: post to channels without being explicitly invited.
- `channels:read`: list channels.

After installing the app to the workspace, Slack issued a Bot User OAuth token (`xoxb-...`). The bot was invited to `#incidents`, where all agent-generated alerts will land.

**Secrets.** The bot token, team ID, and target channel ID are kept in a gitignored `.env`:

```
SLACK_BOT_TOKEN=xoxb-...
SLACK_TEAM_ID=T...
SLACK_CHANNEL_ID=C...
```

**Smoke test: [`slack_smoke_test.py`](./slack_smoke_test.py).** Before touching `agent.py`, we verify the Slack/MCP plumbing end-to-end in isolation so that when the integration later fails we know the failure is in the agent wiring, not in Slack auth or MCP transport. The script:

1. Spawns `npx -y @modelcontextprotocol/server-slack` as an MCP subprocess.
2. Connects via `MultiServerMCPClient` over stdio.
3. Lists the tools the server exposes (`slack_post_message`, `slack_list_channels`, etc.).
4. Calls `slack_post_message` to post a test message to `#incidents`.

```bash
python slack_smoke_test.py
```

A Windows note: Python's `subprocess` needs the `.cmd` suffix to resolve `npx` correctly, so the script uses `NPX = "npx.cmd" if sys.platform == "win32" else "npx"`.

![Bot posting to #incidents from the MCP smoke test](./invite-agent.png)

**Agent integration.** With the smoke test passing, [`agent.py`](./agent.py) was refactored to async so the MCP-discovered Slack tools can be bound alongside the local ones:

- `setup_tools()`: an async function that spawns the MCP server via `MultiServerMCPClient`, awaits `get_tools()`, and returns local + MCP tools combined.
- `build_graph()`: also async, awaits `setup_tools()` before binding tools to the LLM. The `assistant()` node is now a closure inside `build_graph()` so it captures the runtime-discovered tools.
- `main()`: drives the chain via `app.astream(..., stream_mode="values")`, the async sibling of the sync stream used in earlier Components.

**Avoiding an extra LLM round-trip on alert formatting.** The agent could in principle compose the Slack message body itself from `RootCauseHypothesis` / `RecommendedFix` / `AffectedNodes`, but that would add an extra reasoning turn (~30–60s on CPU) and produce inconsistent message shapes between alerts. Instead, `analyze_stack_trace` now also returns a `SlackBody` field: a pre-formatted Slack-flavored markdown string built deterministically by a Python helper (`_format_slack_body` in [`tools.py`](./tools.py)). The system prompt instructs the LLM to pass `SlackBody` directly as the `text` argument to `slack_post_message`. No extra inference cost, consistent formatting, testable in isolation.

**Workflow chain.** The system prompt's routing rules now describe the full incident-report workflow:

```
get_logs_by_severity → analyze_stack_trace → slack_post_message
```

The `__main__` test prompt exercises exactly this chain on the 10 most recent FATAL logs and posts the resulting alert to the channel ID from `.env`.

**Running.**

```bash
ollama pull qwen2.5:7b      # ~4.7 GB
ollama pull llama3.2:3b     # ~2 GB
python agent.py
```

The script prints `Total chain time: Xs` when finished.

**Verified end-to-end.** A single chain run on the BGL FATAL logs successfully posted this incident alert to `#incidents`:

![Posted incident alert in #incidents](./slack-msg.png)

The agent's final user-facing reply matched the Slack message body:

> **Root Cause Hypothesis:** A kernel panic occurred due to an unhandled exception in the rts (real-time scheduler) component of the system.
>
> **Recommended Fix:** Verify and update the real-time scheduler component to handle exceptions properly, and restart the system if necessary.
>
> **Affected Nodes:** `R10-M0-N1-C:J14-U11`

---

## Performance & observability

End-to-end runs are traced with [LangSmith](https://smith.langchain.com), which auto-instruments every LangChain primitive (LLM calls, `@tool` invocations, and LangGraph nodes) once the relevant env vars are set. No code changes: just three lines added to `.env`:

```
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=lsv2_pt_...
LANGSMITH_PROJECT=sre-agent
```

![LangSmith-trace](./langsmith-trace.png)

A representative end-to-end incident-report run on **CPU-only hardware** (no GPU acceleration), `limit=5` FATAL logs:

| Step | Wall time | Tokens | Notes |
| --- | --- | --- | --- |
| `assistant` turn 1 (decide → `get_logs_by_severity`) | 331 s | 1.9 K | Mostly prompt processing of system prompt + 11 tool schemas |
| `get_logs_by_severity` (Python) | 0.7 s | : | Cached log read + filter |
| `assistant` turn 2 (decide → `analyze_stack_trace`) | 274 s | 3.0 K | Generating the 5-log dict array as the tool argument |
| `analyze_stack_trace` (Llama 3.2 3B) | 46 s | 544 | Cold-start + summarization |
| `assistant` turn 3 (decide → `slack_post_message`) | ~50 s | 3.3 K | Output is just channel_id + pre-formatted text |
| `slack_post_message` (MCP subprocess) | 1.7 s | : | RPC + Slack API |
| `assistant` turn 4 (final user-facing reply) | 200 s | 4.0 K | : |
| **Total** | **~17 min** | **12.8 K** | Single end-to-end chain on CPU |

**The dominant cost is Qwen 2.5 7B prompt processing on CPU**, measured at roughly 5.7 tokens/second. Output generation is even slower. Llama 3.2 3B finishes its summarization in 46 s end-to-end despite being a separate model: being 3B not 7B, and only seeing the log rows rather than the full chain context, makes it cheap.

**Pain points discovered during build-out** (worth flagging because they shaped the design):

- **Ollama's default 4096-token context is too small** for a system prompt + 11 tool schemas + a 10-log ToolMessage. Hitting that ceiling causes silent truncation, lost system prompts, and broken tool calls. Fixed by setting `num_ctx=16384` on `ChatOllama`.
- **3B-class reasoning models cannot reliably chain two tool calls.** `qwen2.5:3b` consistently stopped after the first tool invocation, even with explicit workflow examples in the system prompt and tool names called out in the user prompt. 7B is the smallest size that chains reliably here.
- **Generating large structured tool arguments dominates inference time.** When the LLM has to emit 5–10 log dicts as the `error_logs` argument to `analyze_stack_trace`, that argument generation is the slowest single step. Smaller `limit` values translate directly to shorter chains.
- **MCP tool schemas inflate every prompt.** The Slack MCP server exposes ~8 tools, all of which get attached to every assistant turn alongside the local 3. On CPU this is a meaningful tax; on GPU it would be invisible.

---

## Future work

- **GPU acceleration.** Every pain point above shrinks dramatically on a CUDA-capable GPU. NVIDIA-equipped machines run `qwen2.5:7b` at roughly 50–100 tok/s, putting the full chain under one minute. On Intel iGPUs, [IPEX-LLM](https://github.com/intel-analytics/ipex-llm) provides a similar speedup via SYCL/oneAPI but with a heavier setup; this is the most realistic next step for the development machine used to build this.
- **Hosted model APIs.** Routing the reasoning LLM through a free [OpenRouter](https://openrouter.ai) tier (or a managed Anthropic / OpenAI API) would eliminate local-inference latency entirely while keeping the architecture intact: `ChatOllama(...)` becomes `ChatOpenAI(...)` or `ChatAnthropic(...)` and everything else stays the same.
- **Streaming log ingestion.** The current parser operates on a static file slice. Wiring `parse_bgl.py`-style record extraction to a real log stream (e.g., a tail-following socket or an OpenTelemetry collector) would make the agent useful against live infrastructure rather than a frozen 2005 dataset.
- **Expanded toolset and MCP integrations.** Add tools for metric queries (Prometheus), runbook lookups, and ticket creation. The MCP layer makes wiring each new external system mechanical: discover via `MultiServerMCPClient`, then bind alongside the local tools.

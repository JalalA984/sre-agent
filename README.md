# Site Reliability Engineer & Incident Response AI Agent

An AI agent that ingests server logs, reasons about what's failing, summarizes likely root causes, and triggers incident alerts through external systems — built on **LangGraph** with **local LLMs** (Ollama) and **MCP** for external actions.

## Architecture

| Component | Choice | Role |
| --- | --- | --- |
| Agent framework | LangGraph (React agent, `AgentState` as working memory) | Plans and routes tool calls |
| Reasoning LLM | Qwen 3 8B via Ollama (local) | Decides which tool to call and when |
| Task-specific LLM | Llama 3.2 3B via Ollama (local) | Summarizes error logs → root-cause JSON |
| External actions | MCP (Slack or GitHub) | Posts incident alerts |
| Log source | [Loghub BGL](https://github.com/logpai/loghub) — Blue Gene/L supercomputer logs | 4.75M real log lines across 214 days |

Defaults to free, locally-hosted LLMs — no paid API calls required.

## Roadmap

- [x] **Phase 1 — Data ingestion & processing** *(below)*
- [x] **Phase 2 — Custom LangGraph tools** *(below)*
- [ ] Phase 3 — LLM-driven stack-trace analysis (`analyze_stack_trace`)
- [ ] Phase 4 — External alerting via MCP (Slack / GitHub)

---

## Phase 1 — Data ingestion & processing

**Dataset.** [Loghub BGL](https://zenodo.org/records/8196385) — ~709 MiB of raw text logs from the Blue Gene/L supercomputer at Lawrence Livermore National Labs, spanning 214.7 days and 4.75M lines. Chosen over HDFS because BGL has genuine severity levels (`INFO / WARNING / ERROR / FATAL / SEVERE / FAILURE`) baked into the log format — which maps directly onto the agent's severity-filtering tool — and its error messages are rich enough for an LLM to reason about per-line, which HDFS's session-pattern anomalies are not.

Raw logs live in `data/raw/BGL.log` (gitignored — re-downloadable from the Zenodo link above).

**Parser.** [`parse_bgl.py`](./parse_bgl.py) streams the raw log line by line (constant memory, regardless of input size), extracts a structured record per line, optionally slices to a fixed time window, and writes `data/processed/system_logs.json`. Because BGL is chronologically sorted, the parser exits as soon as it passes the end of the window — no need to scan the remaining ~700 MiB.

**Output schema** — one JSON record per log line:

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
| `service_name` | Field 8 (BGL "Component" — `KERNEL`, `APP`, `DISCOVERY`, etc.) | Identifies which subsystem raised the event |
| `message` | Field 10 onward (rest of line preserved intact) | Input to `analyze_stack_trace` and Slack alert body |
| `node` | Field 4 (rack–midplane–node–card identifier) | Makes alerts actionable — tells SRE *which node* to look at |
| `label` | Field 1 (`-` = normal, otherwise an alert category) | Ground-truth anomaly tag for validating Phase 3 output during development |

Malformed lines (roughly 10 out of 4.75M, where unusual whitespace inside a message broke field alignment) are skipped rather than rescued — a 99.9998% yield is fine for this purpose.

**Running the parser.**

```bash
python parse_bgl.py                      # default: first 48 hours of the log
python parse_bgl.py --hours 24           # first 24 hours only
python parse_bgl.py --hours 168 --start 2005-06-04   # custom window
```

The script prints per-severity counts and the output file size when it's done, e.g.:

```
Window:  2005-06-03T15:42:50.363779 → 2005-06-05T15:42:50.363779
Kept:    47,291 rows
Skipped: 0 malformed rows
By severity:
  INFO       34,102
  FATAL      11,845
  ERROR         923
  WARNING       312
  SEVERE        109
  FAILURE         0

Wrote data/processed/system_logs.json (15.4 MiB)
```

Processed JSON lives in `data/processed/` (gitignored — reproducible from `parse_bgl.py`).

---

## Phase 2 — Custom LangGraph tools & agent scaffolding

Phase 2 stands up the agent itself: a ReAct-style LangGraph with two custom tools the reasoning LLM can call to query the parsed log store.

**Tools** — [`tools.py`](./tools.py) — each decorated with `@tool` so LangGraph exposes them to the model. The docstrings are the LLM's contract: they dictate when and how the model will choose each tool, so they are written precisely rather than decoratively.

| Tool | Signature | What it does |
| --- | --- | --- |
| `get_recent_logs` | `(time_window_mins: int) -> list[dict]` | Returns log entries from the most recent N minutes of the dataset. Because BGL is historical (2005), "recent" is measured relative to the latest timestamp in the parsed file, not wall-clock time. |
| `get_logs_by_severity` | `(severity: str, limit: int) -> list[dict]` | Returns up to `limit` entries matching a severity level (`INFO`, `WARNING`, `ERROR`, `FATAL`, `SEVERE`, `FAILURE`). Returns the most-recent matches, ordered oldest-to-newest for readability. |

The log file is loaded once and cached via `functools.lru_cache`; timestamps are pre-parsed to `datetime` objects on first load so filtering is a simple comparison rather than a re-parse per call.

**Agent** — [`agent.py`](./agent.py) — a minimal LangGraph ReAct loop:

```
          ┌──────────────┐
START ──► │  assistant   │ ◄──┐
          │ (Qwen 3 8B)  │    │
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

- **`AgentState`** — a `TypedDict` with a single `messages` field (`Annotated[list[AnyMessage], add_messages]`) so each turn appends to the conversation. Additional state fields (`error_logs`, `root_cause`) will be introduced in Phase 3 when they actually carry data between nodes.
- **`assistant()` node** — prepends a system prompt describing the tools and their preferred uses, then invokes `ChatOllama(model="qwen3:8b", temperature=0)` with tools bound. `temperature=0` is deliberate: tool routing should be deterministic, not creative.
- **`build_graph()`** — wires `START → assistant → tools_condition → tools → assistant`. `tools_condition` (from `langgraph.prebuilt`) routes to the tools node when the LLM emits a tool call, or to `END` when it returns a final answer.

**Running the agent.**

```bash
# One-time: pull the reasoning model (~5 GB)
ollama pull qwen3:8b

python agent.py
```

The included `__main__` block sends *"Show me the 5 most recent FATAL log entries"* and pretty-prints every message in the final state. Expected output shape:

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

**First call is slow** — Ollama cold-starts Qwen 3 on the first invocation. Subsequent calls are fast. Qwen 3 also emits `<think>` reasoning blocks in its output; LangGraph handles them transparently.

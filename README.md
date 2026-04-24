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
- [ ] Phase 2 — Custom LangGraph tools (`get_recent_logs`, `get_logs_by_severity`)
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

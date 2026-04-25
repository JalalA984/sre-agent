"""LangGraph tools for querying logs and analyzing root causes.

Three `@tool`-decorated functions are exposed to the agent:
- `get_recent_logs`, `get_logs_by_severity`: read the parsed BGL log store.
- `analyze_stack_trace`: hand a batch of error rows to a second LLM (Llama 3.2 3B)
  and return a structured root-cause hypothesis plus a Slack-ready alert body.

The `@tool` decorator surfaces each function's docstring to the reasoning LLM
as the contract for when and how to call it; keep them precise rather than
decorative.
"""

import json
import re
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path

from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

LOGS_PATH = Path("data/processed/system_logs.json")

VALID_SEVERITIES = {"INFO", "WARNING", "ERROR", "FATAL", "SEVERE", "FAILURE"}

# Task-specific model for root-cause analysis. Lazy: no network call until .invoke().
# Temperature 0.3: some creativity for hypothesis-generation, but not enough to
# drift from the log content.
_ANALYSIS_MODEL = ChatOllama(model="llama3.2:3b", temperature=0.3)


@lru_cache(maxsize=1)
def _load_logs() -> list[dict]:
    """Load logs once per process and pre-parse timestamps for filtering.

    Mutates each row in place to add a `_dt` datetime field. Doing this here
    once (vs reparsing the timestamp string on every filter call) is the whole
    point of the cache: at ~120K rows, repeated `datetime.fromisoformat` calls
    add up. The leading underscore on `_dt` flags it as internal so `_public()`
    can strip it before returning rows to the LLM.
    """
    with LOGS_PATH.open("r", encoding="utf-8") as f:
        rows = json.load(f)
    for r in rows:
        r["_dt"] = datetime.fromisoformat(r["timestamp"])
    return rows


def _public(row: dict) -> dict:
    """Drop internal fields (e.g. `_dt`) before returning rows to the LLM."""
    return {k: v for k, v in row.items() if not k.startswith("_")}


def _format_slack_body(hypothesis: str, fix: str, nodes: list[str]) -> str:
    """Format an incident-alert message body for Slack from analysis fields.

    Bundling formatting into the analyze_stack_trace return value (rather than
    a separate tool) saves an LLM round-trip; the agent passes `SlackBody`
    straight to slack_post_message without composing the body itself.
    """
    nodes_str = ", ".join(f"`{n}`" for n in nodes) if nodes else "(none identified)"
    return (
        ":rotating_light: *SRE Agent: Incident Alert*\n"
        f"*Root cause hypothesis:* {hypothesis}\n"
        f"*Recommended fix:* {fix}\n"
        f"*Affected nodes:* {nodes_str}"
    )


@tool
def get_recent_logs(time_window_mins: int) -> list[dict]:
    """Return log entries from the most recent `time_window_mins` minutes of the dataset.

    The BGL dataset is historical (2005), so "recent" is measured relative to
    the latest timestamp in the parsed log file; NOT the current wall-clock time.

    Args:
        time_window_mins: Size of the lookback window in minutes. Must be a
            positive integer.

    Returns:
        A list of log-entry dicts ordered oldest-to-newest. Each entry has
        keys: `timestamp`, `severity`, `service_name`, `message`, `node`, `label`.
        Returns an empty list if the store is empty.
    """
    rows = _load_logs()
    if not rows:
        return []
    latest = max(r["_dt"] for r in rows)
    cutoff = latest - timedelta(minutes=time_window_mins)
    window = sorted((r for r in rows if r["_dt"] >= cutoff), key=lambda r: r["_dt"])
    return [_public(r) for r in window]


@tool
def get_logs_by_severity(severity: str, limit: int) -> list[dict]:
    """Return log entries matching a given severity level, up to `limit` rows.

    Args:
        severity: Severity to filter by. One of: INFO, WARNING, ERROR, FATAL,
            SEVERE, FAILURE. Case-insensitive.
        limit: Maximum number of entries to return. Must be a positive integer.

    Returns:
        A list of log-entry dicts (up to `limit`) ordered oldest-to-newest.
        Each entry has keys: `timestamp`, `severity`, `service_name`,
        `message`, `node`, `label`. Returns an empty list if no entries
        match or if `severity` is not a recognized level.
    """
    sev = severity.upper().strip()
    if sev not in VALID_SEVERITIES:
        return []
    rows = _load_logs()
    # rows is already chronological; take the tail so `limit` gives the
    # most-recent matches, then return them oldest-to-newest for readability.
    matches = [r for r in rows if r["severity"] == sev][-limit:]
    return [_public(r) for r in matches]


@tool
def analyze_stack_trace(error_logs: list[dict]) -> dict:
    """Hypothesize the root cause of a batch of error-level log entries.

    Call this AFTER fetching error logs with `get_logs_by_severity` or
    `get_recent_logs`. Typically run on 5-20 entries of FATAL, ERROR, or
    SEVERE severity. Passing hundreds of entries will exceed the
    summarization model's context window.

    Args:
        error_logs: A list of log-entry dicts as returned by the other tools.
            Each entry should contain at least `message`, `severity`,
            `service_name`, and `node` keys.

    Returns:
        A dict with keys:
        - `RootCauseHypothesis` (str): one-sentence best guess at the cause.
        - `RecommendedFix` (str): one-sentence suggested remediation.
        - `AffectedNodes` (list[str]): unique `node` values from the input logs,
          for targeting an incident alert.
        - `SlackBody` (str): a pre-formatted incident-alert message body. Pass
          this directly as the `text` argument to `slack_post_message`.
    """
    affected_nodes = sorted({r.get("node", "") for r in error_logs if r.get("node")})

    prompt = (
        "You are an SRE incident-analysis engine.\n"
        "Given the following server error log entries, hypothesize the most likely "
        "root cause and a recommended fix.\n"
        "Return ONLY valid JSON with this exact structure:\n"
        '{"RootCauseHypothesis": "<one sentence>", "RecommendedFix": "<one sentence>"}\n'
        "No explanations, no extra fields, no markdown fences.\n\n"
        f"Log entries:\n{json.dumps(error_logs, ensure_ascii=False)}"
    )

    response = _ANALYSIS_MODEL.invoke([HumanMessage(content=prompt)])
    text = getattr(response, "content", str(response))

    # Llama 3.2 3B is unreliable about pure-JSON output: it often wraps responses
    # in markdown fences or adds explanatory prose, breaking strict parsing.
    # Three-tier defense: (1) try strict json.loads, (2) regex-extract the first
    # `{...}` block and parse that, (3) fall back to an empty dict (caller
    # substitutes `<parse failed>` sentinels) so the agent still has something
    # to return rather than crashing the chain.
    try:
        parsed = json.loads(text)
    except Exception:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        try:
            parsed = json.loads(match.group(0)) if match else {}
        except Exception:
            parsed = {}

    hypothesis = parsed.get("RootCauseHypothesis", "<parse failed>")
    fix = parsed.get("RecommendedFix", "<parse failed>")
    return {
        "RootCauseHypothesis": hypothesis,
        "RecommendedFix": fix,
        "AffectedNodes": affected_nodes,
        "SlackBody": _format_slack_body(hypothesis, fix, affected_nodes),
    }

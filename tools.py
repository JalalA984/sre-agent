"""LangGraph tools for querying the parsed BGL log store.

`@tool` decorator exposes these functions to the agent; their docstrings
are the LLM's contract for when and how to call them; keep them precise.
"""

import json
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path

from langchain_core.tools import tool

LOGS_PATH = Path("data/processed/system_logs.json")

VALID_SEVERITIES = {"INFO", "WARNING", "ERROR", "FATAL", "SEVERE", "FAILURE"}


@lru_cache(maxsize=1)
def _load_logs() -> list[dict]:
    """Load logs once per process and pre-parse timestamps for filtering."""
    with LOGS_PATH.open("r", encoding="utf-8") as f:
        rows = json.load(f)
    for r in rows:
        r["_dt"] = datetime.fromisoformat(r["timestamp"])
    return rows


def _public(row: dict) -> dict:
    """Drop internal fields (e.g. `_dt`) before returning rows to the LLM."""
    return {k: v for k, v in row.items() if not k.startswith("_")}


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

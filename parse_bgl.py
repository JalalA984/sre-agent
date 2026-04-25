"""Parse raw BGL supercomputer logs into structured JSON for the SRE agent.

Input:  data/raw/BGL.log           (~709 MiB, 4.75M lines from Loghub)
Output: data/processed/system_logs.json

Usage:
    python parse_bgl.py                   # default: first 48 hours of the log
    python parse_bgl.py --hours 24
    python parse_bgl.py --hours 168 --start 2005-06-03
"""

import argparse
import json
import re
from datetime import datetime, timedelta
from pathlib import Path

RAW_LOG = Path("data/raw/BGL.log")
OUT_JSON = Path("data/processed/system_logs.json")

# Whitelist of legitimate BGL severity values. Lines whose field-9 value is not
# in this set are parser collisions (a message containing unexpected whitespace
# pushed an unrelated token into the severity slot): roughly 10 of 4.75M rows.
VALID_SEVERITIES = {"INFO", "WARNING", "ERROR", "FATAL", "SEVERE", "FAILURE"}

# BGL uses a non-standard datetime format: 2005-06-04-00.24.32.398284
DT_PATTERN = re.compile(r"^(\d{4})-(\d{2})-(\d{2})-(\d{2})\.(\d{2})\.(\d{2})\.(\d{6})$")


def parse_dt(token: str) -> datetime | None:
    """Parse a BGL-format timestamp token into a `datetime`, or None if malformed."""
    m = DT_PATTERN.match(token)
    if not m:
        return None
    y, mo, d, h, mi, s, us = (int(x) for x in m.groups())
    return datetime(y, mo, d, h, mi, s, us)


def parse_line(line: str):
    """Split one BGL log line into (entry_dict, datetime), or None if malformed."""
    # maxsplit=9 keeps the 10th field (the message) intact even when it contains
    # spaces, colons, or punctuation. Splitting further would shred error text.
    parts = line.rstrip("\n").split(maxsplit=9)
    if len(parts) < 10:
        return None

    label, _epoch, _date, node, dt_token, _location, _type, component, severity, message = parts

    if severity not in VALID_SEVERITIES:
        return None

    dt = parse_dt(dt_token)
    if dt is None:
        return None

    return {
        "timestamp": dt.isoformat(),
        "severity": severity,
        "service_name": component,
        "message": message,
        "node": node,
        # "-" = normal; any other token is BGL's alert category.
        "label": label,
    }, dt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hours", type=int, default=48, help="window size in hours (default: 48)")
    ap.add_argument("--start", type=str, default=None,
                    help="window start as YYYY-MM-DD (default: the first valid timestamp in the log)")
    args = ap.parse_args()

    if not RAW_LOG.exists():
        raise SystemExit(f"Expected {RAW_LOG}: run the download step first.")

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    start_dt = datetime.fromisoformat(args.start) if args.start else None
    end_dt = None
    window = timedelta(hours=args.hours)

    out: list[dict] = []
    skipped = 0
    severity_counts: dict[str, int] = {}

    # errors="replace": BGL is mostly ASCII but has rare non-UTF-8 bytes in some
    # messages; replacing them is safer than crashing two hours into a parse.
    with RAW_LOG.open("r", encoding="utf-8", errors="replace") as fin:
        for line in fin:
            parsed = parse_line(line)
            if parsed is None:
                skipped += 1
                continue
            entry, dt = parsed

            # Anchor the window to the first valid timestamp on the fly so the user
            # doesn't need to know the log's absolute start date.
            if start_dt is None:
                start_dt = dt
            if end_dt is None:
                end_dt = start_dt + window

            if dt < start_dt:
                continue
            # BGL is chronologically sorted, so once we pass end_dt we're done:
            # no reason to stream the remaining ~700 MiB.
            if dt > end_dt:
                break

            out.append(entry)
            severity_counts[entry["severity"]] = severity_counts.get(entry["severity"], 0) + 1

    with OUT_JSON.open("w", encoding="utf-8") as fout:
        json.dump(out, fout, indent=2)

    size_mib = OUT_JSON.stat().st_size / 1024 / 1024
    print(f"Window:  {start_dt.isoformat()} → {end_dt.isoformat()}")
    print(f"Kept:    {len(out):,} rows")
    print(f"Skipped: {skipped:,} malformed rows")
    print("By severity:")
    for sev, n in sorted(severity_counts.items(), key=lambda kv: -kv[1]):
        print(f"  {sev:<8s} {n:>8,}")
    print(f"\nWrote {OUT_JSON} ({size_mib:.1f} MiB)")


if __name__ == "__main__":
    main()

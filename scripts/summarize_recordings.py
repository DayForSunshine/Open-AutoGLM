#!/usr/bin/env python3
"""
Summarize runs recorded with `main.py --record-dir`: success rate per task and
overall. Give several record directories (e.g. one per model) to compare them
side by side on the same tasks.

Usage:
    python scripts/summarize_recordings.py <record dir> [<record dir> ...] [--since TIME]

--since keeps only episodes started at or after TIME (ISO format, e.g.
2026-12-14T09:30:00); scripts/run_tasks.sh passes its own start time so its
summary covers only that run.
"""

import argparse
import glob
import json
import os
import unicodedata
from collections import defaultdict


def load(record_dir: str, since: str | None) -> dict[str, list[dict]]:
    """task -> list of {label, steps, status}, in run order."""
    runs: dict[str, list[dict]] = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(record_dir, "episodes", "*", "episode.json"))):
        with open(path, encoding="utf-8") as f:
            e = json.load(f)
        # started_at is an ISO timestamp, so string comparison orders it correctly
        if since and (e.get("started_at") or "") < since:
            continue
        runs[e["task"]].append(
            {"label": e.get("label"), "steps": len(e.get("steps", [])), "status": e.get("status")}
        )
    return runs


def cell(runs: list[dict]) -> str:
    if not runs:
        return "-"
    marks = "".join({"success": "✓", "fail": "✗"}.get(r["label"], "?") for r in runs)
    ok = [r["steps"] for r in runs if r["label"] == "success"]
    steps = f" {sum(ok) / len(ok):.0f}步" if ok else ""
    return marks + steps


def display_width(s: str) -> int:
    """Terminal columns: CJK and other wide characters take two."""
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)


def pad(s: str, width: int) -> str:
    return s + " " * max(0, width - display_width(s))


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize recorded task runs")
    parser.add_argument("dirs", nargs="+", metavar="record_dir")
    parser.add_argument("--since", help="Only episodes started at or after this ISO time")
    args = parser.parse_args()

    dirs = args.dirs
    data = {d: load(d, args.since) for d in dirs}
    tasks = list(dict.fromkeys(t for d in dirs for t in data[d]))
    if not tasks:
        scope = f" since {args.since}" if args.since else ""
        raise SystemExit(f"No episodes found under {dirs}{scope}")

    names = [os.path.basename(os.path.normpath(d)) for d in dirs]
    width = max(display_width(t) for t in tasks)
    col = max(16, *(display_width(n) for n in names))
    if args.since:
        print(f"Episodes started since {args.since}")
    print("✓ success  ✗ fail  ? not labeled;  N步 = average steps of successful runs\n")
    print(pad("task", width) + "  " + "  ".join(pad(n, col) for n in names))
    for t in tasks:
        print(pad(t, width) + "  " + "  ".join(pad(cell(data[d].get(t, [])), col) for d in dirs))

    print()
    for d, name in zip(dirs, names):
        runs = [r for rs in data[d].values() for r in rs]
        ok = sum(r["label"] == "success" for r in runs)
        fail = sum(r["label"] == "fail" for r in runs)
        unlabeled = len(runs) - ok - fail
        rate = f"{ok / (ok + fail):.0%}" if ok + fail else "n/a"
        print(f"{name}: {ok}/{ok + fail} succeeded ({rate}), {unlabeled} not labeled, {len(runs)} runs")


if __name__ == "__main__":
    main()

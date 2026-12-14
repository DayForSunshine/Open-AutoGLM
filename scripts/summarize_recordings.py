#!/usr/bin/env python3
"""
Summarize runs recorded with `main.py --record-dir`: success rate per task and
overall. Give several record directories (e.g. one per model) to compare them
side by side on the same tasks.

Usage:
    python scripts/summarize_recordings.py <record dir> [<record dir> ...]
"""

import glob
import json
import os
import sys
from collections import defaultdict


def load(record_dir: str) -> dict[str, list[dict]]:
    """task -> list of {label, steps, status}, in run order."""
    runs: dict[str, list[dict]] = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(record_dir, "episodes", "*", "episode.json"))):
        with open(path, encoding="utf-8") as f:
            e = json.load(f)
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


def main() -> None:
    dirs = sys.argv[1:]
    if not dirs:
        sys.exit(__doc__)
    data = {d: load(d) for d in dirs}
    tasks = list(dict.fromkeys(t for d in dirs for t in data[d]))
    if not tasks:
        sys.exit(f"No episodes found under {dirs}")

    names = [os.path.basename(os.path.normpath(d)) for d in dirs]
    width = max(len(t) for t in tasks)
    print("✓ success  ✗ fail  ? not labeled;  N步 = average steps of successful runs\n")
    print(f"{'task':<{width}}  " + "  ".join(f"{n:<16}" for n in names))
    for t in tasks:
        print(f"{t:<{width}}  " + "  ".join(f"{cell(data[d].get(t, [])):<16}" for d in dirs))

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

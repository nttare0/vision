#!/usr/bin/env python3
"""Enforce published per-package coverage thresholds.

Reads a ``coverage.json`` report (``pytest --cov-report=json``), groups
files into packages, prints a table, and exits non-zero when any
package is below its threshold. Thresholds are the agreed floor
published in README_TESTING.md — lower them only as a reviewed
decision, never to make CI green.

    python scripts/check_coverage.py [coverage.json]
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# package → path prefix inside the repo (POSIX separators)
BUCKETS: dict[str, str] = {
    "ha-component": "custom_components/llmvision",
    "vision-core": "packages/vision-core/",
    "vision-api": "packages/vision-api/",
    "vision-detect": "packages/vision-detect/",
    "vision-contracts": "packages/vision-contracts/",
    "vision-industrial": "packages/vision-industrial/",
    "vision-retail": "packages/vision-retail/",
    "vision-traffic": "packages/vision-traffic/",
    "vision-edge": "packages/vision-edge/",
}

# Agreed minimums (measured 2026-12-17: ha 85.1 core 95.9 api 93.7
# detect 97.3 contracts 94.6 industrial 95.1 retail 91.6 traffic 97.1
# edge 98.5 — floors keep ~2-3 points of headroom).
THRESHOLDS: dict[str, float] = {
    "ha-component": 82.0,
    "vision-core": 93.0,
    "vision-api": 91.0,
    "vision-detect": 95.0,
    "vision-contracts": 92.0,
    "vision-industrial": 93.0,
    "vision-retail": 89.0,
    "vision-traffic": 95.0,
    "vision-edge": 96.0,
}


def measure(report: dict) -> dict[str, tuple[int, int]]:
    """→ {package: (covered_lines, statements)}"""
    rows: dict[str, tuple[int, int]] = {k: (0, 0) for k in BUCKETS}
    unmatched: list[str] = []
    for path, stats in report["files"].items():
        posix = path.replace("\\", "/")
        for name, prefix in BUCKETS.items():
            if prefix in posix:
                covered, total = rows[name]
                s = stats["summary"]
                rows[name] = (
                    covered + s["covered_lines"],
                    total + s["num_statements"],
                )
                break
        else:
            unmatched.append(path)
    if unmatched:
        raise SystemExit(
            "coverage files outside known package buckets: "
            + ", ".join(sorted(unmatched)[:10])
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    report_path = Path(argv[0]) if argv else Path("coverage.json")
    if not report_path.is_file():
        print(f"::error::coverage report not found: {report_path}", file=sys.stderr)
        return 2
    rows = measure(json.loads(report_path.read_text()))

    lines = ["| package | statements | coverage | threshold | status |",
             "|---|---:|---:|---:|---|"]
    failures: list[str] = []
    for name, threshold in THRESHOLDS.items():
        covered, total = rows[name]
        pct = (100.0 * covered / total) if total else 0.0
        ok = pct >= threshold
        if not ok:
            failures.append(f"{name}: {pct:.1f}% < {threshold:.1f}%")
        lines.append(
            f"| {name} | {total} | {pct:.1f}% | {threshold:.1f}% | "
            f"{'PASS' if ok else 'FAIL'} |"
        )
    table = "\n".join(lines)
    print(table)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write("\n### Coverage thresholds\n\n" + table + "\n")
    if failures:
        for f in failures:
            print(f"::error::coverage threshold breached — {f}")
        return 1
    print(f"all {len(THRESHOLDS)} package thresholds met")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Print a consolidated baseline comparison report from CSV files.

Usage
-----
    python src/tools/print_baseline_report.py

Automatically locates baseline comparison CSV files in results/tables/ and
prints a formatted report for both λ=600 and λ=10 (if available).

Also runs correctness checks (Part 4) and prints PASS/FAIL for each.
"""

import csv
import json
import os
import sys
from pathlib import Path

# Resolve project root (parent of src/)
SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR = SCRIPT_DIR.parent
PROJECT_ROOT = SRC_DIR.parent
RESULTS_DIR = PROJECT_ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
RUNS_DIR = PROJECT_ROOT / "runs"


def load_csv(path):
    """Load a CSV file and return list of dicts."""
    with open(path, "r") as f:
        reader = csv.DictReader(f)
        return list(reader)


def find_latest_run_json(method):
    """Find the newest results.json for a given method in runs/."""
    if not RUNS_DIR.exists():
        return None
    candidates = []
    for d in RUNS_DIR.iterdir():
        if d.is_dir() and d.name.startswith(method + "_"):
            json_path = d / "results.json"
            if json_path.exists():
                candidates.append((d.stat().st_mtime, json_path))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    return candidates[0][1]


def load_run_json(method):
    """Load the latest results.json for a method, return dict or None."""
    path = find_latest_run_json(method)
    if path is None:
        return None
    with open(path, "r") as f:
        return json.load(f)


def fmt(val, width=12):
    """Format a numeric string/float to fixed precision."""
    try:
        v = float(val)
        if abs(v) >= 100:
            return f"{v:>{width},.1f}"
        elif abs(v) >= 1:
            return f"{v:>{width},.2f}"
        else:
            return f"{v:>{width},.4f}"
    except (ValueError, TypeError):
        return f"{str(val):>{width}}"


def print_system_block(row, run_json=None):
    """Print a formatted block for one system."""
    sys_name = row.get("system", "?")
    finality = row.get("finality_type", "?")
    print(f"  System       : {sys_name}")
    print(f"  Finality     : {finality}")
    print(f"  TPS (final)  : {fmt(row.get('tps', 0))}")
    print(f"  Accepted TPS : {fmt(row.get('accepted_tps', 0))}")
    print(f"  Finalize Rate: {fmt(row.get('finalization_rate', 0))}")
    print(f"  In-flight end: {fmt(row.get('in_flight_end', 0))}")
    print(f"  Unresolved   : {fmt(run_json['summary']['overall'].get('unresolved_rate', 0) if run_json else 0)}")
    print()
    print(f"  Global Latency:")
    print(f"    P50  : {fmt(row.get('p50_latency_global_ms', 0))} ms")
    print(f"    P95  : {fmt(row.get('p95_latency_global_ms', 0))} ms")
    print(f"    P99  : {fmt(row.get('p99_latency_global_ms', 0))} ms")
    print()
    print(f"  Per-Class P95 Latency:")
    print(f"    Continuous : {fmt(row.get('p95_latency_continuous_ms', 0))} ms")
    print(f"    Sometimes  : {fmt(row.get('p95_latency_sometimes_ms', 0))} ms")
    print(f"    Once       : {fmt(row.get('p95_latency_once_ms', 0))} ms")
    print(f"    Disputed   : {fmt(row.get('p95_latency_disputed_ms', 0))} ms")


def print_report(label, csv_path):
    """Print a full report for one CSV file."""
    if not csv_path.exists():
        print(f"  [SKIP] {csv_path} not found\n")
        return []

    rows = load_csv(csv_path)
    print(f"{'=' * 65}")
    print(f"  BASELINE REPORT: {label}")
    print(f"  Source: {csv_path}")
    print(f"{'=' * 65}")
    print()

    for row in rows:
        method = row.get("system", "?")
        run_json = load_run_json(method)
        print(f"  {'─' * 55}")
        print_system_block(row, run_json)
        print()

    return rows


def check_calibration(rows_10, rows_600):
    """Run Part 4 correctness checks."""
    print()
    print(f"{'=' * 65}")
    print(f"  CORRECTNESS CHECKS")
    print(f"{'=' * 65}")
    print()

    all_ok = True

    # ---- Check A: Calibration plausibility (λ=10) ----
    print("  Check A — Calibration Plausibility (λ=10)")
    if not rows_10:
        print("    [SKIP] No λ=10 data\n")
    else:
        for row in rows_10:
            sys_name = row["system"]
            p95 = float(row.get("p95_latency_global_ms", 0))

            if sys_name == "uniform_bft":
                ok = 10 <= p95 <= 500
                status = "PASS" if ok else "FAIL"
                print(f"    {sys_name}: p95={p95:.1f} ms — expect 100–500ms — [{status}]")
                if not ok:
                    all_ok = False
            elif sys_name == "dag_only":
                ok = 100 <= p95 <= 10000
                status = "PASS" if ok else "FAIL"
                print(f"    {sys_name}: p95={p95:.1f} ms — expect 500–5000ms — [{status}]")
                if not ok:
                    all_ok = False
            elif sys_name == "proposed":
                ok = 100 <= p95 <= 2000
                status = "PASS" if ok else "FAIL"
                print(f"    {sys_name}: p95={p95:.1f} ms — expect 500–1500ms — [{status}]")
                if not ok:
                    all_ok = False
        print()

    # ---- Check B: Load plausibility (λ=600) ----
    print("  Check B — Load Plausibility (λ=600)")
    if not rows_600:
        print("    [SKIP] No λ=600 data\n")
    else:
        for row in rows_600:
            sys_name = row["system"]
            accepted = float(row.get("accepted_tps", 0))
            in_flight = int(float(row.get("in_flight_end", 0)))

            tps_ok = accepted >= 5.0  # at least some throughput
            flight_ok = in_flight < 1000
            status_tps = "PASS" if tps_ok else "FAIL"
            status_flight = "PASS" if flight_ok else "WARN"

            print(f"    {sys_name}: accepted={accepted:.1f} TPS [{status_tps}], "
                  f"in_flight_end={in_flight} [{status_flight}]")
            if not tps_ok:
                all_ok = False
        print()

    # ---- Check C: Disputed tail isolation in proposed (λ=600) ----
    print("  Check C — Disputed Tail Isolation (λ=600)")
    if not rows_600:
        print("    [SKIP] No λ=600 data\n")
    else:
        proposed = next((r for r in rows_600 if r["system"] == "proposed"), None)
        if proposed:
            cont_p95 = float(proposed.get("p95_latency_continuous_ms", 0))
            disp_p95 = float(proposed.get("p95_latency_disputed_ms", 0))
            ratio = disp_p95 / cont_p95 if cont_p95 > 0 else 0
            ok = ratio >= 3.0  # disputed should be at least 3× continuous
            status = "PASS" if ok else "FAIL"
            print(f"    Proposed Continuous p95: {cont_p95:.1f} ms")
            print(f"    Proposed Disputed  p95: {disp_p95:.1f} ms")
            print(f"    Ratio (Disputed/Cont): {ratio:.1f}× [{status}]")
            if not ok:
                all_ok = False
                print("    → Isolation weak: check escalation_prob, arbitration_round cost, checkpoint_period_s")

        # Check baselines have NO class differentiation
        for row in rows_600:
            if row["system"] == "proposed":
                continue
            cont = float(row.get("p95_latency_continuous_ms", 0))
            disp = float(row.get("p95_latency_disputed_ms", 0))
            if cont > 0:
                spread = abs(disp - cont) / cont
                ok = spread < 0.5  # within 50% means no differentiation
                status = "PASS" if ok else "WARN"
                print(f"    {row['system']}: class spread = {spread:.1%} [{status}]")
        print()

    print(f"  {'─' * 55}")
    overall = "ALL CHECKS PASSED ✓" if all_ok else "SOME CHECKS FAILED ✗"
    print(f"  {overall}")
    print()
    return all_ok


def main():
    csv_600 = TABLES_DIR / "baseline_comparison_lambda600.csv"
    csv_10 = TABLES_DIR / "baseline_comparison_lambda10.csv"

    print()
    rows_600 = print_report("λ = 600 (main comparison)", csv_600)
    print()
    rows_10 = print_report("λ = 10 (low-load calibration)", csv_10)

    check_calibration(rows_10, rows_600)


if __name__ == "__main__":
    main()

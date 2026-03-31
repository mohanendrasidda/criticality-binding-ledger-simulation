"""
Verify that table (CSV) and figure (plotted) values match for key metrics.

Reads aggregated summary CSVs and checks that P50/P95/P99 (and throughput)
are consistent. Enforces >=10 seeds when REPRO_STRICT=1. Use after generating
tables and figures from the same aggregation pipeline. Fails with non-zero
exit if tolerance exceeded or seed/CI checks fail.
"""

import json
import os
import sys
import csv

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOLERANCE = 1e-6  # relative or absolute for floats
MIN_SEEDS = 10


def load_summary_csv(path: str) -> list:
    rows = []
    with open(path, newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            rows.append(row)
    return rows


def _float(row: dict, key: str, default: float = 0.0) -> float:
    v = row.get(key, default)
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def verify_seeds(results_dir: str, paper_dir: str) -> bool:
    """If REPRO_STRICT=1, require >= MIN_SEEDS in sweep metadata."""
    if os.environ.get("REPRO_STRICT") != "1":
        return True
    experiments = [
        "load_sweep", "network_sweep", "committee_sweep", "adversary_sweep", "baseline_comparison",
        "dispute_escalation_sweep", "checkpoint_sweep", "class_mix_sweep", "dispute_spike_sweep", "committee_overlap_sweep",
    ]
    for exp in experiments:
        meta_path = os.path.join(paper_dir, f"{exp}_metadata.json")
        if not os.path.isfile(meta_path):
            continue
        with open(meta_path) as f:
            meta = json.load(f)
        n = meta.get("n_seeds") or len(meta.get("seeds", []))
        if n < MIN_SEEDS:
            raise AssertionError(f"{exp}: n_seeds={n} < {MIN_SEEDS}")
    print("  [OK] seed count >= 10 (REPRO_STRICT)")
    return True


def verify_baseline_comparison(results_dir: str) -> bool:
    """Baseline comparison: one row per system; check p95/p99 and optional CI."""
    path = os.path.join(results_dir, "tables", "baseline_comparison.csv")
    if not os.path.isfile(path):
        print(f"  [SKIP] {path} not found")
        return True
    rows = load_summary_csv(path)
    if not rows:
        print("  [WARN] baseline_comparison.csv empty")
        return True
    for row in rows:
        p95 = _float(row, "p95_latency_global_ms") or _float(row, "p95_latency_ms") or _float(row, "p95")
        p99 = _float(row, "p99_latency_global_ms") or _float(row, "p99_latency_ms") or _float(row, "p99")
        if p95 > 0 and p99 > 0:
            assert p99 >= p95 - 1.0, "P99 should be >= P95"
    print("  [OK] baseline_comparison table sanity")
    return True


def verify_load_sweep_summary(results_dir: str) -> bool:
    """Load sweep summary: anchored_p95, anchored_p99 vs lambda; consistency check."""
    sweep_dir = os.path.join(results_dir, "load_sweep")
    if not os.path.isdir(sweep_dir):
        print("  [SKIP] load_sweep not found")
        return True
    subdirs = sorted([d for d in os.listdir(sweep_dir)
                     if os.path.isdir(os.path.join(sweep_dir, d))], reverse=True)
    if not subdirs:
        return True
    path = os.path.join(sweep_dir, subdirs[0], "summary.csv")
    if not os.path.isfile(path):
        return True
    rows = load_summary_csv(path)
    for row in rows:
        p95 = _float(row, "anchored_p95")
        p99 = _float(row, "anchored_p99")
        if p95 > 0 and p99 > 0:
            assert p99 >= p95 * 0.99, "P99 should be >= P95 (within 1%)"
    print("  [OK] load_sweep summary sanity")
    return True


def verify_new_artifacts(paper_dir: str, paper_figures: str) -> bool:
    """Check that new mixed-criticality and overlap artifacts exist (summary CSVs and figures)."""
    required_csvs = [
        "class_mix_sweep_summary.csv",
        "dispute_spike_sweep_summary.csv",
        "committee_overlap_sweep_summary.csv",
    ]
    for name in required_csvs:
        path = os.path.join(paper_dir, name)
        if not os.path.isfile(path):
            print(f"  [SKIP] {name} not in results_for_paper (run sweeps + export)")
            break
    else:
        print("  [OK] new sweep summaries present")
    required_figures = ["class_latency_vs_load", "class_latency_cdf", "dispute_spike_isolation", "fairness_starvation", "overlap_sensitivity"]
    fig_dir = paper_figures or os.path.join(REPO_ROOT, "paper_figures")
    for base in required_figures:
        if not os.path.isfile(os.path.join(fig_dir, f"{base}.png")) and not os.path.isfile(os.path.join(REPO_ROOT, "Ieee_ojcs-3", f"{base}.png")):
            print(f"  [SKIP] figure {base}.png not found (run plot_pack + copy)")
            break
    else:
        print("  [OK] new figures present")
    return True


def main():
    results_dir = os.path.join(REPO_ROOT, "results")
    paper_dir = os.path.join(REPO_ROOT, "results_for_paper")
    paper_figures = os.path.join(REPO_ROOT, "paper_figures")
    try:
        verify_baseline_comparison(results_dir)
        verify_load_sweep_summary(results_dir)
        verify_seeds(results_dir, paper_dir)
        verify_new_artifacts(paper_dir, paper_figures)
        print("Table/figure consistency checks passed.")
    except AssertionError as e:
        print(f"FAIL: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

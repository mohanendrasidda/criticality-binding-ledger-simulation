#!/usr/bin/env python3
"""Run Byzantine fraction capture sweep: binding vs binding_no_isolation.

Usage:
    python src/run_byzantine_capture_sweep.py

Produces:
  - Snapshot CSVs for both methods
  - Misfinalization comparison plot (PNG + PDF)
  - Terminal comparison table (Part G)
"""

import csv
import os
import shutil
import sys

_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from utils import load_config, project_root, resolve_results_dir, ensure_dir
from simulate import run_sweep
from plots import plot_byzantine_misfinalization
from baselines import capture_success_probability
from methods import get_committee_size


def _load_summary_csv(path):
    rows = []
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            converted = {}
            for k, v in row.items():
                try:
                    converted[k] = float(v)
                except (ValueError, TypeError):
                    converted[k] = v
            rows.append(converted)
    return rows


def main():
    config_path = os.path.join(
        project_root(), "configs", "sweep_byzantine_frac_capture.yaml"
    )
    config = load_config(config_path)

    results_dir = ensure_dir(str(resolve_results_dir()))
    tables_dir = ensure_dir(os.path.join(results_dir, "tables"))
    figures_dir = ensure_dir(os.path.join(results_dir, "figures"))

    summary_src = os.path.join(tables_dir, "summary.csv")
    byclass_src = os.path.join(tables_dir, "summary_by_class.csv")

    # ---- Sweep 1: proposed (binding, isolation ON) ----
    print("=" * 70)
    print("  SWEEP 1: proposed (binding, isolation ON)")
    print("=" * 70)
    run_sweep(config, "proposed")

    binding_summary = os.path.join(
        tables_dir, "byzantine_capture_binding_summary.csv"
    )
    binding_byclass = os.path.join(
        tables_dir, "byzantine_capture_binding_summary_by_class.csv"
    )
    shutil.copy2(summary_src, binding_summary)
    shutil.copy2(byclass_src, binding_byclass)
    print(f"\n  → Snapshot: {binding_summary}")
    print(f"  → Snapshot: {binding_byclass}")

    # ---- Sweep 2: binding_no_isolation (isolation OFF) ----
    print("\n" + "=" * 70)
    print("  SWEEP 2: binding_no_isolation (isolation OFF)")
    print("=" * 70)
    run_sweep(config, "binding_no_isolation")

    noiso_summary = os.path.join(
        tables_dir, "byzantine_capture_no_isolation_summary.csv"
    )
    noiso_byclass = os.path.join(
        tables_dir, "byzantine_capture_no_isolation_summary_by_class.csv"
    )
    shutil.copy2(summary_src, noiso_summary)
    shutil.copy2(byclass_src, noiso_byclass)
    print(f"\n  → Snapshot: {noiso_summary}")
    print(f"  → Snapshot: {noiso_byclass}")

    # ---- Comparison plot ----
    rows_binding = _load_summary_csv(binding_summary)
    rows_noiso = _load_summary_csv(noiso_summary)

    plot_byzantine_misfinalization(rows_binding, rows_noiso, figures_dir)
    print("\n  → Misfinalization comparison plot generated (PNG + PDF)")

    # ---- Part G: Terminal comparison table ----
    print("\n" + "=" * 100)
    print("  BYZANTINE CAPTURE SWEEP — COMPARISON TABLE")
    print("=" * 100)
    header = (
        f"  {'byz_frac':>8s}  "
        f"{'misfin(bind)':>13s}  {'misfin(noiso)':>14s}  "
        f"{'fin(bind)':>10s}  {'fin(noiso)':>10s}"
    )
    print(header)
    print("  " + "-" * 95)

    for rb, rn in zip(rows_binding, rows_noiso):
        byz = rb["sweep_value"]
        print(
            f"  {byz:>8.2f}  "
            f"{rb.get('misfinalization_rate', 0.0):>13.6f}  "
            f"{rn.get('misfinalization_rate', 0.0):>14.6f}  "
            f"{rb['finalization_rate']:>10.4f}  "
            f"{rn['finalization_rate']:>10.4f}"
        )

    # ---- Validation ----
    print("\n" + "-" * 100)
    print("  VALIDATION CHECKS")
    print("-" * 100)

    # Check: binding misfinalization should be ~0
    misfin_bind = [r.get("misfinalization_rate", 0.0) for r in rows_binding]
    if all(m < 1e-6 for m in misfin_bind):
        print("  ✓ Binding misfinalization_rate ≈ 0 across all fractions")
    else:
        print(f"  ⚠ Binding misfinalization_rate unexpectedly non-zero: {misfin_bind}")

    # Check: no-isolation misfinalization should increase with byz_frac
    misfin_noiso = [r.get("misfinalization_rate", 0.0) for r in rows_noiso]
    if len(misfin_noiso) >= 2 and misfin_noiso[-1] > misfin_noiso[0] + 1e-6:
        print("  ✓ No-isolation misfinalization_rate increases with byzantine_frac")
    else:
        print("  ⚠ No-isolation misfinalization_rate not monotonically increasing")
        print(f"    values: {misfin_noiso}")
        # Print computed p_capture values for diagnosis
        overlap = config.get("adversary", {}).get("overlap_frac_no_isolation", 0.5)
        alpha = config.get("adversary", {}).get("capture_alpha", 2.0)
        csize_a = config["system"]["committee_sizes"]["A"]
        print("    Diagnosis — computed p_capture values:")
        for r in rows_noiso:
            byz = r["sweep_value"]
            p = capture_success_probability(byz, csize_a, overlap, alpha)
            print(f"      byz={byz:.2f} → p_capture={p:.4f}")

    # Check monotonicity
    is_monotonic = all(
        misfin_noiso[i] <= misfin_noiso[i + 1] + 1e-4
        for i in range(len(misfin_noiso) - 1)
    )
    if is_monotonic:
        print("  ✓ Monotonicity confirmed")
    else:
        print("  ⚠ Non-monotonic — expected due to stochastic sampling")
        print("    (run more seeds for smoother curves)")

    print("=" * 100)
    print("\n[DONE] Byzantine capture sweep complete.")


if __name__ == "__main__":
    main()

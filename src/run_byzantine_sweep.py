#!/usr/bin/env python3
"""Run Byzantine fraction sweep for binding vs binding_no_isolation.

Usage:
    python src/run_byzantine_sweep.py

Runs both methods against configs/sweep_byzantine_frac.yaml, snapshots
outputs with method-specific prefixes, generates comparison plots, and
prints a terminal summary table.
"""

import csv
import os
import shutil
import sys

_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from utils import load_config, project_root, resolve_results_dir, ensure_dir  # noqa: E402
from simulate import run_sweep  # noqa: E402
from metrics import aggregate_sweep_results, save_summary_csv  # noqa: E402
from plots import (  # noqa: E402
    plot_byzantine_finalization,
    plot_byzantine_unresolved,
    plot_byzantine_capture_risk,
)


def _load_summary_csv(path):
    """Read a summary CSV back into a list of dicts with numeric conversion."""
    rows = []
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            converted = {}
            for k, v in row.items():
                try:
                    converted[k] = float(v)
                except (ValueError, TypeError):
                    converted[k] = v
            rows.append(converted)
    return rows


def main():
    config_path = os.path.join(project_root(), "configs", "sweep_byzantine_frac.yaml")
    config = load_config(config_path)

    results_dir = ensure_dir(str(resolve_results_dir()))
    tables_dir = ensure_dir(os.path.join(results_dir, "tables"))
    figures_dir = ensure_dir(os.path.join(results_dir, "figures"))

    summary_src = os.path.join(tables_dir, "summary.csv")
    byclass_src = os.path.join(tables_dir, "summary_by_class.csv")

    # ---- Sweep 1: binding (proposed) ----
    print("=" * 70)
    print("  SWEEP 1: proposed (binding, isolation ON)")
    print("=" * 70)
    run_sweep(config, "proposed")

    # Snapshot before second sweep overwrites
    binding_summary = os.path.join(tables_dir, "byzantine_sweep_binding_summary.csv")
    binding_byclass = os.path.join(tables_dir, "byzantine_sweep_binding_summary_by_class.csv")
    shutil.copy2(summary_src, binding_summary)
    shutil.copy2(byclass_src, binding_byclass)
    print(f"\n  → Snapshot: {binding_summary}")
    print(f"  → Snapshot: {binding_byclass}")

    # Copy figures with binding suffix
    for fig_name in ("p95_latency_vs_param", "p99_latency_vs_param",
                     "throughput_vs_param", "finalization_vs_param"):
        for ext in (".png", ".pdf"):
            src = os.path.join(figures_dir, f"{fig_name}{ext}")
            dst = os.path.join(figures_dir, f"byzantine_binding_{fig_name}{ext}")
            if os.path.exists(src):
                shutil.copy2(src, dst)

    # ---- Sweep 2: binding_no_isolation ----
    print("\n" + "=" * 70)
    print("  SWEEP 2: binding_no_isolation (isolation OFF)")
    print("=" * 70)
    run_sweep(config, "binding_no_isolation")

    noiso_summary = os.path.join(tables_dir, "byzantine_sweep_no_isolation_summary.csv")
    noiso_byclass = os.path.join(tables_dir, "byzantine_sweep_no_isolation_summary_by_class.csv")
    shutil.copy2(summary_src, noiso_summary)
    shutil.copy2(byclass_src, noiso_byclass)
    print(f"\n  → Snapshot: {noiso_summary}")
    print(f"  → Snapshot: {noiso_byclass}")

    for fig_name in ("p95_latency_vs_param", "p99_latency_vs_param",
                     "throughput_vs_param", "finalization_vs_param"):
        for ext in (".png", ".pdf"):
            src = os.path.join(figures_dir, f"{fig_name}{ext}")
            dst = os.path.join(figures_dir, f"byzantine_noiso_{fig_name}{ext}")
            if os.path.exists(src):
                shutil.copy2(src, dst)

    # ---- Load both snapshots for comparison plots ----
    rows_binding = _load_summary_csv(binding_summary)
    rows_noiso = _load_summary_csv(noiso_summary)

    # ---- Part C: Comparison plots ----
    plot_byzantine_finalization(rows_binding, rows_noiso, figures_dir)
    plot_byzantine_unresolved(rows_binding, rows_noiso, figures_dir)
    plot_byzantine_capture_risk(rows_binding, rows_noiso, figures_dir)
    print("\n  → Byzantine comparison plots generated (PNG + PDF)")

    # ---- Part D: Terminal comparison table ----
    print("\n" + "=" * 95)
    print("  BYZANTINE FRACTION SWEEP — COMPARISON TABLE")
    print("=" * 95)
    header = (
        f"  {'byz_frac':>8s}  "
        f"{'fin(bind)':>10s}  {'fin(noiso)':>10s}  "
        f"{'unr(bind)':>10s}  {'unr(noiso)':>10s}  "
        f"{'cap(bind)':>10s}  {'cap(noiso)':>10s}"
    )
    print(header)
    print("  " + "-" * 90)

    for rb, rn in zip(rows_binding, rows_noiso):
        byz = rb["sweep_value"]
        print(
            f"  {byz:>8.2f}  "
            f"{rb['finalization_rate']:>10.4f}  {rn['finalization_rate']:>10.4f}  "
            f"{rb['unresolved_rate']:>10.4f}  {rn['unresolved_rate']:>10.4f}  "
            f"{rb.get('capture_risk', 0.0):>10.4f}  {rn.get('capture_risk', 0.0):>10.4f}"
        )

    # ---- Part E: Validation checks ----
    print("\n" + "-" * 95)
    print("  VALIDATION CHECKS")
    print("-" * 95)

    # Check 1: finalization should drop or unresolved should rise at high byz
    fin_bind_low = rows_binding[0]["finalization_rate"] if rows_binding else 1.0
    fin_bind_high = rows_binding[-1]["finalization_rate"] if rows_binding else 1.0
    unr_bind_low = rows_binding[0]["unresolved_rate"] if rows_binding else 0.0
    unr_bind_high = rows_binding[-1]["unresolved_rate"] if rows_binding else 0.0

    if fin_bind_high < fin_bind_low - 0.001 or unr_bind_high > unr_bind_low + 0.001:
        print("  ✓ Binding: finalization drops / unresolved rises with increasing byz_frac")
    else:
        print("  ⚠ Binding: finalization/unresolved unchanged — check byzantine modeling")
        print(f"    fin: {fin_bind_low:.4f} → {fin_bind_high:.4f}")
        print(f"    unr: {unr_bind_low:.4f} → {unr_bind_high:.4f}")
        print("    DIAGNOSIS: Committee sizes O=21,J=21,A=31 tolerate up to f < n/3.")
        print("    At b=0.3 the quorum may still hold if ceil(2n/3+1) is satisfied.")

    # Check 2: no-isolation should show worse capture_risk
    cap_bind_high = rows_binding[-1].get("capture_risk", 0.0) if rows_binding else 0.0
    cap_noiso_high = rows_noiso[-1].get("capture_risk", 0.0) if rows_noiso else 0.0

    if cap_noiso_high > cap_bind_high + 1e-6:
        print("  ✓ No-isolation shows higher capture_risk than binding at max byz_frac")
    else:
        print("  ⚠ No-isolation capture_risk not clearly worse — check isolation model")
        print(f"    binding capture={cap_bind_high:.6f}, noiso capture={cap_noiso_high:.6f}")
        print("    DIAGNOSIS: If capture_risk is equally low, isolation may not")
        print("    manifest at these committee sizes / byz fractions. The model")
        print("    uses uses_isolation() to gate governance cross-contamination.")

    # Check finalization difference at high byz
    fin_noiso_high = rows_noiso[-1]["finalization_rate"] if rows_noiso else 1.0
    if fin_noiso_high < fin_bind_high - 0.001:
        print("  ✓ No-isolation has worse finalization at max byz_frac")
    else:
        print("  ⚠ Finalization gap not observed — may need higher byz_frac to differentiate")

    print("=" * 95)
    print("\n[DONE] Byzantine fraction sweep complete.")


if __name__ == "__main__":
    main()

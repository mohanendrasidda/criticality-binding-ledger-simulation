#!/usr/bin/env python3
"""
Generate LaTeX table files for the IEEE OJ-CS evaluation section.
Reads from results_for_paper/ and results/tables/; writes to paper_tables/.
Run from repo root after export_final_bundle and sweeps.
"""

import csv
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER_TABLES = os.path.join(REPO_ROOT, "paper_tables")
RESULTS = os.path.join(REPO_ROOT, "results")
RESULTS_PAPER = os.path.join(REPO_ROOT, "results_for_paper")


def load_csv(path):
    if not os.path.isfile(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _f(x, fmt="{:.2f}"):
    try:
        return fmt.format(float(x))
    except (TypeError, ValueError):
        return str(x)


def table_params(config_path=None):
    """Table 1: System parameters (from config or defaults)."""
    os.makedirs(PAPER_TABLES, exist_ok=True)
    # Default values matching base.yaml
    rows = [
        ("Nodes $n$", "100"),
        ("Checkpoint period", "1.0\\,s"),
        ("Committee sizes (O, J, A)", "21, 21, 31"),
        ("Quorum threshold", "$2f+1$"),
        ("Lane workers (DAG, O, J, A)", "40, 12, 6, 4"),
        ("Offered load $\\lambda$", "600 TPS"),
        ("Seeds (sweeps)", "10 (20 for adversary)"),
        ("RTT mean / jitter", "30--60\\,ms / 5\\,ms"),
    ]
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Default evaluation parameters.}",
        "\\label{tab:exp-params}",
        "\\begin{tabular}{ll}",
        "\\toprule",
        "\\textbf{Parameter} & \\textbf{Value} \\\\",
        "\\midrule",
    ]
    for a, b in rows:
        lines.append(f"{a} & {b} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    path = os.path.join(PAPER_TABLES, "table_exp_params.tex")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  Wrote {path}")
    return path


def table_baseline():
    """Table 2: Baseline comparison with 95% CI from baseline_comparison.csv."""
    os.makedirs(PAPER_TABLES, exist_ok=True)
    path = os.path.join(REPO_ROOT, "results", "tables", "baseline_comparison.csv")
    rows = load_csv(path)
    if not rows:
        path2 = os.path.join(RESULTS_PAPER, "baseline_comparison.csv")
        rows = load_csv(path2)
    if not rows:
        print("  [SKIP] No baseline_comparison.csv")
        return None
    labels = {"proposed": "Proposed Binding", "uniform_bft": "Uniform BFT", "dag_only": "DAG-only", "narwhal_like": "Narwhal-like"}
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Baseline performance comparison ($\\lambda \\approx 600$ TPS). 95\\% bootstrap CI in brackets.}",
        "\\label{tab:baseline_lambda600}",
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        "\\textbf{Method} & \\textbf{Throughput (TPS)} & \\textbf{P95 (ms)} & \\textbf{P95 Local (ms)} & \\textbf{P99 (ms)} & \\textbf{Finalization} \\\\",
        "\\midrule",
    ]
    for r in rows:
        sys_name = r.get("system", "")
        label = labels.get(sys_name, sys_name)
        # Higher precision for rigour: 3 decimals for TPS, 2 for latency
        tps = _f(r.get("tps", 0), "{:.3f}")
        tps_lo = r.get("tps_ci_lo")
        tps_hi = r.get("tps_ci_hi")
        if tps_lo is not None and tps_hi is not None:
            tps_str = f"{tps} [{_f(tps_lo, '{:.3f}')}, {_f(tps_hi, '{:.3f}')}]"
        else:
            tps_str = tps
        p95 = _f(r.get("p95_latency_global_ms", r.get("p95", 0)), "{:.2f}")
        p95_lo = r.get("p95_ci_lo")
        p95_hi = r.get("p95_ci_hi")
        if p95_lo is not None and p95_hi is not None:
            p95_str = f"{p95} [{_f(p95_lo, '{:.2f}')}, {_f(p95_hi, '{:.2f}')}]"
        else:
            p95_str = p95
        p95_local = _f(r.get("p95_latency_global_local_ms", r.get("p95_local", p95)), "{:.1f}")
        p99 = _f(r.get("p99_latency_global_ms", r.get("p99", 0)), "{:.1f}")
        fin = _f(r.get("finalization_rate", 1), "{:.4f}")
        lines.append(f"{label} & {tps_str} & {p95_str} & {p95_local} & {p99} & {fin} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    out = os.path.join(PAPER_TABLES, "table_baseline.tex")
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  Wrote {out}")
    return out


def table_sensitivity():
    """Table 3: Sensitivity summary (effect sizes from dispute, checkpoint, network)."""
    os.makedirs(PAPER_TABLES, exist_ok=True)
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Sensitivity summary: effect of dispute escalation $p$, checkpoint period, and network stress.}",
        "\\label{tab:sensitivity}",
        "\\small",
        "\\begin{tabular}{lccc}",
        "\\toprule",
        "\\textbf{Sweep} & \\textbf{Throughput} & \\textbf{P99 (ms)} & \\textbf{Misfinalization} \\\\",
        "\\midrule",
    ]
    # Dispute sweep
    disp = load_csv(os.path.join(RESULTS_PAPER, "dispute_escalation_sweep_summary.csv"))
    if disp:
        r0, r1 = disp[0], disp[-1]
        dtps = _f(float(r1.get("throughput_tps", 0)) - float(r0.get("throughput_tps", 0)), "{:.1f}")
        dp99 = _f(float(r1.get("p99_latency_ms", 0)) - float(r0.get("p99_latency_ms", 0)), "{:.0f}")
        lines.append(f"Dispute $p$: {r0.get('sweep_value', 0)} $\\to$ {r1.get('sweep_value', 0)} & $\\Delta$ {dtps} TPS & $\\Delta$ {dp99} & -- \\\\")
    # Checkpoint
    ckpt = load_csv(os.path.join(RESULTS_PAPER, "checkpoint_sweep_summary.csv"))
    if ckpt:
        r0, r1 = ckpt[0], ckpt[-1]
        dtps = _f(float(r1.get("throughput_tps", 0)) - float(r0.get("throughput_tps", 0)), "{:.1f}")
        dp99 = _f(float(r1.get("p99_latency_ms", 0)) - float(r0.get("p99_latency_ms", 0)), "{:.0f}")
        lines.append(f"Checkpoint: {r0.get('sweep_value', 0)} s $\\to$ {r1.get('sweep_value', 0)} s & $\\Delta$ {dtps} TPS & $\\Delta$ {dp99} & -- \\\\")
    # Committee overlap
    overlap = load_csv(os.path.join(RESULTS_PAPER, "committee_overlap_sweep_summary.csv"))
    if overlap:
        r0, r1 = overlap[0], overlap[-1]
        m0 = _f(r0.get("misfinalization_rate", 0), "{:.4f}")
        m1 = _f(r1.get("misfinalization_rate", 0), "{:.4f}")
        lines.append(f"Overlap: min non-overlap {r0.get('required_min_non_overlap', '')} $\\to$ {r1.get('required_min_non_overlap', '')} & -- & -- & {m0} $\\to$ {m1} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    out = os.path.join(PAPER_TABLES, "table_sensitivity.tex")
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  Wrote {out}")
    return out


def table_security():
    """Table 4: Security stress (Byzantine fraction vs misfinalization)."""
    os.makedirs(PAPER_TABLES, exist_ok=True)
    adv = load_csv(os.path.join(RESULTS_PAPER, "adversary_sweep_summary.csv"))
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Security stress: misfinalization rate and finalization rate vs Byzantine fraction $\\alpha$.}",
        "\\label{tab:security}",
        "\\small",
        "\\begin{tabular}{ccc}",
        "\\toprule",
        "\\textbf{$\\alpha$} & \\textbf{Misfinalization} & \\textbf{Finalization rate} \\\\",
        "\\midrule",
    ]
    for r in (adv or [])[:6]:
        a = r.get("alpha", "")
        m = _f(r.get("misfinalization_rate", 0), "{:.4f}")
        f = _f(r.get("finalization_rate", 1), "{:.4f}")
        lines.append(f"{a} & {m} & {f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    out = os.path.join(PAPER_TABLES, "table_security.tex")
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  Wrote {out}")
    return out


def main():
    print("Generating paper tables...")
    table_params()
    table_baseline()
    table_sensitivity()
    table_security()
    print("Done.")


if __name__ == "__main__":
    main()

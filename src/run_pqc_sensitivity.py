#!/usr/bin/env python3
"""PQC sensitivity experiment — scale Once/Disputed crypto costs and measure impact.

Generates per-scale derived configs, runs the simulator via subprocess,
collects results, produces an aggregated CSV, and plots P95 latency vs
PQC cost scaling factor.

Usage
-----
  python src/run_pqc_sensitivity.py --base_config configs/base.yaml --scales 1 5 10 --method binding

No simulation logic is modified — this script only manipulates configs and
invokes the existing ``simulate.py`` CLI.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

import yaml

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------
_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SRC_DIR)

# ---------------------------------------------------------------------------
# IEEE-friendly plot styling (consistent with plots.py)
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "figure.facecolor":  "white",
    "axes.grid":         True,
    "grid.alpha":        0.15,
    "grid.linewidth":    0.5,
    "grid.linestyle":    "--",
    "font.size":         11,
    "axes.titlesize":    14,
    "axes.labelsize":    12,
    "xtick.labelsize":   11,
    "ytick.labelsize":   11,
    "legend.fontsize":   10,
    "lines.linewidth":   1.8,
    "lines.markersize":  6,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "figure.dpi":        150,
    "savefig.dpi":       300,
})

_COLORS = {
    "blue":        "#2196F3",
    "orange":      "#FF9800",
    "red":         "#F44336",
    "green":       "#4CAF50",
    "purple":      "#9C27B0",
    "pink":        "#E91E63",
    "deep_orange": "#FF5722",
}

_CLASS_COLORS = {
    "Continuous": _COLORS["blue"],
    "Sometimes": _COLORS["orange"],
    "Once":      _COLORS["green"],
    "Disputed":  _COLORS["red"],
}

_CLASS_MARKERS = {
    "Continuous": "o",
    "Sometimes": "s",
    "Once":      "D",
    "Disputed":  "^",
}


# ===========================================================================
# Config manipulation
# ===========================================================================

def load_yaml(path: str) -> dict:
    with open(path) as fh:
        return yaml.safe_load(fh)


def save_yaml(data: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        yaml.dump(data, fh, default_flow_style=False, sort_keys=False)


def make_scaled_config(base_cfg: dict, scale: int | float, out_dir: str) -> dict:
    """Return a config with Once/Disputed crypto costs scaled by *scale*."""
    cfg = copy.deepcopy(base_cfg)
    costs = cfg["costs_ms"]

    for key in ("crypto_sign", "crypto_verify"):
        for cls in ("Once", "Disputed"):
            costs[key][cls] = round(costs[key][cls] * scale, 8)

    cfg["run"]["out_dir"] = out_dir

    # Remove sweep section if present (we do single runs)
    cfg.pop("sweep", None)

    # Meta
    meta = cfg.setdefault("meta", {})
    meta["pqc_sensitivity_scale"] = scale
    meta["pqc_sensitivity_note"] = "Scaled Once/Disputed PQC sign/verify costs only"

    return cfg


# ===========================================================================
# Run the simulator via subprocess
# ===========================================================================

def run_sim(config_path: str, method: str) -> subprocess.CompletedProcess:
    """Invoke simulate.py in a subprocess."""
    cmd = [
        sys.executable,
        os.path.join(_SRC_DIR, "simulate.py"),
        "--config", config_path,
        "--method", method,
        "--mode", "run",
    ]
    print(f"    $ {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=_PROJECT_ROOT, capture_output=True, text=True)
    print(result.stdout)
    if result.stderr:
        print(result.stderr, file=sys.stderr)
    result.check_returncode()
    return result


def find_latest_run_dir(out_dir: str) -> str | None:
    """Find the most recently modified run subfolder in *out_dir*."""
    abs_out = out_dir if os.path.isabs(out_dir) else os.path.join(_PROJECT_ROOT, out_dir)
    if not os.path.isdir(abs_out):
        return None
    subdirs = [
        os.path.join(abs_out, d) for d in os.listdir(abs_out)
        if os.path.isdir(os.path.join(abs_out, d))
    ]
    if not subdirs:
        return None
    return max(subdirs, key=os.path.getmtime)


def collect_results(run_dir: str) -> dict | None:
    """Load results.json from a run directory."""
    rjson = os.path.join(run_dir, "results.json")
    if not os.path.isfile(rjson):
        return None
    with open(rjson) as fh:
        return json.load(fh)


# ===========================================================================
# Aggregation
# ===========================================================================

def build_summary_row(scale: float, metrics: dict, base_cfg: dict) -> dict:
    """Build one summary row from a run's metrics dict."""
    ov = metrics["summary"]["overall"]
    bc = metrics["summary"]["by_class"]
    wl = base_cfg["workload"]

    return {
        "scale": scale,
        "method": metrics.get("method", "binding"),
        "n_nodes": base_cfg["system"]["n_nodes"],
        "lambda_tps": wl["lambda_tps"],
        "escalation_prob": wl["escalation_prob"],
        "byzantine_frac": base_cfg["adversary"]["byzantine_frac"],
        "throughput_tps_mean": round(ov["throughput_tps"], 3),
        "latency_p50_ms_mean": round(ov["median"], 3),
        "latency_p95_ms_mean": round(ov["p95"], 3),
        "latency_p99_ms_mean": round(ov["p99"], 3),
        "latency_p95_continuous_ms_mean": round(bc.get("Continuous", {}).get("p95", 0), 3),
        "latency_p95_sometimes_ms_mean": round(bc.get("Sometimes", {}).get("p95", 0), 3),
        "latency_p95_once_ms_mean": round(bc.get("Once", {}).get("p95", 0), 3),
        "latency_p95_disputed_ms_mean": round(bc.get("Disputed", {}).get("p95", 0), 3),
        "finalization_rate_mean": round(ov["finalization_rate"], 6),
    }


def save_csv(rows: list[dict], path: str):
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"  → CSV saved: {path}")


# ===========================================================================
# Plots
# ===========================================================================

def _savefig(fig, out_dir, basename):
    """Save figure as PNG + PDF (matching project convention)."""
    os.makedirs(out_dir, exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"{basename}.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, f"{basename}.pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_p95_overall(rows: list[dict], out_dir: str):
    """P95 overall latency vs PQC scale factor."""
    xs = [r["scale"] for r in rows]
    ys = [r["latency_p95_ms_mean"] for r in rows]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(xs, ys, "o-", color=_COLORS["pink"], lw=2.2, ms=8, label="Overall P95")
    ax.set_xlabel("PQC Cost Scale Factor")
    ax.set_ylabel("P95 Latency (ms)")
    ax.set_title("Overall P95 Latency vs PQC Cost Scaling")
    ax.set_xticks(xs)
    ax.legend()

    _savefig(fig, out_dir, "p95_latency_vs_pqc_scale")
    print(f"  → Plot saved: {out_dir}/p95_latency_vs_pqc_scale.png")


def plot_p95_by_class(rows: list[dict], out_dir: str):
    """P95 latency per class vs PQC scale factor (4 lines)."""
    xs = [r["scale"] for r in rows]

    fig, ax = plt.subplots(figsize=(9, 5.5))

    for cls in ("Continuous", "Sometimes", "Once", "Disputed"):
        key = f"latency_p95_{cls.lower()}_ms_mean"
        ys = [r[key] for r in rows]
        ax.plot(
            xs, ys,
            marker=_CLASS_MARKERS[cls],
            color=_CLASS_COLORS[cls],
            lw=2, ms=7,
            label=cls,
        )

    ax.set_xlabel("PQC Cost Scale Factor")
    ax.set_ylabel("P95 Latency (ms)")
    ax.set_title("P95 Latency by Transaction Class vs PQC Cost Scaling")
    ax.set_xticks(xs)
    ax.legend(loc="upper left")

    _savefig(fig, out_dir, "p95_latency_by_class_vs_pqc_scale")
    print(f"  → Plot saved: {out_dir}/p95_latency_by_class_vs_pqc_scale.png")


# ===========================================================================
# Main experiment runner
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(
        description="PQC sensitivity experiment — scale Once/Disputed crypto costs",
    )
    parser.add_argument("--base_config", required=True, help="Path to base YAML config")
    parser.add_argument(
        "--scales", nargs="+", type=float, default=[1, 5, 10],
        help="PQC cost scale factors (default: 1 5 10)",
    )
    parser.add_argument("--method", default="binding", help="Simulation method")
    args = parser.parse_args()

    base_cfg = load_yaml(args.base_config)
    results_base = os.path.join(_PROJECT_ROOT, "results", "pqc_sensitivity")
    os.makedirs(results_base, exist_ok=True)

    print("=" * 65)
    print("  PQC Sensitivity Experiment")
    print("=" * 65)
    print(f"  Base config : {args.base_config}")
    print(f"  Method      : {args.method}")
    print(f"  Scale factors: {args.scales}")
    print(f"  Output      : {results_base}")
    print()

    all_summary_rows: list[dict] = []

    for scale in args.scales:
        label = f"x{int(scale)}" if scale == int(scale) else f"x{scale}"
        print(f"{'─' * 65}")
        print(f"  Scale = {scale}  ({label})")
        print(f"{'─' * 65}")

        run_out_dir = os.path.join("runs", "pqc_sensitivity", label)
        scaled_cfg = make_scaled_config(base_cfg, scale, run_out_dir)

        # Per-scale results folder
        scale_results = os.path.join(results_base, label)
        tables_dir = os.path.join(scale_results, "tables")
        figures_dir = os.path.join(scale_results, "figures")
        os.makedirs(tables_dir, exist_ok=True)
        os.makedirs(figures_dir, exist_ok=True)

        # Save derived config
        cfg_used_path = os.path.join(scale_results, "config_used.yaml")
        save_yaml(scaled_cfg, cfg_used_path)
        print(f"  → Config saved: {cfg_used_path}")

        # Write temp config for simulate.py
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", dir=_PROJECT_ROOT, delete=False
        ) as tmp:
            yaml.dump(scaled_cfg, tmp, default_flow_style=False, sort_keys=False)
            tmp_path = tmp.name

        try:
            run_sim(tmp_path, args.method)
        finally:
            os.unlink(tmp_path)

        # Find the run directory produced
        abs_run_out = os.path.join(_PROJECT_ROOT, run_out_dir)
        run_dir = find_latest_run_dir(abs_run_out)
        if run_dir is None:
            print(f"  ✗ Could not locate run output in {abs_run_out}")
            continue

        # Copy run artifacts into per-scale results
        for fname in os.listdir(run_dir):
            src = os.path.join(run_dir, fname)
            if fname.endswith(".csv"):
                shutil.copy2(src, os.path.join(tables_dir, fname))
            elif fname.endswith(".json"):
                shutil.copy2(src, os.path.join(tables_dir, fname))
            elif fname.endswith((".png", ".pdf")):
                shutil.copy2(src, os.path.join(figures_dir, fname))

        # Load metrics
        metrics = collect_results(run_dir)
        if metrics is None:
            print(f"  ✗ No results.json found in {run_dir}")
            continue

        row = build_summary_row(scale, metrics, base_cfg)
        all_summary_rows.append(row)

        print(f"  ✓ Scale {label} complete  "
              f"(TPS={row['throughput_tps_mean']}, "
              f"P95={row['latency_p95_ms_mean']:.2f} ms, "
              f"fin={row['finalization_rate_mean']:.4f})")
        print()

    # ------------------------------------------------------------------
    # Aggregate CSV
    # ------------------------------------------------------------------
    csv_path = os.path.join(results_base, "summary_pqc_sensitivity.csv")
    save_csv(all_summary_rows, csv_path)

    # ------------------------------------------------------------------
    # Plots
    # ------------------------------------------------------------------
    fig_dir = os.path.join(results_base, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    if len(all_summary_rows) >= 2:
        plot_p95_overall(all_summary_rows, fig_dir)
        plot_p95_by_class(all_summary_rows, fig_dir)
    else:
        print("  ⚠ Not enough data points to generate plots")

    # ------------------------------------------------------------------
    # Final summary
    # ------------------------------------------------------------------
    print()
    print("=" * 65)
    print("  PQC Sensitivity Experiment — DONE")
    print("=" * 65)
    print(f"  Aggregated CSV : {csv_path}")
    print(f"  Figures        : {fig_dir}/")
    print()
    print("  Summary:")
    print(f"  {'Scale':>6}  {'TPS':>8}  {'P95 (ms)':>10}  {'P99 (ms)':>10}  {'Fin Rate':>10}")
    print(f"  {'─'*6}  {'─'*8}  {'─'*10}  {'─'*10}  {'─'*10}")
    for r in all_summary_rows:
        print(f"  {r['scale']:>6.0f}  {r['throughput_tps_mean']:>8.1f}  "
              f"{r['latency_p95_ms_mean']:>10.2f}  {r['latency_p99_ms_mean']:>10.2f}  "
              f"{r['finalization_rate_mean']:>10.4f}")
    print()


if __name__ == "__main__":
    main()

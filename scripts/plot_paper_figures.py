#!/usr/bin/env python3
"""
Generate capacity_region.png and security_capture_curve.png from results/ data.
Uses only existing data; no invented numbers.
"""
import csv
import os

# Try matplotlib; if not available, script will fail with clear message
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(REPO_ROOT, "results")


def _latest(subdir):
    path = os.path.join(RESULTS, subdir)
    if not os.path.isdir(path):
        return None
    kids = sorted([d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d)) and not d.startswith(".")], reverse=True)
    return os.path.join(path, kids[0]) if kids else None


RESULTS_LOAD = _latest("load_sweep")
RESULTS_ADV = _latest("adversary_sweep")
OUT_DIR = os.path.join(REPO_ROOT, "Ieee_ojcs-3")


def load_load_sweep_baseline():
    """Load lambda, goodput_tps, anchored_p95 for class_mix=baseline."""
    if not RESULTS_LOAD:
        return [], [], []
    path = os.path.join(RESULTS_LOAD, "summary.csv")
    with open(path) as f:
        r = csv.DictReader(f)
        rows = [x for x in r if x.get("class_mix") == "baseline"]
    lambdas = [float(x["lambda_tps"]) for x in rows]
    goodput = [float(x["goodput_tps"]) for x in rows]
    anchored_p95 = [float(x["anchored_p95"]) for x in rows]
    return lambdas, goodput, anchored_p95


def load_adversary_sweep():
    """Load alpha and misfinalization_rate from adversary_sweep (binding only)."""
    if not RESULTS_ADV:
        return [], []
    path = os.path.join(RESULTS_ADV, "summary.csv")
    with open(path) as f:
        r = csv.DictReader(f)
        rows = list(r)
    alphas = [float(x["alpha"]) for x in rows]
    misfin = [float(x["misfinalization_rate"]) for x in rows]
    return alphas, misfin


def plot_capacity_region():
    lambdas, goodput, anchored_p95 = load_load_sweep_baseline()
    if not lambdas:
        print("Skip capacity_region (no load_sweep data)")
        return
    fig, ax1 = plt.subplots(figsize=(6, 4))
    ax1.set_xlabel("Input load λ (transactions per second)")
    ax1.set_ylabel("Achieved throughput (TPS)", color="C0")
    ax1.plot(lambdas, goodput, "o-", color="tab:blue", linewidth=2, markersize=6, label="Throughput")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax1.set_ylim(bottom=0)
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    ax2.set_ylabel("P95 latency (ms)", color="C1")
    ax2.plot(lambdas, anchored_p95, "s--", color="tab:red", linewidth=2, markersize=6, label="P95 latency")
    ax2.tick_params(axis="y", labelcolor="tab:red")
    ax2.set_ylim(bottom=0)

    plt.title("System Capacity Region Under Increasing Load")
    fig.tight_layout()
    out = os.path.join(OUT_DIR, "capacity_region.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved", out)


def plot_security_capture():
    """Plot misfinalization vs alpha. Only binding (isolation ON) data exists in results/."""
    alphas, misfin = load_adversary_sweep()
    if not alphas:
        print("Skip security_capture (no adversary_sweep data)")
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.set_xlabel("Byzantine fraction α")
    ax.set_ylabel("Misfinalization rate")
    ax.plot(alphas, misfin, "o-", color="tab:blue", linewidth=2, markersize=8, label="Binding (isolation ON)")
    ax.set_ylim(-0.02, max(0.1, max(misfin) + 0.02) if misfin else 0.1)
    ax.set_xlim(0, max(alphas) + 0.02)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")
    plt.title("Safety Under Byzantine Committee Capture")
    fig.tight_layout()
    out = os.path.join(OUT_DIR, "security_capture_curve.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved", out)


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    plot_capacity_region()
    plot_security_capture()

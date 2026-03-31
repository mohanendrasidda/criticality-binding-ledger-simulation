#!/usr/bin/env python3
"""
Calibration and sanity validation for the simulation.

1) Service-time calibration: export crypto verification and consensus message
   processing costs from config (or microbench) into results/calibration/
   for use in plots and validation.

2) Sanity validation: run a single-lane BFT baseline (uniform_bft) at varying
   offered loads; plot offered vs achieved throughput and latency to demonstrate
   expected queueing behavior (throughput plateau, latency increase at saturation).
"""

import csv
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

import numpy as np
from utils import load_config as _load_config

# Matplotlib after path setup
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def get_config():
    return _load_config(os.path.join(REPO_ROOT, "configs", "base.yaml"))


def write_service_time_breakdown(config, out_dir):
    """Write service time breakdown CSV for calibration evidence."""
    os.makedirs(out_dir, exist_ok=True)
    costs = config.get("costs_ms", {})
    crypto_sign = costs.get("crypto_sign", {})
    crypto_verify = costs.get("crypto_verify", {})
    lane_base = costs.get("lane_base", {})

    rows = [
        {"component": "crypto_sign_Continuous", "ms": crypto_sign.get("Continuous", 0)},
        {"component": "crypto_sign_Disputed", "ms": crypto_sign.get("Disputed", 0)},
        {"component": "crypto_verify_Continuous", "ms": crypto_verify.get("Continuous", 0)},
        {"component": "crypto_verify_Disputed", "ms": crypto_verify.get("Disputed", 0)},
        {"component": "lane_dag_confirm", "ms": lane_base.get("dag_confirm", 0)},
        {"component": "lane_committee_round", "ms": lane_base.get("committee_round", 0)},
        {"component": "lane_arbitration_round", "ms": lane_base.get("arbitration_round", 0)},
    ]
    path = os.path.join(out_dir, "service_time_breakdown.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["component", "ms"])
        w.writeheader()
        w.writerows(rows)
    print(f"  Wrote {path}")
    return path


def run_sanity_sweep(config, lambda_values, n_seeds=3):
    """Run uniform_bft at each lambda; return (lambdas, goodput_list, p95_list) per seed then aggregated."""
    import copy
    from baselines import UniformBFTBaseline

    all_goodput, all_p95 = [], []
    for lam in lambda_values:
        cfg = copy.deepcopy(config)
        cfg["workload"] = dict(config["workload"])
        cfg["workload"]["lambda_tps"] = lam
        goodputs, p95s = [], []
        for seed in range(1, 1 + n_seeds):
            sim = UniformBFTBaseline(cfg, seed=seed)
            results = sim.run()
            warmup = cfg["run"]["warmup_s"]
            duration = cfg["run"]["duration_s"]
            window = duration - warmup
            finalized = [tx for tx in results if tx.finalized]
            goodput = len(finalized) / window if window > 0 else 0
            lats = [tx.latency_ms_total for tx in finalized]
            p95 = float(np.percentile(lats, 95)) if lats else 0
            goodputs.append(goodput)
            p95s.append(p95)
        all_goodput.append(np.median(goodputs))
        all_p95.append(np.median(p95s))
    return lambda_values, all_goodput, all_p95


def plot_sanity_curve(lambdas, goodput, p95, out_dir):
    """Plot offered load vs achieved throughput and P95 latency (sanity validation)."""
    os.makedirs(out_dir, exist_ok=True)
    fig, ax1 = plt.subplots(figsize=(4.5, 3))
    ax1.set_xlabel("Offered load λ (TPS)")
    ax1.set_ylabel("Achieved throughput (TPS)", color="C0")
    ax1.plot(lambdas, goodput, "o-", color="tab:blue", linewidth=2, markersize=5, label="Throughput")
    ax1.plot(lambdas, lambdas, "--", color="gray", alpha=0.6, label="Ideal")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax1.set_ylim(bottom=0)
    ax1.legend(loc="upper left", fontsize=7)
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    ax2.set_ylabel("P95 latency (ms)", color="C1")
    ax2.plot(lambdas, p95, "s--", color="tab:red", linewidth=2, markersize=5, label="P95 latency")
    ax2.tick_params(axis="y", labelcolor="tab:red")
    ax2.set_ylim(bottom=0)
    ax2.legend(loc="upper right", fontsize=7)

    plt.title("Sanity: Uniform BFT — offered vs achieved throughput and latency")
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        path = os.path.join(out_dir, f"calibration_sanity_curve.{ext}")
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"  Wrote {path}")
    plt.close(fig)


def main():
    print("Calibration and sanity validation")
    print("=" * 50)
    config = get_config()
    cal_dir = os.path.join(REPO_ROOT, "results", "calibration")
    paper_dir = os.path.join(REPO_ROOT, "results_for_paper")

    # 1) Service time breakdown
    write_service_time_breakdown(config, cal_dir)

    # 2) Sanity sweep: uniform BFT at varying load
    lambda_values = [100, 200, 400, 600, 800, 1000, 1200, 1500, 2000]
    print("  Running sanity sweep (uniform BFT, 3 seeds)...")
    lambdas, goodput, p95 = run_sanity_sweep(config, lambda_values, n_seeds=3)
    plot_sanity_curve(lambdas, goodput, p95, paper_dir)
    # Also write CSV for reproducibility
    sanity_path = os.path.join(paper_dir, "calibration_sanity_data.csv")
    with open(sanity_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["lambda_tps", "goodput_tps", "p95_latency_ms"])
        for a, b, c in zip(lambdas, goodput, p95):
            w.writerow([a, b, c])
    print(f"  Wrote {sanity_path}")
    print("Done.")


if __name__ == "__main__":
    main()

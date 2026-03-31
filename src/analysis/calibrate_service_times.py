#!/usr/bin/env python3
"""Microbenchmark calibration bridge (Step 6).

Validates simulator service-time abstractions against protocol-faithful
microbenchmarks.  Runs HotStuff QC and PBFT microbenchmarks at several
committee sizes, compares with the simulator's committee service time,
and computes the ratio.

Output:
  - microbench_calibration.csv
  - service_time_ratio_vs_committee_size.png

Usage
-----
  python -m analysis.calibrate_service_times
  python -m analysis.calibrate_service_times --rtt_ms 30 --trials 50
"""

import argparse
import csv
import os
import sys

import numpy as np

_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from utils import load_config, ensure_dir, project_root
from microbench.hotstuff import run_hotstuff_bench
from microbench.pbft import run_pbft_bench


def compute_simulator_service_time(config, committee_size, rtt_ms, jitter_ms):
    """Compute the expected simulator service time for a committee lane.

    This mirrors model.py:_compute_service_time for committee_round.

    Returns service time in milliseconds.
    """
    costs = config["costs_ms"]
    # Use 'Once' class as representative for committee lanes
    sign_ms = costs["crypto_sign"].get("Once", 0.163)
    verify_ms = costs["crypto_verify"].get("Once", 0.043)
    base_ms = costs["lane_base"].get("committee_round", 50)
    # Expected network delay (mean of truncated normal ≈ rtt/2)
    delay_ms = rtt_ms / 2.0

    return sign_ms + verify_ms + base_ms + delay_ms


def calibrate(config=None, committee_sizes=None, rtt_ms=30, jitter_ms=5,
              trials=30, seed=42, out_dir=None):
    """Run calibration across committee sizes.

    Returns list of calibration result dicts.
    """
    if config is None:
        config = load_config(str(project_root() / "configs" / "base.yaml"))
    if committee_sizes is None:
        committee_sizes = [7, 13, 19, 25, 31]
    if out_dir is None:
        out_dir = str(project_root() / "results" / "calibration")
    ensure_dir(out_dir)

    rows = []
    for m in committee_sizes:
        print(f"  Calibrating m={m} ...")

        # Simulator service time
        sim_ms = compute_simulator_service_time(config, m, rtt_ms, jitter_ms)

        # HotStuff microbench
        hs = run_hotstuff_bench(
            m=m, rtt_ms=rtt_ms, jitter_ms=jitter_ms,
            trials=trials, seed=seed
        )
        hs_latency = hs["qc_latency_ms"]["median"]

        # PBFT microbench
        pb = run_pbft_bench(
            m=m, rtt_ms=rtt_ms, jitter_ms=jitter_ms,
            trials=trials, seed=seed
        )
        pb_latency = pb["decision_latency_ms"]["median"]

        row = {
            "committee_size": m,
            "simulator_service_ms": round(sim_ms, 4),
            "hotstuff_qc_latency_ms": round(hs_latency, 4),
            "pbft_decision_latency_ms": round(pb_latency, 4),
            "ratio_sim_hotstuff": round(sim_ms / max(hs_latency, 0.001), 4),
            "ratio_sim_pbft": round(sim_ms / max(pb_latency, 0.001), 4),
            "hotstuff_msgs_per_qc": hs["messages_per_qc"]["median"],
            "pbft_msgs_per_tx": pb["messages_per_tx"]["median"],
            "hotstuff_bytes_per_qc": hs["bytes_per_qc"]["median"],
            "pbft_bytes_per_tx": pb["bytes_per_tx"]["median"],
        }
        rows.append(row)

    # Save CSV
    csv_path = os.path.join(out_dir, "microbench_calibration.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"  → Calibration CSV saved to {csv_path}")

    # Plot
    _plot_calibration(rows, out_dir)

    return rows


def _plot_calibration(rows, out_dir):
    """Generate service_time_ratio_vs_committee_size plot."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures_dir = ensure_dir(os.path.join(out_dir, "figures"))

    xs = [r["committee_size"] for r in rows]
    hs_ratios = [r["ratio_sim_hotstuff"] for r in rows]
    pb_ratios = [r["ratio_sim_pbft"] for r in rows]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(xs, hs_ratios, "o-", lw=2, color="#2196F3", label="Sim / HotStuff QC")
    ax.plot(xs, pb_ratios, "^-", lw=2, color="#F44336", label="Sim / PBFT 3-phase")
    ax.axhline(y=1.0, color="gray", linestyle="--", alpha=0.5, label="Ideal (ratio = 1)")
    ax.set_xlabel("Committee Size (m)")
    ax.set_ylabel("Service Time Ratio (simulator / microbench)")
    ax.set_title("Microbenchmark Calibration: Service Time Ratio")
    ax.legend()
    ax.grid(True, alpha=0.15)
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "service_time_ratio_vs_committee_size.png"), dpi=300)
    fig.savefig(os.path.join(figures_dir, "service_time_ratio_vs_committee_size.pdf"))
    plt.close(fig)
    print(f"  → Calibration plot saved to {figures_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Microbenchmark calibration bridge"
    )
    parser.add_argument("--rtt_ms", type=float, default=30)
    parser.add_argument("--jitter_ms", type=float, default=5)
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    print(f"\n{'='*60}")
    print(f"  Microbenchmark Calibration Bridge")
    print(f"{'='*60}")

    rows = calibrate(
        rtt_ms=args.rtt_ms, jitter_ms=args.jitter_ms,
        trials=args.trials, seed=args.seed, out_dir=args.out
    )

    print(f"\n  {'m':<5} {'Sim(ms)':<10} {'HS(ms)':<10} {'PBFT(ms)':<10} "
          f"{'Sim/HS':<10} {'Sim/PBFT'}")
    print(f"  {'-'*55}")
    for r in rows:
        print(f"  {r['committee_size']:<5} {r['simulator_service_ms']:<10.2f} "
              f"{r['hotstuff_qc_latency_ms']:<10.2f} {r['pbft_decision_latency_ms']:<10.2f} "
              f"{r['ratio_sim_hotstuff']:<10.2f} {r['ratio_sim_pbft']:.2f}")

    print(f"\n{'='*60}")


if __name__ == "__main__":
    main()

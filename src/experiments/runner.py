#!/usr/bin/env python3
"""Multi-seed experiment runner with bootstrap 95% CI.

Addresses Steps 2, 3, 4, 7, 9, 10, 11 from evaluation audit:
  - Step 2:  --bootstrap-B, p50 in summary, n_boot=10000 default
  - Step 3:  --full-grid, committee_config_selection metadata
  - Step 4:  metadata.json with loss_model, drop_semantics
  - Step 7:  Adversary metadata (corruption_timing, capabilities, objective)
  - Step 9:  timeout_rate, arb_utilization in load sweep; queue_depth_vs_lambda plot
  - Step 10: interference_metrics.csv, cross-correlation ±5s
  - Step 11: metadata.json per experiment output directory

Usage
-----
  python -m experiments.runner --experiment baseline --num-seeds 10
  python -m experiments.runner --experiment load_sweep --num-seeds 10
  python -m experiments.runner --experiment adversary --num-seeds 20
  python -m experiments.runner --experiment committee_sweep --num-seeds 10
  python -m experiments.runner --experiment committee_sweep --num-seeds 10 --full-grid
  python -m experiments.runner --experiment network_sweep --num-seeds 10
  python -m experiments.runner --experiment interference --num-seeds 10
  python -m experiments.runner --experiment all --num-seeds 10
"""

import argparse
import copy
import csv
import json
import os
import sys
import time
from datetime import datetime

import numpy as np

# Ensure src/ is on path
_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
_PARENT = os.path.dirname(_SRC_DIR)
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

_SIM_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _SIM_SRC not in sys.path:
    sys.path.insert(0, _SIM_SRC)

from utils import load_config, config_hash, ensure_dir, project_root, get_git_hash
from model import LedgerSimulation
from metrics import compute_run_metrics, save_tx_results_csv, save_summary_csv
from analysis.stats import bootstrap_ci, aggregate_with_ci, aggregate_multi_seed_metrics
from instrumentation import ED25519_SIG_BYTES, ML_DSA_44_SIG_BYTES, MSG_HEADER_BYTES


# ------------------------------------------------------------------
# Constants
# ------------------------------------------------------------------
DEFAULT_CONFIG = str(project_root() / "configs" / "base.yaml")
DEFAULT_OUT = str(project_root() / "results")

LAMBDA_VALUES = [100, 200, 400, 600, 800, 1000, 1200, 1500, 2000]
HEAVY_DISPUTED_SHARES = [0.05, 0.10]

COMMITTEE_O_SIZES = [7, 13, 19, 25]
COMMITTEE_J_SIZES = [13, 19, 25, 31]
COMMITTEE_A_SIZES = [13, 19, 25]

NETWORK_RTT_VALUES = [10, 30, 60, 120]

# Adversary strategy metadata (Step 7)
ADVERSARY_SPEC = {
    "random": {
        "corruption_timing": "pre_sampling",
        "capabilities": "controls alpha fraction of validators uniformly at random",
        "objective": "disrupt finalization through random failures",
    },
    "role_targeted": {
        "corruption_timing": "pre_sampling",
        "capabilities": "concentrates corruption on a specific committee tier (e.g. J)",
        "objective": "disable judiciary quorum to block escalation resolution",
    },
    "committee_targeted_static": {
        "corruption_timing": "pre_sampling",
        "capabilities": "corrupts the same committees across rounds (static membership)",
        "objective": "persistently compromise specific lane committees",
    },
    "committee_targeted_adaptive": {
        "corruption_timing": "post_sampling",
        "capabilities": "observes committee sampling and corrupts after assignment",
        "objective": "selectively compromise assigned committees (strongest model)",
    },
    "escalation_flood": {
        "corruption_timing": "pre_sampling",
        "capabilities": "forces all transactions to escalate to Disputed via flood",
        "objective": "overload arbitration lane and inflate latency for all classes",
    },
}


# ------------------------------------------------------------------
# Step 11: Metadata writer
# ------------------------------------------------------------------
def _write_metadata(out_dir, *, config, seeds, experiment_name, n_boot,
                    extra=None):
    """Write metadata.json to the experiment output directory."""
    meta = {
        "git_commit": get_git_hash(),
        "config_hash": config_hash(config),
        "seeds": seeds,
        "bootstrap_B": n_boot,
        "simulation_duration_s": config["run"]["duration_s"],
        "warmup_duration_s": config["run"]["warmup_s"],
        "loss_model": "drop_no_retransmit",
        "drop_semantics": "packet discarded, no retry",
        "signature_sizes": {
            "ED25519_SIG_BYTES": ED25519_SIG_BYTES,
            "ML_DSA_44_SIG_BYTES": ML_DSA_44_SIG_BYTES,
            "MSG_HEADER_BYTES": MSG_HEADER_BYTES,
        },
        "experiment_name": experiment_name,
        "timestamp": datetime.now().isoformat(),
        "n_nodes": config["system"]["n_nodes"],
        "lambda_tps": config["workload"]["lambda_tps"],
        "method": "binding",
    }
    if extra:
        meta.update(extra)
    filepath = os.path.join(out_dir, "metadata.json")
    with open(filepath, "w") as f:
        json.dump(meta, f, indent=2, default=str)
    return filepath


# ------------------------------------------------------------------
# Core: single run with instrumentation
# ------------------------------------------------------------------
def run_single_instrumented(config, method="binding", seed=None):
    """Run a single sim and return (metrics_dict, results_list, instrumentation_dict)."""
    cfg = copy.deepcopy(config)
    if seed is not None:
        cfg["run"]["seed"] = seed

    sim = LedgerSimulation(cfg, method, seed=cfg["run"]["seed"])
    results = sim.run()

    run_id = f"{method}_s{cfg['run']['seed']}_{config_hash(cfg)}"
    metrics = compute_run_metrics(results, cfg, method, run_id)
    metrics["seed"] = cfg["run"]["seed"]
    metrics["config_hash"] = config_hash(cfg)
    metrics["timestamp"] = datetime.now().isoformat()

    instrumentation = sim.get_instrumentation()
    metrics["instrumentation"] = {k: v for k, v in instrumentation.items()
                                   if k not in ("arb_queue_depth_ts",
                                                "consistency_warnings")}

    return metrics, results, instrumentation


# ------------------------------------------------------------------
# Multi-seed runner
# ------------------------------------------------------------------
def run_multi_seed(config, seeds, method="binding", label="", out_dir=None,
                   n_boot=10_000, experiment_name=""):
    """Run simulation across multiple seeds, aggregate with bootstrap CI.

    Returns (all_metrics, summary_with_ci, all_instrumentations)
    """
    all_metrics = []
    all_instruments = []
    all_results = []

    for i, seed in enumerate(seeds):
        print(f"  [{label}] seed {seed} ({i+1}/{len(seeds)}) ...", end=" ", flush=True)
        t0 = time.time()
        m, res, instr = run_single_instrumented(config, method=method, seed=seed)
        dt = time.time() - t0
        n_fin = m["summary"]["overall"]["finalized_tx"]
        tps = m["summary"]["overall"]["throughput_tps"]
        print(f"done in {dt:.1f}s  ({n_fin} tx, {tps:.0f} TPS)")

        all_metrics.append(m)
        all_instruments.append(instr)
        all_results.append(res)

    # Aggregate with configurable n_boot
    agg = aggregate_multi_seed_metrics(all_metrics, n_boot=n_boot)

    # Save
    if out_dir:
        ensure_dir(out_dir)
        _save_raw_runs_csv(all_metrics, os.path.join(out_dir, "raw_runs.csv"))
        _save_summary_with_ci(agg, all_metrics, os.path.join(out_dir, "summary.csv"))
        _write_metadata(out_dir, config=config, seeds=seeds,
                        experiment_name=experiment_name or label,
                        n_boot=n_boot)

    return all_metrics, agg, all_instruments


def _save_raw_runs_csv(all_metrics, filepath):
    """Save per-seed raw results to CSV."""
    rows = []
    for m in all_metrics:
        ov = m["summary"]["overall"]
        instr = m.get("instrumentation", {})
        row = {
            "seed": m.get("seed", ""),
            "config_hash": m.get("config_hash", ""),
            "run_id": m.get("run_id", ""),
            "method": m.get("method", ""),
            "experiment_name": m.get("experiment_name", ""),
            "throughput_tps": ov.get("throughput_tps", 0),
            "finalization_rate": ov.get("finalization_rate", 0),
            "mean_latency_ms": ov.get("mean", 0),
            "p50_latency_ms": ov.get("median", 0),
            "p95_latency_ms": ov.get("p95", 0),
            "p99_latency_ms": ov.get("p99", 0),
            "p95_local_ms": ov.get("p95_local", 0),
            "p99_local_ms": ov.get("p99_local", 0),
            "unresolved_rate": ov.get("unresolved_rate", 0),
            "misfinalization_rate": ov.get("misfinalization_rate", 0),
            "total_tx": ov.get("total_tx", 0),
            "finalized_tx": ov.get("finalized_tx", 0),
            # Instrumentation
            "messages_total": instr.get("messages_total", 0),
            "bytes_total": instr.get("bytes_total", 0),
            "messages_per_finalized_tx": instr.get("messages_per_finalized_tx", 0),
            "bytes_per_finalized_tx": instr.get("bytes_per_finalized_tx", 0),
            "crypto_time_per_finalized_tx_ms": instr.get("crypto_time_per_finalized_tx_ms", 0),
            "sign_count_total": instr.get("sign_count_total", 0),
            "verify_count_total": instr.get("verify_count_total", 0),
            "validation_max_median_ratio": instr.get("validation_max_median_ratio", 0),
            "arbitration_max_median_ratio": instr.get("arbitration_max_median_ratio", 0),
            "validation_gini": instr.get("validation_gini", 0),
            "arbitration_gini": instr.get("arbitration_gini", 0),
        }
        rows.append(row)

    if rows:
        save_summary_csv(rows, filepath)
        print(f"  → raw_runs.csv saved ({len(rows)} rows)")


def _save_summary_with_ci(agg, all_metrics, filepath):
    """Save aggregated summary with bootstrap CI (Step 2: includes p50)."""
    rows = []
    # Step 2: must include p50
    for key in ["throughput_tps", "finalization_rate", "mean", "median",
                 "p95", "p99", "p95_local", "p99_local",
                 "unresolved_rate", "misfinalization_rate"]:
        ci = agg.get(key, {})
        label = "p50_latency" if key == "median" else key
        rows.append({
            "metric": label,
            "median": ci.get("median", 0),
            "ci_low": ci.get("ci_low", 0),
            "ci_high": ci.get("ci_high", 0),
            "n_seeds": len(all_metrics),
        })
    save_summary_csv(rows, filepath)
    print(f"  → summary.csv saved ({len(rows)} metrics)")


# ------------------------------------------------------------------
# Experiment: Load Sweep (Step 9 corrections)
# ------------------------------------------------------------------
def exp_load_sweep(config, seeds, out_base, n_boot=10_000,
                   lambda_values=None, class_mixes=None):
    """Load scaling λ sweep experiment.

    Step 9 corrections:
    - Adds timeout_rate and arbitration_utilization metrics
    - Adds queue_depth_vs_lambda.png plot
    """
    if lambda_values is None:
        lambda_values = LAMBDA_VALUES

    if class_mixes is None:
        class_mixes = [
            {"label": "baseline", "probs": {"Continuous": 0.70, "Sometimes": 0.20,
                                             "Once": 0.08, "Disputed": 0.02}},
        ]
        for ds in HEAVY_DISPUTED_SHARES:
            remaining = 1.0 - ds
            probs = {
                "Continuous": round(0.70 * remaining / 0.98, 4),
                "Sometimes": round(0.20 * remaining / 0.98, 4),
                "Once": round(0.08 * remaining / 0.98, 4),
                "Disputed": ds,
            }
            class_mixes.append({"label": f"disputed_{ds}", "probs": probs})

    all_sweep_rows = []

    for mix in class_mixes:
        print(f"\n{'='*60}")
        print(f"  Load Sweep — class mix: {mix['label']}")
        print(f"{'='*60}")

        for lam in lambda_values:
            cfg = copy.deepcopy(config)
            cfg["workload"]["lambda_tps"] = lam
            cfg["workload"]["class_probs"] = mix["probs"]

            run_label = f"lambda={lam}_{mix['label']}"
            run_out = os.path.join(out_base, "load_sweep", mix["label"], f"lambda_{lam}")

            print(f"\n  λ={lam} TPS, mix={mix['label']}")
            all_m, agg, all_instr = run_multi_seed(
                cfg, seeds, method="binding", label=run_label, out_dir=run_out,
                n_boot=n_boot, experiment_name="load_sweep"
            )

            row = {
                "lambda_tps": lam,
                "class_mix": mix["label"],
                "offered_load": lam,
                "goodput_tps_median": agg["throughput_tps"]["median"],
                "goodput_tps_ci_low": agg["throughput_tps"]["ci_low"],
                "goodput_tps_ci_high": agg["throughput_tps"]["ci_high"],
                "p50_latency_median": agg["median"]["median"],
                "p95_latency_median": agg["p95"]["median"],
                "p95_latency_ci_low": agg["p95"]["ci_low"],
                "p95_latency_ci_high": agg["p95"]["ci_high"],
                "p99_latency_median": agg["p99"]["median"],
                "p99_latency_ci_low": agg["p99"]["ci_low"],
                "p99_latency_ci_high": agg["p99"]["ci_high"],
                "finalization_rate_median": agg["finalization_rate"]["median"],
                "n_seeds": len(seeds),
            }

            # Step 9: timeout_rate = unresolved_rate
            row["timeout_rate_median"] = agg.get("unresolved_rate", {}).get("median", 0)

            # Step 9: arbitration utilization
            #   arb_utilization ≈ finalized(Disputed) / capacity
            arb_util_vals = []
            for m_dict in all_m:
                disputed_tx = m_dict["summary"]["by_class"].get("Disputed", {}).get("finalized_tx", 0)
                duration = cfg["run"]["duration_s"] - cfg["run"]["warmup_s"]
                arb_workers = cfg["system"]["lane_workers"].get("A", 1)
                arb_cost_s = cfg["costs_ms"]["lane_base"].get("arbitration_round", 200) / 1000.0
                capacity = arb_workers * duration / max(arb_cost_s, 0.001)
                arb_util_vals.append(disputed_tx / max(capacity, 1.0))
            row["arb_utilization_median"] = float(np.median(arb_util_vals))

            # By-class latencies
            for cls in ("Continuous", "Sometimes", "Once", "Disputed"):
                cls_agg = agg.get("by_class", {}).get(cls, {})
                for pk in ("p95", "p99", "p95_local", "p99_local"):
                    ci = cls_agg.get(pk, {"median": 0, "ci_low": 0, "ci_high": 0})
                    row[f"{cls}_{pk}_median"] = ci["median"]

            # Arb queue depth
            depths = []
            for instr in all_instr:
                ts = instr.get("arb_queue_depth_ts", [])
                if ts:
                    depths.extend([d for _, d in ts])
            if depths:
                row["arb_queue_depth_median"] = float(np.median(depths))
                row["arb_queue_depth_p95"] = float(np.percentile(depths, 95))
                row["arb_queue_depth_max"] = float(np.max(depths))

            all_sweep_rows.append(row)

    sweep_out = os.path.join(out_base, "load_sweep")
    ensure_dir(sweep_out)
    save_summary_csv(all_sweep_rows, os.path.join(sweep_out, "sweep_summary.csv"))
    _write_metadata(sweep_out, config=config, seeds=seeds,
                    experiment_name="load_sweep", n_boot=n_boot,
                    extra={"lambda_values": lambda_values})
    print(f"\n  → Load sweep summary saved to {sweep_out}/sweep_summary.csv")

    _plot_load_sweep(all_sweep_rows, sweep_out)
    return all_sweep_rows


def _plot_load_sweep(rows, out_dir):
    """Generate load sweep plots including queue_depth_vs_lambda (Step 9)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures_dir = ensure_dir(os.path.join(out_dir, "figures"))

    # Goodput vs λ
    for mix_label in set(r["class_mix"] for r in rows):
        mix_rows = sorted([r for r in rows if r["class_mix"] == mix_label],
                          key=lambda r: r["lambda_tps"])
        xs = [r["lambda_tps"] for r in mix_rows]
        ys = [r["goodput_tps_median"] for r in mix_rows]
        lo = [r["goodput_tps_ci_low"] for r in mix_rows]
        hi = [r["goodput_tps_ci_high"] for r in mix_rows]

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(xs, ys, "o-", lw=2, label=f"Goodput ({mix_label})")
        ax.fill_between(xs, lo, hi, alpha=0.2)
        ax.plot(xs, xs, "--", color="gray", alpha=0.5, label="Ideal (λ)")
        ax.set_xlabel("Arrival Rate λ (TPS)")
        ax.set_ylabel("Goodput (finalized TPS)")
        ax.set_title(f"Goodput vs λ — {mix_label}")
        ax.legend()
        ax.grid(True, alpha=0.15)
        fig.tight_layout()
        fig.savefig(os.path.join(figures_dir, f"goodput_vs_lambda_{mix_label}.png"), dpi=300)
        fig.savefig(os.path.join(figures_dir, f"goodput_vs_lambda_{mix_label}.pdf"))
        plt.close(fig)

    # Latency vs λ (Step 9)
    baseline_rows = sorted([r for r in rows if r["class_mix"] == "baseline"],
                            key=lambda r: r["lambda_tps"])
    if baseline_rows:
        xs = [r["lambda_tps"] for r in baseline_rows]

        fig, ax = plt.subplots(figsize=(10, 6))
        for pk, style, color, label in [
            ("p50_latency_median", "s-", "#4CAF50", "P50"),
            ("p95_latency_median", "o-", "#2196F3", "P95"),
            ("p99_latency_median", "^-", "#F44336", "P99"),
        ]:
            ys = [r.get(pk, 0) for r in baseline_rows]
            ax.plot(xs, ys, style, color=color, lw=2, label=label)
        ax.set_xlabel("Arrival Rate λ (TPS)")
        ax.set_ylabel("Anchored Latency (ms)")
        ax.set_title("Latency vs λ (baseline)")
        ax.legend()
        ax.grid(True, alpha=0.15)
        fig.tight_layout()
        fig.savefig(os.path.join(figures_dir, "latency_vs_lambda.png"), dpi=300)
        fig.savefig(os.path.join(figures_dir, "latency_vs_lambda.pdf"))
        plt.close(fig)

        # P95/P99 by class
        for cls in ("Continuous", "Sometimes", "Disputed"):
            fig, ax = plt.subplots(figsize=(10, 6))
            for pk, style, color in [("p95", "o-", "#2196F3"), ("p99", "^-", "#F44336")]:
                ys = [r.get(f"{cls}_{pk}_median", 0) for r in baseline_rows]
                ax.plot(xs, ys, style, color=color, lw=2, label=f"{pk.upper()}")
            ax.set_xlabel("Arrival Rate λ (TPS)")
            ax.set_ylabel("Latency (ms)")
            ax.set_title(f"{cls} P95/P99 vs λ")
            ax.legend()
            ax.grid(True, alpha=0.15)
            fig.tight_layout()
            fig.savefig(os.path.join(figures_dir, f"p95_p99_vs_lambda_{cls}.png"), dpi=300)
            fig.savefig(os.path.join(figures_dir, f"p95_p99_vs_lambda_{cls}.pdf"))
            plt.close(fig)

        # Step 9: Queue depth vs λ
        fig, ax = plt.subplots(figsize=(10, 6))
        ys_med = [r.get("arb_queue_depth_median", 0) for r in baseline_rows]
        ys_p95 = [r.get("arb_queue_depth_p95", 0) for r in baseline_rows]
        ax.plot(xs, ys_med, "o-", lw=2, color="#2196F3", label="Median Depth")
        ax.plot(xs, ys_p95, "^-", lw=2, color="#F44336", label="P95 Depth")
        ax.set_xlabel("Arrival Rate λ (TPS)")
        ax.set_ylabel("Arbitration Queue Depth")
        ax.set_title("Queue Depth vs λ")
        ax.legend()
        ax.grid(True, alpha=0.15)
        fig.tight_layout()
        fig.savefig(os.path.join(figures_dir, "queue_depth_vs_lambda.png"), dpi=300)
        fig.savefig(os.path.join(figures_dir, "queue_depth_vs_lambda.pdf"))
        plt.close(fig)

    print(f"  → Load sweep plots saved to {figures_dir}")


# ------------------------------------------------------------------
# Experiment: Targeted Adversary (Step 7 corrections)
# ------------------------------------------------------------------
def exp_adversary(config, seeds, out_base, n_boot=10_000):
    """Targeted adversary scenarios experiment.

    Step 7: includes corruption_timing, capabilities, objective metadata.
    """
    strategies = list(ADVERSARY_SPEC.keys())
    alphas = [0.10, 0.20, 0.25, 0.30, 0.33]

    all_rows = []
    adv_out = os.path.join(out_base, "adversary")
    ensure_dir(adv_out)

    for strategy in strategies:
        spec = ADVERSARY_SPEC[strategy]
        for alpha in alphas:
            print(f"\n  [ADVERSARY] strategy={strategy}, α={alpha}")
            cfg = copy.deepcopy(config)

            cfg["adversary"]["byzantine_frac"] = alpha
            cfg["adversary"]["strategy"] = strategy

            if strategy == "escalation_flood":
                cfg["workload"]["escalation_prob"] = 1.0
                cfg["adversary"]["flood_rate"] = 1.0

            if strategy == "role_targeted":
                cfg["adversary"]["target_tier"] = "J"

            if strategy == "committee_targeted_adaptive":
                cfg["adversary"]["post_sampling_adaptive"] = True

            run_label = f"adv_{strategy}_a{alpha}"
            run_out = os.path.join(adv_out, strategy, f"alpha_{alpha}")

            all_m, agg, all_instr = run_multi_seed(
                cfg, seeds, method="binding", label=run_label, out_dir=run_out,
                n_boot=n_boot, experiment_name="adversary"
            )

            misf_rates = [m["summary"]["overall"].get("misfinalization_rate", 0)
                          for m in all_m]
            fin_rates = [m["summary"]["overall"].get("finalization_rate", 0)
                         for m in all_m]
            tps_vals = [m["summary"]["overall"].get("throughput_tps", 0)
                        for m in all_m]

            offered = cfg["workload"]["lambda_tps"]

            row = {
                "strategy": strategy,
                "alpha": alpha,
                # Step 7: explicit adversary metadata
                "adversary_strategy": strategy,
                "corruption_timing": spec["corruption_timing"],
                "capabilities": spec["capabilities"],
                "objective": spec["objective"],
                "post_sampling_adaptive": strategy == "committee_targeted_adaptive",
                "misfinalization_rate_median": float(np.median(misf_rates)),
                "misfinalization_rate_p95": float(np.percentile(misf_rates, 95)) if len(misf_rates) > 1 else misf_rates[0],
                "finalization_rate_median": float(np.median(fin_rates)),
                "throughput_tps_median": float(np.median(tps_vals)),
                "liveness_collapse": float(np.median(tps_vals)) < 0.1 * offered,
                "n_seeds": len(seeds),
            }

            depths = []
            for instr in all_instr:
                ts = instr.get("arb_queue_depth_ts", [])
                if ts:
                    depths.extend([d for _, d in ts])
            if depths:
                row["arb_backlog_median"] = float(np.median(depths))
                row["arb_backlog_p95"] = float(np.percentile(depths, 95))

            if strategy == "escalation_flood":
                for cls in ("Continuous", "Sometimes"):
                    cls_p95 = [m["summary"]["by_class"].get(cls, {}).get("p95", 0)
                               for m in all_m]
                    row[f"{cls}_p95_under_flood"] = float(np.median(cls_p95))

            all_rows.append(row)

    save_summary_csv(all_rows, os.path.join(adv_out, "adversary_summary.csv"))
    _write_metadata(adv_out, config=config, seeds=seeds,
                    experiment_name="adversary", n_boot=n_boot,
                    extra={"adversary_strategies": strategies,
                           "alphas": alphas})
    _plot_adversary(all_rows, adv_out)
    print(f"\n  → Adversary results saved to {adv_out}")
    return all_rows


def _plot_adversary(rows, out_dir):
    """Generate adversary scenario plots."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures_dir = ensure_dir(os.path.join(out_dir, "figures"))
    strategies = sorted(set(r["strategy"] for r in rows))
    colors = ["#2196F3", "#FF9800", "#F44336", "#4CAF50", "#9C27B0"]

    fig, ax = plt.subplots(figsize=(10, 6))
    for i, strat in enumerate(strategies):
        strat_rows = sorted([r for r in rows if r["strategy"] == strat],
                           key=lambda r: r["alpha"])
        xs = [r["alpha"] for r in strat_rows]
        ys = [r["misfinalization_rate_median"] for r in strat_rows]
        ax.plot(xs, ys, "o-", color=colors[i % len(colors)], lw=2, label=strat)
    ax.set_xlabel("Byzantine Fraction (α)")
    ax.set_ylabel("Misfinalization Rate")
    ax.set_title("Misfinalization Rate vs α by Adversary Strategy")
    ax.legend()
    ax.grid(True, alpha=0.15)
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "adversary_misfinalization.png"), dpi=300)
    fig.savefig(os.path.join(figures_dir, "adversary_misfinalization.pdf"))
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    for i, strat in enumerate(strategies):
        strat_rows = sorted([r for r in rows if r["strategy"] == strat],
                           key=lambda r: r["alpha"])
        xs = [r["alpha"] for r in strat_rows]
        ys = [r["finalization_rate_median"] for r in strat_rows]
        ax.plot(xs, ys, "o-", color=colors[i % len(colors)], lw=2, label=strat)
    ax.set_xlabel("Byzantine Fraction (α)")
    ax.set_ylabel("Finalization Rate")
    ax.set_title("Liveness vs α by Adversary Strategy")
    ax.set_ylim(-0.05, 1.05)
    ax.legend()
    ax.grid(True, alpha=0.15)
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "adversary_liveness.png"), dpi=300)
    fig.savefig(os.path.join(figures_dir, "adversary_liveness.pdf"))
    plt.close(fig)
    print(f"  → Adversary plots saved to {figures_dir}")


# ------------------------------------------------------------------
# Experiment: Committee Size Sweep (Step 3 corrections)
# ------------------------------------------------------------------
def exp_committee_sweep(config, seeds, out_base, n_boot=10_000,
                        full_grid=False):
    """Committee-size sweep experiment.

    Step 3 corrections:
    - Default subset follows: diagonal + extremes + midpoint
    - --full-grid flag runs complete 4×4×3=48 grid
    - Output metadata includes committee_config_selection
    """
    all_rows = []
    comm_out = os.path.join(out_base, "committee_sweep")
    ensure_dir(comm_out)

    if full_grid:
        configs_to_run = [
            {"O": mO, "J": mJ, "A": mA}
            for mO in COMMITTEE_O_SIZES
            for mJ in COMMITTEE_J_SIZES
            for mA in COMMITTEE_A_SIZES
        ]
        selection_method = "full_grid"
    else:
        # Step 3: Diagonal + extremes + midpoint
        configs_to_run = [
            {"O": 7,  "J": 13, "A": 13},   # diagonal small
            {"O": 13, "J": 19, "A": 19},    # diagonal mid-low
            {"O": 19, "J": 25, "A": 25},    # diagonal mid-high
            {"O": 25, "J": 31, "A": 25},    # diagonal large
            {"O": 13, "J": 25, "A": 19},    # midpoint
            {"O": 7,  "J": 31, "A": 25},    # extreme: min O + max J/A
            {"O": 25, "J": 13, "A": 13},    # extreme: max O + min J/A
        ]
        selection_method = "subset"

    print(f"\n  Committee sweep: {len(configs_to_run)} configs ({selection_method})")

    for sizes in configs_to_run:
        mO, mJ, mA = sizes["O"], sizes["J"], sizes["A"]
        fO, fJ, fA = (mO-1)//3, (mJ-1)//3, (mA-1)//3

        print(f"\n  [COMMITTEE] O={mO}(f={fO}), J={mJ}(f={fJ}), A={mA}(f={fA})")

        cfg = copy.deepcopy(config)
        cfg["system"]["committee_sizes"] = {"O": mO, "J": mJ, "A": mA}

        run_label = f"comm_O{mO}_J{mJ}_A{mA}"
        run_out = os.path.join(comm_out, run_label)

        all_m, agg, all_instr = run_multi_seed(
            cfg, seeds, method="binding", label=run_label, out_dir=run_out,
            n_boot=n_boot, experiment_name="committee_sweep"
        )

        row = {
            "m_O": mO, "m_J": mJ, "m_A": mA,
            "f_O": fO, "f_J": fJ, "f_A": fA,
            "q_O": 2*fO+1, "q_J": 2*fJ+1, "q_A": 2*fA+1,
            "throughput_tps_median": agg["throughput_tps"]["median"],
            "finalization_rate_median": agg["finalization_rate"]["median"],
            "p95_latency_median": agg["p95"]["median"],
            "p99_latency_median": agg["p99"]["median"],
            "misfinalization_rate_median": agg.get("misfinalization_rate", {}).get("median", 0),
            "n_seeds": len(seeds),
        }

        msgs_per_tx = [instr.get("messages_per_finalized_tx", 0) for instr in all_instr]
        bytes_per_tx = [instr.get("bytes_per_finalized_tx", 0) for instr in all_instr]
        crypto_per_tx = [instr.get("crypto_time_per_finalized_tx_ms", 0) for instr in all_instr]
        row["messages_per_tx_median"] = float(np.median(msgs_per_tx))
        row["bytes_per_tx_median"] = float(np.median(bytes_per_tx))
        row["crypto_time_per_tx_ms_median"] = float(np.median(crypto_per_tx))

        val_ratios = [instr.get("validation_max_median_ratio", 0) for instr in all_instr]
        row["validation_max_median_ratio"] = float(np.median(val_ratios))

        all_rows.append(row)

    save_summary_csv(all_rows, os.path.join(comm_out, "committee_sweep_summary.csv"))
    _write_metadata(comm_out, config=config, seeds=seeds,
                    experiment_name="committee_sweep", n_boot=n_boot,
                    extra={"committee_config_selection": selection_method,
                           "n_configs": len(configs_to_run)})
    print(f"\n  → Committee sweep saved to {comm_out}")
    return all_rows


# ------------------------------------------------------------------
# Experiment: Network Impairment Sweep (Step 4 corrections)
# ------------------------------------------------------------------
def exp_network_sweep(config, seeds, out_base, n_boot=10_000):
    """Network impairment sweep.

    Step 4: explicit loss_model metadata, serialization_delay documented.
    """
    all_rows = []
    net_out = os.path.join(out_base, "network_sweep")
    ensure_dir(net_out)

    representative_points = [
        {"rtt": 10, "jitter": 0, "loss": 0, "bw": float('inf')},
        {"rtt": 30, "jitter": 5, "loss": 0, "bw": float('inf')},
        {"rtt": 60, "jitter": 5, "loss": 0, "bw": float('inf')},
        {"rtt": 120, "jitter": 20, "loss": 0, "bw": float('inf')},
        {"rtt": 30, "jitter": 5, "loss": 0.005, "bw": float('inf')},
        {"rtt": 30, "jitter": 5, "loss": 0.01, "bw": float('inf')},
        {"rtt": 30, "jitter": 5, "loss": 0, "bw": 1e8},
        {"rtt": 60, "jitter": 20, "loss": 0.005, "bw": 1e8},
    ]

    for point in representative_points:
        rtt, jitter, loss, bw = point["rtt"], point["jitter"], point["loss"], point["bw"]
        bw_label = "inf" if bw == float('inf') else f"{bw/1e6:.0f}Mbps"

        print(f"\n  [NETWORK] RTT={rtt}ms, jitter={jitter}ms, loss={loss*100}%, BW={bw_label}")

        cfg = copy.deepcopy(config)
        cfg["network"]["rtt_mean_ms"] = rtt
        cfg["network"]["rtt_jitter_ms"] = jitter
        cfg["network"]["packet_loss_rate"] = loss
        cfg["network"]["bandwidth_bps"] = bw

        run_label = f"net_rtt{rtt}_j{jitter}_l{loss}_bw{bw_label}"
        run_out = os.path.join(net_out, run_label)

        all_m, agg, all_instr = run_multi_seed(
            cfg, seeds, method="binding", label=run_label, out_dir=run_out,
            n_boot=n_boot, experiment_name="network_sweep"
        )

        row = {
            "rtt_mean_ms": rtt,
            "jitter_ms": jitter,
            "loss_rate": loss,
            "bandwidth": bw_label,
            # Step 4: explicit semantics
            "loss_model": "drop_no_retransmit",
            "drop_semantics": "packet discarded, no retry",
            "serialization_delay": "bytes / bandwidth" if bw != float('inf') else "none",
            "throughput_tps_median": agg["throughput_tps"]["median"],
            "finalization_rate_median": agg["finalization_rate"]["median"],
            "p95_latency_median": agg["p95"]["median"],
            "p99_latency_median": agg["p99"]["median"],
            "n_seeds": len(seeds),
        }
        all_rows.append(row)

    save_summary_csv(all_rows, os.path.join(net_out, "network_sweep_summary.csv"))
    _write_metadata(net_out, config=config, seeds=seeds,
                    experiment_name="network_sweep", n_boot=n_boot,
                    extra={"loss_model": "drop_no_retransmit",
                           "serialization_delay_model": "bytes/bandwidth"})
    _plot_network_sweep(all_rows, net_out)
    print(f"\n  → Network sweep saved to {net_out}")
    return all_rows


def _plot_network_sweep(rows, out_dir):
    """Generate network sweep plots."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures_dir = ensure_dir(os.path.join(out_dir, "figures"))

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    base_rows = sorted([r for r in rows if r["loss_rate"] == 0 and r["bandwidth"] == "inf"],
                        key=lambda r: r["rtt_mean_ms"])
    if base_rows:
        xs = [r["rtt_mean_ms"] for r in base_rows]
        ys = [r["throughput_tps_median"] for r in base_rows]
        axes[0].plot(xs, ys, "o-", lw=2)
        axes[0].set_xlabel("RTT Mean (ms)")
        axes[0].set_ylabel("Throughput (TPS)")
        axes[0].set_title("Throughput vs RTT")
        axes[0].grid(True, alpha=0.15)

        ys = [r["p95_latency_median"] for r in base_rows]
        axes[1].plot(xs, ys, "^-", color="#F44336", lw=2)
        axes[1].set_xlabel("RTT Mean (ms)")
        axes[1].set_ylabel("P95 Latency (ms)")
        axes[1].set_title("P95 Latency vs RTT")
        axes[1].grid(True, alpha=0.15)

    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "network_sweep_rtt.png"), dpi=300)
    fig.savefig(os.path.join(figures_dir, "network_sweep_rtt.pdf"))
    plt.close(fig)
    print(f"  → Network sweep plots saved to {figures_dir}")


# ------------------------------------------------------------------
# Experiment: Interference + Queue Coupling (Step 10 corrections)
# ------------------------------------------------------------------
def exp_interference(config, seeds, out_base, n_boot=10_000):
    """Cross-class interference and queue coupling analysis.

    Step 10: outputs interference_metrics.csv, cross-correlation ±5s.
    """
    intf_out = os.path.join(out_base, "interference")
    ensure_dir(intf_out)

    print("\n  [INTERFERENCE] Running baseline ...")
    baseline_m, baseline_agg, baseline_instr = run_multi_seed(
        config, seeds, method="binding", label="baseline",
        out_dir=os.path.join(intf_out, "baseline"),
        n_boot=n_boot, experiment_name="interference"
    )

    stress_scenarios = [
        {"label": "high_load", "lambda_tps": 1500},
        {"label": "extreme_load", "lambda_tps": 2000},
        {"label": "high_disputed", "escalation_prob": 0.20},
        {"label": "extreme_disputed", "escalation_prob": 0.50},
    ]

    interference_rows = []
    for scenario in stress_scenarios:
        print(f"\n  [INTERFERENCE] Stress: {scenario['label']}")
        cfg = copy.deepcopy(config)
        if "lambda_tps" in scenario:
            cfg["workload"]["lambda_tps"] = scenario["lambda_tps"]
        if "escalation_prob" in scenario:
            cfg["workload"]["escalation_prob"] = scenario["escalation_prob"]

        stress_m, stress_agg, stress_instr = run_multi_seed(
            cfg, seeds, method="binding", label=scenario["label"],
            out_dir=os.path.join(intf_out, scenario["label"]),
            n_boot=n_boot, experiment_name="interference"
        )

        for cls in ("Continuous", "Sometimes", "Once"):
            baseline_p95 = baseline_agg.get("by_class", {}).get(cls, {}).get(
                "p95", {"median": 1.0})["median"]
            stress_p95 = stress_agg.get("by_class", {}).get(cls, {}).get(
                "p95", {"median": 0.0})["median"]

            if baseline_p95 > 0:
                interference = (stress_p95 - baseline_p95) / baseline_p95
            else:
                interference = 0.0

            interference_rows.append({
                "scenario": scenario["label"],
                "class": cls,
                "baseline_p95": baseline_p95,
                "stress_p95": stress_p95,
                "interference_I": interference,
            })

    # Step 10: save as interference_metrics.csv (corrected name)
    save_summary_csv(interference_rows,
                     os.path.join(intf_out, "interference_metrics.csv"))

    # Queue coupling with cross-correlation ±5s
    _queue_coupling_analysis(baseline_m, baseline_instr, intf_out)

    _write_metadata(intf_out, config=config, seeds=seeds,
                    experiment_name="interference", n_boot=n_boot)
    _plot_interference(interference_rows, intf_out)
    print(f"\n  → Interference analysis saved to {intf_out}")
    return interference_rows


def _queue_coupling_analysis(all_metrics, all_instrumentations, out_dir):
    """Compute correlation and cross-correlation ±5s for queue coupling."""
    coupling_rows = []
    for i, (m, instr) in enumerate(zip(all_metrics, all_instrumentations)):
        ts = instr.get("arb_queue_depth_ts", [])
        if not ts or len(ts) < 10:
            continue

        times = np.array([t for t, _ in ts])
        depths = np.array([d for _, d in ts])

        if len(depths) < 10:
            continue

        # Auto-correlation at lag 1
        autocorr = float(np.corrcoef(depths[:-1], depths[1:])[0, 1])

        # Step 10: cross-correlation ±5 seconds
        dt = np.median(np.diff(times)) if len(times) > 1 else 0.5
        steps_5s = max(1, int(5.0 / dt))
        xcorr_results = {}
        for lag in range(-steps_5s, steps_5s + 1):
            if lag == 0:
                xcorr_results[f"xcorr_lag{lag}"] = 1.0
            elif lag > 0 and lag < len(depths):
                c = float(np.corrcoef(depths[:-lag], depths[lag:])[0, 1])
                xcorr_results[f"xcorr_lag{lag}"] = c
            elif lag < 0 and -lag < len(depths):
                c = float(np.corrcoef(depths[-lag:], depths[:lag])[0, 1])
                xcorr_results[f"xcorr_lag{lag}"] = c

        row = {
            "seed": m.get("seed", i),
            "mean_depth": float(np.mean(depths)),
            "max_depth": float(np.max(depths)),
            "autocorr_lag1": autocorr,
        }
        # Add representative cross-correlation lags
        for key in [f"xcorr_lag{-steps_5s}", "xcorr_lag0",
                     f"xcorr_lag{steps_5s}"]:
            if key in xcorr_results:
                row[key] = xcorr_results[key]

        coupling_rows.append(row)

    if coupling_rows:
        save_summary_csv(coupling_rows,
                         os.path.join(out_dir, "queue_coupling.csv"))


def _plot_interference(rows, out_dir):
    """Generate interference bar plot."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures_dir = ensure_dir(os.path.join(out_dir, "figures"))
    scenarios = sorted(set(r["scenario"] for r in rows))
    classes = ["Continuous", "Sometimes", "Once"]
    colors = {"Continuous": "#2196F3", "Sometimes": "#FF9800", "Once": "#4CAF50"}

    x = np.arange(len(scenarios))
    w = 0.25

    fig, ax = plt.subplots(figsize=(12, 6))
    for i, cls in enumerate(classes):
        vals = []
        for scen in scenarios:
            match = [r for r in rows if r["scenario"] == scen and r["class"] == cls]
            vals.append(match[0]["interference_I"] if match else 0)
        ax.bar(x + i * w, vals, w, label=cls, color=colors[cls])

    ax.set_xlabel("Stress Scenario")
    ax.set_ylabel("Interference I_c(S)")
    ax.set_title("Cross-Class Interference under Stress")
    ax.set_xticks(x + w)
    ax.set_xticklabels(scenarios, rotation=15, ha="right")
    ax.legend()
    ax.grid(True, alpha=0.15, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "interference_bar.png"), dpi=300)
    fig.savefig(os.path.join(figures_dir, "interference_bar.pdf"))
    plt.close(fig)
    print(f"  → Interference plots saved to {figures_dir}")


# ------------------------------------------------------------------
# CLI (Step 2, 3 corrections)
# ------------------------------------------------------------------
def _parse_seeds(args):
    if args.seeds:
        return [int(s) for s in args.seeds.split(",")]
    base = args.base_seed
    n = args.num_seeds
    return list(range(base, base + n))


def main():
    parser = argparse.ArgumentParser(
        description="Multi-seed experiment runner for criticality-binding ledger simulation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--experiment", required=True,
                        choices=["baseline", "load_sweep", "adversary",
                                 "committee_sweep", "network_sweep",
                                 "interference", "all"],
                        help="Experiment to run")
    parser.add_argument("--config", default=DEFAULT_CONFIG,
                        help="Path to base YAML config")
    parser.add_argument("--seeds", default=None,
                        help="Comma-separated seed list (e.g. 1,2,3,...)")
    parser.add_argument("--num-seeds", type=int, default=10,
                        help="Number of seeds (default 10)")
    parser.add_argument("--base-seed", type=int, default=1,
                        help="Base seed (default 1)")
    parser.add_argument("--out", default=None,
                        help="Output directory (default: results/<exp_name>)")
    parser.add_argument("--warmup-sec", type=float, default=None,
                        help="Override warmup seconds")
    parser.add_argument("--duration-sec", type=float, default=None,
                        help="Override duration seconds")
    # Step 2: --bootstrap-B
    parser.add_argument("--bootstrap-B", type=int, default=10_000,
                        dest="bootstrap_B",
                        help="Number of bootstrap resamples (default 10000)")
    # Step 3: --full-grid
    parser.add_argument("--full-grid", action="store_true",
                        help="Run full 48-config committee grid instead of subset")

    args = parser.parse_args()

    config = load_config(args.config)
    seeds = _parse_seeds(args)
    n_boot = args.bootstrap_B

    if args.warmup_sec is not None:
        config["run"]["warmup_s"] = args.warmup_sec
    if args.duration_sec is not None:
        config["run"]["duration_s"] = args.duration_sec

    out_base = args.out or str(project_root() / "results" / args.experiment)
    ensure_dir(out_base)

    print(f"{'='*60}")
    print(f"  Experiment: {args.experiment}")
    print(f"  Seeds: {seeds}")
    print(f"  Bootstrap B: {n_boot}")
    print(f"  Output: {out_base}")
    print(f"{'='*60}")

    experiments = {
        "baseline": lambda: run_multi_seed(
            config, seeds, method="binding", label="baseline",
            out_dir=out_base, n_boot=n_boot, experiment_name="baseline"
        ),
        "load_sweep": lambda: exp_load_sweep(config, seeds, out_base,
                                              n_boot=n_boot),
        "adversary": lambda: exp_adversary(config, seeds, out_base,
                                            n_boot=n_boot),
        "committee_sweep": lambda: exp_committee_sweep(
            config, seeds, out_base, n_boot=n_boot,
            full_grid=args.full_grid
        ),
        "network_sweep": lambda: exp_network_sweep(config, seeds, out_base,
                                                     n_boot=n_boot),
        "interference": lambda: exp_interference(config, seeds, out_base,
                                                   n_boot=n_boot),
    }

    if args.experiment == "all":
        for name, fn in experiments.items():
            print(f"\n{'#'*60}")
            print(f"# Running: {name}")
            print(f"{'#'*60}")
            fn()
    else:
        experiments[args.experiment]()

    print(f"\n{'='*60}")
    print(f"  DONE — {args.experiment}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()

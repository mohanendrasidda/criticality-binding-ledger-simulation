#!/usr/bin/env python3
"""Comprehensive evaluation sweep orchestrator.

Runs the three missing acceptance-grade evaluation sweeps:
  1. Load scaling λ sweep (capacity region)
  2. Network impairment sweep (RTT/jitter/loss/bandwidth)
  3. Full simulation committee-size sweep

Also re-runs existing sweeps with increased seed counts
(10 normal, 20 adversary) and exports a paste-ready results pack.

Usage:
  python src/run_evaluation_sweeps.py --all
  python src/run_evaluation_sweeps.py --load-sweep
  python src/run_evaluation_sweeps.py --network-sweep
  python src/run_evaluation_sweeps.py --committee-sweep
  python src/run_evaluation_sweeps.py --rerun-existing
  python src/run_evaluation_sweeps.py --export-pack
"""

import argparse
import copy
import csv
import json
import math
import os
import shutil
import sys
import time
from datetime import datetime

import numpy as np

# Path setup
_THIS = os.path.dirname(os.path.abspath(__file__))
if _THIS not in sys.path:
    sys.path.insert(0, _THIS)
_EXP = os.path.join(_THIS, "experiments")
if _EXP not in sys.path:
    sys.path.insert(0, _EXP)

from utils import load_config, ensure_dir, project_root, config_hash, get_git_hash
from model import LedgerSimulation
from metrics import compute_run_metrics, save_summary_csv
from analysis.stats import bootstrap_ci, aggregate_multi_seed_metrics
from instrumentation import ED25519_SIG_BYTES, ML_DSA_44_SIG_BYTES, MSG_HEADER_BYTES
from baselines import UniformBFTBaseline, DAGOnlyBaseline, NarwhalLikeBaseline

# ── Constants ──────────────────────────────────────────────────────
ROOT = str(project_root())
DEFAULT_CFG = os.path.join(ROOT, "configs", "base.yaml")

LAMBDA_VALUES = [100, 200, 400, 600, 800, 1000, 1200, 1500, 2000]
HEAVY_DISPUTED = [0.05, 0.10]
NORMAL_SEEDS = 10
ADVERSARY_SEEDS = 20

TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")


# ── Helpers ────────────────────────────────────────────────────────
def _make_seeds(n, base=1):
    return list(range(base, base + n))


def _write_meta(out_dir, *, config, seeds, name, n_boot=10000, extra=None):
    meta = {
        "experiment_name": name,
        "timestamp": datetime.now().isoformat(),
        "git_commit": get_git_hash(),
        "config_hash": config_hash(config),
        "seeds": seeds,
        "n_seeds": len(seeds),
        "bootstrap_B": n_boot,
        "duration_s": config["run"]["duration_s"],
        "warmup_s": config["run"]["warmup_s"],
        "loss_model": "drop_no_retransmit",
        "loss_semantics": "packet discarded, no retry",
        "bandwidth_model": "serialization_delay = bytes / bandwidth",
        "serialization_delay_enabled": True,
        "n_nodes": config["system"]["n_nodes"],
        "lambda_tps": config["workload"]["lambda_tps"],
    }
    if extra:
        meta.update(extra)
    fp = os.path.join(out_dir, "metadata.json")
    with open(fp, "w") as f:
        json.dump(meta, f, indent=2, default=str)
    return fp


def _run_single(config, method="binding", seed=None):
    cfg = copy.deepcopy(config)
    if seed is not None:
        cfg["run"]["seed"] = seed
    # Dispatch: proposed -> binding; baselines use same workload/crypto
    if method == "proposed":
        sim = LedgerSimulation(cfg, "binding", seed=cfg["run"]["seed"])
    elif method == "uniform_bft":
        sim = UniformBFTBaseline(cfg, seed=cfg["run"]["seed"])
    elif method == "dag_only":
        sim = DAGOnlyBaseline(cfg, seed=cfg["run"]["seed"])
    elif method == "narwhal_like":
        sim = NarwhalLikeBaseline(cfg, seed=cfg["run"]["seed"])
    else:
        sim = LedgerSimulation(cfg, method, seed=cfg["run"]["seed"])
    results = sim.run()
    rid = f"{method}_s{cfg['run']['seed']}_{config_hash(cfg)}"
    metrics = compute_run_metrics(results, cfg, method, rid)
    metrics["seed"] = cfg["run"]["seed"]
    instr = getattr(sim, "get_instrumentation", lambda: {})()
    return metrics, results, instr


def _run_multi(config, seeds, method="binding", label="", n_boot=10000):
    all_m, all_i = [], []
    for i, s in enumerate(seeds):
        print(f"    [{label}] seed {s} ({i+1}/{len(seeds)}) ...", end=" ", flush=True)
        t0 = time.time()
        m, _, instr = _run_single(config, method=method, seed=s)
        dt = time.time() - t0
        tps = m["summary"]["overall"]["throughput_tps"]
        print(f"done {dt:.1f}s ({tps:.0f} TPS)")
        all_m.append(m)
        all_i.append(instr)
    agg = aggregate_multi_seed_metrics(all_m, n_boot=n_boot)
    return all_m, agg, all_i


def _save_raw(all_m, fp):
    rows = []
    for m in all_m:
        ov = m["summary"]["overall"]
        ins = m.get("instrumentation", {})
        rows.append({
            "seed": m.get("seed", ""),
            "throughput_tps": ov.get("throughput_tps", 0),
            "finalization_rate": ov.get("finalization_rate", 0),
            "p50_latency_ms": ov.get("median", 0),
            "p95_latency_ms": ov.get("p95", 0),
            "p99_latency_ms": ov.get("p99", 0),
            "p95_local_ms": ov.get("p95_local", 0),
            "unresolved_rate": ov.get("unresolved_rate", 0),
            "misfinalization_rate": ov.get("misfinalization_rate", 0),
            "total_tx": ov.get("total_tx", 0),
            "finalized_tx": ov.get("finalized_tx", 0),
        })
    if rows:
        save_summary_csv(rows, fp)


def _save_summary(agg, all_m, fp):
    rows = []
    for key in ["throughput_tps", "finalization_rate", "median", "p95",
                 "p99", "p95_local", "p99_local", "unresolved_rate",
                 "misfinalization_rate", "reversal_rate"]:
        ci = agg.get(key, {})
        rows.append({
            "metric": key,
            "median": ci.get("median", 0),
            "ci_low": ci.get("ci_low", 0),
            "ci_high": ci.get("ci_high", 0),
            "n_seeds": len(all_m),
        })
    save_summary_csv(rows, fp)


def _knee_point(xs, ys):
    """Heuristic knee detection: max curvature point."""
    if len(xs) < 3:
        return xs[0] if xs else None
    xs_n = np.array(xs, dtype=float)
    ys_n = np.array(ys, dtype=float)
    xs_n = (xs_n - xs_n.min()) / max(xs_n.max() - xs_n.min(), 1)
    ys_n = (ys_n - ys_n.min()) / max(ys_n.max() - ys_n.min(), 1)
    max_curv, knee_idx = 0, 0
    for i in range(1, len(xs_n) - 1):
        dx1, dy1 = xs_n[i] - xs_n[i-1], ys_n[i] - ys_n[i-1]
        dx2, dy2 = xs_n[i+1] - xs_n[i], ys_n[i+1] - ys_n[i]
        cross = abs(dx1 * dy2 - dx2 * dy1)
        denom = math.sqrt((dx1**2 + dy1**2) * (dx2**2 + dy2**2)) + 1e-12
        curv = cross / denom
        if curv > max_curv:
            max_curv = curv
            knee_idx = i
    return xs[knee_idx]


# ── Plotting helpers ───────────────────────────────────────────────
def _init_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 11, "axes.grid": True, "grid.alpha": 0.15,
        "figure.dpi": 150, "savefig.dpi": 300,
    })
    return plt


def _savefig(fig, d, name):
    fig.savefig(os.path.join(d, f"{name}.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(d, f"{name}.pdf"), bbox_inches="tight")


# ══════════════════════════════════════════════════════════════════
# STEP 1: LOAD SWEEP
# ══════════════════════════════════════════════════════════════════
def run_load_sweep(config, n_seeds=NORMAL_SEEDS):
    print("\n" + "="*70)
    print("  STEP 1 — LOAD SCALING λ SWEEP")
    print("="*70)
    seeds = _make_seeds(n_seeds)
    ts = TIMESTAMP
    out = ensure_dir(os.path.join(ROOT, "results", "load_sweep", ts))
    plots_dir = ensure_dir(os.path.join(out, "plots"))

    # Build class mixes
    mixes = [{"label": "baseline", "probs": {"Continuous": 0.70, "Sometimes": 0.20,
                                               "Once": 0.08, "Disputed": 0.02}}]
    for ds in HEAVY_DISPUTED:
        rem = 1.0 - ds
        mixes.append({"label": f"disputed_{ds}", "probs": {
            "Continuous": round(0.70 * rem / 0.98, 4),
            "Sometimes": round(0.20 * rem / 0.98, 4),
            "Once": round(0.08 * rem / 0.98, 4),
            "Disputed": ds,
        }})

    all_rows = []
    for mix in mixes:
        print(f"\n  ── Mix: {mix['label']} ──")
        for lam in LAMBDA_VALUES:
            cfg = copy.deepcopy(config)
            cfg["workload"]["lambda_tps"] = lam
            cfg["workload"]["class_probs"] = mix["probs"]
            # Ensure network fields exist
            cfg["network"].setdefault("packet_loss_rate", 0.0)
            cfg["network"].setdefault("bandwidth_bps", float('inf'))

            lbl = f"λ={lam}_{mix['label']}"
            print(f"\n  λ={lam}")
            all_m, agg, all_i = _run_multi(cfg, seeds, label=lbl)

            # Save per-point
            pt_dir = ensure_dir(os.path.join(out, mix["label"], f"lambda_{lam}"))
            _save_raw(all_m, os.path.join(pt_dir, "raw_runs.csv"))
            _save_summary(agg, all_m, os.path.join(pt_dir, "summary.csv"))
            _write_meta(pt_dir, config=cfg, seeds=seeds, name="load_sweep")

            row = {
                "lambda_tps": lam, "class_mix": mix["label"],
                "offered_load": lam,
                "goodput_tps": agg["throughput_tps"]["median"],
                "goodput_ci_lo": agg["throughput_tps"]["ci_low"],
                "goodput_ci_hi": agg["throughput_tps"]["ci_high"],
                "finalization_rate": agg["finalization_rate"]["median"],
                "timeout_rate": agg.get("unresolved_rate", {}).get("median", 0),
                "unresolved_rate": agg.get("unresolved_rate", {}).get("median", 0),
                "anchored_p50": agg["median"]["median"],
                "anchored_p95": agg["p95"]["median"],
                "anchored_p95_ci_lo": agg["p95"]["ci_low"],
                "anchored_p95_ci_hi": agg["p95"]["ci_high"],
                "anchored_p99": agg["p99"]["median"],
                "anchored_p99_ci_lo": agg["p99"]["ci_low"],
                "anchored_p99_ci_hi": agg["p99"]["ci_high"],
                "local_p95": agg.get("p95_local", {}).get("median", 0),
                "local_p99": agg.get("p99_local", {}).get("median", 0),
                "n_seeds": len(seeds),
            }

            # Arb utilization
            util_vals = []
            for md in all_m:
                d_tx = md["summary"]["by_class"].get("Disputed", {}).get("finalized_tx",
                       md["summary"]["by_class"].get("Disputed", {}).get("finalized", 0))
                dur = cfg["run"]["duration_s"] - cfg["run"]["warmup_s"]
                aw = cfg["system"]["lane_workers"].get("A", 1)
                ac = cfg["costs_ms"]["lane_base"].get("arbitration_round", 200) / 1000.0
                cap = aw * dur / max(ac, 0.001)
                util_vals.append(d_tx / max(cap, 1.0))
            row["arb_utilization"] = float(np.median(util_vals))

            # By-class P95
            for cls in ("Continuous", "Sometimes", "Once", "Disputed"):
                ca = agg.get("by_class", {}).get(cls, {})
                row[f"{cls}_local_p95"] = ca.get("p95_local", {}).get("median", 0)
                row[f"{cls}_p95"] = ca.get("p95", {}).get("median", 0)

            # Queue depth
            depths = []
            for instr in all_i:
                ts_data = instr.get("arb_queue_depth_ts", [])
                if ts_data:
                    depths.extend([d for _, d in ts_data])
            if depths:
                row["arb_queue_depth_mean"] = float(np.mean(depths))
                row["arb_queue_depth_p95"] = float(np.percentile(depths, 95))
                row["arb_queue_depth_max"] = float(np.max(depths))

            all_rows.append(row)

    # Save sweep summary
    save_summary_csv(all_rows, os.path.join(out, "summary.csv"))

    # Compute knee point
    bl = sorted([r for r in all_rows if r["class_mix"] == "baseline"],
                key=lambda r: r["lambda_tps"])
    knee = None
    if bl:
        knee = _knee_point([r["lambda_tps"] for r in bl],
                           [r["anchored_p95"] for r in bl])
    _write_meta(out, config=config, seeds=seeds, name="load_sweep",
                extra={"lambda_values": LAMBDA_VALUES,
                       "lambda_knee_estimate": knee,
                       "class_mixes": [m["label"] for m in mixes]})

    # ── Plots ──
    _plot_load_sweep(all_rows, plots_dir, bl, knee)

    print(f"\n  ✓ Load sweep complete → {out}")
    return out, all_rows


def _plot_load_sweep(all_rows, plots_dir, bl, knee):
    plt = _init_mpl()

    # 1. Goodput vs λ (per mix)
    for mix_lbl in sorted(set(r["class_mix"] for r in all_rows)):
        mr = sorted([r for r in all_rows if r["class_mix"] == mix_lbl],
                    key=lambda r: r["lambda_tps"])
        xs = [r["lambda_tps"] for r in mr]
        ys = [r["goodput_tps"] for r in mr]
        lo = [r["goodput_ci_lo"] for r in mr]
        hi = [r["goodput_ci_hi"] for r in mr]
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(xs, ys, "o-", lw=2, label=f"Goodput ({mix_lbl})")
        ax.fill_between(xs, lo, hi, alpha=0.2)
        ax.plot(xs, xs, "--", color="gray", alpha=0.5, label="Ideal")
        if knee and mix_lbl == "baseline":
            ax.axvline(knee, ls=":", color="red", alpha=0.7, label=f"Knee ≈ {knee}")
        ax.set_xlabel("Arrival Rate λ (TPS)")
        ax.set_ylabel("Goodput (finalized TPS)")
        ax.set_title(f"Goodput vs λ — {mix_lbl}")
        ax.legend(); fig.tight_layout()
        _savefig(fig, plots_dir, f"goodput_vs_lambda_{mix_lbl}")
        plt.close(fig)

    if not bl:
        return

    xs = [r["lambda_tps"] for r in bl]

    # 2. Anchored P95 vs λ
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(xs, [r["anchored_p95"] for r in bl], "o-", lw=2, color="#2196F3")
    ax.fill_between(xs, [r["anchored_p95_ci_lo"] for r in bl],
                    [r["anchored_p95_ci_hi"] for r in bl], alpha=0.2)
    if knee:
        ax.axvline(knee, ls=":", color="red", alpha=0.7, label=f"Knee ≈ {knee}")
    ax.set_xlabel("λ (TPS)"); ax.set_ylabel("Anchored P95 (ms)")
    ax.set_title("Anchored P95 Latency vs λ"); ax.legend(); fig.tight_layout()
    _savefig(fig, plots_dir, "anchored_p95_vs_lambda"); plt.close(fig)

    # 3. Anchored P99 vs λ
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(xs, [r["anchored_p99"] for r in bl], "^-", lw=2, color="#F44336")
    ax.fill_between(xs, [r["anchored_p99_ci_lo"] for r in bl],
                    [r["anchored_p99_ci_hi"] for r in bl], alpha=0.2, color="#F44336")
    ax.set_xlabel("λ (TPS)"); ax.set_ylabel("Anchored P99 (ms)")
    ax.set_title("Anchored P99 Latency vs λ"); fig.tight_layout()
    _savefig(fig, plots_dir, "anchored_p99_vs_lambda"); plt.close(fig)

    # 4. Local P95 by class overlay
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(xs, [r["local_p95"] for r in bl], "o-", lw=2, label="Overall")
    for cls, c in [("Continuous", "#4CAF50"), ("Sometimes", "#FF9800")]:
        ax.plot(xs, [r.get(f"{cls}_local_p95", 0) for r in bl], "s--",
                color=c, lw=1.5, label=cls)
    ax.set_xlabel("λ (TPS)"); ax.set_ylabel("Local P95 (ms)")
    ax.set_title("Local P95 vs λ"); ax.legend(); fig.tight_layout()
    _savefig(fig, plots_dir, "local_p95_vs_lambda"); plt.close(fig)

    # 5. Queue depth at 3 representative λ values
    idxs = [0, len(bl)//2, len(bl)-1]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for i, idx in enumerate(idxs):
        lam = bl[idx]["lambda_tps"]
        qm = bl[idx].get("arb_queue_depth_mean", 0)
        qp = bl[idx].get("arb_queue_depth_p95", 0)
        axes[i].bar(["Mean", "P95", "Max"],
                    [qm, qp, bl[idx].get("arb_queue_depth_max", 0)],
                    color=["#2196F3", "#FF9800", "#F44336"])
        axes[i].set_title(f"λ={lam}")
        axes[i].set_ylabel("Queue Depth")
    fig.suptitle("Arbitration Queue Depth at Representative λ")
    fig.tight_layout()
    _savefig(fig, plots_dir, "queue_depth_vs_time_representative")
    plt.close(fig)

    print(f"  → Load sweep plots saved to {plots_dir}")


# ══════════════════════════════════════════════════════════════════
# STEP 2: NETWORK IMPAIRMENT SWEEP
# ══════════════════════════════════════════════════════════════════
def run_network_sweep(config, n_seeds=NORMAL_SEEDS):
    print("\n" + "="*70)
    print("  STEP 2 — NETWORK IMPAIRMENT SWEEP")
    print("="*70)
    seeds = _make_seeds(n_seeds)
    out = ensure_dir(os.path.join(ROOT, "results", "network_sweep", TIMESTAMP))
    plots_dir = ensure_dir(os.path.join(out, "plots"))

    RTTs = [10, 30, 60, 120]
    JITTERS = [0, 5, 20]
    LOSSES = [0.0, 0.001, 0.005, 0.01]
    BWs_raw = [float('inf'), 1e9, 1e8, 1e7]

    # Grid plan (tractable):
    # A) Full RTT×loss at jitter=5, bw=1Gbps
    # B) BW sweep at RTT=60, loss=0.005, jitter=5
    # C) Jitter sweep at RTT=60, loss=0.001, bw=1Gbps
    grid = []
    # A
    for rtt in RTTs:
        for loss in LOSSES:
            grid.append({"rtt": rtt, "jitter": 5, "loss": loss, "bw": 1e9})
    # B
    for bw in BWs_raw:
        key = (60, 5, 0.005, bw)
        if not any((g["rtt"], g["jitter"], g["loss"], g["bw"]) == key for g in grid):
            grid.append({"rtt": 60, "jitter": 5, "loss": 0.005, "bw": bw})
    # C
    for jit in JITTERS:
        key = (60, jit, 0.001, 1e9)
        if not any((g["rtt"], g["jitter"], g["loss"], g["bw"]) == key for g in grid):
            grid.append({"rtt": 60, "jitter": jit, "loss": 0.001, "bw": 1e9})

    all_rows = []
    for pt in grid:
        rtt, jit, loss, bw = pt["rtt"], pt["jitter"], pt["loss"], pt["bw"]
        bw_lbl = "inf" if bw == float('inf') else f"{bw/1e6:.0f}Mbps"

        print(f"\n  RTT={rtt}ms  jitter={jit}ms  loss={loss*100:.1f}%  BW={bw_lbl}")

        cfg = copy.deepcopy(config)
        cfg["network"]["rtt_mean_ms"] = rtt
        cfg["network"]["rtt_jitter_ms"] = jit
        cfg["network"]["packet_loss_rate"] = loss
        cfg["network"]["bandwidth_bps"] = bw

        lbl = f"rtt{rtt}_j{jit}_l{loss}_bw{bw_lbl}"
        pt_dir = ensure_dir(os.path.join(out, lbl))

        all_m, agg, all_i = _run_multi(cfg, seeds, label=lbl)
        _save_raw(all_m, os.path.join(pt_dir, "raw_runs.csv"))
        _save_summary(agg, all_m, os.path.join(pt_dir, "summary.csv"))
        _write_meta(pt_dir, config=cfg, seeds=seeds, name="network_sweep")

        row = {
            "rtt_mean_ms": rtt, "jitter_ms": jit, "loss_rate": loss,
            "bandwidth_bps": bw, "bandwidth_label": bw_lbl,
            "loss_model": "drop_no_retransmit",
            "loss_semantics": "packet discarded, no retry",
            "bandwidth_model": "serialization_delay = bytes/bandwidth",
            "serialization_delay_enabled": bw != float('inf'),
            "goodput_tps": agg["throughput_tps"]["median"],
            "finalization_rate": agg["finalization_rate"]["median"],
            "anchored_p95": agg["p95"]["median"],
            "anchored_p99": agg["p99"]["median"],
            "timeout_rate": agg.get("unresolved_rate", {}).get("median", 0),
            "n_seeds": len(seeds),
        }

        # Queue growth
        depths = []
        for instr in all_i:
            ts_data = instr.get("arb_queue_depth_ts", [])
            if ts_data:
                depths.extend([d for _, d in ts_data])
        if depths:
            row["arb_queue_growth_max"] = float(np.max(depths))

        all_rows.append(row)

    save_summary_csv(all_rows, os.path.join(out, "summary.csv"))
    _write_meta(out, config=config, seeds=seeds, name="network_sweep",
                extra={"grid_points": len(grid),
                       "rtt_values": RTTs, "jitter_values": JITTERS,
                       "loss_values": LOSSES,
                       "bandwidth_values": [str(b) for b in BWs_raw]})

    _plot_network_sweep(all_rows, plots_dir)
    print(f"\n  ✓ Network sweep complete → {out}")
    return out, all_rows


def _plot_network_sweep(all_rows, plots_dir):
    plt = _init_mpl()

    # ── Heatmap: P95 latency (RTT vs loss) at jitter=5, bw=1Gbps ──
    grid_a = [r for r in all_rows
              if r["jitter_ms"] == 5 and r["bandwidth_label"] == "1000Mbps"]
    rtts = sorted(set(r["rtt_mean_ms"] for r in grid_a))
    losses = sorted(set(r["loss_rate"] for r in grid_a))

    if rtts and losses:
        mat_p95 = np.zeros((len(rtts), len(losses)))
        mat_to = np.zeros((len(rtts), len(losses)))
        for r in grid_a:
            ri = rtts.index(r["rtt_mean_ms"])
            li = losses.index(r["loss_rate"])
            mat_p95[ri, li] = r["anchored_p95"]
            mat_to[ri, li] = r["timeout_rate"]

        for mat, title, fname in [
            (mat_p95, "P95 Latency (ms) — RTT vs Loss", "p95_latency_heatmap_rtt_vs_loss"),
            (mat_to, "Timeout Rate — RTT vs Loss", "timeout_rate_heatmap_rtt_vs_loss"),
        ]:
            fig, ax = plt.subplots(figsize=(8, 5))
            im = ax.imshow(mat, aspect="auto", cmap="YlOrRd", origin="lower")
            ax.set_xticks(range(len(losses)))
            ax.set_xticklabels([f"{l*100:.1f}%" for l in losses])
            ax.set_yticks(range(len(rtts)))
            ax.set_yticklabels([str(r) for r in rtts])
            ax.set_xlabel("Packet Loss Rate")
            ax.set_ylabel("RTT Mean (ms)")
            ax.set_title(title)
            for i in range(len(rtts)):
                for j in range(len(losses)):
                    ax.text(j, i, f"{mat[i,j]:.1f}", ha="center", va="center", fontsize=9)
            fig.colorbar(im, ax=ax)
            fig.tight_layout()
            _savefig(fig, plots_dir, fname)
            plt.close(fig)

    # ── Line: P95 vs bandwidth ──
    bw_rows = sorted([r for r in all_rows if r["rtt_mean_ms"] == 60
                      and r["jitter_ms"] == 5 and r["loss_rate"] == 0.005],
                     key=lambda r: -r["bandwidth_bps"] if r["bandwidth_bps"] != float('inf') else -1e18)
    if bw_rows:
        fig, ax = plt.subplots(figsize=(8, 5))
        xs = [r["bandwidth_label"] for r in bw_rows]
        ys = [r["anchored_p95"] for r in bw_rows]
        ax.plot(range(len(xs)), ys, "o-", lw=2, color="#2196F3")
        ax.set_xticks(range(len(xs))); ax.set_xticklabels(xs, rotation=15)
        ax.set_xlabel("Bandwidth"); ax.set_ylabel("P95 Latency (ms)")
        ax.set_title("P95 vs Bandwidth"); fig.tight_layout()
        _savefig(fig, plots_dir, "p95_vs_bandwidth"); plt.close(fig)

    # ── Line: P95 vs jitter ──
    jit_rows = sorted([r for r in all_rows if r["rtt_mean_ms"] == 60
                       and r["loss_rate"] == 0.001 and r["bandwidth_label"] == "1000Mbps"],
                      key=lambda r: r["jitter_ms"])
    if jit_rows:
        fig, ax = plt.subplots(figsize=(8, 5))
        xs = [r["jitter_ms"] for r in jit_rows]
        ys = [r["anchored_p95"] for r in jit_rows]
        ax.plot(xs, ys, "^-", lw=2, color="#F44336")
        ax.set_xlabel("Jitter (ms)"); ax.set_ylabel("P95 Latency (ms)")
        ax.set_title("P95 vs Jitter"); fig.tight_layout()
        _savefig(fig, plots_dir, "p95_vs_jitter"); plt.close(fig)

    print(f"  → Network sweep plots saved to {plots_dir}")


# ══════════════════════════════════════════════════════════════════
# STEP 3: COMMITTEE-SIZE SWEEP
# ══════════════════════════════════════════════════════════════════
def run_committee_sweep(config, n_seeds=NORMAL_SEEDS, full_grid=False):
    print("\n" + "="*70)
    print("  STEP 3 — COMMITTEE-SIZE SWEEP (full simulation)")
    print("="*70)
    seeds = _make_seeds(n_seeds)
    out = ensure_dir(os.path.join(ROOT, "results", "committee_sweep", TIMESTAMP))
    plots_dir = ensure_dir(os.path.join(out, "plots"))

    O_SIZES = [7, 13, 19, 25]
    J_SIZES = [13, 19, 25, 31]
    A_SIZES = [13, 19, 25]

    if full_grid:
        configs_run = [{"O": o, "J": j, "A": a}
                       for o in O_SIZES for j in J_SIZES for a in A_SIZES]
        sel = "full_grid"
    else:
        configs_run = [
            {"O": 7,  "J": 13, "A": 13},
            {"O": 13, "J": 19, "A": 19},
            {"O": 19, "J": 25, "A": 25},
            {"O": 25, "J": 31, "A": 25},
            {"O": 13, "J": 25, "A": 19},  # midpoint
            {"O": 25, "J": 13, "A": 25},  # extreme
        ]
        sel = "diagonal_extremes_midpoint"

    print(f"  Configs: {len(configs_run)} ({sel})")
    all_rows = []
    for sz in configs_run:
        mO, mJ, mA = sz["O"], sz["J"], sz["A"]
        fO, fJ, fA = (mO-1)//3, (mJ-1)//3, (mA-1)//3

        print(f"\n  O={mO}(f={fO})  J={mJ}(f={fJ})  A={mA}(f={fA})")

        cfg = copy.deepcopy(config)
        cfg["system"]["committee_sizes"] = {"O": mO, "J": mJ, "A": mA}
        cfg["network"].setdefault("packet_loss_rate", 0.0)
        cfg["network"].setdefault("bandwidth_bps", float('inf'))

        lbl = f"O{mO}_J{mJ}_A{mA}"
        pt_dir = ensure_dir(os.path.join(out, lbl))

        all_m, agg, all_i = _run_multi(cfg, seeds, label=lbl)
        _save_raw(all_m, os.path.join(pt_dir, "raw_runs.csv"))
        _save_summary(agg, all_m, os.path.join(pt_dir, "summary.csv"))
        _write_meta(pt_dir, config=cfg, seeds=seeds, name="committee_sweep")

        msg_per = [i.get("messages_per_finalized_tx", 0) for i in all_i]
        byte_per = [i.get("bytes_per_finalized_tx", 0) for i in all_i]
        crypto_per = [i.get("crypto_time_per_finalized_tx_ms", 0) for i in all_i]
        val_ratio = [i.get("validation_max_median_ratio", 0) for i in all_i]
        val_gini = [i.get("validation_gini", 0) for i in all_i]

        row = {
            "m_O": mO, "m_J": mJ, "m_A": mA,
            "f_O": fO, "f_J": fJ, "f_A": fA,
            "total_committee": mO + mJ + mA,
            "goodput_tps": agg["throughput_tps"]["median"],
            "finalization_rate": agg["finalization_rate"]["median"],
            "anchored_p95": agg["p95"]["median"],
            "anchored_p99": agg["p99"]["median"],
            "messages_per_tx": float(np.median(msg_per)),
            "bytes_per_tx": float(np.median(byte_per)),
            "crypto_time_per_tx_ms": float(np.median(crypto_per)),
            "max_median_load_ratio": float(np.median(val_ratio)),
            "gini_coefficient": float(np.median(val_gini)),
            "n_seeds": len(seeds),
        }

        # By-class P95
        for cls in ("Continuous", "Sometimes", "Disputed"):
            ca = agg.get("by_class", {}).get(cls, {})
            row[f"{cls}_p95"] = ca.get("p95", {}).get("median", 0)

        all_rows.append(row)

    save_summary_csv(all_rows, os.path.join(out, "summary.csv"))
    _write_meta(out, config=config, seeds=seeds, name="committee_sweep",
                extra={"committee_config_selection": sel,
                       "n_configs": len(configs_run)})

    _plot_committee_sweep(all_rows, plots_dir)
    print(f"\n  ✓ Committee sweep complete → {out}")
    return out, all_rows


def _plot_committee_sweep(all_rows, plots_dir):
    plt = _init_mpl()
    rows = sorted(all_rows, key=lambda r: r["total_committee"])
    xs = [r["total_committee"] for r in rows]
    lbls = [f"({r['m_O']},{r['m_J']},{r['m_A']})" for r in rows]

    for metric, ylabel, fname, color in [
        ("messages_per_tx", "Messages / TX", "messages_per_tx_vs_committee_size", "#2196F3"),
        ("bytes_per_tx", "Bytes / TX", "bytes_per_tx_vs_committee_size", "#FF9800"),
        ("crypto_time_per_tx_ms", "Crypto Time / TX (ms)", "crypto_time_per_tx_vs_committee_size", "#4CAF50"),
        ("anchored_p95", "P95 Latency (ms)", "p95_latency_vs_committee_size", "#F44336"),
        ("max_median_load_ratio", "Max/Median Load Ratio", "max_median_load_ratio_vs_committee_size", "#9C27B0"),
    ]:
        fig, ax = plt.subplots(figsize=(8, 5))
        ys = [r[metric] for r in rows]
        ax.plot(range(len(xs)), ys, "o-", lw=2, color=color)
        ax.set_xticks(range(len(xs)))
        ax.set_xticklabels(lbls, rotation=30, ha="right", fontsize=8)
        ax.set_xlabel("Committee Config (O,J,A)")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} vs Committee Size")
        fig.tight_layout()
        _savefig(fig, plots_dir, fname)
        plt.close(fig)

    print(f"  → Committee sweep plots saved to {plots_dir}")


# ══════════════════════════════════════════════════════════════════
# DISPUTE ESCALATION SWEEP
# ══════════════════════════════════════════════════════════════════
ESCALATION_VALUES = [0.0, 0.01, 0.05, 0.1, 0.2, 0.5]


def run_dispute_escalation_sweep(config, n_seeds=NORMAL_SEEDS):
    """Sweep workload.escalation_prob (dispute escalation p) with bootstrap CI."""
    print("\n" + "="*70)
    print("  DISPUTE ESCALATION SWEEP (p)")
    print("="*70)
    seeds = _make_seeds(n_seeds)
    out = ensure_dir(os.path.join(ROOT, "results", "dispute_escalation_sweep", TIMESTAMP))
    plots_dir = ensure_dir(os.path.join(out, "plots"))
    all_rows = []
    for p in ESCALATION_VALUES:
        cfg = copy.deepcopy(config)
        cfg["workload"]["escalation_prob"] = p
        cfg["network"].setdefault("packet_loss_rate", 0.0)
        cfg["network"].setdefault("bandwidth_bps", float('inf'))
        print(f"\n  p={p}")
        all_m, agg, _ = _run_multi(cfg, seeds, label=f"p{p}")
        pt_dir = ensure_dir(os.path.join(out, f"p_{p}"))
        _save_raw(all_m, os.path.join(pt_dir, "raw_runs.csv"))
        _save_summary(agg, all_m, os.path.join(pt_dir, "summary.csv"))
        _write_meta(pt_dir, config=cfg, seeds=seeds, name="dispute_escalation_sweep")
        row = {
            "sweep_param": "escalation_prob",
            "sweep_value": p,
            "n_seeds": len(seeds),
            "throughput_tps": agg["throughput_tps"]["median"],
            "throughput_ci_lo": agg["throughput_tps"]["ci_low"],
            "throughput_ci_hi": agg["throughput_tps"]["ci_high"],
            "p95_latency_ms": agg["p95"]["median"],
            "p95_ci_lo": agg["p95"]["ci_low"],
            "p95_ci_hi": agg["p95"]["ci_high"],
            "p99_latency_ms": agg["p99"]["median"],
            "triggered_escalation_rate": agg.get("triggered_escalation_rate", {}).get("median", 0),
            "finalization_rate": agg["finalization_rate"]["median"],
        }
        all_rows.append(row)
    save_summary_csv(all_rows, os.path.join(out, "summary.csv"))
    _write_meta(out, config=config, seeds=seeds, name="dispute_escalation_sweep",
                extra={"escalation_values": ESCALATION_VALUES})
    print(f"\n  ✓ Dispute escalation sweep → {out}")
    return out, all_rows


# ══════════════════════════════════════════════════════════════════
# CHECKPOINT INTERVAL SWEEP
# ══════════════════════════════════════════════════════════════════
CHECKPOINT_VALUES = [0.25, 0.5, 1.0, 1.5, 2.0]


def run_checkpoint_sweep(config, n_seeds=NORMAL_SEEDS):
    """Sweep system.checkpoint_period_s with bootstrap CI."""
    print("\n" + "="*70)
    print("  CHECKPOINT INTERVAL SWEEP")
    print("="*70)
    seeds = _make_seeds(n_seeds)
    out = ensure_dir(os.path.join(ROOT, "results", "checkpoint_sweep", TIMESTAMP))
    plots_dir = ensure_dir(os.path.join(out, "plots"))
    all_rows = []
    for cp in CHECKPOINT_VALUES:
        cfg = copy.deepcopy(config)
        cfg["system"]["checkpoint_period_s"] = cp
        cfg["network"].setdefault("packet_loss_rate", 0.0)
        cfg["network"].setdefault("bandwidth_bps", float('inf'))
        print(f"\n  checkpoint_period_s={cp}")
        all_m, agg, _ = _run_multi(cfg, seeds, label=f"cp{cp}")
        pt_dir = ensure_dir(os.path.join(out, f"cp_{cp}"))
        _save_raw(all_m, os.path.join(pt_dir, "raw_runs.csv"))
        _save_summary(agg, all_m, os.path.join(pt_dir, "summary.csv"))
        _write_meta(pt_dir, config=cfg, seeds=seeds, name="checkpoint_sweep")
        row = {
            "sweep_param": "checkpoint_period_s",
            "sweep_value": cp,
            "n_seeds": len(seeds),
            "throughput_tps": agg["throughput_tps"]["median"],
            "throughput_ci_lo": agg["throughput_tps"]["ci_low"],
            "throughput_ci_hi": agg["throughput_tps"]["ci_high"],
            "p95_latency_ms": agg["p95"]["median"],
            "p95_ci_lo": agg["p95"]["ci_low"],
            "p95_ci_hi": agg["p95"]["ci_high"],
            "p99_latency_ms": agg["p99"]["median"],
            "finalization_rate": agg["finalization_rate"]["median"],
        }
        all_rows.append(row)
    save_summary_csv(all_rows, os.path.join(out, "summary.csv"))
    _write_meta(out, config=config, seeds=seeds, name="checkpoint_sweep",
                extra={"checkpoint_values": CHECKPOINT_VALUES})
    print(f"\n  ✓ Checkpoint sweep → {out}")
    return out, all_rows


# ══════════════════════════════════════════════════════════════════
# CLASS MIX SWEEP (per-class QoS evidence)
# ══════════════════════════════════════════════════════════════════
CLASS_MIXES = [
    {"label": "baseline", "probs": {"Continuous": 0.70, "Sometimes": 0.20, "Once": 0.08, "Disputed": 0.02}},
    {"label": "more_disputed", "probs": {"Continuous": 0.65, "Sometimes": 0.20, "Once": 0.08, "Disputed": 0.07}},
    {"label": "heavy_continuous", "probs": {"Continuous": 0.85, "Sometimes": 0.10, "Once": 0.03, "Disputed": 0.02}},
]


def run_class_mix_sweep(config, n_seeds=NORMAL_SEEDS):
    """Sweep workload class distribution; output per-class latency and throughput with CI."""
    print("\n" + "="*70)
    print("  CLASS MIX SWEEP (mixed-criticality evidence)")
    print("="*70)
    seeds = _make_seeds(n_seeds)
    out = ensure_dir(os.path.join(ROOT, "results", "class_mix_sweep", TIMESTAMP))
    all_rows = []
    by_class_rows = []
    for mix in CLASS_MIXES:
        cfg = copy.deepcopy(config)
        cfg["workload"]["class_probs"] = mix["probs"]
        cfg["network"].setdefault("packet_loss_rate", 0.0)
        cfg["network"].setdefault("bandwidth_bps", float('inf'))
        print(f"\n  mix={mix['label']}")
        all_m, agg, _ = _run_multi(cfg, seeds, label=mix["label"])
        pt_dir = ensure_dir(os.path.join(out, mix["label"]))
        _save_raw(all_m, os.path.join(pt_dir, "raw_runs.csv"))
        _save_summary(agg, all_m, os.path.join(pt_dir, "summary.csv"))
        _write_meta(pt_dir, config=cfg, seeds=seeds, name="class_mix_sweep")
        row = {
            "mix": mix["label"],
            "n_seeds": len(seeds),
            "throughput_tps": agg["throughput_tps"]["median"],
            "throughput_ci_lo": agg["throughput_tps"]["ci_low"],
            "throughput_ci_hi": agg["throughput_tps"]["ci_high"],
            "p95_latency_ms": agg["p95"]["median"],
            "p95_ci_lo": agg["p95"]["ci_low"],
            "p95_ci_hi": agg["p95"]["ci_high"],
            "p99_latency_ms": agg["p99"]["median"],
            "p99_ci_lo": agg["p99"]["ci_low"],
            "p99_ci_hi": agg["p99"]["ci_high"],
        }
        by_class = agg.get("by_class", {})
        for cls in ("Continuous", "Sometimes", "Once", "Disputed"):
            c = by_class.get(cls, {})
            row[f"p50_{cls}"] = c.get("median", {}).get("median", 0)
            row[f"p95_{cls}"] = c.get("p95", {}).get("median", 0)
            row[f"p99_{cls}"] = c.get("p99", {}).get("median", 0)
            by_class_rows.append({
                "mix": mix["label"], "class": cls,
                "p50": c.get("median", {}).get("median", 0),
                "p95": c.get("p95", {}).get("median", 0),
                "p99": c.get("p99", {}).get("median", 0),
                "p95_ci_lo": c.get("p95", {}).get("ci_low", 0),
                "p95_ci_hi": c.get("p95", {}).get("ci_high", 0),
                "n_seeds": len(seeds),
            })
        all_rows.append(row)
    save_summary_csv(all_rows, os.path.join(out, "summary.csv"))
    save_summary_csv(by_class_rows, os.path.join(out, "summary_by_class.csv"))
    _write_meta(out, config=config, seeds=seeds, name="class_mix_sweep",
                extra={"mixes": [m["label"] for m in CLASS_MIXES]})
    print(f"\n  ✓ Class mix sweep → {out}")
    return out, all_rows


# ══════════════════════════════════════════════════════════════════
# DISPUTE SPIKE SWEEP (time-varying p(t) burst)
# ══════════════════════════════════════════════════════════════════
DISPUTE_SPIKE_SCHEDULES = [
    ("no_burst", [[40, 0.02], [80, 0.02], [120, 0.02]]),
    ("medium_burst", [[40, 0.02], [80, 0.20], [120, 0.02]]),
    ("high_burst", [[40, 0.02], [80, 0.35], [120, 0.02]]),
]


def run_dispute_spike_sweep(config, n_seeds=NORMAL_SEEDS):
    """Run with time-varying escalation (burst in middle); per-class latency stability."""
    print("\n" + "="*70)
    print("  DISPUTE SPIKE SWEEP (isolation under burst)")
    print("="*70)
    seeds = _make_seeds(n_seeds)
    out = ensure_dir(os.path.join(ROOT, "results", "dispute_spike_sweep", TIMESTAMP))
    all_rows = []
    for label, schedule in DISPUTE_SPIKE_SCHEDULES:
        cfg = copy.deepcopy(config)
        cfg["workload"]["escalation_schedule"] = schedule
        cfg["network"].setdefault("packet_loss_rate", 0.0)
        cfg["network"].setdefault("bandwidth_bps", float('inf'))
        print(f"\n  schedule={label}")
        all_m, agg, _ = _run_multi(cfg, seeds, label=label)
        pt_dir = ensure_dir(os.path.join(out, label))
        _save_raw(all_m, os.path.join(pt_dir, "raw_runs.csv"))
        _save_summary(agg, all_m, os.path.join(pt_dir, "summary.csv"))
        _write_meta(pt_dir, config=cfg, seeds=seeds, name="dispute_spike_sweep")
        by_class = agg.get("by_class", {})
        row = {
            "schedule": label,
            "n_seeds": len(seeds),
            "throughput_tps": agg["throughput_tps"]["median"],
            "p95_latency_ms": agg["p95"]["median"],
            "p99_latency_ms": agg["p99"]["median"],
        }
        for cls in ("Continuous", "Sometimes", "Disputed"):
            c = by_class.get(cls, {})
            row[f"p99_{cls}"] = c.get("p99", {}).get("median", 0)
            row[f"p99_{cls}_ci_lo"] = c.get("p99", {}).get("ci_low", 0)
            row[f"p99_{cls}_ci_hi"] = c.get("p99", {}).get("ci_high", 0)
        all_rows.append(row)
    save_summary_csv(all_rows, os.path.join(out, "summary.csv"))
    _write_meta(out, config=config, seeds=seeds, name="dispute_spike_sweep",
                extra={"schedules": [s[0] for s in DISPUTE_SPIKE_SCHEDULES]})
    print(f"\n  ✓ Dispute spike sweep → {out}")
    return out, all_rows


# ══════════════════════════════════════════════════════════════════
# COMMITTEE OVERLAP SWEEP
# ══════════════════════════════════════════════════════════════════
OVERLAP_SETTINGS = [
    {"required_min_non_overlap": 1, "overlap_max": 20},
    {"required_min_non_overlap": 5, "overlap_max": 15},
    {"required_min_non_overlap": 10, "overlap_max": 10},
]


def run_committee_overlap_sweep(config, n_seeds=NORMAL_SEEDS):
    """Vary committee overlap; record empirical misfinalization + analytic capture prob."""
    from baselines import capture_success_probability
    print("\n" + "="*70)
    print("  COMMITTEE OVERLAP SWEEP")
    print("="*70)
    seeds = _make_seeds(n_seeds)
    out = ensure_dir(os.path.join(ROOT, "results", "committee_overlap_sweep", TIMESTAMP))
    all_rows = []
    m_a = config["system"]["committee_sizes"].get("A", 31)
    byz = config["adversary"]["byzantine_frac"]
    for i, overlap_cfg in enumerate(OVERLAP_SETTINGS):
        cfg = copy.deepcopy(config)
        cfg["system"].setdefault("committee_overlap", {})
        cfg["system"]["committee_overlap"].update(overlap_cfg)
        cfg["network"].setdefault("packet_loss_rate", 0.0)
        cfg["network"].setdefault("bandwidth_bps", float('inf'))
        label = f"min_nonov{overlap_cfg['required_min_non_overlap']}_maxov{overlap_cfg['overlap_max']}"
        print(f"\n  {label}")
        all_m, agg, _ = _run_multi(cfg, seeds, label=label)
        pt_dir = ensure_dir(os.path.join(out, label))
        _save_raw(all_m, os.path.join(pt_dir, "raw_runs.csv"))
        _save_summary(agg, all_m, os.path.join(pt_dir, "summary.csv"))
        _write_meta(pt_dir, config=cfg, seeds=seeds, name="committee_overlap_sweep")
        overlap_frac_approx = overlap_cfg["overlap_max"] / max(m_a, 1)
        capture_prob = capture_success_probability(byz, m_a, overlap_frac_approx)
        row = {
            "required_min_non_overlap": overlap_cfg["required_min_non_overlap"],
            "overlap_max": overlap_cfg["overlap_max"],
            "overlap_frac_approx": overlap_frac_approx,
            "capture_prob_analytic": capture_prob,
            "n_seeds": len(seeds),
            "misfinalization_rate": agg.get("misfinalization_rate", {}).get("median", 0),
            "misfinalization_ci_lo": agg.get("misfinalization_rate", {}).get("ci_low", 0),
            "misfinalization_ci_hi": agg.get("misfinalization_rate", {}).get("ci_high", 0),
            "reversal_rate": agg.get("reversal_rate", {}).get("median", 0),
            "throughput_tps": agg["throughput_tps"]["median"],
            "p99_latency_ms": agg["p99"]["median"],
        }
        all_rows.append(row)
    save_summary_csv(all_rows, os.path.join(out, "summary.csv"))
    _write_meta(out, config=config, seeds=seeds, name="committee_overlap_sweep",
                extra={"settings": OVERLAP_SETTINGS})
    print(f"\n  ✓ Committee overlap sweep → {out}")
    return out, all_rows


# ══════════════════════════════════════════════════════════════════
# BASELINE COMPARISON (multi-seed, with CI)
# ══════════════════════════════════════════════════════════════════
def run_baseline_comparison_multi_seed(config, n_seeds=NORMAL_SEEDS):
    """Run proposed, uniform_bft, dag_only each with n_seeds; write table with 95% CI."""
    print("\n" + "="*70)
    print("  BASELINE COMPARISON (multi-seed with bootstrap 95% CI)")
    print("="*70)
    seeds = _make_seeds(n_seeds)
    methods = ["proposed", "uniform_bft", "dag_only", "narwhal_like"]
    finality = {"proposed": "deterministic_checkpointed", "uniform_bft": "deterministic_bft",
                "dag_only": "probabilistic_k_confirm", "narwhal_like": "deterministic_dag_plus_ordering"}
    out_bl = ensure_dir(os.path.join(ROOT, "results", "baseline_comparison", TIMESTAMP))
    tables_dir = ensure_dir(os.path.join(ROOT, "results", "tables"))
    comparison_rows = []
    for method in methods:
        print(f"\n  ── {method} ({n_seeds} seeds) ──")
        all_m, agg, _ = _run_multi(config, seeds, method=method, label=method)
        _save_raw(all_m, os.path.join(out_bl, f"raw_runs_{method}.csv"))
        ov = agg.get("throughput_tps", {})
        p95 = agg.get("p95", {})
        p99 = agg.get("p99", {})
        p95l = agg.get("p95_local", {})
        p99l = agg.get("p99_local", {})
        fin = agg.get("finalization_rate", {})
        med = agg.get("median", {})
        by_class = agg.get("by_class", {})
        row = {
            "system": method,
            "finality_type": finality[method],
            "tps": ov.get("median", 0),
            "tps_ci_lo": ov.get("ci_low", 0),
            "tps_ci_hi": ov.get("ci_high", 0),
            "p50_latency_global_ms": med.get("median", 0),
            "p95_latency_global_ms": p95.get("median", 0),
            "p95_ci_lo": p95.get("ci_low", 0),
            "p95_ci_hi": p95.get("ci_high", 0),
            "p99_latency_global_ms": p99.get("median", 0),
            "p99_ci_lo": p99.get("ci_low", 0),
            "p99_ci_hi": p99.get("ci_high", 0),
            "p95_latency_global_local_ms": p95l.get("median", p95.get("median", 0)),
            "p99_latency_global_local_ms": p99l.get("median", p99.get("median", 0)),
            "finalization_rate": fin.get("median", 0),
            "misfinalization_rate": agg.get("misfinalization_rate", {}).get("median", 0),
            "n_seeds": n_seeds,
        }
        for cls in ("Continuous", "Sometimes", "Once", "Disputed"):
            c = by_class.get(cls, {})
            row[f"p95_latency_{cls.lower()}_ms"] = c.get("p95", {}).get("median", 0)
        comparison_rows.append(row)
    save_summary_csv(comparison_rows, os.path.join(tables_dir, "baseline_comparison.csv"))
    save_summary_csv(comparison_rows, os.path.join(out_bl, "summary.csv"))
    _write_meta(out_bl, config=config, seeds=seeds, name="baseline_comparison",
                extra={"methods": methods, "n_seeds": n_seeds})
    print(f"\n  ✓ Baseline comparison → {tables_dir}/baseline_comparison.csv")
    return out_bl


# ══════════════════════════════════════════════════════════════════
# STEP 4: RE-RUN EXISTING WITH INCREASED SEEDS
# ══════════════════════════════════════════════════════════════════
def run_rerun_existing(config, n_seeds=NORMAL_SEEDS):
    print("\n" + "="*70)
    print("  STEP 4 — RE-RUN EXISTING SWEEPS (10/20 seeds)")
    print("="*70)

    # Baseline comparison (multi-seed, all three methods)
    out_bl = run_baseline_comparison_multi_seed(config, n_seeds=n_seeds)

    # Adversary sweep (20 seeds)
    seeds20 = _make_seeds(20)
    out_adv = ensure_dir(os.path.join(ROOT, "results", "adversary_sweep", TIMESTAMP))
    alphas = [0.0, 0.10, 0.20, 0.25, 0.33]
    adv_rows = []
    print("\n  ── adversary_sweep (20 seeds) ──")
    for alpha in alphas:
        cfg = copy.deepcopy(config)
        cfg["adversary"]["byzantine_frac"] = alpha
        cfg["network"].setdefault("packet_loss_rate", 0.0)
        cfg["network"].setdefault("bandwidth_bps", float('inf'))

        print(f"\n  α={alpha}")
        all_m, agg, all_i = _run_multi(cfg, seeds20, label=f"adv_a{alpha}")

        misf = [m["summary"]["overall"].get("misfinalization_rate", 0) for m in all_m]
        fin = [m["summary"]["overall"].get("finalization_rate", 0) for m in all_m]
        tps = [m["summary"]["overall"].get("throughput_tps", 0) for m in all_m]

        tps_ci = bootstrap_ci(tps, n_boot=10000)
        fin_ci = bootstrap_ci(fin, n_boot=10000)
        misf_ci = bootstrap_ci(misf, n_boot=10000)
        adv_rows.append({
            "alpha": alpha,
            "misfinalization_rate": float(np.median(misf)),
            "misfinalization_ci_lo": misf_ci["ci_low"],
            "misfinalization_ci_hi": misf_ci["ci_high"],
            "finalization_rate": float(np.median(fin)),
            "finalization_ci_lo": fin_ci["ci_low"],
            "finalization_ci_hi": fin_ci["ci_high"],
            "throughput_tps": float(np.median(tps)),
            "throughput_ci_lo": tps_ci["ci_low"],
            "throughput_ci_hi": tps_ci["ci_high"],
            "liveness_collapse": float(np.median(tps)) < 0.1 * config["workload"]["lambda_tps"],
            "n_seeds": len(seeds20),
        })

    save_summary_csv(adv_rows, os.path.join(out_adv, "summary.csv"))
    _write_meta(out_adv, config=config, seeds=seeds20, name="adversary_sweep",
                extra={"alphas": alphas})

    print(f"\n  ✓ Re-runs complete → baseline: {out_bl}, adversary: {out_adv}")
    return out_bl, out_adv


# ══════════════════════════════════════════════════════════════════
# STEP 5: EXPORT RESULTS PACK
# ══════════════════════════════════════════════════════════════════
def export_results_pack():
    print("\n" + "="*70)
    print("  STEP 5 — EXPORT RESULTS PACK")
    print("="*70)
    pack_dir = ensure_dir(os.path.join(ROOT, "results_for_chatgpt"))

    # Find latest results for each experiment
    experiments = ["load_sweep", "network_sweep", "committee_sweep",
                   "dispute_escalation_sweep", "checkpoint_sweep",
                   "class_mix_sweep", "dispute_spike_sweep", "committee_overlap_sweep",
                   "adversary_sweep", "baseline_comparison"]

    results_info = {}
    for exp in experiments:
        exp_dir = os.path.join(ROOT, "results", exp)
        if not os.path.isdir(exp_dir):
            print(f"  ⚠ No results for {exp}")
            continue

        # Find latest timestamped subdir
        subdirs = sorted([d for d in os.listdir(exp_dir)
                         if os.path.isdir(os.path.join(exp_dir, d))
                         and not d.startswith(".")],
                        reverse=True)
        if subdirs:
            latest = os.path.join(exp_dir, subdirs[0])
        else:
            latest = exp_dir

        # Copy summary + metadata
        for fname in ["summary.csv", "metadata.json"]:
            src = os.path.join(latest, fname)
            if os.path.isfile(src):
                dst = os.path.join(pack_dir, f"{exp}_{fname}")
                shutil.copy2(src, dst)
                results_info[f"{exp}_{fname}"] = dst

        # Copy key plots
        pdir = os.path.join(latest, "plots")
        if os.path.isdir(pdir):
            for pf in os.listdir(pdir):
                if pf.endswith(".pdf") or pf.endswith(".png"):
                    src = os.path.join(pdir, pf)
                    dst = os.path.join(pack_dir, f"{exp}_{pf}")
                    shutil.copy2(src, dst)

    # ── Build results_pack.txt ──
    pack_lines = []
    pack_lines.append("=" * 72)
    pack_lines.append("EVALUATION RESULTS PACK")
    pack_lines.append(f"Generated: {datetime.now().isoformat()}")
    pack_lines.append(f"Git: {get_git_hash()}")
    pack_lines.append("=" * 72)

    for exp in experiments:
        csv_path = os.path.join(pack_dir, f"{exp}_summary.csv")
        meta_path = os.path.join(pack_dir, f"{exp}_metadata.json")
        pack_lines.append(f"\n{'─'*60}")
        pack_lines.append(f"  {exp.upper()}")
        pack_lines.append(f"{'─'*60}")

        if os.path.isfile(meta_path):
            with open(meta_path) as f:
                meta = json.load(f)
            pack_lines.append(f"  Seeds: {meta.get('n_seeds', meta.get('seeds', 'N/A'))}")
            pack_lines.append(f"  Bootstrap B: {meta.get('bootstrap_B', 10000)}")
            if "lambda_knee_estimate" in meta:
                pack_lines.append(f"  λ knee estimate: {meta['lambda_knee_estimate']}")

        if os.path.isfile(csv_path):
            with open(csv_path) as f:
                content = f.read()
            pack_lines.append("")
            pack_lines.append(content[:3000])

    pack_txt = "\n".join(pack_lines)
    with open(os.path.join(pack_dir, "results_pack.txt"), "w") as f:
        f.write(pack_txt)

    # ── Build figures_index.txt ──
    fig_lines = ["FIGURES INDEX", "=" * 50]
    for fn in sorted(os.listdir(pack_dir)):
        if fn.endswith((".pdf", ".png")):
            exp = fn.split("_")[0]
            desc = fn.replace(".pdf", "").replace(".png", "").replace("_", " ").title()
            fig_lines.append(f"  {fn}")
            fig_lines.append(f"    → {desc}")
    with open(os.path.join(pack_dir, "figures_index.txt"), "w") as f:
        f.write("\n".join(fig_lines))

    # Verification pack metadata (configs, seeds, commit, runtime)
    pack_meta = {
        "generated": datetime.now().isoformat(),
        "git_commit": get_git_hash(),
        "config_base": "configs/base.yaml",
        "experiments": experiments,
        "n_seeds_default": 10,
        "adversary_seeds": 20,
        "bootstrap_B": 10000,
        "description": "Verification pack: CSVs and plots from aggregation pipeline; tables and figures share same source.",
    }
    with open(os.path.join(pack_dir, "metadata.json"), "w") as f:
        json.dump(pack_meta, f, indent=2)

    print(f"\n  ✓ Results pack exported to:")
    print(f"    {pack_dir}")
    print(f"    results_pack.txt")
    print(f"    figures_index.txt")
    return pack_dir


# ══════════════════════════════════════════════════════════════════
# STEP 6: EXPORT FINAL PAPER BUNDLE (results_for_paper/)
# ══════════════════════════════════════════════════════════════════
def export_final_bundle():
    """Create results_for_paper/ with results_pack_final.txt, figures_index_final.txt,
    all summary CSVs, top plots, and metadata.json."""
    print("\n" + "="*70)
    print("  EXPORT FINAL PAPER BUNDLE (results_for_paper/)")
    print("="*70)
    pack_dir = ensure_dir(os.path.join(ROOT, "results_for_paper"))

    experiments = ["load_sweep", "network_sweep", "committee_sweep",
                   "dispute_escalation_sweep", "checkpoint_sweep",
                   "class_mix_sweep", "dispute_spike_sweep", "committee_overlap_sweep",
                   "adversary_sweep", "baseline_comparison"]
    all_meta = {"generated": datetime.now().isoformat(), "git": get_git_hash(),
                "experiments": {}}

    for exp in experiments:
        exp_dir = os.path.join(ROOT, "results", exp)
        if not os.path.isdir(exp_dir):
            continue
        subdirs = sorted([d for d in os.listdir(exp_dir)
                         if os.path.isdir(os.path.join(exp_dir, d)) and not d.startswith(".")],
                        reverse=True)
        latest = os.path.join(exp_dir, subdirs[0]) if subdirs else exp_dir

        for fname in ["summary.csv", "metadata.json", "summary_by_class.csv"]:
            src = os.path.join(latest, fname)
            if os.path.isfile(src):
                dst = os.path.join(pack_dir, f"{exp}_{fname}")
                shutil.copy2(src, dst)
                if fname == "metadata.json":
                    with open(src) as f:
                        all_meta["experiments"][exp] = json.load(f)

        pdir = os.path.join(latest, "plots")
        if os.path.isdir(pdir):
            for pf in os.listdir(pdir):
                if pf.endswith((".pdf", ".png")):
                    shutil.copy2(os.path.join(pdir, pf), os.path.join(pack_dir, f"{exp}_{pf}"))

    # Baseline comparison table from results/tables (from simulate.py)
    bl_csv = os.path.join(ROOT, "results", "tables", "baseline_comparison.csv")
    if os.path.isfile(bl_csv):
        shutil.copy2(bl_csv, os.path.join(pack_dir, "baseline_comparison.csv"))
    bl_fig = os.path.join(ROOT, "results", "figures", "baseline_comparison_latency.png")
    if os.path.isfile(bl_fig):
        shutil.copy2(bl_fig, os.path.join(pack_dir, "baseline_comparison_latency.png"))

    # Mixed-criticality and overlap figures from paper_figures (generated by plot_pack)
    paper_figures_dir = os.path.join(ROOT, "paper_figures")
    for base in ["class_latency_vs_load", "class_latency_cdf", "dispute_spike_isolation", "fairness_starvation", "overlap_sensitivity"]:
        for ext in ("png", "pdf"):
            src = os.path.join(paper_figures_dir, f"{base}.{ext}")
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(pack_dir, f"{base}.{ext}"))

    # Build results_pack_final.txt
    pack_lines = [
        "=" * 72,
        "EVALUATION RESULTS PACK (FINAL)",
        f"Generated: {datetime.now().isoformat()}",
        f"Git: {get_git_hash()}",
        "=" * 72,
        "",
        "GLOBAL METADATA",
        "─" * 60,
    ]
    pack_lines.append(json.dumps({k: v for k, v in all_meta.items() if k != "experiments"}, indent=2))
    pack_lines.append("")
    pack_lines.append("MASTER COMPARISON (baseline_comparison)")
    pack_lines.append("─" * 60)
    if os.path.isfile(os.path.join(pack_dir, "baseline_comparison.csv")):
        with open(os.path.join(pack_dir, "baseline_comparison.csv")) as f:
            pack_lines.append(f.read())
    for exp in experiments:
        csv_path = os.path.join(pack_dir, f"{exp}_summary.csv")
        meta_path = os.path.join(pack_dir, f"{exp}_metadata.json")
        pack_lines.append(f"\n{'─'*60}\n  {exp.upper()}\n{'─'*60}")
        if os.path.isfile(meta_path):
            with open(meta_path) as f:
                meta = json.load(f)
            pack_lines.append(f"  Seeds: {meta.get('n_seeds', meta.get('seeds', 'N/A'))}")
            if "lambda_knee_estimate" in meta:
                pack_lines.append(f"  λ knee: {meta['lambda_knee_estimate']}")
        if os.path.isfile(csv_path):
            with open(csv_path) as f:
                pack_lines.append("")
                pack_lines.append(f.read()[:4000])
    with open(os.path.join(pack_dir, "results_pack_final.txt"), "w") as f:
        f.write("\n".join(pack_lines))

    # Build figures_index_final.txt
    fig_lines = ["FIGURES INDEX (FINAL)", "=" * 50]
    for fn in sorted(os.listdir(pack_dir)):
        if fn.endswith((".pdf", ".png")):
            desc = fn.replace(".pdf", "").replace(".png", "").replace("_", " ").title()
            fig_lines.append(f"  {fn}")
            fig_lines.append(f"    → {desc}")
    with open(os.path.join(pack_dir, "figures_index_final.txt"), "w") as f:
        f.write("\n".join(fig_lines))

    with open(os.path.join(pack_dir, "metadata.json"), "w") as f:
        json.dump(all_meta, f, indent=2, default=str)

    print(f"\n  ✓ Final bundle → {pack_dir}")
    print(f"    results_pack_final.txt")
    print(f"    figures_index_final.txt")
    print(f"    metadata.json")
    return pack_dir


# ══════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="Evaluation sweep orchestrator")
    parser.add_argument("--config", default=DEFAULT_CFG)
    parser.add_argument("--all", action="store_true", help="Run all sweeps + export")
    parser.add_argument("--load-sweep", action="store_true")
    parser.add_argument("--network-sweep", action="store_true")
    parser.add_argument("--committee-sweep", action="store_true")
    parser.add_argument("--dispute-sweep", action="store_true", help="Dispute escalation probability sweep")
    parser.add_argument("--checkpoint-sweep", action="store_true", help="Checkpoint interval sweep")
    parser.add_argument("--class-mix-sweep", action="store_true", help="Class distribution sweep (mixed-criticality)")
    parser.add_argument("--dispute-spike-sweep", action="store_true", help="Time-varying dispute burst (isolation)")
    parser.add_argument("--committee-overlap-sweep", action="store_true", help="Committee overlap sensitivity")
    parser.add_argument("--full-grid", action="store_true")
    parser.add_argument("--rerun-existing", action="store_true")
    parser.add_argument("--export-pack", action="store_true")
    parser.add_argument("--export-final", action="store_true",
                       help="Build results_for_paper/ with results_pack_final.txt and figures_index_final.txt")
    parser.add_argument("--num-seeds", type=int, default=None,
                        help="Number of seeds (default: REPRO_SEEDS env or 10)")
    args = parser.parse_args()
    if args.num_seeds is None:
        args.num_seeds = int(os.environ.get("REPRO_SEEDS", str(NORMAL_SEEDS)))

    config = load_config(args.config)
    config["network"].setdefault("packet_loss_rate", 0.0)
    config["network"].setdefault("bandwidth_bps", float('inf'))

    commands_run = []

    if args.all or args.load_sweep:
        run_load_sweep(config, n_seeds=args.num_seeds)
        commands_run.append(f"python src/run_evaluation_sweeps.py --load-sweep --num-seeds {args.num_seeds}")

    if args.all or args.network_sweep:
        run_network_sweep(config, n_seeds=args.num_seeds)
        commands_run.append(f"python src/run_evaluation_sweeps.py --network-sweep --num-seeds {args.num_seeds}")

    if args.all or args.committee_sweep:
        run_committee_sweep(config, n_seeds=args.num_seeds, full_grid=args.full_grid)
        commands_run.append(f"python src/run_evaluation_sweeps.py --committee-sweep --num-seeds {args.num_seeds}")

    if args.all or args.dispute_sweep:
        run_dispute_escalation_sweep(config, n_seeds=args.num_seeds)
        commands_run.append(f"python src/run_evaluation_sweeps.py --dispute-sweep --num-seeds {args.num_seeds}")

    if args.all or args.checkpoint_sweep:
        run_checkpoint_sweep(config, n_seeds=args.num_seeds)
        commands_run.append(f"python src/run_evaluation_sweeps.py --checkpoint-sweep --num-seeds {args.num_seeds}")

    if args.all or args.class_mix_sweep:
        run_class_mix_sweep(config, n_seeds=args.num_seeds)
        commands_run.append(f"python src/run_evaluation_sweeps.py --class-mix-sweep --num-seeds {args.num_seeds}")
    if args.all or args.dispute_spike_sweep:
        run_dispute_spike_sweep(config, n_seeds=args.num_seeds)
        commands_run.append(f"python src/run_evaluation_sweeps.py --dispute-spike-sweep --num-seeds {args.num_seeds}")
    if args.all or args.committee_overlap_sweep:
        run_committee_overlap_sweep(config, n_seeds=args.num_seeds)
        commands_run.append(f"python src/run_evaluation_sweeps.py --committee-overlap-sweep --num-seeds {args.num_seeds}")

    if args.all or args.rerun_existing:
        run_rerun_existing(config, n_seeds=args.num_seeds)
        commands_run.append(f"python src/run_evaluation_sweeps.py --rerun-existing")

    if args.all or args.export_pack:
        export_results_pack()
        commands_run.append(f"python src/run_evaluation_sweeps.py --export-pack")

    if args.all or args.export_final:
        export_final_bundle()
        commands_run.append(f"python src/run_evaluation_sweeps.py --export-final")

    if commands_run:
        print("\n" + "="*70)
        print("  COMMANDS USED:")
        print("="*70)
        for c in commands_run:
            print(f"  {c}")

    if args.all:
        print(f"\n  Results pack: {os.path.join(ROOT, 'results_for_chatgpt')}")
        print(f"  Final bundle: {os.path.join(ROOT, 'results_for_paper')}")

    print("\n  DONE ✓")


if __name__ == "__main__":
    main()

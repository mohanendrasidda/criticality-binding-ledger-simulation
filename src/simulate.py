#!/usr/bin/env python3
"""CLI entrypoint for the criticality-binding ledger simulation.

Usage
-----
Single run:
    python sim/src/simulate.py --config sim/configs/base.yaml --method binding --mode run

Sweep:
    python sim/src/simulate.py --config sim/configs/sweep_lambda.yaml --method binding --mode sweep

Baseline comparison:
    python sim/src/simulate.py --config sim/configs/baseline_comparison.yaml
"""

import argparse
import copy
import json
import os
import sys
from datetime import datetime

# Ensure src/ is on the path regardless of working directory
_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from utils import (  # noqa: E402
    load_config, config_hash, get_git_hash, make_run_id, ensure_dir,
    set_nested, project_root, resolve_out_dir, resolve_results_dir,
)
from model import LedgerSimulation  # noqa: E402
from metrics import (  # noqa: E402
    compute_run_metrics,
    save_tx_results_csv,
    save_summary_csv,
    aggregate_sweep_results,
    aggregate_sweep_by_class,
)
from plots import (  # noqa: E402
    plot_latency_by_class,
    plot_p95_latency,
    plot_p99_latency,
    plot_throughput,
    plot_mean_latency,
    plot_finalization,
    generate_baseline_comparison_plot,
    plot_disputed_tail_vs_escalation,
    plot_checkpoint_tradeoff,
    plot_checkpoint_tradeoff_p99,
)
from methods import ALL_METHODS  # noqa: E402
from baselines import UniformBFTBaseline, DAGOnlyBaseline, NarwhalLikeBaseline  # noqa: E402

# Extend the allowed methods list to include baseline comparison methods
BASELINE_METHODS = ["proposed", "uniform_bft", "dag_only", "narwhal_like"]
CLI_METHODS = ALL_METHODS + [m for m in BASELINE_METHODS if m not in ALL_METHODS]


# ------------------------------------------------------------------
# Single run
# ------------------------------------------------------------------

def run_single(config, method, seed=None, out_dir=None):
    """Execute one simulation run and persist outputs."""
    import time
    t0 = time.perf_counter()
    start_iso = datetime.now().isoformat()
    cfg = copy.deepcopy(config)
    if seed is not None:
        cfg["run"]["seed"] = seed

    run_id = make_run_id(method, cfg)
    raw_out = out_dir or cfg["run"].get("out_dir", "runs")
    base_out = str(resolve_out_dir(raw_out))
    run_dir = ensure_dir(os.path.join(base_out, run_id))

    print(f"[RUN] method={method}  seed={cfg['run']['seed']}  id={run_id}")

    # --- Dispatch to the right simulation engine ---
    if method == "proposed":
        # "proposed" is the binding method (our system)
        sim = LedgerSimulation(cfg, "binding", seed=cfg["run"]["seed"])
        results = sim.run()
    elif method == "uniform_bft":
        # Baseline: HotStuff-style quorum certificate pipeline
        sim = UniformBFTBaseline(cfg, seed=cfg["run"]["seed"])
        results = sim.run()
    elif method == "dag_only":
        # Baseline: Pure DAG k-confirmation gossip
        sim = DAGOnlyBaseline(cfg, seed=cfg["run"]["seed"])
        results = sim.run()
    elif method == "narwhal_like":
        # Baseline: Narwhal/Tusk-style DAG availability + BFT ordering
        sim = NarwhalLikeBaseline(cfg, seed=cfg["run"]["seed"])
        results = sim.run()
    else:
        # Existing methods (binding, uniform_bft/dag/pow, ablations)
        sim = LedgerSimulation(cfg, method, seed=cfg["run"]["seed"])
        results = sim.run()

    print(f"  → {len(results)} transactions (post-warmup)")

    # CSV
    save_tx_results_csv(results, os.path.join(run_dir, "tx_results.csv"))

    # JSON
    runtime_s = time.perf_counter() - t0
    metrics = compute_run_metrics(results, cfg, method, run_id)
    metrics["timestamp"] = datetime.now().isoformat()
    metrics["config_hash"] = config_hash(cfg)
    metrics["git_hash"] = get_git_hash()
    metrics["seed"] = cfg["run"]["seed"]
    metrics["runtime_s"] = round(runtime_s, 2)
    metrics["start_time"] = start_iso
    metrics["end_time"] = datetime.now().isoformat()

    with open(os.path.join(run_dir, "results.json"), "w") as fh:
        json.dump(metrics, fh, indent=2)

    ov = metrics["summary"]["overall"]
    print()
    print("  Overall:")
    print(f"    Throughput : {ov['throughput_tps']:.1f} TPS")
    print(f"    Accepted   : {ov.get('accepted_tps', 0):.1f} TPS")
    print(f"    Mean latency (anchored) : {ov['mean']:.2f} ms")
    print(f"    Mean latency (local)    : {ov.get('mean_local', 0):.2f} ms")
    print(f"    P95 latency  (anchored) : {ov['p95']:.2f} ms")
    print(f"    P95 latency  (local)    : {ov.get('p95_local', 0):.2f} ms")
    print(f"    P99 latency  (anchored) : {ov['p99']:.2f} ms")
    print(f"    P99 latency  (local)    : {ov.get('p99_local', 0):.2f} ms")
    print(f"    Finalized    : {ov['finalization_rate']:.4f}")
    print(f"    Unresolved   : {ov['unresolved_rate']:.4f}")
    print(f"    In-flight end: {ov.get('in_flight_end', 0)}")

    print()
    print("  By Class:")
    by_class = metrics["summary"]["by_class"]
    for cls_name in ("Continuous", "Sometimes", "Once", "Disputed"):
        cs = by_class.get(cls_name, {})
        local_p95 = cs.get('p95_local', 0)
        print(f"    {cls_name}: mean={cs.get('mean', 0):.2f} ms, "
              f"p95={cs.get('p95', 0):.2f} ms (local={local_p95:.2f}), "
              f"p99={cs.get('p99', 0):.2f} ms")

    print()
    print(f"  Triggered escalation rate: {ov.get('triggered_escalation_rate', 0):.4f}")
    print(f"  Base disputed rate       : {ov.get('base_disputed_rate', 0):.4f}")
    print(f"  → Saved to {run_dir}")

    return metrics, results


# ------------------------------------------------------------------
# Baseline comparison mode
# ------------------------------------------------------------------

def run_baseline_comparison(config):
    """Execute a baseline comparison: run proposed, uniform_bft, and
    dag_only sequentially with identical parameters, then generate
    comparison CSV and plot."""
    methods = config.get("baseline_comparison", {}).get(
        "methods", ["proposed", "uniform_bft", "dag_only"]
    )

    print(f"[BASELINE COMPARISON] methods={methods}")
    print()

    all_metrics = {}
    for method in methods:
        cfg = copy.deepcopy(config)
        print(f"{'='*60}")
        print(f"  Running: {method}")
        print(f"{'='*60}")
        metrics, results = run_single(cfg, method)
        all_metrics[method] = metrics
        print()

    # --- Build comparison table ---
    results_dir = ensure_dir(str(resolve_results_dir()))
    tables_dir = ensure_dir(os.path.join(results_dir, "tables"))
    figures_dir = ensure_dir(os.path.join(results_dir, "figures"))

    comparison_rows = []
    for method in methods:
        m = all_metrics[method]
        ov = m["summary"]["overall"]
        by_class = m["summary"]["by_class"]

        # Finality type label for paper clarity
        _FINALITY_TYPE = {
            "proposed":     "deterministic_checkpointed",
            "uniform_bft":  "deterministic_bft",
            "dag_only":     "probabilistic_k_confirm",
            "narwhal_like": "deterministic_dag_plus_ordering",
        }

        # Part E: For baselines, local == anchored (no checkpoint separation);
        # for proposed, local captures lane-only finality.
        is_proposed = (method == "proposed")
        p95_local = ov.get("p95_local", ov["p95"]) if is_proposed else ov["p95"]
        p99_local = ov.get("p99_local", ov["p99"]) if is_proposed else ov["p99"]

        row = {
            "system": method,
            "finality_type": _FINALITY_TYPE.get(method, "unknown"),
            "tps": ov["throughput_tps"],
            "accepted_tps": ov.get("accepted_tps", 0),
            "finalization_rate": ov["finalization_rate"],
            "in_flight_end": ov.get("in_flight_end", 0),
            "p50_latency_global_ms": ov["median"],
            "p95_latency_global_ms": ov["p95"],
            "p99_latency_global_ms": ov["p99"],
            # Part E: local finality columns
            "p95_latency_global_local_ms": p95_local,
            "p99_latency_global_local_ms": p99_local,
            "p95_latency_continuous_ms": by_class.get("Continuous", {}).get("p95", 0.0),
            "p95_latency_sometimes_ms": by_class.get("Sometimes", {}).get("p95", 0.0),
            "p95_latency_once_ms": by_class.get("Once", {}).get("p95", 0.0),
            "p95_latency_disputed_ms": by_class.get("Disputed", {}).get("p95", 0.0),
        }
        comparison_rows.append(row)

    # Save CSV
    csv_path = os.path.join(tables_dir, "baseline_comparison.csv")
    save_summary_csv(comparison_rows, csv_path)
    print(f"[TABLE] Saved baseline comparison → {csv_path}")

    # Save plot
    generate_baseline_comparison_plot(comparison_rows, figures_dir)
    print(f"[PLOT]  Saved baseline comparison plot → {figures_dir}/baseline_comparison_latency.png")

    print(f"\n[DONE] Baseline comparison complete — {len(methods)} systems evaluated.")
    return all_metrics


# ------------------------------------------------------------------
# Sweep
# ------------------------------------------------------------------

def run_sweep(config, method, out_dir=None):
    """Execute a parameter sweep over multiple seeds."""
    sweep = config["sweep"]
    param = sweep["parameter"]
    values = sweep["values"]
    seeds = sweep.get("seeds", [1, 2, 3, 4, 5])

    raw_out = out_dir or config["run"].get("out_dir", "runs")
    base_out = str(resolve_out_dir(raw_out))
    print(f"[SWEEP] param={param}  values={values}  seeds={seeds}  method={method}\n")

    all_metrics = []
    for val in values:
        for seed in seeds:
            cfg = copy.deepcopy(config)
            set_nested(cfg, param, val)
            cfg["run"]["seed"] = seed
            metrics, _ = run_single(cfg, method, seed=seed, out_dir=base_out)
            metrics["_sweep_value"] = val
            metrics["_sweep_seed"] = seed
            all_metrics.append(metrics)
        print()

    # Aggregate tables
    print("[AGGREGATE] Computing summary statistics …")
    results_dir = ensure_dir(str(resolve_results_dir()))
    tables_dir  = ensure_dir(os.path.join(results_dir, "tables"))
    figures_dir = ensure_dir(os.path.join(results_dir, "figures"))

    summary_rows, ci_rows = aggregate_sweep_results(all_metrics, param, values)
    save_summary_csv(summary_rows, os.path.join(tables_dir, "summary.csv"))
    save_summary_csv(ci_rows, os.path.join(tables_dir, "summary_ci.csv"))

    # By-class summary table
    by_class_rows = aggregate_sweep_by_class(all_metrics, param, values)
    save_summary_csv(by_class_rows, os.path.join(tables_dir, "summary_by_class.csv"))
    print(f"  → Tables saved to {tables_dir}")

    # Plots – always generate p95, p99, throughput; param-aware titles
    plot_p95_latency(summary_rows, figures_dir, sweep_param=param)
    plot_p99_latency(summary_rows, figures_dir, sweep_param=param)
    plot_throughput(summary_rows, figures_dir, sweep_param=param)

    if "escalation" in param:
        plot_mean_latency(summary_rows, figures_dir, sweep_param=param)
        print("  → Mean-latency sweep plot generated")
        # Part D2: Disputed tail vs escalation probability plot
        if by_class_rows:
            plot_disputed_tail_vs_escalation(by_class_rows, figures_dir)
            print("  → Disputed tail vs escalation plot generated (PNG + PDF)")
    if "byzantine" in param:
        plot_finalization(summary_rows, figures_dir, sweep_param=param)
        print("  → Finalization sweep plot generated")

    if "checkpoint" in param:
        plot_checkpoint_tradeoff(summary_rows, figures_dir)
        plot_checkpoint_tradeoff_p99(summary_rows, figures_dir)
        print("  → Checkpoint tradeoff plots generated (PNG + PDF)")
        # Part D: stable snapshot copies
        import shutil
        src_summary = os.path.join(tables_dir, "summary.csv")
        src_byclass = os.path.join(tables_dir, "summary_by_class.csv")
        dst_summary = os.path.join(tables_dir, "checkpoint_sweep_summary.csv")
        dst_byclass = os.path.join(tables_dir, "checkpoint_sweep_summary_by_class.csv")
        if os.path.exists(src_summary):
            shutil.copy2(src_summary, dst_summary)
            print(f"  → Snapshot: {dst_summary}")
        if os.path.exists(src_byclass):
            shutil.copy2(src_byclass, dst_byclass)
            print(f"  → Snapshot: {dst_byclass}")

    print("  → P95/P99/Throughput sweep plots generated (PNG + PDF)")

    if all_metrics:
        plot_latency_by_class(all_metrics[-1], figures_dir)
        print("  → Latency-by-class plot generated (PNG + PDF)")

    # Part E: Validation summary for checkpoint sweep
    if "checkpoint" in param:
        print("\n" + "="*65)
        print("  CHECKPOINT PERIOD SENSITIVITY — VALIDATION SUMMARY")
        print("="*65)
        print(f"  {'checkpoint_period_s':>20s}  {'anchored_p95':>14s}  {'local_p95':>14s}")
        print(f"  {'-'*20}  {'-'*14}  {'-'*14}")
        for row in summary_rows:
            val = row["sweep_value"]
            a_p95 = row["p95_latency_ms"]
            l_p95 = row.get("p95_local_latency_ms", 0.0)
            print(f"  {val:>20.2f}  {a_p95:>14.2f}  {l_p95:>14.2f}")
        print()
        print("  ✓ Anchored P95 should increase roughly with checkpoint period")
        print("  ✓ Local P95 should be approximately stable across checkpoint periods")
        print("="*65)

    print(f"\n[DONE] Sweep complete — {len(all_metrics)} runs executed.")
    return all_metrics


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Criticality-Binding Ledger Simulation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--method", default=None, choices=CLI_METHODS, help="Simulation method")
    parser.add_argument("--mode", default=None, choices=["run", "sweep", "baseline_comparison"],
                        help="Execution mode")
    parser.add_argument("--seed", type=int, default=None, help="Override seed (run mode)")
    parser.add_argument("--out-dir", default=None, help="Override output directory")
    args = parser.parse_args()

    config = load_config(args.config)

    # ---- auto-detect mode from config if not specified ----
    if args.mode is None:
        if "baseline_comparison" in config:
            args.mode = "baseline_comparison"
        elif "sweep" in config:
            args.mode = "sweep"
        else:
            args.mode = "run"

    # ---- auto-detect method from config if not specified ----
    if args.method is None and args.mode not in ("baseline_comparison",):
        args.method = config.get("method", "binding")

    # ---- debug path logging ----
    raw_out = args.out_dir or config["run"].get("out_dir", "runs")
    print("[PATHS]")
    print(f"  cwd            = {os.getcwd()}")
    print(f"  project_root   = {project_root()}")
    print(f"  out_dir        = {resolve_out_dir(raw_out)}")
    print(f"  results_tables = {resolve_results_dir() / 'tables'}")
    print(f"  results_figures= {resolve_results_dir() / 'figures'}")
    print()

    if args.mode == "baseline_comparison":
        run_baseline_comparison(config)
    elif args.mode == "run":
        run_single(config, args.method, seed=args.seed, out_dir=args.out_dir)
    else:
        run_sweep(config, args.method, out_dir=args.out_dir)


if __name__ == "__main__":
    main()

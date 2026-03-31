# Evaluation Gap Audit — IEEE OJ-CS Acceptance Criteria

**Date:** 2026-03-04  
**Purpose:** Map current evaluation pipeline to OJ-CS requirements and document gaps.

---

## 1. Current Eval Entrypoints

| Entrypoint | Location | What it does |
|------------|----------|----------------|
| **reproduce_all.sh** | `scripts/reproduce_all.sh` | Venv, deps; runs `simulate.py` (baseline_comparison.yaml); runs `run_evaluation_sweeps.py --all` (load, network, committee, rerun); export-final; capture_probability.py; verify_table_figure_consistency.py; plot_pack; optional build_paper.sh |
| **run_evaluation_sweeps.py** | `src/run_evaluation_sweeps.py` | Load sweep (λ), network sweep (RTT/jitter/loss/BW), committee sweep, rerun (baseline 10 seeds + adversary 20 seeds), export-pack, export-final. Does **not** run dispute-p or checkpoint sweeps. |
| **plot_pack** | `analysis/plot_pack.py` | Generates figures from `results/tables/` and `results/calibration/` into `paper_figures/`. Uses byzantine_sweep_binding_summary, escalation_sweep_summary, etc. |
| **results_for_paper pipeline** | export_final_bundle() in run_evaluation_sweeps.py | Copies latest results from each sweep to `results_for_paper/`, builds results_pack_final.txt, figures_index_final.txt, metadata.json. Baseline table from `results/tables/baseline_comparison.csv`. |
| **verify_table_figure_consistency.py** | `analysis/verify_table_figure_consistency.py` | Checks baseline_comparison (P99 ≥ P95) and load_sweep summary (P99 ≥ P95). Does not verify table numbers vs CSV, or seed count, or CI columns. |

**Gaps:**
- Baseline comparison is run via `simulate.py` with **single seed** (no multi-seed/CI).
- Dispute escalation and checkpoint sweeps exist as configs but are **not** invoked by `--all`.
- Paper expects figures in `Ieee_ojcs-3/` (capacity_region.png, etc.); plot_pack writes to `paper_figures/`; plot_paper_figures.py writes to Ieee_ojcs-3 with hardcoded result paths.
- Verify script does not enforce ≥10 seeds or CI presence.

---

## 2. Metrics and Where Computed

| Metric | Computed in | Aggregated (CI) in |
|--------|--------------|--------------------|
| throughput_tps, finalization_rate | `src/metrics.compute_run_metrics` | `analysis/stats.aggregate_multi_seed_metrics` (bootstrap) |
| mean, median, p95, p99 (anchored) | same | same |
| mean_local, p95_local, p99_local | same | same |
| unresolved_rate, triggered_escalation_rate | same | same |
| misfinalization_rate, reversal_rate | same | aggregate_multi_seed_metrics includes misfinalization_rate; reversal_rate not in keys list |
| By-class (per-class latency, throughput) | same (by_class) | by_class in aggregate_multi_seed_metrics |

**Gaps:**
- `reversal_rate` is computed per run but **not** in the `keys` list in `aggregate_multi_seed_metrics`; add it.
- Single source of truth: summary CSVs are written per sweep; no single `results/*_summary.csv` with mean + CI bounds for every config point used by all tables/plots. Need to ensure one aggregator output format and verify script checks against it.

---

## 3. Existing Sweeps and Baseline Configs

| Config | Purpose | Run by --all? |
|--------|---------|----------------|
| base.yaml | Default params | Used as base for sweeps |
| baseline_comparison.yaml | proposed, uniform_bft, dag_only | Yes (via simulate.py before sweeps) |
| baseline_uniform_bft.yaml, baseline_dag_only.yaml | Standalone baseline | No (only via baseline_comparison) |
| sweep_dispute_p.yaml, sweep_escalation_*.yaml | Escalation probability | **No** |
| sweep_checkpoint_period.yaml | Checkpoint interval | **No** |
| sweep_lambda.yaml | Load (λ) | No; load_sweep in run_evaluation_sweeps uses LAMBDA_VALUES |
| sweep_byzantine*.yaml | Byzantine fraction | No; adversary_sweep in rerun uses alphas |
| (no sweep_bandwidth, sweep_loss, sweep_committee_overlap) | Network/committee | Network/committee sweeps exist in code but no dedicated configs |

**Gaps:**
- Dispute escalation sweep: config exists; must be run from `--all` with 10 seeds and output to results_for_paper.
- Checkpoint sweep: config exists; must be run from `--all` with 10 seeds.
- Bandwidth/loss/committee_overlap: either add configs or ensure run_evaluation_sweeps grid covers them (network_sweep already has RTT/jitter/loss/BW; committee_sweep has sizes; need overlap sweep).
- **Modern baseline:** Only uniform BFT and DAG-only. Need at least one more (e.g. HotStuff-like pipelined or Narwhal/Tusk-like) with precise definition and same network/crypto/workload.

---

## 4. Current evaluation content in performance-evaluation.tex

**Claims made:**
- Simulation: SimPy, Poisson arrivals, four classes, multi-seed, bootstrap CI.
- Default: n=100, RTT 60 ms (30 in baseline), λ=600 TPS, committee sizes, checkpoint 1 s.
- Latency: local (lane) vs anchored (checkpoint); P95 local ~70–80 ms, anchored ~1000 ms.
- Load scaling: goodput linear until ~800 TPS knee; beyond that tail latency grows (refs load_sweep, load_sweep_summary.csv).
- Byzantine: α ∈ {0.1, 0.2, 0.25, 0.3, 0.33}; misfinalization zero; finalization rate and throughput decrease (refs adversary_sweep).
- Committee: tradeoff security vs messages/bytes/crypto (refs committee_sweep).
- Network: RTT/jitter/loss (refs network_sweep).
- Baselines: proposed ~595 TPS, P95 1005 ms, P95 local 76 ms; uniform BFT ~585 TPS, P95 267 ms; DAG-only ~599 TPS, P95 194 ms (refs baseline_comparison.csv).
- Capture probability: analytic plots (capture_probability_vs_alpha, two_phase_capture_vs_alpha).

**Figures/tables referenced:**
- Table 1 (tab:exp-params): hardcoded parameter table.
- Fig capacity_region: capacity region (throughput + tail vs load).
- Fig security_capture: safety under Byzantine.
- Fig byzantine_sweep_misfinalization: misfinalization vs α.
- Table 2 (tab:baseline_lambda600): hardcoded baseline comparison (no CI).
- Fig baseline_comparison_latency_lambda600: latency comparison.

**Missing vs OJ-CS expectations:**
- **Credibility:** No calibration/validation (microbench calibration, sanity curve).
- **Competitive baselines:** No modern baseline beyond uniform BFT and DAG-only (e.g. HotStuff-like or Narwhal-like).
- **Mixed-criticality:** No per-class latency distributions (P50/P95/P99 vs load), no isolation-under-dispute-spike plot, no fairness/starvation metric.
- **Sensitivity:** Dispute p sweep not in narrative/figures; checkpoint interval not in narrative; network/committee/Byzantine need to be tied to plots with CI; Byzantine fraction should include 0 and show failure modes beyond threshold.
- **Statistics:** Table 2 has no CI; need ≥10 seeds default; bootstrap 95% CI on key plots/tables; verify script should enforce seeds and CI.
- **Reproducibility:** One command exists (reproduce_all.sh) but export pack should include raw+aggregates, metadata, seeds, configs; paper should point to artifact location.
- **Narrative:** Limitations and tradeoffs (e.g. latency vs safety) not clearly stated; no “what is abstracted” subsection.

---

## 5. Mapping to Required New Experiments/Plots/Tables

| Requirement | New/updated artifact | Source data |
|-------------|----------------------|-------------|
| Calibration | calibration plot (service time breakdown); sanity curve (offered vs achieved, queue depth) | analysis/calibrate_service_times.py; single-lane BFT sanity run |
| Modern baseline | HotStuff-like or Narwhal-like baseline; config; README | src/baselines (new module or class); configs/baseline_hotstuff_like.yaml; baseline_comparison includes it |
| Per-class QoS | class_latency_vs_load, class_latency_cdf, isolation_under_dispute_spike, fairness_starvation | sweep_class_mix, sweep_dispute_spike; results_for_paper/ |
| Dispute p sweep | Integrated in paper with plot + interpretation | run_evaluation_sweeps --all (add dispute sweep); results_for_paper |
| Checkpoint sweep | Plot + table with CI | run_evaluation_sweeps --all (add checkpoint sweep) |
| Network stress | Bandwidth/latency/loss plots with CI | Existing network_sweep; ensure configs/sweep_bandwidth.yaml, sweep_loss.yaml if needed |
| Committee overlap | Capture probability + empirical misfinalization | sweep_committee_overlap; config |
| Byzantine α | Include 0, 0.1, 0.2, 0.25, 0.33; show failure beyond threshold | run_rerun_existing (already 0.1–0.33); add α=0; document failure mode |
| Table 1 | System parameters (from config) | paper_tables/table_params.tex (auto from config) |
| Table 2 | Baseline comparison with 95% CI | paper_tables/table_baseline.tex from baseline_comparison summary CSV |
| Table 3 | Sensitivity summary (effect sizes) | paper_tables/table_sensitivity.tex from sweep summaries |
| Table 4 | Security stress (capture analytic + observed misfinalization) | paper_tables/table_security.tex |
| All figures | Two-column safe, 300 DPI; from single source | paper_figures/ and/or Ieee_ojcs-3/; \input from paper_tables/paper_figures |

---

## 6. Summary

- **Entrypoints:** reproduce_all.sh and run_evaluation_sweeps.py are the main ones; add dispute + checkpoint sweeps to --all; unify figure output so paper gets figures from one place (e.g. copy paper_figures → Ieee_ojcs-3 in script).
- **Metrics:** Add reversal_rate to aggregate_multi_seed_metrics; ensure all key metrics have bootstrap CI in summary CSVs.
- **Sweeps:** Add dispute_p and checkpoint to --all; add sweep_committee_overlap and optionally sweep_bandwidth/sweep_loss; ensure adversary includes α=0.
- **Baselines:** Add one modern baseline (Narwhal-like or refined HotStuff-like), same network/crypto/workload, same metrics schema.
- **Calibration:** Add calibrate_service_times.py and sanity validation plot.
- **Mixed-criticality:** Add class mix and dispute spike sweeps; add per-class latency, isolation, and fairness plots.
- **Tables:** Auto-generate Table 1–4 from CSVs into paper_tables/*.tex; \input in performance-evaluation.tex; no hardcoded numbers.
- **Verify:** Extend verify_table_figure_consistency.py to check ≥10 seeds, CI columns, and that table numbers exist in aggregated CSV.
- **Narrative:** Rewrite performance-evaluation.tex with setup, baselines, results, sensitivity, security, limitations, and reproducibility; every claim tied to a figure/table.

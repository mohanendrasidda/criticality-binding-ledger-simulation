# Reproducing Final Evaluation Runs

This document describes how to get a clean, reproducible evaluation from scratch.

## One-command full reproduction

From repository root:

```bash
bash scripts/reproduce_all.sh
```

Optional: `REPRO_SEEDS=2` for a quick check (default 10 seeds). `SKIP_PAPER=1` to skip LaTeX build.

**Expected runtime:** ~45–60 min with 10 seeds (baseline comparison ~40 s; load sweep ~15 min; network ~5 min; committee ~2 min; adversary ~5 min; export and plots ~1 min). With 2 seeds, ~15–20 min.

## Prerequisites

- Python 3 with dependencies from `requirements.txt`
- Configs reference `results/tables/crypto_bench.json`; copy from archive if needed:
  - `cp archive_results/results_for_chatgpt/crypto_bench.json results/tables/`

## Clean Layout (already done if you ran the cleanup)

- Old results are under `archive_results/` (e.g. `archive_results/results_pre_clean_20250304`).
- Fresh `results/` has: `load_sweep/`, `network_sweep/`, `committee_sweep/`, `adversary_sweep/`, `escalation_sweep/`, `baseline_comparison/`, `microbench/`, `tables/`, `figures/`.

## Run Order

### 1. Baseline comparison (λ = 600, proposed vs uniform_bft vs dag_only vs narwhal_like)

```bash
python src/simulate.py --config configs/baseline_comparison.yaml
```

Output: `results/tables/baseline_comparison.csv`, `results/figures/baseline_comparison_latency.png`

### 2. Full evaluation sweeps (10 seeds; override with REPRO_SEEDS)

```bash
python src/run_evaluation_sweeps.py --all --num-seeds 10 --config configs/base.yaml
```

This runs: load sweep (λ ∈ {100,…,2000}), network sweep, committee sweep, dispute escalation sweep (p ∈ {0, 0.01, 0.05, 0.1, 0.2, 0.5}), checkpoint sweep, class mix sweep, dispute spike sweep (time-varying p(t)), committee overlap sweep, multi-seed baseline comparison (proposed, uniform_bft, dag_only, narwhal_like), adversary sweep (α ∈ {0, 0.1, 0.2, 0.25, 0.33}, 20 seeds), then export pack and final bundle.

### 3. Escalation / dispute-probability sweep

Escalation (p ∈ {0, 0.01, 0.05, 0.1}, 10 seeds):

```bash
python src/simulate.py --config configs/sweep_escalation_final.yaml --method binding --mode sweep
```

Dispute p extended (p ∈ {0, 0.01, 0.05, 0.1, 0.2, 0.5}, 10 seeds):

```bash
python src/simulate.py --config configs/sweep_dispute_p.yaml --method binding --mode sweep
```

### 4. Capture probability analysis (analytic plots → results_for_paper/)

```bash
python analysis/capture_probability.py
```

### 5. Verify table/figure consistency

```bash
python analysis/verify_table_figure_consistency.py
```

### 6. Regenerate final paper bundle

```bash
python src/run_evaluation_sweeps.py --export-final
```

## Final artifact paths

- **results_pack_final.txt**: `results_for_paper/results_pack_final.txt`
- **figures_index_final.txt**: `results_for_paper/figures_index_final.txt`
- **results_for_paper/**: summary CSVs, capture-probability plots, metadata.json
- **results_for_chatgpt/**: verification pack — results_pack.txt, metadata.json (configs, seeds, commit, runtime), aggregated CSVs, figures_index.txt

## Optional: publication figures (300 DPI PNG + PDF)

After sweeps and tables are in place:

```bash
python -m analysis.plot_pack
```

Figures go to `paper_figures/` (and tables to `paper_tables/`).

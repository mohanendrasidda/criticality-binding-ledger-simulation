# Reproduction Report (Before Hardening)

**Date:** 2026-03-04  
**Branch:** feature/ojcs-hardening (create with `git checkout -b feature/ojcs-hardening` when git has commits)  
**Purpose:** Baseline reproduction before protocol/simulation fixes.

## Commands Used

```bash
# From repository root: sim/
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Baseline comparison (λ=600, proposed vs uniform_bft vs dag_only)
python src/simulate.py --config configs/baseline_comparison.yaml

# 2. Full evaluation sweeps (use 10 seeds for paper; 2 for quick check)
python src/run_evaluation_sweeps.py --all --num-seeds 10 --config configs/base.yaml

# 3. Escalation sweep (optional per REPRODUCE.md)
python src/simulate.py --config configs/sweep_escalation_final.yaml --method binding --mode sweep

# 4. Export final bundle
python src/run_evaluation_sweeps.py --export-final

# 5. Capture probability analysis (plots → results_for_paper/)
python analysis/capture_probability.py

# 6. Verify table/figure consistency
python analysis/verify_table_figure_consistency.py

# 7. Build paper PDF (requires IEEEtran.cls)
bash scripts/build_paper.sh
```

**One-command full reproduction:** `bash scripts/reproduce_all.sh`  
Optional: `REPRO_SEEDS=2` for quick check; `SKIP_PAPER=1` to skip LaTeX.

## Runtime (Observed)

- Baseline comparison (3 methods, 1 seed each): ~27 s (observed 2026-03-04)
- Protocol tests: `python -m unittest tests.test_protocol -v`: ~1.4 s
- Full sweeps (10 seeds): ~45–60 min estimated (load + network + committee + adversary + export)
- Paper build: requires TeX Live / MacTeX with IEEEtran.cls. Run `bash scripts/build_paper.sh` from a machine with IEEEtran installed.

## Git Commit Hash

- If repository has no commits yet, hash is N/A. After first commit, record with `git rev-parse --short HEAD`.

## Outputs vs archive_results/

- Baseline comparison: produces `results/tables/baseline_comparison.csv`, `results/figures/baseline_comparison_latency.png`.
- Sweeps: produce `results/load_sweep/<ts>/`, `results/network_sweep/<ts>/`, `results/committee_sweep/<ts>/`, `results/adversary_sweep/<ts>/`, and export to `results_for_paper/`.
- Comparison with `archive_results/`: not yet diffed; structure matches (same CSV columns and sweep layout).

## Known Issues Before Fix

1. **Protocol:** Code has dual-attestation (TxIntent, ClassificationAttestation, attestation required). Paper wording should explicitly state class-attestation model.
2. **Committee/adversary:** CommitteeSelector and capture-probability analysis exist; ensure paper includes capture plots and discussion.
3. **Baselines:** UniformBFTBaseline (HotStuff-style) and DAGOnlyBaseline (k-confirmation) exist; add configs/baseline_*.yaml and document in README.
4. **Tail latency:** Single aggregator and verify_table_figure_consistency.py in place; ensure tables and figures use same CSVs.
5. **Sensitivity:** Add/confirm dispute p, checkpoint interval, bandwidth sweeps; committee sweep with capture overlay.
6. **Paper hygiene:** Fix contributions, protocol description, evaluation section, references; do not claim "large-scale" if N=100.
7. **Local vs canonical finality:** Defined in metrics (local_commit_t vs commit_t); reversal rate (locally confirmed then invalidated) to be added and measured.
8. **Reproducibility:** results.json includes seed, config_hash, git_hash, runtime_s; REPRODUCE.md has one-command reproduction.

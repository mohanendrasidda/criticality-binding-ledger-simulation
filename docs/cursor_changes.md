# Cursor Hardening Summary (IEEE OJ-CS)

## What Changed / Why

### Protocol model (Phase 1)
- **Dual-attestation:** Client signs `TxIntent` (no criticality class). Ingress runs deterministic `Classify(op, ctx)` and issues `ClassificationAttestation`. Validators accept only if attestation is present and valid; no downgrade (client cannot force lower class).
- **Data structures:** `TxIntent`, `ClassificationAttestation`, `EffectiveTx` in `src/protocol.py`. `Classify()` is deterministic and versioned (`policy_version`); config in `configs/*.yaml` under `protocol:`.
- **Enforcement:** In `model.py`, binding methods require attestation; missing attestation → reject with `attestation_required`.
- **Tests:** `tests/test_protocol.py`: `test_attestation_required_binding_run`, `test_no_downgrade_attempt_rejected`, `test_attestation_missing_rejected`, `test_binding_function_enforced`, `test_classify_deterministic_*`.

### Committees / tiers (Phase 2)
- **CommitteeSelector** in `src/committee.py`: deterministic selection from tiers (epoch_seed, tx_id, role). Tiers O, J, A as node sets; overlap stats logged.
- **Config:** `system.quorum_threshold_frac`, `system.tier_sizes`, `system.committee_overlap` (required_min_non_overlap, overlap_max).
- **Logging:** `committee_composition` in `results.json` (overlap_mean, overlap_max, non_overlap_mean).

### Adversary / selection analysis (Phase 3)
- **Capture probability:** `analysis/capture_probability.py` computes P(captured | α, N, m) via hypergeometric; generates `capture_probability_vs_alpha` and `two_phase_capture_vs_alpha` plots and CSVs in `results_for_paper/`.

### Evaluation credibility (Phase 5)
- **results.json:** Now includes `seed`, `runtime_s`, `start_time`, `end_time` with existing `config_hash`, `git_hash`.
- **Sanity check:** `analysis/verify_table_figure_consistency.py` checks P95/P99 consistency between table and expectations (e.g. P99 ≥ P95).

### Cross-lane safety / reversal (Phase 4)
- **Reversal rate:** In `src/metrics.py`, added `reversal_rate` = (tx locally confirmed then invalidated) / locally_confirmed; currently equals misfinalization. Documented in notes.
- **Local vs anchored:** Already in metrics (`local_commit_t` vs `commit_t`).

### Baselines (Phase 6)
- **Configs:** `configs/baseline_uniform_bft.yaml`, `configs/baseline_dag_only.yaml`. **README:** "Baselines" section (HotStuff-style BFT, DAG-only k-confirmation).

### Sensitivity (Phase 7)
- **Dispute p sweep:** `configs/sweep_dispute_p.yaml` (escalation_prob ∈ {0, 0.01, 0.05, 0.1, 0.2, 0.5}).

### Paper (Phase 8)
- **Contributions:** "Large-scale evaluation" → "Evaluation" ($n=100$, capture-probability, baselines). **Parameter table:** Table in performance-evaluation.tex. **Committee/adversary:** Paragraph on analytic capture probability and plot references. **References:** PBFT (Castro-Liskov), HotStuff, Narwhal/Tusk, NIST FIPS 204.

## Experiments Added
- Capture probability analysis (analytic plots) via `python analysis/capture_probability.py`.
- Table/figure consistency verification in reproduction pipeline.

## Plots / tables regenerated
- Capture probability: `results_for_paper/capture_probability_vs_alpha.{png,pdf}`, `two_phase_capture_vs_alpha.{png,pdf}` and corresponding CSVs.
- All sweeps (load, network, committee, adversary, baseline) are produced by `run_evaluation_sweeps.py --all`; figures in `results/<sweep>/<ts>/plots/` and export to `results_for_chatgpt/` and `results_for_paper/`.

## Known limitations (honest)
- **Remediation:** Rollback vs compensating tx for already-checkpointed disputed tx not modeled; reversal_rate reflects misfinalization only.
- **Narwhal-like baseline:** Single-committee BFT (PBFT/HotStuff) and DAG+BFT ordering baselines exist as `UniformBFTBaseline` and `DAGOnlyBaseline`; no additional “Narwhal-like” DAG+ordering baseline was added.
- **Phase 7 (sensitivity):** Dispute probability p sweep, checkpoint interval sweep, bandwidth stress, and committee size with capture overlay are partially present in existing configs/sweeps; not all requested sweeps were added as new configs.
- **Paper:** Full LaTeX update (contributions, protocol wording, evaluation section, references) was not completed; only duplicate conclusion fix applied. Build requires IEEEtran.cls (TeX Live / MacTeX).
- **Scale:** Paper should not claim “large-scale” if N=100; either increase N in config or remove the claim in text.

#!/usr/bin/env bash
# Full reproduction: venv, deps, sweeps, aggregation, calibration, tables, figures, verify, paper build.
# Run from repository root:  bash scripts/reproduce_all.sh
# Optional: REPRO_SEEDS=N for seeds (default 10); SKIP_PAPER=1 to skip LaTeX.
# Pipeline fails if verify_table_figure_consistency.py reports a mismatch.

set -e
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

echo "=== Reproduce all (root=$REPO_ROOT) ==="

# 1. Venv + deps
if [ -z "$VIRTUAL_ENV" ]; then
  if [ ! -d ".venv" ]; then
    python3 -m venv .venv
  fi
  . .venv/bin/activate
fi
pip install -q -r requirements.txt

# 2. Full evaluation sweeps (includes multi-seed baseline comparison; REPRO_SEEDS default 10)
SEEDS="${REPRO_SEEDS:-10}"
echo "--- Full sweeps (seeds=$SEEDS) ---"
python src/run_evaluation_sweeps.py --all --num-seeds "$SEEDS" --config configs/base.yaml

# 3. Export final bundle (results_for_paper, results_for_chatgpt)
echo "--- Export final ---"
python src/run_evaluation_sweeps.py --export-final

# 4. Calibration and sanity validation
echo "--- Calibration ---"
python analysis/calibrate_service_times.py

# 5. Capture probability analysis (plots to results_for_paper)
echo "--- Capture probability analysis ---"
python analysis/capture_probability.py

# 6. Generate paper tables (paper_tables/*.tex from CSVs)
echo "--- Generate paper tables ---"
python analysis/generate_paper_tables.py

# 7. Paper figures: capacity_region, security_capture, etc. into Ieee_ojcs-3/
if [ -f scripts/plot_paper_figures.py ]; then
  echo "--- Paper figures (Ieee_ojcs-3) ---"
  python scripts/plot_paper_figures.py
fi
if python -c "import analysis.plot_pack" 2>/dev/null; then
  echo "--- Paper figure pack (paper_figures/) ---"
  python -m analysis.plot_pack
fi
# Copy mixed-criticality and overlap figures into Ieee_ojcs-3 and results_for_paper
for f in class_latency_vs_load class_latency_cdf dispute_spike_isolation fairness_starvation overlap_sensitivity security_performance_tradeoff security_throughput_tradeoff isolation_stability_vs_dispute_load capacity_region latency_cdf_baselines; do
  for ext in png pdf; do
    [ -f "paper_figures/$f.$ext" ] && cp "paper_figures/$f.$ext" "Ieee_ojcs-3/$f.$ext"
    [ -f "paper_figures/$f.$ext" ] && cp "paper_figures/$f.$ext" "results_for_paper/$f.$ext"
  done
done

# 8. Verify table/figure consistency (fail pipeline on mismatch)
echo "--- Verify table/figure consistency ---"
python analysis/verify_table_figure_consistency.py || exit 1

# 9. Build paper PDF (optional; skip if SKIP_PAPER=1 or no latex)
if [ -z "$SKIP_PAPER" ] && command -v pdflatex >/dev/null 2>&1; then
  echo "--- Build paper ---"
  bash scripts/build_paper.sh
else
  echo "--- Skip paper build (SKIP_PAPER or no pdflatex) ---"
fi

echo "=== Done. Results: results/, results_for_paper/, results_for_chatgpt/, paper_tables/ ==="

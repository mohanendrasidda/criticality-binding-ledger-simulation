# Criticality-Binding Ledger Simulation

Reproducible discrete-event simulation (SimPy) evaluating a **criticality-binding ledger** with multi-lane validation (DAG / committee / arbitration) and governance-isolated escalation.

## Quick Start

```bash
# 1. Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r sim/requirements.txt

# 3. Single run (binding method)
python sim/src/simulate.py \
    --config sim/configs/base.yaml \
    --method binding \
    --mode run

# 4. Baseline run (uniform BFT)
python sim/src/simulate.py \
    --config sim/configs/base.yaml \
    --method uniform_bft \
    --mode run

# 5. Parameter sweep (lambda)
python sim/src/simulate.py \
    --config sim/configs/sweep_lambda.yaml \
    --method binding \
    --mode sweep

# 6. Byzantine sweep
python sim/src/simulate.py \
    --config sim/configs/sweep_byzantine.yaml \
    --method binding \
    --mode sweep

# 7. Escalation sweep
python sim/src/simulate.py \
    --config sim/configs/sweep_escalation.yaml \
    --method binding \
    --mode sweep
```

## Repository Structure

```
sim/
├── configs/
│   ├── base.yaml              # Default configuration
│   ├── sweep_lambda.yaml      # Arrival-rate sweep
│   ├── sweep_byzantine.yaml   # Byzantine-fraction sweep
│   └── sweep_escalation.yaml  # Escalation-probability sweep
├── src/
│   ├── simulate.py            # CLI entrypoint
│   ├── model.py               # SimPy simulation model
│   ├── workloads.py           # Transaction class & generation
│   ├── methods.py             # Method routing definitions
│   ├── baselines/              # Baseline simulators (uniform_bft, dag_only, narwhal_like)
│   ├── metrics.py             # Metrics & aggregation
│   ├── plots.py               # Matplotlib plotting
│   └── utils.py               # Shared utilities
├── runs/                      # Auto-generated run outputs (git-ignored)
├── results/
│   ├── tables/                # Aggregated CSV tables
│   └── figures/               # Generated plots (PNG)
├── requirements.txt
├── .gitignore
└── README.md
```

## Methods

| Method | Description |
|--------|-------------|
| `binding` | Multi-lane with escalation + checkpointing (main method) |
| `uniform_bft` | All tx use committee path with `committee_round` time |
| `uniform_dag` | All tx use DAG path with `dag_confirm` time |
| `uniform_pow` | All tx use slow path with `pow_round` time |
| `binding_no_escalation_dominance` | Escalation triggers but tx finalizes without arbitration |
| `binding_no_isolation` | Arbitration uses overlapping validators (capture risk = 1) |

## Baselines (comparison systems)

Baseline comparison runs **proposed** (binding), **uniform_bft**, **dag_only**, and **narwhal_like** with identical parameters (`configs/baseline_comparison.yaml`). Same workload generator (Poisson arrival, class mix), network model (RTT, jitter), and crypto cost model are used for all systems; fairness is ensured by identical duration, warmup, and seeds across methods.

| Baseline | Description | Config |
|----------|-------------|--------|
| **uniform_bft** | Single-committee BFT: HotStuff-style 3-phase quorum certificate pipeline (Proposal → Vote → Commit). Transactions are **batched** into consensus rounds; consensus cost is per-batch. Quorum size and Byzantine tolerance follow standard 2f+1. | `configs/baseline_uniform_bft.yaml` |
| **dag_only** | DAG dissemination + k-confirmation: pure gossip DAG with no committee ordering. Finality is probabilistic (k confirmations). No BFT phase. | `configs/baseline_dag_only.yaml` |
| **narwhal_like** | Modern two-phase: DAG availability layer (k-confirmation) plus separate BFT ordering committee. Matches Narwhal/Tusk-style abstraction (availability + ordering). Same network/crypto/workload as above. | `configs/baseline_narwhal_like.yaml` |

All baselines use the same N (nodes), network model (RTT, bandwidth), and cost model (crypto, lane_base) as the proposed system for a fair comparison.

## Transaction Classes

| Class | Default Prob | Lane |
|-------|-------------|------|
| Continuous | 0.70 | DAG |
| Sometimes | 0.20 | Committee O |
| Once | 0.08 | Committee J |
| Disputed | 0.02 | Arbitration A |

## Outputs

### Per-run (`sim/runs/<run_id>/`)
- `tx_results.csv` — per-transaction timing and outcome
- `results.json` — summary metrics (overall + by-class)

### Aggregated (`sim/results/`)
- `tables/summary.csv` — mean metrics per sweep point
- `tables/summary_ci.csv` — 95% CI (t-distribution) per sweep point
- `figures/` — latency_by_class, p95_latency_vs_lambda, throughput_vs_lambda, latency_vs_escalation, finalization_vs_byzantine

## Determinism

Running twice with the same seed produces **identical** `tx_results.csv` (except the `run_id` directory name, which includes a timestamp).

```bash
# Verify determinism
python sim/src/simulate.py --config sim/configs/base.yaml --method binding --mode run --seed 42
# Run again with same seed and diff the CSV files
python sim/src/simulate.py --config sim/configs/base.yaml --method binding --mode run --seed 42
```

## Configuration

See `sim/configs/base.yaml` for the full configuration schema:

- `run` — seed, duration, warmup, output directory
- `system` — nodes, checkpoint period, committee sizes, lane workers
- `workload` — arrival rate (λ), class probabilities, escalation probability
- `adversary` — Byzantine fraction
- `timeouts_s` — committee / arbitration timeout
- `network` — RTT mean / jitter
- `costs_ms` — crypto sign/verify per class, lane base times

## Acceptance Tests

1. **binding run** → produces `sim/runs/<id>/tx_results.csv` + `results.json`
2. **uniform_bft run** → same output structure
3. **sweep** → produces `sim/results/tables/summary.csv`, `summary_ci.csv`, and plots in `sim/results/figures/`
4. **determinism** → two runs with `--seed 42` yield identical CSV content

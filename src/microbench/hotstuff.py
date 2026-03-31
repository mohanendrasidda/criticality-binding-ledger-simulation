#!/usr/bin/env python3
"""HotStuff-style Quorum Certificate (QC) flow microbenchmark.

Simulates the protocol-faithful HotStuff QC formation:
  Leader propose → Replicas vote → Leader aggregates QC

Measures:
  - QC formation latency
  - Messages per QC
  - Bytes per QC
  - Verify cost

Usage
-----
  python -m microbench.hotstuff --m 19 --rtt_ms 30 --trials 30
  python -m microbench.hotstuff --m 19 --rtt_ms 30 --trials 30 --pqc
"""

import argparse
import csv
import os
import sys
import time

import numpy as np

_SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from analysis.stats import bootstrap_ci
from utils import truncated_normal, ensure_dir, project_root


# --- Constants ---
ED25519_SIG_BYTES = 64
ML_DSA_44_SIG_BYTES = 2420
HEADER_BYTES = 128
PAYLOAD_BYTES = 256

# Empirical crypto costs (ms) from bench
ED25519_SIGN_MS = 0.134
ED25519_VERIFY_MS = 0.427
ML_DSA_44_SIGN_MS = 0.163
ML_DSA_44_VERIFY_MS = 0.043


def simulate_hotstuff_qc(m, byzantine_frac, rtt_ms, jitter_ms, pqc=False,
                          rng=None):
    """Simulate one HotStuff QC formation and return metrics.

    Parameters
    ----------
    m : int
        Committee size.
    byzantine_frac : float
        Fraction of Byzantine validators.
    rtt_ms : float
        Round-trip time in ms.
    jitter_ms : float
        RTT jitter std dev in ms.
    pqc : bool
        If True, use ML-DSA-44 (post-quantum) signatures.
    rng : numpy Generator

    Returns
    -------
    dict with latency_ms, messages, bytes_total, verify_cost_ms, signs, verifies
    """
    if rng is None:
        rng = np.random.default_rng()

    f = (m - 1) // 3
    q = 2 * f + 1  # quorum threshold

    sign_ms = ML_DSA_44_SIGN_MS if pqc else ED25519_SIGN_MS
    verify_ms = ML_DSA_44_VERIFY_MS if pqc else ED25519_VERIFY_MS
    sig_bytes = ML_DSA_44_SIG_BYTES if pqc else ED25519_SIG_BYTES

    latency = 0.0

    # Phase 1: Leader creates proposal + signs
    latency += sign_ms  # leader signs proposal

    # Broadcast proposal to m replicas (1 hop)
    delay_ms = truncated_normal(rng, rtt_ms / 2.0, jitter_ms, low=0.0)
    latency += delay_ms

    # Phase 2: Each replica verifies proposal + signs vote
    latency += verify_ms  # replica verifies (parallel — 1 on critical path)
    latency += sign_ms    # replica signs vote (parallel — 1 on critical path)

    # Votes sent back to leader (1 hop)
    delay_ms = truncated_normal(rng, rtt_ms / 2.0, jitter_ms, low=0.0)
    latency += delay_ms

    # Phase 3: Leader verifies q votes (parallel with 8 threads)
    parallelism = min(8, q)
    latency += (q * verify_ms) / parallelism

    # Leader aggregates QC
    latency += sign_ms  # QC signature

    # Messages: proposal broadcast (m) + votes (m) + QC broadcast (m) = 3m
    # But optimistically: proposal(m) + votes(q) + QC(m) = 2m + q
    messages = m + q + m  # propose + vote + commit broadcast

    # Bytes
    bytes_total = (
        m * (HEADER_BYTES + PAYLOAD_BYTES + sig_bytes) +  # proposal broadcast
        q * (HEADER_BYTES + sig_bytes) +                   # vote messages
        m * (HEADER_BYTES + sig_bytes)                     # QC broadcast
    )

    # Crypto operations
    signs = 1 + q + 1  # leader proposal + q replica votes + QC
    verifies = q + q    # q replicas verify proposal + leader verifies q votes

    return {
        "latency_ms": latency,
        "messages": messages,
        "bytes_total": bytes_total,
        "verify_cost_ms": q * verify_ms,
        "signs": signs,
        "verifies": verifies,
        "quorum": q,
        "committee_size": m,
    }


def run_hotstuff_bench(m=19, byzantine_frac=0.1, rtt_ms=30, jitter_ms=5,
                        trials=30, pqc=False, seed=42):
    """Run multiple HotStuff QC trials and aggregate with bootstrap CI.

    Returns
    -------
    dict with trial results and CI
    """
    rng = np.random.default_rng(seed)
    trial_results = []

    for _ in range(trials):
        result = simulate_hotstuff_qc(
            m=m, byzantine_frac=byzantine_frac, rtt_ms=rtt_ms,
            jitter_ms=jitter_ms, pqc=pqc, rng=rng
        )
        trial_results.append(result)

    # Aggregate
    latencies = [r["latency_ms"] for r in trial_results]
    messages = [r["messages"] for r in trial_results]
    bytes_vals = [r["bytes_total"] for r in trial_results]
    verify_costs = [r["verify_cost_ms"] for r in trial_results]

    latency_ci = bootstrap_ci(latencies, stat_fn=np.median, rng=rng)
    messages_ci = bootstrap_ci(messages, stat_fn=np.median, rng=rng)
    bytes_ci = bootstrap_ci(bytes_vals, stat_fn=np.median, rng=rng)
    verify_ci = bootstrap_ci(verify_costs, stat_fn=np.median, rng=rng)

    return {
        "protocol": "hotstuff",
        "committee_size": m,
        "byzantine_frac": byzantine_frac,
        "rtt_ms": rtt_ms,
        "jitter_ms": jitter_ms,
        "pqc": pqc,
        "trials": trials,
        "qc_latency_ms": latency_ci,
        "messages_per_qc": messages_ci,
        "bytes_per_qc": bytes_ci,
        "verify_cost_ms": verify_ci,
        "raw_trials": trial_results,
    }


def main():
    parser = argparse.ArgumentParser(
        description="HotStuff QC flow microbenchmark"
    )
    parser.add_argument("--m", type=int, default=19,
                        help="Committee size (default 19)")
    parser.add_argument("--rtt_ms", type=float, default=30,
                        help="RTT mean in ms (default 30)")
    parser.add_argument("--jitter_ms", type=float, default=5,
                        help="RTT jitter std dev in ms (default 5)")
    parser.add_argument("--byzantine_frac", type=float, default=0.1,
                        help="Byzantine fraction (default 0.1)")
    parser.add_argument("--trials", type=int, default=30,
                        help="Number of trials (default 30)")
    parser.add_argument("--pqc", action="store_true",
                        help="Use ML-DSA-44 (post-quantum) signatures")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default 42)")
    parser.add_argument("--out", default=None,
                        help="Output directory")
    args = parser.parse_args()

    result = run_hotstuff_bench(
        m=args.m, byzantine_frac=args.byzantine_frac,
        rtt_ms=args.rtt_ms, jitter_ms=args.jitter_ms,
        trials=args.trials, pqc=args.pqc, seed=args.seed
    )

    # Print results
    print(f"\n{'='*60}")
    print(f"  HotStuff QC Microbenchmark")
    print(f"{'='*60}")
    print(f"  Committee size   : {args.m}")
    print(f"  Byzantine frac   : {args.byzantine_frac}")
    print(f"  RTT              : {args.rtt_ms} ± {args.jitter_ms} ms")
    print(f"  PQC              : {args.pqc}")
    print(f"  Trials           : {args.trials}")
    print()

    lat = result["qc_latency_ms"]
    msg = result["messages_per_qc"]
    byt = result["bytes_per_qc"]
    ver = result["verify_cost_ms"]

    print(f"  QC formation latency : {lat['median']:.2f} ms "
          f"[{lat['ci_low']:.2f}, {lat['ci_high']:.2f}]")
    print(f"  Messages / QC        : {msg['median']:.0f} "
          f"[{msg['ci_low']:.0f}, {msg['ci_high']:.0f}]")
    print(f"  Bytes / QC           : {byt['median']:.0f} "
          f"[{byt['ci_low']:.0f}, {byt['ci_high']:.0f}]")
    print(f"  Verify cost          : {ver['median']:.2f} ms "
          f"[{ver['ci_low']:.2f}, {ver['ci_high']:.2f}]")

    # Save
    out_dir = args.out or str(project_root() / "results" / "microbench")
    ensure_dir(out_dir)

    # CSV
    rows = [{
        "protocol": "hotstuff",
        "committee_size": args.m,
        "byzantine_frac": args.byzantine_frac,
        "rtt_ms": args.rtt_ms,
        "pqc": args.pqc,
        "qc_latency_median_ms": lat["median"],
        "qc_latency_ci_low": lat["ci_low"],
        "qc_latency_ci_high": lat["ci_high"],
        "messages_per_qc": msg["median"],
        "bytes_per_qc": byt["median"],
        "verify_cost_ms": ver["median"],
    }]
    csv_path = os.path.join(out_dir, "hotstuff_results.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    print(f"\n  → Saved to {csv_path}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""PBFT 3-phase microbenchmark.

Simulates the protocol-faithful PBFT 3-phase commit:
  PRE-PREPARE → PREPARE → COMMIT

Measures:
  - End-to-end decision latency
  - Messages per tx
  - Bytes per tx

Usage
-----
  python -m microbench.pbft --m 19 --rtt_ms 30 --trials 30
  python -m microbench.pbft --m 19 --rtt_ms 30 --trials 30 --pqc
"""

import argparse
import csv
import os
import sys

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

ED25519_SIGN_MS = 0.134
ED25519_VERIFY_MS = 0.427
ML_DSA_44_SIGN_MS = 0.163
ML_DSA_44_VERIFY_MS = 0.043


def simulate_pbft_3phase(m, byzantine_frac, rtt_ms, jitter_ms, pqc=False,
                          rng=None):
    """Simulate one PBFT 3-phase consensus round.

    PBFT requires 3 communication phases:
      1. PRE-PREPARE: primary → all replicas (1-to-n)
      2. PREPARE: all-to-all (n-to-n)
      3. COMMIT: all-to-all (n-to-n)

    Parameters
    ----------
    m : int
        Number of replicas (committee size).
    byzantine_frac : float
        Fraction of Byzantine replicas.
    rtt_ms : float
        RTT mean in ms.
    jitter_ms : float
        RTT jitter std dev in ms.
    pqc : bool
        Use ML-DSA-44 instead of Ed25519.
    rng : numpy Generator

    Returns
    -------
    dict with latency_ms, messages, bytes_total, etc.
    """
    if rng is None:
        rng = np.random.default_rng()

    f = (m - 1) // 3
    q = 2 * f + 1

    sign_ms = ML_DSA_44_SIGN_MS if pqc else ED25519_SIGN_MS
    verify_ms = ML_DSA_44_VERIFY_MS if pqc else ED25519_VERIFY_MS
    sig_bytes = ML_DSA_44_SIG_BYTES if pqc else ED25519_SIG_BYTES

    latency = 0.0

    # ---- Phase 1: PRE-PREPARE ----
    # Primary signs and broadcasts to all replicas
    latency += sign_ms  # primary signs
    delay_ms = truncated_normal(rng, rtt_ms / 2.0, jitter_ms, low=0.0)
    latency += delay_ms  # broadcast delay

    # ---- Phase 2: PREPARE ----
    # Each replica verifies PRE-PREPARE, signs PREPARE, broadcasts to all
    latency += verify_ms  # verify PRE-PREPARE (parallel, 1 on critical path)
    latency += sign_ms    # sign PREPARE message

    # All-to-all broadcast (1 hop, concurrent)
    delay_ms = truncated_normal(rng, rtt_ms / 2.0, jitter_ms, low=0.0)
    latency += delay_ms

    # Collect 2f+1 PREPARE messages
    # Verification of q PREPARE messages (parallelized)
    parallelism = min(8, q)
    latency += (q * verify_ms) / parallelism

    # ---- Phase 3: COMMIT ----
    # Each replica signs COMMIT, broadcasts to all
    latency += sign_ms  # sign COMMIT

    delay_ms = truncated_normal(rng, rtt_ms / 2.0, jitter_ms, low=0.0)
    latency += delay_ms

    # Verify q COMMIT messages
    latency += (q * verify_ms) / parallelism

    # ---- Message counting ----
    # PRE-PREPARE: primary → (m-1) = m-1 messages
    # PREPARE: each of m replicas → (m-1) = m*(m-1) messages
    # COMMIT: each of m replicas → (m-1) = m*(m-1) messages
    messages = (m - 1) + m * (m - 1) + m * (m - 1)
    # Simplified: messages ≈ (m-1) + 2*m*(m-1) = (2m+1)*(m-1)

    # ---- Byte counting ----
    # PRE-PREPARE: (m-1) × (header + payload + sig)
    # PREPARE: m*(m-1) × (header + sig)
    # COMMIT: m*(m-1) × (header + sig)
    bytes_total = (
        (m - 1) * (HEADER_BYTES + PAYLOAD_BYTES + sig_bytes) +
        m * (m - 1) * (HEADER_BYTES + sig_bytes) +
        m * (m - 1) * (HEADER_BYTES + sig_bytes)
    )

    # ---- Crypto ops ----
    # Signs: 1 (PRE-PREPARE) + m (PREPARE) + m (COMMIT) = 1 + 2m
    signs = 1 + 2 * m
    # Verifies: m (verify PRE-PREPARE) + m*q (verify PREPARE) + m*q (verify COMMIT)
    # On critical path: q + q = 2q verifies (parallelized)
    verifies = m + 2 * q  # simplified for fairness

    return {
        "latency_ms": latency,
        "messages": messages,
        "bytes_total": bytes_total,
        "signs": signs,
        "verifies": verifies,
        "quorum": q,
        "committee_size": m,
    }


def run_pbft_bench(m=19, byzantine_frac=0.1, rtt_ms=30, jitter_ms=5,
                    trials=30, pqc=False, seed=42):
    """Run multiple PBFT trials and aggregate with bootstrap CI."""
    rng = np.random.default_rng(seed)
    trial_results = []

    for _ in range(trials):
        result = simulate_pbft_3phase(
            m=m, byzantine_frac=byzantine_frac, rtt_ms=rtt_ms,
            jitter_ms=jitter_ms, pqc=pqc, rng=rng
        )
        trial_results.append(result)

    latencies = [r["latency_ms"] for r in trial_results]
    messages = [r["messages"] for r in trial_results]
    bytes_vals = [r["bytes_total"] for r in trial_results]

    latency_ci = bootstrap_ci(latencies, stat_fn=np.median, rng=rng)
    messages_ci = bootstrap_ci(messages, stat_fn=np.median, rng=rng)
    bytes_ci = bootstrap_ci(bytes_vals, stat_fn=np.median, rng=rng)

    return {
        "protocol": "pbft",
        "committee_size": m,
        "byzantine_frac": byzantine_frac,
        "rtt_ms": rtt_ms,
        "jitter_ms": jitter_ms,
        "pqc": pqc,
        "trials": trials,
        "decision_latency_ms": latency_ci,
        "messages_per_tx": messages_ci,
        "bytes_per_tx": bytes_ci,
        "raw_trials": trial_results,
    }


def main():
    parser = argparse.ArgumentParser(
        description="PBFT 3-phase microbenchmark"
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

    result = run_pbft_bench(
        m=args.m, byzantine_frac=args.byzantine_frac,
        rtt_ms=args.rtt_ms, jitter_ms=args.jitter_ms,
        trials=args.trials, pqc=args.pqc, seed=args.seed
    )

    print(f"\n{'='*60}")
    print(f"  PBFT 3-Phase Microbenchmark")
    print(f"{'='*60}")
    print(f"  Committee size   : {args.m}")
    print(f"  Byzantine frac   : {args.byzantine_frac}")
    print(f"  RTT              : {args.rtt_ms} ± {args.jitter_ms} ms")
    print(f"  PQC              : {args.pqc}")
    print(f"  Trials           : {args.trials}")
    print()

    lat = result["decision_latency_ms"]
    msg = result["messages_per_tx"]
    byt = result["bytes_per_tx"]

    print(f"  Decision latency : {lat['median']:.2f} ms "
          f"[{lat['ci_low']:.2f}, {lat['ci_high']:.2f}]")
    print(f"  Messages / tx    : {msg['median']:.0f} "
          f"[{msg['ci_low']:.0f}, {msg['ci_high']:.0f}]")
    print(f"  Bytes / tx       : {byt['median']:.0f} "
          f"[{byt['ci_low']:.0f}, {byt['ci_high']:.0f}]")

    # Save
    out_dir = args.out or str(project_root() / "results" / "microbench")
    ensure_dir(out_dir)

    rows = [{
        "protocol": "pbft",
        "committee_size": args.m,
        "byzantine_frac": args.byzantine_frac,
        "rtt_ms": args.rtt_ms,
        "pqc": args.pqc,
        "decision_latency_median_ms": lat["median"],
        "decision_latency_ci_low": lat["ci_low"],
        "decision_latency_ci_high": lat["ci_high"],
        "messages_per_tx": msg["median"],
        "bytes_per_tx": byt["median"],
    }]
    csv_path = os.path.join(out_dir, "pbft_results.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    print(f"\n  → Saved to {csv_path}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()

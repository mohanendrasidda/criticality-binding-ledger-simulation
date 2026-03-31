#!/usr/bin/env python3
"""Empirical cryptographic micro-benchmarking for the criticality-binding ledger.

Measures Ed25519 (and optionally Dilithium2 / Kyber512) keygen, sign, and
verify latencies and signature/ciphertext sizes.

Usage
-----
  python src/crypto_bench.py --iters 1000 --warmup 100
  python src/crypto_bench.py --iters 5000 --warmup 500 --enable_pqc 1
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import statistics
import sys
import time
from datetime import datetime, timezone

# ---------------------------------------------------------------------------
# Ensure src/ is importable regardless of cwd
# ---------------------------------------------------------------------------
_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SRC_DIR)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)


# ===========================================================================
# Helpers
# ===========================================================================

def _ns_to_ms(ns: int) -> float:
    return ns / 1_000_000.0


def _stats(timings_ns: list[int]) -> dict:
    """Return mean / median / p95 / p99 / min / max in ms and ns."""
    ms = [_ns_to_ms(t) for t in timings_ns]
    ms_sorted = sorted(ms)
    n = len(ms_sorted)
    return {
        "n": n,
        "mean_ms": statistics.mean(ms),
        "median_ms": statistics.median(ms),
        "stdev_ms": statistics.stdev(ms) if n > 1 else 0.0,
        "p95_ms": ms_sorted[int(n * 0.95)] if n > 1 else ms_sorted[0],
        "p99_ms": ms_sorted[int(n * 0.99)] if n > 1 else ms_sorted[0],
        "min_ms": ms_sorted[0],
        "max_ms": ms_sorted[-1],
        "mean_ns": statistics.mean(timings_ns),
    }


def _hardware_meta() -> dict:
    return {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "machine": platform.machine(),
        "python_version": sys.version,
        "python_executable": sys.executable,
        "cpu_count": os.cpu_count(),
    }


# ===========================================================================
# Ed25519 benchmark  (PyNaCl)
# ===========================================================================

def bench_ed25519(msg: bytes, iters: int, warmup: int) -> dict:
    """Benchmark Ed25519 keygen / sign / verify via PyNaCl."""
    from nacl.signing import SigningKey

    # -- warmup --
    for _ in range(warmup):
        sk = SigningKey.generate()
        signed = sk.sign(msg)
        sk.verify_key.verify(signed)

    # -- keygen --
    keygen_ns: list[int] = []
    for _ in range(iters):
        t0 = time.perf_counter_ns()
        _sk = SigningKey.generate()
        keygen_ns.append(time.perf_counter_ns() - t0)

    # Fixed keypair for sign / verify
    sk = SigningKey.generate()
    vk = sk.verify_key

    # -- sign --
    sign_ns: list[int] = []
    for _ in range(iters):
        t0 = time.perf_counter_ns()
        signed = sk.sign(msg)
        sign_ns.append(time.perf_counter_ns() - t0)

    sig_bytes = len(signed.signature)

    # -- verify --
    verify_ns: list[int] = []
    for _ in range(iters):
        t0 = time.perf_counter_ns()
        vk.verify(signed)
        verify_ns.append(time.perf_counter_ns() - t0)

    return {
        "algorithm": "Ed25519",
        "library": "PyNaCl",
        "keygen": _stats(keygen_ns),
        "sign": _stats(sign_ns),
        "verify": _stats(verify_ns),
        "signature_bytes": sig_bytes,
        "message_bytes": len(msg),
    }


# ===========================================================================
# Dilithium2 benchmark  (liboqs-python or pqcrypto)
# ===========================================================================

def _try_oqs_dilithium(msg: bytes, iters: int, warmup: int) -> dict | None:
    """Try liboqs-python (pip install oqs)."""
    try:
        import oqs  # type: ignore
    except ImportError:
        return None

    alg = "Dilithium2"
    try:
        with oqs.Signature(alg) as signer:
            # warmup
            for _ in range(warmup):
                pk = signer.generate_keypair()
                sig = signer.sign(msg)
                signer.verify(msg, sig, pk)

            # keygen
            keygen_ns: list[int] = []
            for _ in range(iters):
                t0 = time.perf_counter_ns()
                _pk = signer.generate_keypair()
                keygen_ns.append(time.perf_counter_ns() - t0)

            pk = signer.generate_keypair()

            # sign
            sign_ns: list[int] = []
            for _ in range(iters):
                t0 = time.perf_counter_ns()
                sig = signer.sign(msg)
                sign_ns.append(time.perf_counter_ns() - t0)

            sig_bytes = len(sig)

            # verify
            verify_ns: list[int] = []
            for _ in range(iters):
                t0 = time.perf_counter_ns()
                signer.verify(msg, sig, pk)
                verify_ns.append(time.perf_counter_ns() - t0)

        return {
            "algorithm": "Dilithium2",
            "library": "liboqs-python (oqs)",
            "keygen": _stats(keygen_ns),
            "sign": _stats(sign_ns),
            "verify": _stats(verify_ns),
            "signature_bytes": sig_bytes,
            "message_bytes": len(msg),
        }
    except Exception as exc:
        print(f"  ⚠  oqs Dilithium2 failed: {exc}", file=sys.stderr)
        return None


def _try_pqcrypto_dilithium(msg: bytes, iters: int, warmup: int) -> dict | None:
    """Try pqcrypto.sign.dilithium2 (legacy module name)."""
    try:
        from pqcrypto.sign.dilithium2 import generate_keypair, sign, verify  # type: ignore
    except ImportError:
        return None

    try:
        # warmup
        for _ in range(warmup):
            pk, sk = generate_keypair()
            sig = sign(sk, msg)
            verify(pk, msg, sig)

        # keygen
        keygen_ns: list[int] = []
        for _ in range(iters):
            t0 = time.perf_counter_ns()
            _pk, _sk = generate_keypair()
            keygen_ns.append(time.perf_counter_ns() - t0)

        pk, sk = generate_keypair()

        # sign
        sign_ns: list[int] = []
        for _ in range(iters):
            t0 = time.perf_counter_ns()
            sig = sign(sk, msg)
            sign_ns.append(time.perf_counter_ns() - t0)

        sig_bytes = len(sig)

        # verify
        verify_ns: list[int] = []
        for _ in range(iters):
            t0 = time.perf_counter_ns()
            verify(pk, msg, sig)
            verify_ns.append(time.perf_counter_ns() - t0)

        return {
            "algorithm": "Dilithium2",
            "library": "pqcrypto (dilithium2)",
            "keygen": _stats(keygen_ns),
            "sign": _stats(sign_ns),
            "verify": _stats(verify_ns),
            "signature_bytes": sig_bytes,
            "message_bytes": len(msg),
        }
    except Exception as exc:
        print(f"  ⚠  pqcrypto Dilithium2 failed: {exc}", file=sys.stderr)
        return None


def _try_pqcrypto_ml_dsa_44(msg: bytes, iters: int, warmup: int) -> dict | None:
    """Try pqcrypto.sign.ml_dsa_44 (FIPS 204 / ML-DSA-44 ≡ Dilithium2).

    pqcrypto >=0.4.0 ships ML-DSA-44 under its standardised FIPS name
    instead of the earlier 'dilithium2' module name.
    """
    try:
        from pqcrypto.sign.ml_dsa_44 import generate_keypair, sign, verify  # type: ignore
    except ImportError:
        return None

    try:
        # warmup
        for _ in range(warmup):
            pk, sk = generate_keypair()
            sig = sign(sk, msg)
            verify(pk, msg, sig)

        # keygen
        keygen_ns: list[int] = []
        for _ in range(iters):
            t0 = time.perf_counter_ns()
            _pk, _sk = generate_keypair()
            keygen_ns.append(time.perf_counter_ns() - t0)

        pk, sk = generate_keypair()

        # sign
        sign_ns: list[int] = []
        for _ in range(iters):
            t0 = time.perf_counter_ns()
            sig = sign(sk, msg)
            sign_ns.append(time.perf_counter_ns() - t0)

        sig_bytes = len(sig)

        # verify
        verify_ns: list[int] = []
        for _ in range(iters):
            t0 = time.perf_counter_ns()
            verify(pk, msg, sig)
            verify_ns.append(time.perf_counter_ns() - t0)

        return {
            "algorithm": "Dilithium2",
            "library": "pqcrypto (ML-DSA-44 / FIPS 204)",
            "keygen": _stats(keygen_ns),
            "sign": _stats(sign_ns),
            "verify": _stats(verify_ns),
            "signature_bytes": sig_bytes,
            "message_bytes": len(msg),
        }
    except Exception as exc:
        print(f"  ⚠  pqcrypto ML-DSA-44 failed: {exc}", file=sys.stderr)
        return None


def bench_dilithium2(msg: bytes, iters: int, warmup: int) -> dict | None:
    """Best-effort Dilithium2 benchmark.

    Probe order:
      1. liboqs-python  (oqs.Signature("Dilithium2"))
      2. pqcrypto.sign.dilithium2  (legacy name)
      3. pqcrypto.sign.ml_dsa_44  (FIPS 204 standardised name)
    """
    result = _try_oqs_dilithium(msg, iters, warmup)
    if result is not None:
        return result
    result = _try_pqcrypto_dilithium(msg, iters, warmup)
    if result is not None:
        return result
    result = _try_pqcrypto_ml_dsa_44(msg, iters, warmup)
    if result is not None:
        return result
    print("  ⚠  No PQC sign library available — Dilithium2 skipped.", file=sys.stderr)
    return None


# ===========================================================================
# Kyber512 benchmark  (optional KEM)
# ===========================================================================

def bench_kyber512(iters: int, warmup: int) -> dict | None:
    """Optional Kyber512 KEM benchmark via liboqs-python."""
    try:
        import oqs  # type: ignore
    except ImportError:
        return None

    alg = "Kyber512"
    try:
        with oqs.KeyEncapsulation(alg) as kem:
            # warmup
            for _ in range(warmup):
                pk = kem.generate_keypair()
                ct, ss_enc = kem.encap_secret(pk)
                ss_dec = kem.decap_secret(ct)

            pk = kem.generate_keypair()

            # encaps
            encap_ns: list[int] = []
            for _ in range(iters):
                t0 = time.perf_counter_ns()
                ct, ss_enc = kem.encap_secret(pk)
                encap_ns.append(time.perf_counter_ns() - t0)

            ct_bytes = len(ct)

            # decaps
            decap_ns: list[int] = []
            for _ in range(iters):
                t0 = time.perf_counter_ns()
                _ss = kem.decap_secret(ct)
                decap_ns.append(time.perf_counter_ns() - t0)

        return {
            "algorithm": "Kyber512",
            "library": "liboqs-python (oqs)",
            "encapsulate": _stats(encap_ns),
            "decapsulate": _stats(decap_ns),
            "ciphertext_bytes": ct_bytes,
        }
    except Exception as exc:
        print(f"  ⚠  oqs Kyber512 failed: {exc}", file=sys.stderr)
        return None


# ===========================================================================
# Output writers
# ===========================================================================

def _flatten_for_csv(results: dict) -> list[dict]:
    """Flatten nested benchmark results into flat rows for CSV."""
    rows: list[dict] = []
    for alg_key in ("ed25519", "dilithium2", "kyber512"):
        alg = results.get(alg_key)
        if alg is None:
            continue
        algo_name = alg["algorithm"]
        lib = alg["library"]
        for op_name in ("keygen", "sign", "verify", "encapsulate", "decapsulate"):
            op = alg.get(op_name)
            if op is None:
                continue
            row = {
                "algorithm": algo_name,
                "library": lib,
                "operation": op_name,
                "n": op["n"],
                "mean_ms": round(op["mean_ms"], 6),
                "median_ms": round(op["median_ms"], 6),
                "stdev_ms": round(op["stdev_ms"], 6),
                "p95_ms": round(op["p95_ms"], 6),
                "p99_ms": round(op["p99_ms"], 6),
                "min_ms": round(op["min_ms"], 6),
                "max_ms": round(op["max_ms"], 6),
            }
            # Add size columns
            if "signature_bytes" in alg:
                row["signature_bytes"] = alg["signature_bytes"]
            if "ciphertext_bytes" in alg:
                row["ciphertext_bytes"] = alg["ciphertext_bytes"]
            if "message_bytes" in alg:
                row["message_bytes"] = alg["message_bytes"]
            rows.append(row)
    return rows


def save_results(results: dict, json_path: str, csv_path: str):
    """Persist JSON + CSV outputs."""
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)

    with open(json_path, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"  → JSON saved: {json_path}")

    rows = _flatten_for_csv(results)
    if rows:
        fieldnames = list(rows[0].keys())
        # Ensure consistent ordering across rows with differing keys
        all_keys = set()
        for r in rows:
            all_keys.update(r.keys())
        fieldnames = sorted(all_keys)
        with open(csv_path, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    print(f"  → CSV saved:  {csv_path}")


# ===========================================================================
# CLI
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Cryptographic micro-benchmarking for the criticality-binding ledger",
    )
    parser.add_argument(
        "--out_json",
        default=os.path.join(_PROJECT_ROOT, "results", "tables", "crypto_bench.json"),
        help="JSON output path",
    )
    parser.add_argument(
        "--out_csv",
        default=os.path.join(_PROJECT_ROOT, "results", "tables", "crypto_bench.csv"),
        help="CSV output path",
    )
    parser.add_argument("--iters", type=int, default=1000, help="Measurement iterations")
    parser.add_argument("--warmup", type=int, default=100, help="Warm-up iterations")
    parser.add_argument("--msg_bytes", type=int, default=256, help="Message size in bytes")
    parser.add_argument("--seed", type=int, default=12345, help="PRNG seed for message")
    parser.add_argument(
        "--enable_pqc",
        type=int,
        default=1,
        choices=[0, 1],
        help="1 = attempt PQC benchmarks; 0 = Ed25519 only",
    )
    args = parser.parse_args()

    # Deterministic random message
    import random as _rng

    _rng.seed(args.seed)
    msg = bytes(_rng.getrandbits(8) for _ in range(args.msg_bytes))

    print("=" * 60)
    print("  Crypto Micro-Benchmark")
    print("=" * 60)
    hw = _hardware_meta()
    print(f"  Platform  : {hw['platform']}")
    print(f"  Processor : {hw['processor']}")
    print(f"  Python    : {hw['python_version'].split(chr(10))[0]}")
    print(f"  Iterations: {args.iters}  |  Warm-up: {args.warmup}")
    print(f"  Message   : {args.msg_bytes} bytes  |  Seed: {args.seed}")
    print()

    results: dict = {
        "meta": {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "hardware": hw,
            "iters": args.iters,
            "warmup": args.warmup,
            "msg_bytes": args.msg_bytes,
            "seed": args.seed,
            "enable_pqc": bool(args.enable_pqc),
        },
    }

    # --- Ed25519 ---
    print("  [1/3] Benchmarking Ed25519 …")
    results["ed25519"] = bench_ed25519(msg, args.iters, args.warmup)
    ed = results["ed25519"]
    print(f"        keygen  : {ed['keygen']['mean_ms']:.4f} ms")
    print(f"        sign    : {ed['sign']['mean_ms']:.4f} ms")
    print(f"        verify  : {ed['verify']['mean_ms']:.4f} ms")
    print(f"        sig size: {ed['signature_bytes']} bytes")
    print()

    # --- Dilithium2 ---
    if args.enable_pqc:
        print("  [2/3] Benchmarking Dilithium2 …")
        dil = bench_dilithium2(msg, args.iters, args.warmup)
        results["dilithium2"] = dil
        if dil:
            print(f"        keygen  : {dil['keygen']['mean_ms']:.4f} ms")
            print(f"        sign    : {dil['sign']['mean_ms']:.4f} ms")
            print(f"        verify  : {dil['verify']['mean_ms']:.4f} ms")
            print(f"        sig size: {dil['signature_bytes']} bytes")
        print()

        # --- Kyber512 ---
        print("  [3/3] Benchmarking Kyber512 (optional KEM) …")
        kyb = bench_kyber512(args.iters, args.warmup)
        results["kyber512"] = kyb
        if kyb:
            print(f"        encaps  : {kyb['encapsulate']['mean_ms']:.4f} ms")
            print(f"        decaps  : {kyb['decapsulate']['mean_ms']:.4f} ms")
            print(f"        ct size : {kyb['ciphertext_bytes']} bytes")
        print()
    else:
        print("  [2/3] PQC disabled — skipping Dilithium2")
        print("  [3/3] PQC disabled — skipping Kyber512")
        print()

    # --- save ---
    save_results(results, args.out_json, args.out_csv)
    print()
    print("  Done ✓")
    print("=" * 60)


if __name__ == "__main__":
    main()

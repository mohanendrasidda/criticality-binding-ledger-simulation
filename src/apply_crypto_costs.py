#!/usr/bin/env python3
"""Apply empirically measured crypto latencies to simulation YAML configs.

Reads the JSON output from ``crypto_bench.py`` and overwrites the
``costs_ms.crypto_sign`` and ``costs_ms.crypto_verify`` entries in every
config file provided via ``--configs``.

Usage
-----
  python src/apply_crypto_costs.py \\
      --bench results/tables/crypto_bench.json \\
      --configs configs/base.yaml configs/sweep_lambda.yaml \\
                configs/sweep_escalation.yaml configs/sweep_byzantine.yaml
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import yaml  # PyYAML

_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SRC_DIR)


# ===========================================================================
# Helpers
# ===========================================================================

def _load_bench(path: str) -> dict:
    with open(path) as fh:
        return json.load(fh)


def _load_yaml(path: str) -> dict:
    with open(path) as fh:
        return yaml.safe_load(fh)


def _save_yaml(data: dict, path: str):
    with open(path, "w") as fh:
        yaml.dump(data, fh, default_flow_style=False, sort_keys=False)


# ===========================================================================
# Core logic
# ===========================================================================

def extract_costs(bench: dict) -> dict:
    """Pull mean sign/verify latencies from bench JSON.

    Returns::

        {
            "ed25519": {"sign_ms": ..., "verify_ms": ...},
            "dilithium2": {"sign_ms": ..., "verify_ms": ...} | None,
        }
    """
    ed = bench.get("ed25519")
    if ed is None:
        raise ValueError("crypto_bench.json missing 'ed25519' results")

    costs: dict = {
        "ed25519": {
            "sign_ms": round(ed["sign"]["mean_ms"], 6),
            "verify_ms": round(ed["verify"]["mean_ms"], 6),
        },
    }

    dil = bench.get("dilithium2")
    if dil:
        costs["dilithium2"] = {
            "sign_ms": round(dil["sign"]["mean_ms"], 6),
            "verify_ms": round(dil["verify"]["mean_ms"], 6),
        }
    else:
        costs["dilithium2"] = None

    return costs


def apply_to_config(cfg: dict, costs: dict, bench: dict) -> dict:
    """Mutate *cfg* in-place with measured crypto costs + meta fields."""

    ed = costs["ed25519"]
    dil = costs.get("dilithium2")

    # -- crypto_sign --
    cs = cfg.setdefault("costs_ms", {}).setdefault("crypto_sign", {})
    cs["Continuous"] = ed["sign_ms"]
    cs["Sometimes"] = ed["sign_ms"]
    if dil:
        cs["Once"] = dil["sign_ms"]
        cs["Disputed"] = dil["sign_ms"]
    # If Dilithium2 unavailable, leave Once/Disputed at their current value

    # -- crypto_verify --
    cv = cfg.setdefault("costs_ms", {}).setdefault("crypto_verify", {})
    cv["Continuous"] = ed["verify_ms"]
    cv["Sometimes"] = ed["verify_ms"]
    if dil:
        cv["Once"] = dil["verify_ms"]
        cv["Disputed"] = dil["verify_ms"]

    # -- meta fields --
    meta = cfg.setdefault("meta", {})
    meta["crypto_cost_source"] = "measured"
    meta["crypto_bench_file"] = "results/tables/crypto_bench.json"
    meta["crypto_bench_iters"] = bench.get("meta", {}).get("iters")
    hw = bench.get("meta", {}).get("hardware", {})
    meta["crypto_bench_machine"] = hw.get("platform", "unknown")
    meta["crypto_bench_timestamp"] = bench.get("meta", {}).get("timestamp")

    return cfg


# ===========================================================================
# CLI
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Apply measured crypto latencies to simulation YAML configs",
    )
    parser.add_argument(
        "--bench",
        default=os.path.join(_PROJECT_ROOT, "results", "tables", "crypto_bench.json"),
        help="Path to crypto_bench.json",
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        required=True,
        help="YAML config file(s) to update",
    )
    args = parser.parse_args()

    bench = _load_bench(args.bench)
    costs = extract_costs(bench)

    print("=" * 60)
    print("  Apply Measured Crypto Costs to Configs")
    print("=" * 60)
    print(f"  Bench file: {args.bench}")
    print(f"  Ed25519   sign={costs['ed25519']['sign_ms']:.6f} ms  "
          f"verify={costs['ed25519']['verify_ms']:.6f} ms")
    if costs["dilithium2"]:
        print(f"  Dilithium2 sign={costs['dilithium2']['sign_ms']:.6f} ms  "
              f"verify={costs['dilithium2']['verify_ms']:.6f} ms")
    else:
        print("  Dilithium2: unavailable — Once/Disputed costs unchanged")
    print()

    for cfg_path in args.configs:
        resolved = cfg_path
        # Allow relative paths from project root
        if not os.path.isabs(cfg_path):
            resolved = os.path.join(_PROJECT_ROOT, cfg_path)
        if not os.path.isfile(resolved):
            print(f"  ✗ NOT FOUND: {resolved}")
            continue
        cfg = _load_yaml(resolved)
        apply_to_config(cfg, costs, bench)
        _save_yaml(cfg, resolved)
        print(f"  ✓ Updated: {resolved}")

    print()
    print("  Done ✓")
    print("=" * 60)


if __name__ == "__main__":
    main()

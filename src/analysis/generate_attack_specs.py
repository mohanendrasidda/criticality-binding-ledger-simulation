#!/usr/bin/env python3
"""Generate attack specification table for adversary scenarios (Step 8).

Automatically generates a CSV describing each attack scenario with
knowledge model, corruption timing, capabilities, objective, and
success criteria.

Usage
-----
  python -m analysis.generate_attack_specs
  python -m analysis.generate_attack_specs --out results/attack_spec_table.csv
"""

import argparse
import csv
import os
import sys

_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from utils import ensure_dir, project_root


ATTACK_SPECS = [
    {
        "scenario": "random",
        "knowledge_model": "no_knowledge",
        "corruption_timing": "pre_sampling",
        "capabilities": "Controls alpha fraction of validators uniformly at random. "
                         "No specific targeting of lanes or committees.",
        "objective": "Disrupt finalization through random validation failures.",
        "success_criteria": "misfinalization_rate > 0 OR finalization_rate < 1.0",
    },
    {
        "scenario": "role_targeted",
        "knowledge_model": "tier_awareness",
        "corruption_timing": "pre_sampling",
        "capabilities": "Concentrates corruption on a specific committee tier (e.g. J). "
                         "Knows which validators are assigned to which tier.",
        "objective": "Disable judiciary quorum to block escalation resolution, "
                      "causing liveness failure for Disputed transactions.",
        "success_criteria": "Disputed finalization_rate drops below threshold",
    },
    {
        "scenario": "committee_targeted_static",
        "knowledge_model": "committee_membership",
        "corruption_timing": "pre_sampling",
        "capabilities": "Corrupts the same committees across rounds (static membership model). "
                         "Knows committee assignment before rounds begin.",
        "objective": "Persistently compromise specific lane committees to degrade "
                      "safety or liveness for targeted lanes.",
        "success_criteria": "misfinalization_rate > 0 for targeted lane under binding_no_isolation",
    },
    {
        "scenario": "committee_targeted_adaptive",
        "knowledge_model": "full_adaptive",
        "corruption_timing": "post_sampling",
        "capabilities": "Observes committee sampling results and adaptively corrupts "
                         "after assignment. Strongest adversary model. Can concentrate "
                         "corruption on sampled committee members.",
        "objective": "Selectively compromise assigned committees to maximize "
                      "capture probability for arbitration decisions.",
        "success_criteria": "misfinalization_rate significantly exceeds random baseline",
    },
    {
        "scenario": "escalation_flood",
        "knowledge_model": "protocol_awareness",
        "corruption_timing": "pre_sampling",
        "capabilities": "Forces all transactions to escalate to Disputed lane via "
                         "escalation flooding (escalation_prob = 1.0). Does not require "
                         "corrupting validators, only the ability to trigger escalation.",
        "objective": "Overload arbitration lane capacity to inflate latency for "
                      "all transaction classes through cross-class interference.",
        "success_criteria": "Continuous/Sometimes P95 increases > 50% over baseline; "
                             "arb_queue_depth_p95 exceeds threshold",
    },
]

COLUMNS = [
    "scenario",
    "knowledge_model",
    "corruption_timing",
    "capabilities",
    "objective",
    "success_criteria",
]


def generate_attack_specs(out_path=None):
    """Generate attack_spec_table.csv.

    Parameters
    ----------
    out_path : str or None
        Output file path. If None, writes to results/attack_spec_table.csv.

    Returns
    -------
    list of dict : the spec rows
    """
    if out_path is None:
        out_dir = str(project_root() / "results")
        ensure_dir(out_dir)
        out_path = os.path.join(out_dir, "attack_spec_table.csv")

    ensure_dir(os.path.dirname(out_path))
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(ATTACK_SPECS)

    print(f"  → Attack specification table saved to {out_path}")
    print(f"    {len(ATTACK_SPECS)} scenarios documented")
    return ATTACK_SPECS


def main():
    parser = argparse.ArgumentParser(
        description="Generate attack specification table"
    )
    parser.add_argument("--out", default=None,
                        help="Output CSV path (default: results/attack_spec_table.csv)")
    args = parser.parse_args()

    specs = generate_attack_specs(args.out)

    # Print summary
    print(f"\n  {'Scenario':<35} {'Timing':<15} {'Knowledge'}")
    print(f"  {'-'*35} {'-'*15} {'-'*20}")
    for s in specs:
        print(f"  {s['scenario']:<35} {s['corruption_timing']:<15} "
              f"{s['knowledge_model']}")


if __name__ == "__main__":
    main()

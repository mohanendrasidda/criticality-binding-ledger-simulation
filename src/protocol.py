"""Dual-attestation protocol model: TxIntent, ClassificationAttestation, Classify.

Client signs TxIntent (no criticality class). Ingress/classifier computes class
deterministically and issues ClassificationAttestation. Validators accept only
if attestation is present and valid; no downgrade (client cannot force lower class).
"""

from dataclasses import dataclass
from typing import Any, Optional
import hashlib
import numpy as np


# ---------------------------------------------------------------------------
# Data structures (dual-attestation model)
# ---------------------------------------------------------------------------

@dataclass
class TxIntent:
    """Client-signed payload: operation and context only (no criticality class)."""
    tx_id: int
    op_type: str       # operation type (for sim: "default")
    ctx: str           # context identifier (for sim: derived from tx_id)
    nonce: int
    ts: float          # submission timestamp (sim time)


@dataclass
class ClassificationAttestation:
    """Ingress-signed attestation of criticality class for a tx."""
    tx_id: int
    class_: str       # criticality class from Classify()
    policy_version: str
    features_hash: str  # hash of (op_type, ctx) for binding verification
    classifier_id: str
    epoch: int


@dataclass
class EffectiveTx:
    """Intent + attestation + routing metadata accepted by validators."""
    intent: TxIntent
    attestation: ClassificationAttestation
    routing_metadata: dict  # e.g. lane, cost_key, path_label


# ---------------------------------------------------------------------------
# Deterministic classification (config-driven, versioned)
# ---------------------------------------------------------------------------

def classify_deterministic(
    tx_id: int,
    run_seed: int,
    class_probs: dict[str, float],
    policy_version: str,
) -> tuple[str, dict[str, Any]]:
    """Compute criticality class for a tx deterministically.

    Same (tx_id, run_seed, policy_version) always yields the same class.
    Preserves the configured class distribution over many txs.

    Returns
    -------
    (class_name, reason_dict) for logging/reproducibility.
    """
    classes = list(class_probs.keys())
    probs = [class_probs[c] for c in classes]
    total = sum(probs)
    probs = [p / total for p in probs]

    # Deterministic RNG from (tx_id, run_seed, policy_version)
    h = hashlib.sha256(
        f"{tx_id}:{run_seed}:{policy_version}".encode()
    ).hexdigest()
    seed = int(h[:16], 16) % (2**32)
    rng = np.random.default_rng(seed)
    u = float(rng.random())
    cumul = 0.0
    for i, p in enumerate(probs):
        cumul += p
        if u <= cumul:
            chosen = classes[i]
            break
    else:
        chosen = classes[-1]

    reason = {
        "policy_version": policy_version,
        "tx_id": tx_id,
        "class": chosen,
        "class_probs": class_probs,
    }
    return chosen, reason


def make_intent(tx_id: int, ts: float, nonce: Optional[int] = None) -> TxIntent:
    """Build TxIntent for simulation (op/ctx derived from tx_id)."""
    return TxIntent(
        tx_id=tx_id,
        op_type="default",
        ctx=f"ctx_{tx_id}",
        nonce=nonce if nonce is not None else tx_id,
        ts=ts,
    )


def make_attestation(
    tx_id: int,
    class_: str,
    policy_version: str,
    classifier_id: str,
    epoch: int,
    intent: TxIntent,
) -> ClassificationAttestation:
    """Build ClassificationAttestation binding to the given intent."""
    features = f"{intent.op_type}:{intent.ctx}:{intent.nonce}"
    features_hash = hashlib.sha256(features.encode()).hexdigest()[:16]
    return ClassificationAttestation(
        tx_id=tx_id,
        class_=class_,
        policy_version=policy_version,
        features_hash=features_hash,
        classifier_id=classifier_id,
        epoch=epoch,
    )

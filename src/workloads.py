"""Transaction data-class and workload generation helpers."""

from dataclasses import dataclass
from typing import Any


@dataclass
class Transaction:
    """Represents a single ledger transaction flowing through the simulation."""

    txid: int = 0
    cls_original: str = ""   # class from ingress attestation (or legacy sampling)
    cls_final: str = ""      # class used for routing (attested or Disputed after escalation)
    escalated: bool = False

    # Dual-attestation: intent has no class; attestation carries attested class
    tx_intent: Any = None           # TxIntent (client-signed, no class)
    classification_attestation: Any = None  # ClassificationAttestation (ingress-signed)
    attested_class: str = ""       # class from attestation (same as cls_original when attestation used)

    # Timestamps (simulation seconds)
    submit_t: float = 0.0
    start_service_t: float = 0.0
    end_service_t: float = 0.0
    commit_t: float = 0.0
    local_commit_t: float = 0.0  # time when lane processing + lane quorum completes

    # Latency decomposition (milliseconds)
    latency_ms_total: float = 0.0
    latency_ms_queue: float = 0.0
    latency_ms_service: float = 0.0
    latency_ms_checkpoint: float = 0.0
    latency_ms_local: float = 0.0  # local finality latency (before checkpoint anchor)

    # Routing
    path: str = ""

    # Outcome
    finalized: bool = False
    unresolved: bool = False
    rejected: bool = False
    reason: str = ""

    # Safety metrics (misfinalization via arbitration capture)
    misfinalized: bool = False
    safety_violation: bool = False
    finality_type: str = ""

    # Ablation-specific
    capture_risk: int = 0

    # --- Instrumentation: message / byte / work accounting ---
    msg_count: int = 0           # total messages exchanged for this tx
    bytes_total: int = 0         # total bytes exchanged for this tx
    sign_count: int = 0          # number of signing operations
    verify_count: int = 0        # number of verify operations
    crypto_time_ms: float = 0.0  # total crypto time in ms
    node_id: int = 0             # assigned processing node (for load concentration)


def generate_tx_class(rng, class_probs):
    """Sample a transaction class according to the configured distribution.

    Parameters
    ----------
    rng : numpy Generator
    class_probs : dict  e.g. {"Continuous": 0.70, ...}

    Returns
    -------
    str – one of the class names
    """
    classes = list(class_probs.keys())
    probs = [class_probs[c] for c in classes]
    # Normalise (guard against floating-point drift)
    total = sum(probs)
    probs = [p / total for p in probs]
    return str(rng.choice(classes, p=probs))


def check_escalation(rng, tx_class, escalation_prob):
    """Return True if the transaction should escalate to Disputed.

    Disputed transactions cannot escalate further (already at max level).
    """
    if tx_class == "Disputed":
        return False
    return float(rng.random()) < escalation_prob

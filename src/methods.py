"""Method configurations – lane routing, escalation policy, and isolation rules.

Each 'method' string maps to a routing strategy that determines which lane
a transaction is processed on, whether escalation is enforced, and whether
governance isolation is maintained.
"""

# ---------------------------------------------------------------------------
# Lane mapping for the main *binding* method
# ---------------------------------------------------------------------------
# Maps cls_final → (lane_resource_key, cost_key_in_lane_base)
BINDING_LANE_MAP = {
    "Continuous": ("DAG", "dag_confirm"),
    "Sometimes": ("O", "committee_round"),
    "Once":      ("J", "committee_round"),
    "Disputed":  ("A", "arbitration_round"),
}

ALL_METHODS = [
    "binding",
    "proposed",
    "uniform_bft",
    "uniform_dag",
    "uniform_pow",
    "dag_only",
    "binding_no_escalation_dominance",
    "binding_no_isolation",
]


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------

def get_lane_assignment(method, cls_final, config):
    """Determine lane-resource key, cost key, and path label for a tx.

    Returns
    -------
    (lane_name, cost_key, path_label)
    """
    if method in ("binding", "binding_no_escalation_dominance", "binding_no_isolation"):
        lane, cost_key = BINDING_LANE_MAP[cls_final]
        return lane, cost_key, lane
    elif method == "uniform_bft":
        return "Uniform_BFT", "committee_round", "Uniform_BFT"
    elif method == "uniform_dag":
        return "Uniform_DAG", "dag_confirm", "Uniform_DAG"
    elif method == "uniform_pow":
        return "Uniform_POW", "pow_round", "Uniform_POW"
    else:
        raise ValueError(f"Unknown method: {method}")


def needs_quorum_check(method, lane_name):
    """Return True if the lane requires a Byzantine quorum check."""
    if method in ("uniform_dag", "uniform_pow"):
        return False
    if method == "uniform_bft":
        return True
    # binding variants – only committee / arbitration lanes
    return lane_name in ("O", "J", "A")


def get_committee_size(lane_name, config):
    """Return the committee size configured for *lane_name*."""
    sizes = config["system"]["committee_sizes"]
    if lane_name in sizes:
        return sizes[lane_name]
    # Uniform methods fall back to 'O' size
    return sizes.get("O", 21)


def should_escalate(method):
    """True if this method models escalation at ingress."""
    return method not in ("uniform_bft", "uniform_dag", "uniform_pow")


def requires_arbitration_for_escalation(method):
    """True if an escalated tx **must** complete arbitration to finalise."""
    if method == "binding_no_escalation_dominance":
        return False
    return True


def uses_isolation(method):
    """True if governance isolation is properly enforced."""
    return method != "binding_no_isolation"

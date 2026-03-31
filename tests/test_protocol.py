"""Unit tests for dual-attestation protocol: Classify, attestation required, no-downgrade, binding."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import unittest
from protocol import (
    classify_deterministic,
    make_intent,
    make_attestation,
    TxIntent,
    ClassificationAttestation,
)
from methods import get_lane_assignment, BINDING_LANE_MAP


# ---------------------------------------------------------------------------
# Classify deterministic
# ---------------------------------------------------------------------------
class TestProtocol(unittest.TestCase):
    pass

def test_classify_deterministic_reproducible(self):
    """Same (tx_id, seed, policy_version) yields same class."""
    class_probs = {"Continuous": 0.7, "Sometimes": 0.2, "Once": 0.08, "Disputed": 0.02}
    c1, _ = classify_deterministic(1, 42, class_probs, "v1")
    c2, _ = classify_deterministic(1, 42, class_probs, "v1")
    self.assertEqual(c1, c2)


def test_classify_deterministic_different_tx_different_possible(self):
    """Different tx_id can yield different class (distribution over many txs)."""
    class_probs = {"Continuous": 0.7, "Sometimes": 0.2, "Once": 0.08, "Disputed": 0.02}
    classes = []
    for tx_id in range(1, 201):
        c, _ = classify_deterministic(tx_id, 12345, class_probs, "v1")
        classes.append(c)
    self.assertGreaterEqual(len(set(classes)), 2)
    from collections import Counter
    cnt = Counter(classes)
    self.assertGreaterEqual(cnt["Continuous"], 100)


# ---------------------------------------------------------------------------
# Attestation required (binding method rejects tx without attestation)
# ---------------------------------------------------------------------------
def test_attestation_required_binding_run(self):
    """For binding method, every finalized tx has classification_attestation set."""
    from model import LedgerSimulation
    from utils import load_config, project_root
    cfg = load_config(str(project_root() / "configs" / "base.yaml"))
    cfg["run"]["duration_s"] = 2.0
    cfg["run"]["warmup_s"] = 0.5
    sim = LedgerSimulation(cfg, "binding", seed=999)
    results = sim.run()
    for tx in results:
        self.assertIsNotNone(tx.classification_attestation, "binding must have attestation")
        self.assertEqual(tx.attested_class, tx.cls_original)


# ---------------------------------------------------------------------------
# No downgrade: client cannot force lower class; only attested or Disputed
# ---------------------------------------------------------------------------
def test_no_downgrade_attempt_rejected(self):
    """cls_final is either attested_class or Disputed (escalation); no client-set lower class."""
    from model import LedgerSimulation
    from utils import load_config, project_root
    cfg = load_config(str(project_root() / "configs" / "base.yaml"))
    cfg["run"]["duration_s"] = 2.0
    cfg["run"]["warmup_s"] = 0.5
    sim = LedgerSimulation(cfg, "binding", seed=999)
    results = sim.run()
    for tx in results:
        self.assertIn(tx.cls_final, (tx.attested_class, "Disputed"))
        if tx.escalated:
            self.assertEqual(tx.cls_final, "Disputed")


# ---------------------------------------------------------------------------
# Binding function B(c) enforced: lane assignment matches BINDING_LANE_MAP
# ---------------------------------------------------------------------------
def test_binding_function_enforced(self):
    """get_lane_assignment for binding method returns correct lane per class."""
    cfg = {"system": {"committee_sizes": {"O": 21, "J": 21, "A": 31}}}
    for cls, (lane, cost_key) in BINDING_LANE_MAP.items():
        l, c, p = get_lane_assignment("binding", cls, cfg)
        self.assertEqual(l, lane)
        self.assertEqual(c, cost_key)
    self.assertEqual(get_lane_assignment("binding", "Continuous", cfg)[0], "DAG")
    self.assertEqual(get_lane_assignment("binding", "Disputed", cfg)[0], "A")


def test_attestation_missing_rejected(self):
    """A tx with no attestation in binding method is rejected (attestation_required)."""
    from model import LedgerSimulation
    from workloads import Transaction
    from utils import load_config, project_root
    cfg = load_config(str(project_root() / "configs" / "base.yaml"))
    cfg["run"]["duration_s"] = 0.5
    cfg["run"]["warmup_s"] = 0.0
    sim = LedgerSimulation(cfg, "binding", seed=1)
    tx = Transaction(txid=0)
    tx.cls_original = "Continuous"
    tx.cls_final = "Continuous"
    tx.classification_attestation = None  # missing
    tx.tx_intent = make_intent(0, 0.0)
    sim.env.process(sim._process_tx(tx))
    sim.env.run(until=1.0)
    self.assertTrue(tx.rejected)
    self.assertEqual(tx.reason, "attestation_required")


# Attach test methods to class
TestProtocol.test_classify_deterministic_reproducible = test_classify_deterministic_reproducible
TestProtocol.test_classify_deterministic_different_tx_different_possible = test_classify_deterministic_different_tx_different_possible
TestProtocol.test_attestation_required_binding_run = test_attestation_required_binding_run
TestProtocol.test_no_downgrade_attempt_rejected = test_no_downgrade_attempt_rejected
TestProtocol.test_binding_function_enforced = test_binding_function_enforced
TestProtocol.test_attestation_missing_rejected = test_attestation_missing_rejected

if __name__ == "__main__":
    unittest.main()

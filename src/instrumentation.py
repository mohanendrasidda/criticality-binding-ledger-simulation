"""Centralized instrumentation counter for accounting consistency.

Provides a single source of truth for message, byte, and crypto
accounting. Transaction-level fields are optional debug mirrors.
"""

import numpy as np


# --- Signature size constants (canonical, single source of truth) ---
ED25519_SIG_BYTES = 64
ML_DSA_44_SIG_BYTES = 2420       # Dilithium2 / ML-DSA-44
MSG_HEADER_BYTES = 128           # constant header/metadata overhead
TX_PAYLOAD_BYTES = 256           # representative tx payload

SIG_SCHEME = {
    "Continuous": "ed25519",
    "Sometimes": "ed25519",
    "Once":      "ml_dsa_44",
    "Disputed":  "ml_dsa_44",
}


def sig_bytes_for_class(cls):
    """Return signature size in bytes for a transaction class."""
    return ML_DSA_44_SIG_BYTES if SIG_SCHEME.get(cls) == "ml_dsa_44" else ED25519_SIG_BYTES


class InstrumentationCounter:
    """Centralized, authoritative accounting for simulation instrumentation.

    This is the single source of truth. Per-transaction fields in
    ``Transaction`` are debug mirrors only.  After a run, call
    :meth:`check_consistency` to flag any drift.
    """

    def __init__(self, n_nodes):
        self.n_nodes = n_nodes
        # -- system-wide counters --
        self.total_messages = 0
        self.total_bytes = 0
        self.total_sign_count = 0
        self.total_verify_count = 0
        self.total_crypto_time_ms = 0.0

        # -- per-lane counters --
        self.messages_by_lane = {"DAG": 0, "O": 0, "J": 0, "A": 0}
        self.bytes_by_lane = {"DAG": 0, "O": 0, "J": 0, "A": 0}

        # -- per-node load --
        self.node_validation_counts = np.zeros(n_nodes, dtype=int)
        self.node_arbitration_counts = np.zeros(n_nodes, dtype=int)

        # -- queue depth time series --
        self.arb_queue_depth_ts = []

        # -- per-tx accumulator for consistency check --
        self._tx_msg_sum = 0
        self._tx_bytes_sum = 0
        self._tx_sign_sum = 0
        self._tx_verify_sum = 0
        self._tx_crypto_time_sum = 0.0

    # ---------------------------------------------------------------
    # Recording
    # ---------------------------------------------------------------
    def record_tx(self, tx, lane_name, msgs, bytes_count, signs, verifies,
                  crypto_time_ms):
        """Record accounting for one tx (authoritative path)."""
        self.total_messages += msgs
        self.total_bytes += bytes_count
        self.total_sign_count += signs
        self.total_verify_count += verifies
        self.total_crypto_time_ms += crypto_time_ms
        self.messages_by_lane[lane_name] = (
            self.messages_by_lane.get(lane_name, 0) + msgs
        )
        self.bytes_by_lane[lane_name] = (
            self.bytes_by_lane.get(lane_name, 0) + bytes_count
        )

        # Mirror to tx for debug
        tx.msg_count = msgs
        tx.bytes_total = bytes_count
        tx.sign_count = signs
        tx.verify_count = verifies
        tx.crypto_time_ms = crypto_time_ms

        # Accumulate for consistency check
        self._tx_msg_sum += msgs
        self._tx_bytes_sum += bytes_count
        self._tx_sign_sum += signs
        self._tx_verify_sum += verifies
        self._tx_crypto_time_sum += crypto_time_ms

    def record_node_assignment(self, node_id, lane_name):
        """Record that node_id processed a transaction on lane_name."""
        self.node_validation_counts[node_id] += 1
        if lane_name == "A":
            self.node_arbitration_counts[node_id] += 1

    def record_queue_depth(self, time, depth):
        """Record a sampled queue depth at simulation time."""
        self.arb_queue_depth_ts.append((time, depth))

    # ---------------------------------------------------------------
    # Consistency check
    # ---------------------------------------------------------------
    def check_consistency(self):
        """Check that system-wide and per-tx totals agree.

        Returns
        -------
        list of str : warning messages (empty if consistent)
        """
        warnings = []
        checks = [
            ("messages", self.total_messages, self._tx_msg_sum),
            ("bytes", self.total_bytes, self._tx_bytes_sum),
            ("sign_count", self.total_sign_count, self._tx_sign_sum),
            ("verify_count", self.total_verify_count, self._tx_verify_sum),
        ]
        for label, system_val, tx_sum in checks:
            if system_val != tx_sum:
                warnings.append(
                    f"Accounting mismatch [{label}]: "
                    f"system={system_val} vs sum(tx)={tx_sum}"
                )
        # Float comparison with tolerance for crypto time
        if abs(self.total_crypto_time_ms - self._tx_crypto_time_sum) > 0.01:
            warnings.append(
                f"Accounting mismatch [crypto_time]: "
                f"system={self.total_crypto_time_ms:.4f} vs "
                f"sum(tx)={self._tx_crypto_time_sum:.4f}"
            )
        return warnings

    # ---------------------------------------------------------------
    # Summary export
    # ---------------------------------------------------------------
    def summary(self, results_list):
        """Return instrumentation summary dict for post-run analysis.

        Parameters
        ----------
        results_list : list[Transaction]
            Post-warmup results (used for per-tx ratios).
        """
        n_fin = sum(1 for tx in results_list if tx.finalized)
        n_fin = max(n_fin, 1)

        val_counts = self.node_validation_counts
        arb_counts = self.node_arbitration_counts

        val_med = float(np.median(val_counts)) if np.any(val_counts) else 1.0
        val_max = float(np.max(val_counts)) if np.any(val_counts) else 0.0
        arb_med = float(np.median(arb_counts)) if np.any(arb_counts) else 1.0
        arb_max = float(np.max(arb_counts)) if np.any(arb_counts) else 0.0

        return {
            "messages_total": self.total_messages,
            "bytes_total": self.total_bytes,
            "messages_by_lane": dict(self.messages_by_lane),
            "bytes_by_lane": dict(self.bytes_by_lane),
            "sign_count_total": self.total_sign_count,
            "verify_count_total": self.total_verify_count,
            "crypto_time_total_ms": self.total_crypto_time_ms,
            "messages_per_finalized_tx": self.total_messages / n_fin,
            "bytes_per_finalized_tx": self.total_bytes / n_fin,
            "crypto_time_per_finalized_tx_ms": self.total_crypto_time_ms / n_fin,
            "validation_max_median_ratio": val_max / max(val_med, 1.0),
            "arbitration_max_median_ratio": arb_max / max(arb_med, 1.0),
            "validation_gini": _gini(val_counts),
            "arbitration_gini": _gini(arb_counts),
            "arb_queue_depth_ts": self.arb_queue_depth_ts,
            "consistency_warnings": self.check_consistency(),
        }


def _gini(arr):
    """Compute the Gini coefficient of a 1-D array."""
    a = np.sort(np.asarray(arr, dtype=float))
    n = len(a)
    if n == 0 or np.sum(a) == 0:
        return 0.0
    index = np.arange(1, n + 1)
    return float((2 * np.sum(index * a) - (n + 1) * np.sum(a)) / (n * np.sum(a)))

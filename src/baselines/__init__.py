"""Baseline and ablation-specific logic.

Provides Byzantine quorum simulation, analytical quorum-success probability,
the capture-risk metric for the isolation ablation, and baseline simulation classes:

- **UniformBFTBaseline** – HotStuff-style quorum certificate pipeline
- **DAGOnlyBaseline**    – Pure k-confirmation gossip (no committees)
- **NarwhalLikeBaseline** – Narwhal/Tusk-style: DAG availability + BFT ordering
"""

import math

import numpy as np
import simpy
from scipy.stats import binom as _binom

from workloads import Transaction, generate_tx_class
from utils import truncated_normal

from .narwhal_like import NarwhalLikeBaseline

__all__ = [
    "compute_quorum_success",
    "compute_quorum_success_prob",
    "compute_capture_risk",
    "capture_success_probability",
    "UniformBFTBaseline",
    "DAGOnlyBaseline",
    "NarwhalLikeBaseline",
]


# ======================================================================
# Helper functions
# ======================================================================

def compute_quorum_success(committee_size, byzantine_frac, rng):
    """Simulate whether a BFT committee achieves quorum."""
    m = committee_size
    f = (m - 1) // 3
    q = 2 * f + 1
    p_honest = 1.0 - byzantine_frac
    n_honest = int(rng.binomial(m, p_honest))
    return n_honest >= q, n_honest, q


def compute_quorum_success_prob(committee_size, byzantine_frac):
    """Analytical probability that a committee achieves quorum."""
    m = committee_size
    f = (m - 1) // 3
    q = 2 * f + 1
    p_honest = 1.0 - byzantine_frac
    return float(1.0 - _binom.cdf(q - 1, m, p_honest))


def compute_capture_risk(method, lane_name):
    """Capture-risk indicator for the isolation ablation."""
    if method == "binding_no_isolation" and lane_name == "A":
        return 1
    return 0


def capture_success_probability(byzantine_frac, committee_size, overlap_frac, alpha=2.0):
    """Minimal capture model for arbitration under no-isolation."""
    return min(1.0, alpha * byzantine_frac * overlap_frac * (committee_size / 21.0))


# ======================================================================
# UniformBFTBaseline — HotStuff-style quorum certificate pipeline
# ======================================================================

class UniformBFTBaseline:
    """HotStuff-style 3-phase quorum certificate pipeline; every tx batched through Proposal→Vote→Commit."""

    def __init__(self, config, seed=None):
        self.config = config
        self.seed = seed if seed is not None else config["run"]["seed"]
        self.rng = np.random.default_rng(self.seed)
        self.env = simpy.Environment()
        self.results = []
        self.tx_counter = 0
        self.n = config["system"]["n_nodes"]
        self.f = (self.n - 1) // 3
        self.quorum = 2 * self.f + 1
        ubft_cfg = config.get("uniform_bft", {})
        self.batch_size = ubft_cfg.get("batch_size", 200)
        self.batch_timeout_s = ubft_cfg.get("batch_timeout_s", 0.050)
        self.leader_verify_parallelism = ubft_cfg.get("leader_verify_parallelism", 8)
        self.qc_aggregation_factor = ubft_cfg.get("qc_aggregation_factor", 1.0)
        self.debug = ubft_cfg.get("debug", False)
        self.sign_cost_ms = config["costs_ms"]["crypto_sign"].get("Continuous", 0.134)
        self.verify_cost_ms = config["costs_ms"]["crypto_verify"].get("Continuous", 0.427)
        self.leader_resource = simpy.Resource(self.env, capacity=1)
        total_workers = sum(config["system"]["lane_workers"].values())
        self.replica_resource = simpy.Resource(self.env, capacity=total_workers)
        self.byzantine_frac = config["adversary"]["byzantine_frac"]
        self.inbox = simpy.Store(self.env)

    def run(self):
        self.env.process(self._batcher())
        self.env.process(self._workload_generator())
        self.env.run(until=self.config["run"]["duration_s"])
        return self._collect_results()

    def _workload_generator(self):
        lam = self.config["workload"]["lambda_tps"]
        class_probs = self.config["workload"]["class_probs"]
        while True:
            inter = float(self.rng.exponential(1.0 / lam))
            yield self.env.timeout(inter)
            self.tx_counter += 1
            tx = Transaction(txid=self.tx_counter)
            tx.cls_original = generate_tx_class(self.rng, class_probs)
            tx.cls_final = tx.cls_original
            tx.path = "uniform_bft"
            tx.submit_t = self.env.now
            yield self.inbox.put(tx)

    def _batcher(self):
        B, timeout = self.batch_size, self.batch_timeout_s
        while True:
            first_tx = yield self.inbox.get()
            batch = [first_tx]
            batch_start = self.env.now
            while len(batch) < B:
                remaining = timeout - (self.env.now - batch_start)
                if remaining <= 0:
                    break
                get_ev, timeout_ev = self.inbox.get(), self.env.timeout(remaining)
                result = yield get_ev | timeout_ev
                if get_ev in result:
                    batch.append(result[get_ev])
                else:
                    break
            self.env.process(self._process_batch(batch))

    def _process_batch(self, batch):
        net = self.config["network"]
        for tx in batch:
            tx.start_service_t = self.env.now
        with self.leader_resource.request() as req:
            yield req
            yield self.env.timeout(self.sign_cost_ms / 1000.0)
            delay1_ms = truncated_normal(self.rng, net["rtt_mean_ms"] / 2.0, net["rtt_jitter_ms"], low=0.0)
            yield self.env.timeout(delay1_ms / 1000.0)
            yield self.env.timeout(self.verify_cost_ms / 1000.0)
            yield self.env.timeout(self.sign_cost_ms / 1000.0)
            delay2_ms = truncated_normal(self.rng, net["rtt_mean_ms"] / 2.0, net["rtt_jitter_ms"], low=0.0)
            yield self.env.timeout(delay2_ms / 1000.0)
            par = max(self.leader_verify_parallelism, 1)
            yield self.env.timeout((self.quorum * self.verify_cost_ms / 1000.0) / par)
            yield self.env.timeout((self.qc_aggregation_factor * self.quorum * self.verify_cost_ms / 1000.0) / par)
            delay3_ms = truncated_normal(self.rng, net["rtt_mean_ms"] / 2.0, net["rtt_jitter_ms"], low=0.0)
            yield self.env.timeout(delay3_ms / 1000.0)
        service_end = self.env.now
        for tx in batch:
            tx.end_service_t = service_end
        ok, _, _ = compute_quorum_success(self.n, self.byzantine_frac, self.rng)
        if not ok:
            yield self.env.timeout(self.config["timeouts_s"]["committee"])
            commit_t = self.env.now
            for tx in batch:
                tx.unresolved = True
                tx.rejected = True
                tx.reason = "quorum_failed"
                tx.commit_t = commit_t
                self._record_latencies(tx)
                self.results.append(tx)
            return
        commit_t = self.env.now
        for tx in batch:
            tx.commit_t = commit_t
            tx.finalized = True
            tx.reason = "finalized"
            self._record_latencies(tx)
            self.results.append(tx)

    def _record_latencies(self, tx):
        tx.latency_ms_queue = (tx.start_service_t - tx.submit_t) * 1000.0
        tx.latency_ms_service = (tx.end_service_t - tx.start_service_t) * 1000.0
        tx.latency_ms_checkpoint = (tx.commit_t - tx.end_service_t) * 1000.0
        tx.latency_ms_total = (tx.commit_t - tx.submit_t) * 1000.0
        tx.local_commit_t = tx.commit_t
        tx.latency_ms_local = tx.latency_ms_total

    def _collect_results(self):
        warmup = self.config["run"]["warmup_s"]
        return [tx for tx in self.results if tx.submit_t >= warmup]


# ======================================================================
# DAGOnlyBaseline — Pure k-confirmation gossip
# ======================================================================

class DAGOnlyBaseline:
    """Pure gossip DAG; every tx finalized via k-confirmation. Same network/crypto/workload."""

    def __init__(self, config, seed=None):
        self.config = config
        self.seed = seed if seed is not None else config["run"]["seed"]
        self.rng = np.random.default_rng(self.seed)
        self.env = simpy.Environment()
        self.results = []
        self.tx_counter = 0
        self.k_confirm = config.get("dag", {}).get("k_confirm", 6)
        total_workers = sum(config["system"]["lane_workers"].values())
        self.dag_resource = simpy.Resource(self.env, capacity=total_workers)
        self.sign_cost_ms = config["costs_ms"]["crypto_sign"].get("Continuous", 0.134)
        self.verify_cost_ms = config["costs_ms"]["crypto_verify"].get("Continuous", 0.427)
        dag_only_cfg = config.get("dag_only", {})
        self.refs_per_tx = dag_only_cfg.get("refs_per_tx", 2)
        self.confirm_scaling = dag_only_cfg.get("confirm_scaling", 1.0)
        self.outstanding = 0

    def run(self):
        self.env.process(self._workload_generator())
        self.env.run(until=self.config["run"]["duration_s"])
        return self._collect_results()

    def _workload_generator(self):
        lam = self.config["workload"]["lambda_tps"]
        class_probs = self.config["workload"]["class_probs"]
        while True:
            inter = float(self.rng.exponential(1.0 / lam))
            yield self.env.timeout(inter)
            self.tx_counter += 1
            tx = Transaction(txid=self.tx_counter)
            tx.cls_original = generate_tx_class(self.rng, class_probs)
            tx.cls_final = tx.cls_original
            tx.path = "dag_only"
            self.env.process(self._process_tx(tx))

    def _process_tx(self, tx):
        tx.submit_t = self.env.now
        net = self.config["network"]
        lam = self.config["workload"]["lambda_tps"]
        with self.dag_resource.request() as req:
            yield req
            tx.start_service_t = self.env.now
            yield self.env.timeout(self.sign_cost_ms / 1000.0)
            init_delay_ms = truncated_normal(self.rng, net["rtt_mean_ms"] / 2.0, net["rtt_jitter_ms"], low=0.0)
            yield self.env.timeout(init_delay_ms / 1000.0)
            yield self.env.timeout(self.verify_cost_ms / 1000.0)
        self.outstanding += 1
        base_confirm_rate = lam * self.refs_per_tx * self.confirm_scaling
        eps = 0.01
        for _ in range(self.k_confirm):
            damped = max(math.sqrt(max(self.outstanding, 1)), 1.0)
            effective_rate = max(base_confirm_rate / damped, eps)
            wait_s = float(self.rng.exponential(1.0 / effective_rate))
            hop_delay_ms = truncated_normal(self.rng, net["rtt_mean_ms"] / 2.0, net["rtt_jitter_ms"], low=0.0)
            yield self.env.timeout(wait_s + hop_delay_ms / 1000.0 + self.verify_cost_ms / 1000.0)
        self.outstanding -= 1
        tx.end_service_t = self.env.now
        tx.commit_t = self.env.now
        tx.finalized = True
        tx.reason = "finalized"
        self._record_latencies(tx)
        self.results.append(tx)

    def _record_latencies(self, tx):
        tx.latency_ms_queue = (tx.start_service_t - tx.submit_t) * 1000.0
        tx.latency_ms_service = (tx.end_service_t - tx.start_service_t) * 1000.0
        tx.latency_ms_checkpoint = (tx.commit_t - tx.end_service_t) * 1000.0
        tx.latency_ms_total = (tx.commit_t - tx.submit_t) * 1000.0
        tx.local_commit_t = tx.commit_t
        tx.latency_ms_local = tx.latency_ms_total

    def _collect_results(self):
        warmup = self.config["run"]["warmup_s"]
        return [tx for tx in self.results if tx.submit_t >= warmup]

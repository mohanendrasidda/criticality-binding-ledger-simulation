"""
Narwhal-like baseline: DAG availability layer + separate BFT ordering committee.

Two-phase abstraction matching Narwhal/Tusk-style systems:
  Phase 1 (Availability): Transactions are disseminated and achieve k-confirmation
    in a DAG (same model as DAG-only: sign, gossip, sqrt-damped confirmation rate).
  Phase 2 (Ordering): Batches of DAG-confirmed transactions are totally ordered
    by a single committee (one BFT round per batch; leader + quorum cost).

Uses the SAME network model (RTT, jitter), SAME crypto costs (config costs_ms),
and SAME workload generator (Poisson arrival, class_probs) as other baselines.
All transactions follow the same path; no mixed-criticality routing.
"""

import math
import simpy
import numpy as np

from workloads import Transaction, generate_tx_class
from utils import truncated_normal


class NarwhalLikeBaseline:
    """
    Narwhal/Tusk-style: DAG dissemination (availability) then separate
    ordering committee. Same network, crypto, and workload as proposed and
    other baselines. Message model: Phase 1 = 1 sign + k verifies + gossip;
    Phase 2 = 1 batch proposal + quorum votes + commit (shared by batch).
    """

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
        self.outstanding = 0

        nwl = config.get("narwhal_like", {})
        self.order_batch_size = nwl.get("order_batch_size", 100)
        self.order_batch_timeout_s = nwl.get("order_batch_timeout_s", 0.1)
        self.committee_round_ms = config["costs_ms"]["lane_base"].get("committee_round", 50)
        self.refs_per_tx = nwl.get("refs_per_tx", 2)
        self.confirm_scaling = nwl.get("confirm_scaling", 1.0)

        self.ordering_inbox = simpy.Store(self.env)
        self.leader_resource = simpy.Resource(self.env, capacity=1)

    def run(self):
        self.env.process(self._ordering_batcher())
        self.env.process(self._workload_generator())
        self.env.run(until=self.config["run"]["duration_s"])
        return self._collect_results()

    def _workload_generator(self):
        lam = self.config["workload"]["lambda_tps"]
        class_probs = self.config["workload"]["class_probs"]
        net = self.config["network"]
        while True:
            inter = float(self.rng.exponential(1.0 / lam))
            yield self.env.timeout(inter)
            self.tx_counter += 1
            tx = Transaction(txid=self.tx_counter)
            tx.cls_original = generate_tx_class(self.rng, class_probs)
            tx.cls_final = tx.cls_original
            tx.path = "narwhal_like"
            tx.submit_t = self.env.now
            self.env.process(self._dag_then_order(tx, net))

    def _dag_then_order(self, tx, net):
        # ---- Phase 1: DAG availability (k-confirmation) ----
        with self.dag_resource.request() as req:
            yield req
            tx.start_service_t = self.env.now
            yield self.env.timeout(self.sign_cost_ms / 1000.0)
            init_delay_ms = truncated_normal(
                self.rng, net["rtt_mean_ms"] / 2.0, net["rtt_jitter_ms"], low=0.0
            )
            yield self.env.timeout(init_delay_ms / 1000.0)
            yield self.env.timeout(self.verify_cost_ms / 1000.0)
        self.outstanding += 1
        lam = self.config["workload"]["lambda_tps"]
        base_confirm_rate = lam * self.refs_per_tx * self.confirm_scaling
        for _ in range(self.k_confirm):
            damped = max(math.sqrt(max(self.outstanding, 1)), 1.0)
            rate = max(base_confirm_rate / damped, 0.01)
            yield self.env.timeout(float(self.rng.exponential(1.0 / rate)))
            hop_delay_ms = truncated_normal(
                self.rng, net["rtt_mean_ms"] / 2.0, net["rtt_jitter_ms"], low=0.0
            )
            yield self.env.timeout(hop_delay_ms / 1000.0)
            yield self.env.timeout(self.verify_cost_ms / 1000.0)
        self.outstanding -= 1
        tx.dag_confirm_t = self.env.now
        yield self.ordering_inbox.put(tx)

    def _ordering_batcher(self):
        B = self.order_batch_size
        timeout = self.order_batch_timeout_s
        while True:
            first = yield self.ordering_inbox.get()
            batch = [first]
            t0 = self.env.now
            while len(batch) < B:
                remaining = timeout - (self.env.now - t0)
                if remaining <= 0:
                    break
                get_ev = self.ordering_inbox.get()
                result = yield get_ev | self.env.timeout(remaining)
                if get_ev in result:
                    batch.append(result[get_ev])
                else:
                    break
            self.env.process(self._order_batch(batch))

    def _order_batch(self, batch):
        with self.leader_resource.request() as req:
            yield req
            yield self.env.timeout(self.committee_round_ms / 1000.0)
        for tx in batch:
            tx.end_service_t = self.env.now
            tx.commit_t = self.env.now
            tx.finalized = True
            tx.local_commit_t = tx.commit_t
            tx.latency_ms_queue = (tx.start_service_t - tx.submit_t) * 1000.0
            tx.latency_ms_service = (tx.end_service_t - tx.start_service_t) * 1000.0
            tx.latency_ms_checkpoint = 0.0
            tx.latency_ms_total = (tx.commit_t - tx.submit_t) * 1000.0
            tx.latency_ms_local = tx.latency_ms_total
            tx.reason = "finalized"
            self.results.append(tx)

    def _collect_results(self):
        warmup = self.config["run"]["warmup_s"]
        return [tx for tx in self.results if tx.submit_t >= warmup]

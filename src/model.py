"""SimPy discrete-event simulation model for the criticality-binding ledger."""

import simpy
import numpy as np

from workloads import Transaction, generate_tx_class, check_escalation
from protocol import (
    TxIntent,
    ClassificationAttestation,
    classify_deterministic,
    make_intent,
    make_attestation,
)
from methods import (
    get_lane_assignment,
    needs_quorum_check,
    get_committee_size,
    should_escalate,
    requires_arbitration_for_escalation,
    BINDING_LANE_MAP,
)
from baselines import compute_quorum_success, compute_capture_risk, capture_success_probability
from utils import truncated_normal
from instrumentation import (
    InstrumentationCounter,
    ED25519_SIG_BYTES,
    ML_DSA_44_SIG_BYTES,
    MSG_HEADER_BYTES,
    TX_PAYLOAD_BYTES,
    sig_bytes_for_class,
)

# Re-export for backward compat
HEADER_BYTES = MSG_HEADER_BYTES


class LedgerSimulation:
    """Full simulation of the multi-lane criticality-binding ledger.

    Instantiate with a config dict, method name, and seed, then call
    :meth:`run` to execute and collect results.
    """

    def __init__(self, config, method, seed=None):
        self.config = config
        self.method = method
        self.seed = seed if seed is not None else config["run"]["seed"]
        self.rng = np.random.default_rng(self.seed)
        self.env = simpy.Environment()
        self.results: list[Transaction] = []
        self.tx_counter = 0
        self._setup_resources()

        # --- Part C: Arbitration batching for Disputed lane (lane A) ---
        arb_cfg = config.get("binding_arbitration", {})
        self.arb_batch_size = arb_cfg.get("batch_size", 50)
        self.arb_batch_timeout_s = arb_cfg.get("batch_timeout_s", 0.25)
        self.arb_parallelism = arb_cfg.get(
            "parallelism", config["system"]["lane_workers"].get("A", 1)
        )
        self.arb_inbox = simpy.Store(self.env)
        self._arb_batcher_started = False

        # --- Instrumentation: centralized counter (single source of truth) ---
        n_nodes = config["system"]["n_nodes"]
        self.counter = InstrumentationCounter(n_nodes)
        self._arb_depth_sample_interval = 0.5  # seconds

        # Backward-compat aliases (delegate to counter)
        self.arb_queue_depth_ts = self.counter.arb_queue_depth_ts
        self.node_validation_counts = self.counter.node_validation_counts
        self.node_arbitration_counts = self.counter.node_arbitration_counts

    # ------------------------------------------------------------------
    # Resource setup
    # ------------------------------------------------------------------
    def _setup_resources(self):
        workers = self.config["system"]["lane_workers"]
        if self.method.startswith("uniform_"):
            total = sum(workers.values())
            label = {
                "uniform_bft": "Uniform_BFT",
                "uniform_dag": "Uniform_DAG",
                "uniform_pow": "Uniform_POW",
            }[self.method]
            self.resources = {label: simpy.Resource(self.env, capacity=total)}
        else:
            self.resources = {
                "DAG": simpy.Resource(self.env, capacity=workers["DAG"]),
                "O":   simpy.Resource(self.env, capacity=workers["O"]),
                "J":   simpy.Resource(self.env, capacity=workers["J"]),
                "A":   simpy.Resource(self.env, capacity=workers["A"]),
            }

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def run(self):
        """Run the simulation and return post-warmup results."""
        # Start the arbitration batcher background process for binding methods
        if self.method in ("binding",) and not self._arb_batcher_started:
            self.env.process(self._arb_batcher())
            self._arb_batcher_started = True
        # Start queue depth sampler
        self.env.process(self._arb_depth_sampler())
        self.env.process(self._workload_generator())
        self.env.run(until=self.config["run"]["duration_s"])
        return self._collect_results()

    # ------------------------------------------------------------------
    # Workload generator (Poisson arrivals)
    # ------------------------------------------------------------------
    def _escalation_prob_at(self, t):
        """Current escalation probability at time t; supports time-varying schedule."""
        schedule = self.config["workload"].get("escalation_schedule")
        if not schedule:
            return self.config["workload"]["escalation_prob"]
        for t_end, p in schedule:
            if t <= t_end:
                return p
        return schedule[-1][1] if schedule else self.config["workload"]["escalation_prob"]

    def _workload_generator(self):
        lam = self.config["workload"]["lambda_tps"]
        class_probs = self.config["workload"]["class_probs"]
        esc_prob = self.config["workload"]["escalation_prob"]
        proto = self.config.get("protocol", {})
        policy_version = proto.get("policy_version", "v1")
        classifier_id = proto.get("classifier_id", "ingress-0")
        epoch = proto.get("epoch", 0)
        use_dual_attestation = self.method in (
            "binding", "binding_no_escalation_dominance", "binding_no_isolation"
        )

        while True:
            inter = float(self.rng.exponential(1.0 / lam))
            yield self.env.timeout(inter)

            self.tx_counter += 1
            tx = Transaction(txid=self.tx_counter)

            if use_dual_attestation:
                # Dual-attestation: client signs intent (no class); ingress classifies
                ts = self.env.now
                tx.tx_intent = make_intent(self.tx_counter, ts)
                attested_class, _reason = classify_deterministic(
                    tx.txid, self.seed, class_probs, policy_version
                )
                tx.classification_attestation = make_attestation(
                    tx.txid, attested_class, policy_version, classifier_id, epoch, tx.tx_intent
                )
                tx.attested_class = attested_class
                tx.cls_original = attested_class
                tx.cls_final = attested_class
            else:
                tx.cls_original = generate_tx_class(self.rng, class_probs)
                tx.cls_final = tx.cls_original

            esc_prob_now = self._escalation_prob_at(self.env.now)
            if should_escalate(self.method) and check_escalation(
                self.rng, tx.cls_original, esc_prob_now
            ):
                tx.escalated = True
                tx.cls_final = "Disputed"

            self.env.process(self._process_tx(tx))

    # ------------------------------------------------------------------
    # Per-transaction processing
    # ------------------------------------------------------------------
    def _process_tx(self, tx):
        tx.submit_t = self.env.now

        # --- Dual-attestation: attestation required for binding methods; reject if missing ---
        if self.method in ("binding", "binding_no_escalation_dominance", "binding_no_isolation"):
            if tx.classification_attestation is None:
                tx.unresolved = True
                tx.rejected = True
                tx.reason = "attestation_required"
                tx.local_commit_t = self.env.now
                tx.commit_t = self.env.now
                self._record_latencies(tx)
                self.results.append(tx)
                return
            # No-downgrade: we use only attested class (already in cls_final / cls_original)

        # --- lane assignment ---
        lane_name, cost_key, path_label = get_lane_assignment(
            self.method, tx.cls_final, self.config
        )

        # Ablation: binding_no_escalation_dominance – escalated tx keeps
        # its *original* lane (skips arbitration).
        if self.method == "binding_no_escalation_dominance" and tx.escalated:
            orig = BINDING_LANE_MAP.get(
                tx.cls_original, ("A", "arbitration_round")
            )
            lane_name, cost_key = orig[0], orig[1]
            path_label = lane_name + "_esc"

        tx.path = path_label
        tx.capture_risk = compute_capture_risk(self.method, lane_name)

        # --- Part C: Route Disputed tx (lane A) through batched arbitration
        #     for binding/proposed method.  Other lanes are unaffected. ---
        if (
            self.method == "binding"
            and lane_name == "A"
            and not (self.method == "binding_no_escalation_dominance" and tx.escalated)
        ):
            # Enqueue for batched arbitration; the _arb_batcher process
            # will handle service, quorum, and checkpoint.
            yield self.arb_inbox.put(tx)
            return

        # --- queue + service (non-batched path for other lanes) ---
        resource = self.resources.get(lane_name)
        if resource is None:
            resource = next(iter(self.resources.values()))

        with resource.request() as req:
            yield req
            tx.start_service_t = self.env.now
            # Assign node for load concentration tracking
            n_nodes = self.config["system"]["n_nodes"]
            tx.node_id = int(self.rng.integers(0, n_nodes))
            self.counter.record_node_assignment(tx.node_id, lane_name)
            svc_s = self._compute_service_time(tx, cost_key)
            yield self.env.timeout(svc_s)
            tx.end_service_t = self.env.now

        # --- Instrument message/byte/crypto via centralized counter ---
        self._instrument_tx(tx, lane_name, cost_key)

        # --- Byzantine quorum ---
        if needs_quorum_check(self.method, lane_name):
            success = self._quorum_check(lane_name)
            if not success:
                tkey = "arbitration" if lane_name == "A" else "committee"
                yield self.env.timeout(self.config["timeouts_s"][tkey])
                tx.unresolved = True
                tx.rejected = True
                tx.reason = "quorum_failed"
                tx.local_commit_t = self.env.now
                tx.commit_t = self.env.now
                self._record_latencies(tx)
                self.results.append(tx)
                return

        # --- Misfinalization check (safety, not liveness) ---
        # After quorum passes on lane A under no-isolation, check for
        # arbitration capture.  Does NOT affect timing.
        self._check_misfinalization(tx, lane_name)

        # --- Part A2: Local finality ---
        # Lane processing + quorum complete → record local commit time.
        tx.local_commit_t = self.env.now

        # --- checkpoint anchor (anchored finality) ---
        cp = self.config["system"]["checkpoint_period_s"]
        remainder = self.env.now % cp
        if remainder > 1e-12:
            yield self.env.timeout(cp - remainder)

        tx.commit_t = self.env.now
        tx.finalized = True
        tx.reason = "misfinalized_capture" if tx.misfinalized else "finalized"
        self._record_latencies(tx)
        self.results.append(tx)

    # ------------------------------------------------------------------
    # Part C: Arbitration batcher for Disputed lane (lane A)
    # ------------------------------------------------------------------
    def _arb_batcher(self):
        """Background process that batches disputed txs for arbitration.

        Collects up to ``arb_batch_size`` txs or waits up to
        ``arb_batch_timeout_s``, then processes the entire batch through
        one shared arbitration round on resource A.

        Each tx in the batch:
          - shares the arbitration service completion time
          - gets its own quorum check (conservative: per-tx quorum)
          - then proceeds to normal checkpoint anchoring

        This reduces Disputed p95/p99 by amortising service time across
        the batch, analogous to the UniformBFT batching model.
        """
        B = self.arb_batch_size
        timeout = self.arb_batch_timeout_s

        while True:
            # Block until the first disputed tx arrives
            first_tx = yield self.arb_inbox.get()
            batch = [first_tx]
            batch_start = self.env.now

            # Fill up to batch_size or until timeout expires
            while len(batch) < B:
                remaining = timeout - (self.env.now - batch_start)
                if remaining <= 0:
                    break
                get_ev = self.arb_inbox.get()
                timeout_ev = self.env.timeout(remaining)
                result = yield get_ev | timeout_ev
                if get_ev in result:
                    batch.append(result[get_ev])
                else:
                    break

            # Process the batch
            self.env.process(self._process_arb_batch(batch))

    def _process_arb_batch(self, batch):
        """Process a batch of disputed txs through one arbitration round."""
        resource = self.resources["A"]
        cost_key = "arbitration_round"

        # All txs enter service together
        with resource.request() as req:
            yield req
            service_start = self.env.now
            for tx in batch:
                tx.start_service_t = service_start

            # One arbitration round for the whole batch (amortised cost)
            # Use first tx for service time computation (all Disputed class)
            svc_s = self._compute_service_time(batch[0], cost_key)
            yield self.env.timeout(svc_s)

            service_end = self.env.now
            for tx in batch:
                tx.end_service_t = service_end

        # --- Byzantine quorum check ---
        # Conservative: per-tx quorum check after batch service.
        # Each tx independently checks whether the arbitration committee
        # achieved quorum, reflecting realistic validator randomness.
        for tx in batch:
            if needs_quorum_check(self.method, "A"):
                success = self._quorum_check("A")
                if not success:
                    yield self.env.timeout(self.config["timeouts_s"]["arbitration"])
                    tx.unresolved = True
                    tx.rejected = True
                    tx.reason = "quorum_failed"
                    tx.local_commit_t = self.env.now
                    tx.commit_t = self.env.now
                    self._record_latencies(tx)
                    self.results.append(tx)
                    continue

            # --- Misfinalization check for batched arbitration ---
            self._check_misfinalization(tx, "A")

            # Part A2: local finality after successful quorum
            tx.local_commit_t = self.env.now

            # --- checkpoint anchor (anchored finality) ---
            cp = self.config["system"]["checkpoint_period_s"]
            remainder = self.env.now % cp
            if remainder > 1e-12:
                yield self.env.timeout(cp - remainder)

            tx.commit_t = self.env.now
            tx.finalized = True
            tx.reason = "misfinalized_capture" if tx.misfinalized else "finalized"
            self._record_latencies(tx)
            self.results.append(tx)

    # ------------------------------------------------------------------
    # Queue depth sampler
    # ------------------------------------------------------------------
    def _arb_depth_sampler(self):
        """Periodically sample arbitration queue depth."""
        while True:
            yield self.env.timeout(self._arb_depth_sample_interval)
            depth = len(self.arb_inbox.items) if hasattr(self.arb_inbox, 'items') else 0
            # Also add resource queue length
            if "A" in self.resources:
                depth += len(self.resources["A"].queue)
            self.counter.record_queue_depth(self.env.now, depth)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _compute_service_time(self, tx, cost_key):
        """Total service time in **seconds**.

        Includes serialization delay = bytes / bandwidth when
        ``network.bandwidth_bps`` is configured and finite.
        """
        costs = self.config["costs_ms"]
        net = self.config["network"]

        cls = tx.cls_final
        sign_ms = costs["crypto_sign"].get(cls, 0.05)
        verify_ms = costs["crypto_verify"].get(cls, 0.03)
        base_ms = costs["lane_base"].get(cost_key, 50)
        delay_ms = truncated_normal(
            self.rng, net["rtt_mean_ms"] / 2.0, net["rtt_jitter_ms"], low=0.0
        )

        # Serialization delay: bytes / bandwidth
        bw_bps = net.get("bandwidth_bps", float('inf'))
        if bw_bps and bw_bps != float('inf') and bw_bps > 0:
            sig_b = sig_bytes_for_class(cls)
            msg_bytes = MSG_HEADER_BYTES + TX_PAYLOAD_BYTES + sig_b
            serialization_ms = (msg_bytes * 8.0 / bw_bps) * 1000.0
        else:
            serialization_ms = 0.0

        # Packet loss: drop model (no retransmit)
        loss_rate = net.get("packet_loss_rate", 0.0)
        if loss_rate > 0 and float(self.rng.random()) < loss_rate:
            # Packet dropped — add timeout penalty
            tkey = "committee" if cost_key != "arbitration_round" else "arbitration"
            return self.config["timeouts_s"].get(tkey, 2.0)

        return (sign_ms + verify_ms + base_ms + delay_ms + serialization_ms) / 1000.0

    def _instrument_tx(self, tx, lane_name, cost_key):
        """Record message/byte/crypto accounting via centralized counter."""
        costs = self.config["costs_ms"]
        cls = tx.cls_final
        sign_ms = costs["crypto_sign"].get(cls, 0.05)
        verify_ms = costs["crypto_verify"].get(cls, 0.03)
        sig_b = sig_bytes_for_class(cls)

        csize = get_committee_size(lane_name, self.config)
        needs_qc = needs_quorum_check(self.method, lane_name)

        # Message count: submit(1) + broadcast(csize) + votes(csize) = 1 + 2*csize
        if needs_qc:
            msgs = 1 + 2 * csize
            signs = 1 + csize  # submitter sign + each voter signs
            verifies = csize + 1  # each voter verifies + leader verifies QC
        else:
            msgs = 1 + 1  # submit + confirm
            signs = 1
            verifies = 1

        # Bytes: each msg = header + payload. Votes include signature.
        bytes_count = msgs * (MSG_HEADER_BYTES + TX_PAYLOAD_BYTES)
        bytes_count += signs * sig_b  # signatures attached

        crypto_time_ms = signs * sign_ms + verifies * verify_ms

        # Record through centralized counter (authoritative)
        self.counter.record_tx(
            tx, lane_name, msgs, bytes_count, signs, verifies, crypto_time_ms
        )

    def _quorum_check(self, lane_name):
        """Run Byzantine quorum check, returning True on success."""
        csize = get_committee_size(lane_name, self.config)
        byz = self.config["adversary"]["byzantine_frac"]
        ok, _, _ = compute_quorum_success(csize, byz, self.rng)
        return ok

    def _check_misfinalization(self, tx, lane_name):
        """Check for capture-based misfinalization on lane A."""
        if lane_name != "A":
            return
        if self.method == "binding_no_isolation":
            overlap = self.config.get("adversary", {}).get(
                "overlap_frac_no_isolation", 0.5
            )
        else:
            overlap = 0.0

        alpha = self.config.get("adversary", {}).get("capture_alpha", 2.0)
        csize = get_committee_size("A", self.config)
        byz = self.config["adversary"]["byzantine_frac"]

        p_capture = capture_success_probability(byz, csize, overlap, alpha)
        if p_capture > 0 and float(self.rng.random()) < p_capture:
            tx.misfinalized = True
            tx.safety_violation = True

    def _record_latencies(self, tx):
        """Record latency decomposition."""
        tx.latency_ms_queue = (tx.start_service_t - tx.submit_t) * 1000.0
        tx.latency_ms_service = (tx.end_service_t - tx.start_service_t) * 1000.0
        tx.latency_ms_checkpoint = (tx.commit_t - tx.end_service_t) * 1000.0
        tx.latency_ms_total = (tx.commit_t - tx.submit_t) * 1000.0
        tx.latency_ms_local = (tx.local_commit_t - tx.submit_t) * 1000.0

    def _collect_results(self):
        warmup = self.config["run"]["warmup_s"]
        post_warmup = [tx for tx in self.results if tx.submit_t >= warmup]
        # Run consistency check
        warnings = self.counter.check_consistency()
        if warnings:
            import sys
            for w in warnings:
                print(f"  ⚠ {w}", file=sys.stderr)
        return post_warmup

    def get_instrumentation(self):
        """Return instrumentation data for post-run analysis.

        Delegates to the centralized InstrumentationCounter.
        """
        return self.counter.summary(self.results)

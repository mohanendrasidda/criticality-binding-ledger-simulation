"""Metrics computation – per-run summaries, cross-seed aggregation, CSV I/O."""

import csv
import json
import os

import numpy as np
from scipy import stats


# ------------------------------------------------------------------
# Per-run metrics
# ------------------------------------------------------------------

def compute_latency_stats(latencies):
    """Return mean / median / p95 / p99 for a list of latency values."""
    if len(latencies) == 0:
        return {"mean": 0.0, "median": 0.0, "p95": 0.0, "p99": 0.0}
    arr = np.asarray(latencies, dtype=float)
    return {
        "mean":   float(np.mean(arr)),
        "median": float(np.median(arr)),
        "p95":    float(np.percentile(arr, 95)),
        "p99":    float(np.percentile(arr, 99)),
    }


def compute_run_metrics(results, config, method, run_id):
    """Compute all summary metrics for one simulation run.

    Parameters
    ----------
    results : list[Transaction]
    config  : dict
    method  : str
    run_id  : str

    Returns
    -------
    dict – JSON-serialisable summary
    """
    warmup = config["run"]["warmup_s"]
    duration = config["run"]["duration_s"]
    window = duration - warmup

    finalized  = [tx for tx in results if tx.finalized]
    unresolved = [tx for tx in results if tx.unresolved]
    escalated  = [tx for tx in results if tx.escalated]

    # Triggered escalation: txs whose *original* class was non-Disputed but
    # were escalated to Disputed.  Must filter by cls_original (not cls_final)
    # because escalated txs have cls_final == "Disputed" after reclassification.
    originally_non_disputed = [tx for tx in results if tx.cls_original != "Disputed"]
    triggered_escalated = [tx for tx in originally_non_disputed if tx.escalated]

    # --- Part B1: Compute both anchored and local latency distributions ---
    # Anchored latency (existing): tx.latency_ms_total
    all_lat_anchored = [tx.latency_ms_total for tx in finalized]
    # Local latency (new): tx.latency_ms_local
    all_lat_local = [tx.latency_ms_local for tx in finalized]

    overall = compute_latency_stats(all_lat_anchored)
    overall_local = compute_latency_stats(all_lat_local)

    # Add local latency keys alongside existing anchored keys
    overall["mean_local"]   = overall_local["mean"]
    overall["median_local"] = overall_local["median"]
    overall["p95_local"]    = overall_local["p95"]
    overall["p99_local"]    = overall_local["p99"]

    overall["throughput_tps"]              = len(finalized) / window if window > 0 else 0
    overall["accepted_tps"]               = len(results) / window if window > 0 else 0
    overall["finalization_rate"]           = len(finalized) / len(results) if results else 0
    overall["unresolved_rate"]             = len(unresolved) / len(results) if results else 0
    overall["triggered_escalation_rate"]   = (
        len(triggered_escalated) / len(originally_non_disputed) if originally_non_disputed else 0
    )
    overall["base_disputed_rate"]          = config["workload"]["class_probs"].get("Disputed", 0.0)
    overall["total_tx"]                    = len(results)
    overall["finalized_tx"]                = len(finalized)
    overall["unresolved_tx"]               = len(unresolved)
    overall["in_flight_end"]              = len(results) - len(finalized) - len(unresolved)

    # Safety: misfinalization via arbitration capture
    misfinalized = [tx for tx in results if tx.misfinalized]
    overall["misfinalized_tx"]             = len(misfinalized)
    overall["misfinalization_rate"]        = (
        len(misfinalized) / len(finalized) if finalized else 0.0
    )
    # Reversal rate: fraction of (locally confirmed then invalidated) — currently
    # modeled as misfinalization (arbitration capture). Future: dispute rollback/remediation.
    locally_confirmed = [tx for tx in results if tx.local_commit_t > 0 and tx.finalized]
    invalidated_after_local = [tx for tx in misfinalized if tx.local_commit_t > 0]
    overall["reversal_rate"] = (
        len(invalidated_after_local) / len(locally_confirmed) if locally_confirmed else 0.0
    )

    by_class = {}
    for cls in ("Continuous", "Sometimes", "Once", "Disputed"):
        cls_all = [tx for tx in results if tx.cls_final == cls]
        cls_fin = [tx for tx in cls_all if tx.finalized]

        # Anchored latency stats (existing)
        cls_lat_anchored = [tx.latency_ms_total for tx in cls_fin]
        s = compute_latency_stats(cls_lat_anchored)

        # Part B1: local latency stats per class
        cls_lat_local = [tx.latency_ms_local for tx in cls_fin]
        s_local = compute_latency_stats(cls_lat_local)
        s["mean_local"]   = s_local["mean"]
        s["median_local"] = s_local["median"]
        s["p95_local"]    = s_local["p95"]
        s["p99_local"]    = s_local["p99"]

        s["count"]                        = len(cls_all)
        s["finalized"]                    = len(cls_fin)
        s["throughput_tps"]               = len(cls_fin) / window if window > 0 else 0
        s["finalization_rate"]            = len(cls_fin) / len(cls_all) if cls_all else 0
        s["unresolved_rate"]              = (
            sum(1 for tx in cls_all if tx.unresolved) / len(cls_all)
            if cls_all else 0
        )
        s["triggered_escalation_rate"]    = (
            sum(1 for tx in cls_all if tx.escalated) / len(cls_all)
            if cls_all else 0
        )
        # Per-class misfinalization (most relevant for Disputed)
        cls_misfin = [tx for tx in cls_fin if tx.misfinalized]
        s["misfinalized_tx"]              = len(cls_misfin)
        s["misfinalization_rate"]          = (
            len(cls_misfin) / len(cls_fin) if cls_fin else 0.0
        )
        by_class[cls] = s

    capture = [tx.capture_risk for tx in results]
    avg_capture = float(np.mean(capture)) if capture else 0.0

    # Committee composition summary (overlap stats) when tier_sizes in config
    committee_composition = {}
    try:
        sys_cfg = config.get("system", {})
        if sys_cfg.get("tier_sizes") and sys_cfg.get("committee_sizes"):
            from committee import CommitteeSelector, committee_composition_summary
            n_nodes = sys_cfg.get("n_nodes", 100)
            selector = CommitteeSelector(
                n_nodes,
                sys_cfg["tier_sizes"],
                sys_cfg["committee_sizes"],
            )
            epoch_seed = config.get("run", {}).get("seed", 0)
            tx_ids = [tx.txid for tx in results]
            committee_composition = committee_composition_summary(selector, epoch_seed, tx_ids)
    except Exception:
        pass

    out = {
        "run_id":      run_id,
        "method":      method,
        "timestamp":   None,
        "config_hash": None,
        "git_hash":    None,
        "notes": {
            "escalation_definition": (
                "triggered escalation excludes intrinsically Disputed workload"
            ),
            "latency_definitions": (
                "anchored (latency_ms_total) = checkpoint-aligned finality; "
                "local (latency_ms_local) = lane processing + quorum only"
            ),
            "misfinalization_definition": (
                "misfinalization_rate = misfinalized_tx / finalized_tx; "
                "driven by capture_success_probability on lane A when "
                "isolation is disabled"
            ),
            "reversal_rate_definition": (
                "reversal_rate = (tx locally confirmed then invalidated) / locally_confirmed; "
                "currently = misfinalization (arbitration capture); future: dispute rollback/remediation"
            ),
        },
        "summary": {
            "overall":      overall,
            "by_class":     by_class,
            "capture_risk": avg_capture,
        },
    }
    if committee_composition:
        out["committee_composition"] = committee_composition
    return out


# ------------------------------------------------------------------
# Sweep aggregation
# ------------------------------------------------------------------

def _ci_95(data):
    """Return (lo, mean, hi) 95 % CI using t-distribution."""
    if len(data) < 2:
        m = float(np.mean(data)) if data else 0.0
        return m, m, m
    n = len(data)
    m = float(np.mean(data))
    se = float(stats.sem(data))
    t_val = float(stats.t.ppf(0.975, n - 1))
    margin = t_val * se
    return m - margin, m, m + margin


def aggregate_sweep_results(all_run_metrics, sweep_param, sweep_values):
    """Aggregate per-seed runs into summary and CI tables.

    Returns
    -------
    (summary_rows, ci_rows)  – lists of dicts
    """
    summary_rows, ci_rows = [], []

    for val in sweep_values:
        matching = [m for m in all_run_metrics if m.get("_sweep_value") == val]
        if not matching:
            continue

        lat_mean = [m["summary"]["overall"]["mean"]                        for m in matching]
        lat_p95  = [m["summary"]["overall"]["p95"]                         for m in matching]
        lat_p99  = [m["summary"]["overall"]["p99"]                         for m in matching]
        tps_vals = [m["summary"]["overall"]["throughput_tps"]               for m in matching]
        fin_vals = [m["summary"]["overall"]["finalization_rate"]            for m in matching]
        unr_vals = [m["summary"]["overall"]["unresolved_rate"]              for m in matching]
        esc_vals = [m["summary"]["overall"]["triggered_escalation_rate"]    for m in matching]
        bdr_vals = [m["summary"]["overall"]["base_disputed_rate"]           for m in matching]
        cap_vals = [m["summary"].get("capture_risk", 0.0)                  for m in matching]
        misfin_vals = [m["summary"]["overall"].get("misfinalization_rate", 0.0) for m in matching]

        # Local latency metrics
        lat_mean_local  = [m["summary"]["overall"].get("mean_local", 0)   for m in matching]
        lat_median_local = [m["summary"]["overall"].get("median_local", 0) for m in matching]
        lat_p95_local   = [m["summary"]["overall"].get("p95_local", 0)    for m in matching]
        lat_p99_local   = [m["summary"]["overall"].get("p99_local", 0)    for m in matching]

        summary_rows.append({
            "sweep_param":                sweep_param,
            "sweep_value":                val,
            "n_seeds":                    len(matching),
            "mean_latency_ms":            float(np.mean(lat_mean)),
            "p95_latency_ms":             float(np.mean(lat_p95)),
            "p99_latency_ms":             float(np.mean(lat_p99)),
            "mean_local_latency_ms":      float(np.mean(lat_mean_local)),
            "median_local_latency_ms":    float(np.mean(lat_median_local)),
            "p95_local_latency_ms":       float(np.mean(lat_p95_local)),
            "p99_local_latency_ms":       float(np.mean(lat_p99_local)),
            "throughput_tps":             float(np.mean(tps_vals)),
            "finalization_rate":          float(np.mean(fin_vals)),
            "unresolved_rate":            float(np.mean(unr_vals)),
            "triggered_escalation_rate":  float(np.mean(esc_vals)),
            "base_disputed_rate":         float(np.mean(bdr_vals)),
            "capture_risk":               float(np.mean(cap_vals)),
            "misfinalization_rate":       float(np.mean(misfin_vals)),
        })

        lo_l, m_l, hi_l = _ci_95(lat_mean)
        lo_p, m_p, hi_p = _ci_95(lat_p95)
        lo_9, m_9, hi_9 = _ci_95(lat_p99)
        lo_t, m_t, hi_t = _ci_95(tps_vals)
        lo_f, m_f, hi_f = _ci_95(fin_vals)
        lo_e, m_e, hi_e = _ci_95(esc_vals)

        # Local latency CIs
        lo_pl, m_pl, hi_pl = _ci_95(lat_p95_local)
        lo_9l, m_9l, hi_9l = _ci_95(lat_p99_local)

        ci_rows.append({
            "sweep_param":                        sweep_param,
            "sweep_value":                        val,
            "n_seeds":                            len(matching),
            "mean_latency_ms_low":                lo_l,
            "mean_latency_ms_mean":               m_l,
            "mean_latency_ms_high":               hi_l,
            "p95_latency_ms_low":                 lo_p,
            "p95_latency_ms_mean":                m_p,
            "p95_latency_ms_high":                hi_p,
            "p99_latency_ms_low":                 lo_9,
            "p99_latency_ms_mean":                m_9,
            "p99_latency_ms_high":                hi_9,
            "p95_local_latency_ms_low":           lo_pl,
            "p95_local_latency_ms_mean":          m_pl,
            "p95_local_latency_ms_high":          hi_pl,
            "p99_local_latency_ms_low":           lo_9l,
            "p99_local_latency_ms_mean":          m_9l,
            "p99_local_latency_ms_high":          hi_9l,
            "throughput_tps_low":                 lo_t,
            "throughput_tps_mean":                m_t,
            "throughput_tps_high":                hi_t,
            "finalization_rate_low":              lo_f,
            "finalization_rate_mean":             m_f,
            "finalization_rate_high":             hi_f,
            "triggered_escalation_rate_low":      lo_e,
            "triggered_escalation_rate_mean":     m_e,
            "triggered_escalation_rate_high":     hi_e,
        })

    return summary_rows, ci_rows


def aggregate_sweep_by_class(all_run_metrics, sweep_param, sweep_values):
    """Aggregate per-seed runs into a per-class summary table.

    Returns
    -------
    list[dict] – one row per (sweep_value, class), with mean and CI95
    """
    classes = ("Continuous", "Sometimes", "Once", "Disputed")
    rows = []

    for val in sweep_values:
        matching = [m for m in all_run_metrics if m.get("_sweep_value") == val]
        if not matching:
            continue

        method = matching[0].get("method", "")
        # overall metrics (repeated per class row for convenience)
        ov_tps = [m["summary"]["overall"]["throughput_tps"]             for m in matching]
        ov_fin = [m["summary"]["overall"]["finalization_rate"]          for m in matching]
        ov_esc = [m["summary"]["overall"]["triggered_escalation_rate"]  for m in matching]

        for cls in classes:
            cls_mean = [m["summary"]["by_class"][cls]["mean"] for m in matching]
            cls_p95  = [m["summary"]["by_class"][cls]["p95"]  for m in matching]
            cls_p99  = [m["summary"]["by_class"][cls]["p99"]  for m in matching]

            # Part B1: local latency per class
            cls_p95_local = [m["summary"]["by_class"][cls].get("p95_local", 0) for m in matching]
            cls_p99_local = [m["summary"]["by_class"][cls].get("p99_local", 0) for m in matching]
            cls_mean_local = [m["summary"]["by_class"][cls].get("mean_local", 0) for m in matching]

            lo_m, m_m, hi_m = _ci_95(cls_mean)
            lo_p, m_p, hi_p = _ci_95(cls_p95)
            lo_9, m_9, hi_9 = _ci_95(cls_p99)

            rows.append({
                "method":                         method,
                "sweep_param":                    sweep_param,
                "sweep_value":                    val,
                "class":                          cls,
                "mean_latency_ms":                float(np.mean(cls_mean)),
                "mean_latency_ms_mean":           m_m,
                "mean_latency_ms_ci95":           hi_m - m_m,
                "p95_latency_ms":                 float(np.mean(cls_p95)),
                "p95_latency_ms_mean":            m_p,
                "p95_latency_ms_ci95":            hi_p - m_p,
                "p99_latency_ms":                 float(np.mean(cls_p99)),
                "p99_latency_ms_mean":            m_9,
                "p99_latency_ms_ci95":            hi_9 - m_9,
                # Local latency fields for Disputed tail analysis
                "mean_local_latency_ms":          float(np.mean(cls_mean_local)),
                "p95_local_latency_ms":           float(np.mean(cls_p95_local)),
                "p99_local_latency_ms":           float(np.mean(cls_p99_local)),
                "throughput_tps":                 float(np.mean(ov_tps)),
                "finalization_rate":              float(np.mean(ov_fin)),
                "triggered_escalation_rate":      float(np.mean(ov_esc)),
            })

    return rows


# ------------------------------------------------------------------
# CSV helpers
# ------------------------------------------------------------------

# Part B2: Include local_commit_t and latency_ms_local in TX CSV output
_TX_FIELDS = [
    "txid", "cls_original", "cls_final", "escalated",
    "submit_t", "start_service_t", "end_service_t", "commit_t",
    "local_commit_t",
    "latency_ms_total", "latency_ms_queue", "latency_ms_service",
    "latency_ms_checkpoint", "latency_ms_local",
    "path", "finalized", "unresolved",
    "rejected", "reason",
    "misfinalized", "safety_violation",
    "msg_count", "bytes_total", "sign_count", "verify_count",
    "crypto_time_ms", "node_id",
]


def save_tx_results_csv(results, filepath):
    """Write per-transaction results to CSV."""
    with open(filepath, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=_TX_FIELDS)
        w.writeheader()
        for tx in results:
            w.writerow({
                "txid":                tx.txid,
                "cls_original":        tx.cls_original,
                "cls_final":           tx.cls_final,
                "escalated":           tx.escalated,
                "submit_t":            f"{tx.submit_t:.6f}",
                "start_service_t":     f"{tx.start_service_t:.6f}",
                "end_service_t":       f"{tx.end_service_t:.6f}",
                "commit_t":            f"{tx.commit_t:.6f}",
                "local_commit_t":      f"{tx.local_commit_t:.6f}",
                "latency_ms_total":    f"{tx.latency_ms_total:.4f}",
                "latency_ms_queue":    f"{tx.latency_ms_queue:.4f}",
                "latency_ms_service":  f"{tx.latency_ms_service:.4f}",
                "latency_ms_checkpoint": f"{tx.latency_ms_checkpoint:.4f}",
                "latency_ms_local":    f"{tx.latency_ms_local:.4f}",
                "path":                tx.path,
                "finalized":           tx.finalized,
                "unresolved":          tx.unresolved,
                "rejected":            tx.rejected,
                "reason":              tx.reason,
                "misfinalized":        tx.misfinalized,
                "safety_violation":    tx.safety_violation,
                "msg_count":           tx.msg_count,
                "bytes_total":         tx.bytes_total,
                "sign_count":          tx.sign_count,
                "verify_count":        tx.verify_count,
                "crypto_time_ms":      f"{tx.crypto_time_ms:.4f}",
                "node_id":             tx.node_id,
            })


def save_summary_csv(rows, filepath):
    """Write a list of dicts as a CSV table."""
    if not rows:
        return
    with open(filepath, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

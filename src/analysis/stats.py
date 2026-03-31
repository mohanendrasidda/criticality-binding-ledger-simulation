"""Bootstrap 95% confidence interval utilities.

Provides percentile-bootstrap CI for rates, throughputs, and latency
percentiles (P50/P95/P99).  Used by the multi-seed runner and all
experiment sweep scripts.
"""

import numpy as np


def bootstrap_ci(data, stat_fn=np.median, n_boot=10_000, ci=0.95, rng=None):
    """Compute bootstrap percentile CI for *stat_fn* over *data*.

    Parameters
    ----------
    data : array-like
        1-D array of per-seed metric values.
    stat_fn : callable
        Statistic to compute (e.g. np.median, np.mean).
    n_boot : int
        Number of bootstrap resamples.
    ci : float
        Confidence level (default 0.95).
    rng : numpy Generator or None

    Returns
    -------
    dict with keys: median, ci_low, ci_high
    """
    if rng is None:
        rng = np.random.default_rng(42)
    arr = np.asarray(data, dtype=float)
    if len(arr) == 0:
        return {"median": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    if len(arr) == 1:
        v = float(stat_fn(arr))
        return {"median": v, "ci_low": v, "ci_high": v}

    boot_stats = np.empty(n_boot)
    n = len(arr)
    for i in range(n_boot):
        sample = rng.choice(arr, size=n, replace=True)
        boot_stats[i] = stat_fn(sample)

    alpha = (1 - ci) / 2
    lo = float(np.percentile(boot_stats, 100 * alpha))
    hi = float(np.percentile(boot_stats, 100 * (1 - alpha)))
    med = float(stat_fn(arr))
    return {"median": med, "ci_low": lo, "ci_high": hi}


def bootstrap_percentile_ci(per_seed_arrays, percentile, n_boot=10_000,
                            ci=0.95, rng=None):
    """Bootstrap CI for a specific percentile across seeds.

    Parameters
    ----------
    per_seed_arrays : list of array-like
        Each element is the raw latency array from one seed.
    percentile : float
        The percentile to compute (e.g. 50, 95, 99).

    Returns
    -------
    dict with keys: median, ci_low, ci_high
    """
    per_seed_vals = [float(np.percentile(a, percentile))
                     for a in per_seed_arrays if len(a) > 0]
    return bootstrap_ci(per_seed_vals, stat_fn=np.median,
                        n_boot=n_boot, ci=ci, rng=rng)


def aggregate_with_ci(per_seed_values, n_boot=10_000, ci=0.95, rng=None):
    """Convenience: compute median + bootstrap CI for a list of scalars.

    Returns
    -------
    dict with keys: median, ci_low, ci_high
    """
    return bootstrap_ci(per_seed_values, stat_fn=np.median,
                        n_boot=n_boot, ci=ci, rng=rng)


def aggregate_multi_seed_metrics(all_run_metrics, n_boot=10_000, rng=None):
    """Aggregate a list of per-seed run metric dicts into summary + CI.

    Parameters
    ----------
    all_run_metrics : list[dict]
        Each dict is the output of compute_run_metrics for one seed.

    Returns
    -------
    dict with overall summary + CI for key metrics
    """
    if rng is None:
        rng = np.random.default_rng(42)

    keys = [
        "throughput_tps", "finalization_rate", "mean", "median", "p95", "p99",
        "mean_local", "p95_local", "p99_local", "unresolved_rate",
        "misfinalization_rate", "reversal_rate",
    ]
    result = {}
    for k in keys:
        vals = [m["summary"]["overall"].get(k, 0.0) for m in all_run_metrics]
        ci_info = bootstrap_ci(vals, stat_fn=np.median, n_boot=n_boot, rng=rng)
        result[k] = ci_info

    # By-class aggregation
    classes = ("Continuous", "Sometimes", "Once", "Disputed")
    by_class = {}
    for cls in classes:
        cls_result = {}
        for k in ["mean", "median", "p95", "p99", "p95_local", "p99_local",
                   "throughput_tps", "finalization_rate"]:
            vals = [m["summary"]["by_class"].get(cls, {}).get(k, 0.0)
                    for m in all_run_metrics]
            cls_result[k] = bootstrap_ci(vals, stat_fn=np.median,
                                         n_boot=n_boot, rng=rng)
        by_class[cls] = cls_result
    result["by_class"] = by_class

    return result

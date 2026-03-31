"""Matplotlib plotting functions (no seaborn).

All figures are saved as both PNG (300 dpi) and vector PDF to the
specified output directory, using IEEE-friendly styling.
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np               # noqa: E402

# ------------------------------------------------------------------
# IEEE-friendly style
# ------------------------------------------------------------------
plt.rcParams.update({
    "figure.facecolor":  "white",
    "axes.grid":         True,
    "grid.alpha":        0.15,
    "grid.linewidth":    0.5,
    "grid.linestyle":    "--",
    "font.size":         11,
    "axes.titlesize":    14,
    "axes.labelsize":    12,
    "xtick.labelsize":   11,
    "ytick.labelsize":   11,
    "legend.fontsize":   10,
    "lines.linewidth":   1.8,
    "lines.markersize":  6,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "figure.dpi":        150,
    "savefig.dpi":       300,
})

_COLORS = {
    "blue":        "#2196F3",
    "orange":      "#FF9800",
    "red":         "#F44336",
    "green":       "#4CAF50",
    "purple":      "#9C27B0",
    "pink":        "#E91E63",
    "deep_orange": "#FF5722",
}


# ------------------------------------------------------------------
# Sweep-param → human label mapping
# ------------------------------------------------------------------

_PARAM_LABELS = {
    "workload.lambda_tps":           "Arrival Rate λ (TPS)",
    "workload.escalation_prob":      "Escalation Probability",
    "adversary.byzantine_frac":      "Byzantine Fraction (b)",
    "system.checkpoint_period_s":    "Checkpoint Period (s)",
}


def _xlabel_for(sweep_param: str) -> str:
    """Return human-readable x-axis label for a sweep parameter."""
    return _PARAM_LABELS.get(sweep_param, sweep_param)


def _title_for(metric_label: str, sweep_param: str) -> str:
    """Return a title like '<Metric> vs <Parameter Label>'."""
    param_short = _xlabel_for(sweep_param).split("(")[0].strip()
    return f"{metric_label} vs {param_short}"


# ------------------------------------------------------------------
# Save helper – always emit PNG + PDF
# ------------------------------------------------------------------

def _savefig(fig, out_dir, basename):
    """Save *fig* as both PNG and PDF under *out_dir/basename*."""
    fig.tight_layout()
    png_path = os.path.join(out_dir, f"{basename}.png")
    pdf_path = os.path.join(out_dir, f"{basename}.pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------
# Single-run plot
# ------------------------------------------------------------------

def plot_latency_by_class(run_metrics, out_dir):
    """Grouped bar chart of mean / P95 / P99 latency per tx class."""
    classes = ["Continuous", "Sometimes", "Once", "Disputed"]
    by_cls = run_metrics["summary"]["by_class"]

    means = [by_cls[c]["mean"] for c in classes]
    p95s  = [by_cls[c]["p95"]  for c in classes]
    p99s  = [by_cls[c]["p99"]  for c in classes]

    x = np.arange(len(classes))
    w = 0.25

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - w, means, w, label="Mean",  color=_COLORS["blue"])
    ax.bar(x,     p95s,  w, label="P95",   color=_COLORS["orange"])
    ax.bar(x + w, p99s,  w, label="P99",   color=_COLORS["red"])

    ax.set_xlabel("Transaction Class")
    ax.set_ylabel("Latency (ms)")
    ax.set_title(f"Latency by Transaction Class — {run_metrics['method']}")
    ax.set_xticks(x)
    ax.set_xticklabels(classes)
    ax.legend()

    _savefig(fig, out_dir, "latency_by_class")


# ------------------------------------------------------------------
# Generic sweep plots (param-aware titles)
# ------------------------------------------------------------------

def plot_p95_latency(sweep_rows, out_dir, sweep_param="workload.lambda_tps"):
    """P95 latency vs sweep parameter."""
    xs = [r["sweep_value"]    for r in sweep_rows]
    ys = [r["p95_latency_ms"] for r in sweep_rows]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(xs, ys, "o-", color=_COLORS["pink"], lw=2, ms=6)
    ax.set_xlabel(_xlabel_for(sweep_param))
    ax.set_ylabel("P95 Latency (ms)")
    ax.set_title(_title_for("P95 Latency", sweep_param))

    _savefig(fig, out_dir, "p95_latency_vs_param")


def plot_p99_latency(sweep_rows, out_dir, sweep_param="workload.lambda_tps"):
    """P99 latency vs sweep parameter."""
    xs = [r["sweep_value"]    for r in sweep_rows]
    ys = [r["p99_latency_ms"] for r in sweep_rows]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(xs, ys, "^-", color=_COLORS["red"], lw=2, ms=6)
    ax.set_xlabel(_xlabel_for(sweep_param))
    ax.set_ylabel("P99 Latency (ms)")
    ax.set_title(_title_for("P99 Latency", sweep_param))

    _savefig(fig, out_dir, "p99_latency_vs_param")


def plot_throughput(sweep_rows, out_dir, sweep_param="workload.lambda_tps"):
    """Throughput vs sweep parameter."""
    xs  = [r["sweep_value"]   for r in sweep_rows]
    tps = [r["throughput_tps"] for r in sweep_rows]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(xs, tps, "s-", color=_COLORS["green"], lw=2, ms=6)
    # Show ideal line only for lambda sweeps
    if "lambda" in sweep_param:
        ax.plot(xs, xs, "--", color="gray", alpha=0.5, label="Ideal (λ)")
        ax.legend()
    ax.set_xlabel(_xlabel_for(sweep_param))
    ax.set_ylabel("Throughput (TPS)")
    ax.set_title(_title_for("Throughput", sweep_param))

    _savefig(fig, out_dir, "throughput_vs_param")


def plot_mean_latency(sweep_rows, out_dir, sweep_param="workload.escalation_prob"):
    """Mean latency vs sweep parameter."""
    xs = [r["sweep_value"]     for r in sweep_rows]
    ys = [r["mean_latency_ms"] for r in sweep_rows]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(xs, ys, "D-", color=_COLORS["purple"], lw=2, ms=6)
    ax.set_xlabel(_xlabel_for(sweep_param))
    ax.set_ylabel("Mean Latency (ms)")
    ax.set_title(_title_for("Mean Latency", sweep_param))

    _savefig(fig, out_dir, "mean_latency_vs_param")


def plot_finalization(sweep_rows, out_dir, sweep_param="adversary.byzantine_frac"):
    """Finalization rate vs sweep parameter."""
    xs = [r["sweep_value"]      for r in sweep_rows]
    ys = [r["finalization_rate"] for r in sweep_rows]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(xs, ys, "^-", color=_COLORS["deep_orange"], lw=2, ms=6)
    ax.set_xlabel(_xlabel_for(sweep_param))
    ax.set_ylabel("Finalization Rate")
    ax.set_title(_title_for("Finalization Rate", sweep_param))
    ax.set_ylim(-0.05, 1.05)

    _savefig(fig, out_dir, "finalization_vs_param")


# ------------------------------------------------------------------
# Baseline comparison plot
# ------------------------------------------------------------------

_SYSTEM_LABELS = {
    "proposed":     "Proposed\n(Criticality-Binding)",
    "uniform_bft":  "Uniform BFT\n(HotStuff-style)",
    "dag_only":     "DAG-Only\n(k-confirm gossip)",
}

_SYSTEM_COLORS_P95 = {
    "proposed":    "#2196F3",
    "uniform_bft": "#FF9800",
    "dag_only":    "#4CAF50",
}

_SYSTEM_COLORS_P99 = {
    "proposed":    "#1565C0",
    "uniform_bft": "#E65100",
    "dag_only":    "#2E7D32",
}


def generate_baseline_comparison_plot(comparison_rows, out_dir):
    """Generate a grouped bar chart of P95 and P99 global latency
    per system (proposed, uniform_bft, dag_only).

    Parameters
    ----------
    comparison_rows : list[dict]
        Each dict must contain 'system', 'p95_latency_global_ms',
        'p99_latency_global_ms'.
    out_dir : str
        Directory to save the figure.
    """
    systems = [r["system"] for r in comparison_rows]
    p95s = [r["p95_latency_global_ms"] for r in comparison_rows]
    p99s = [r["p99_latency_global_ms"] for r in comparison_rows]
    labels = [_SYSTEM_LABELS.get(s, s) for s in systems]

    x = np.arange(len(systems))
    w = 0.32

    fig, ax = plt.subplots(figsize=(10, 6))

    bars_p95 = ax.bar(
        x - w / 2, p95s, w, label="P95 Latency",
        color=[_SYSTEM_COLORS_P95.get(s, _COLORS["blue"]) for s in systems],
        edgecolor="white", linewidth=0.8,
    )
    bars_p99 = ax.bar(
        x + w / 2, p99s, w, label="P99 Latency",
        color=[_SYSTEM_COLORS_P99.get(s, _COLORS["red"]) for s in systems],
        edgecolor="white", linewidth=0.8,
    )

    # Value labels on bars
    for bar in bars_p95:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0, h + 0.5,
            f"{h:.1f}", ha="center", va="bottom", fontsize=9,
        )
    for bar in bars_p99:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0, h + 0.5,
            f"{h:.1f}", ha="center", va="bottom", fontsize=9,
        )

    ax.set_xlabel("System")
    ax.set_ylabel("Latency (ms)")
    ax.set_title("Baseline Comparison — P95 and P99 Global Latency")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()

    _savefig(fig, out_dir, "baseline_comparison_latency")


# ------------------------------------------------------------------
# Part D2: Disputed tail latency vs escalation probability
# ------------------------------------------------------------------

def plot_disputed_tail_vs_escalation(summary_by_class_rows, figures_dir):
    """Plot Disputed P95 (anchored AND local) vs escalation probability.

    Parameters
    ----------
    summary_by_class_rows : list[dict]
        Output of aggregate_sweep_by_class.  Each row has keys:
        ``sweep_value``, ``class``, ``p95_latency_ms``, ``p95_local_latency_ms``.
    figures_dir : str
        Directory to save the figure.
    """
    # Filter to Disputed class only
    disputed = [r for r in summary_by_class_rows if r["class"] == "Disputed"]
    if not disputed:
        return

    xs = [r["sweep_value"] for r in disputed]
    p95_anchored = [r["p95_latency_ms"] for r in disputed]
    p95_local = [r.get("p95_local_latency_ms", 0.0) for r in disputed]

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(xs, p95_anchored, "o-", color=_COLORS["red"], lw=2.2, ms=7,
            label="Disputed P95 (Anchored)")
    ax.plot(xs, p95_local, "s--", color=_COLORS["blue"], lw=2.2, ms=7,
            label="Disputed P95 (Local)")

    # Fill between to highlight checkpoint overhead
    ax.fill_between(xs, p95_local, p95_anchored, alpha=0.12,
                     color=_COLORS["purple"], label="Checkpoint Overhead")

    ax.set_xlabel(_xlabel_for("workload.escalation_prob"))
    ax.set_ylabel("P95 Latency (ms)")
    ax.set_title("Disputed P95 Tail Latency vs Escalation Probability")
    ax.legend(framealpha=0.9)

    _savefig(fig, figures_dir, "disputed_tail_vs_escalation")


# ------------------------------------------------------------------
# Checkpoint period tradeoff plots
# ------------------------------------------------------------------

def plot_checkpoint_tradeoff(summary_rows, figures_dir):
    """Plot anchored P95 vs local P95 as a function of checkpoint period.

    Parameters
    ----------
    summary_rows : list[dict]
        Output of aggregate_sweep_results.  Must contain keys:
        ``sweep_value``, ``p95_latency_ms``, ``p95_local_latency_ms``.
    figures_dir : str
        Directory to save the figure.
    """
    xs = [r["sweep_value"] for r in summary_rows]
    p95_anchored = [r["p95_latency_ms"] for r in summary_rows]
    p95_local = [r.get("p95_local_latency_ms", 0.0) for r in summary_rows]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(xs, p95_anchored, "o-", label="Anchored P95")
    ax.plot(xs, p95_local, "s--", label="Local P95")
    ax.set_xlabel("Checkpoint Period (s)")
    ax.set_ylabel("P95 Latency (ms)")
    ax.set_title("P95 Latency: Anchored vs Local")
    ax.legend()

    _savefig(fig, figures_dir, "checkpoint_sweep_p95_tradeoff")


def plot_checkpoint_tradeoff_p99(summary_rows, figures_dir):
    """Plot anchored P99 vs local P99 as a function of checkpoint period.

    Parameters
    ----------
    summary_rows : list[dict]
        Output of aggregate_sweep_results.  Must contain keys:
        ``sweep_value``, ``p99_latency_ms``, ``p99_local_latency_ms``.
    figures_dir : str
        Directory to save the figure.
    """
    xs = [r["sweep_value"] for r in summary_rows]
    p99_anchored = [r["p99_latency_ms"] for r in summary_rows]
    p99_local = [r.get("p99_local_latency_ms", 0.0) for r in summary_rows]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(xs, p99_anchored, "o-", label="Anchored P99")
    ax.plot(xs, p99_local, "s--", label="Local P99")
    ax.set_xlabel("Checkpoint Period (s)")
    ax.set_ylabel("P99 Latency (ms)")
    ax.set_title("P99 Latency: Anchored vs Local")
    ax.legend()

    _savefig(fig, figures_dir, "checkpoint_sweep_p99_tradeoff")


# ------------------------------------------------------------------
# Byzantine fraction robustness comparison plots
# ------------------------------------------------------------------

def plot_byzantine_finalization(summary_binding, summary_noiso, figures_dir):
    """Finalization rate vs byzantine_frac for binding vs no-isolation.

    Parameters
    ----------
    summary_binding : list[dict]
        Sweep summary rows for the binding (proposed) method.
    summary_noiso : list[dict]
        Sweep summary rows for the binding_no_isolation method.
    figures_dir : str
    """
    xs_b = [r["sweep_value"] for r in summary_binding]
    ys_b = [r["finalization_rate"] for r in summary_binding]
    xs_n = [r["sweep_value"] for r in summary_noiso]
    ys_n = [r["finalization_rate"] for r in summary_noiso]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(xs_b, ys_b, "o-", label="Binding (isolation ON)")
    ax.plot(xs_n, ys_n, "s--", label="No-Isolation (isolation OFF)")
    ax.set_xlabel("Byzantine Fraction")
    ax.set_ylabel("Finalization Rate")
    ax.set_title("Finalization Rate vs Byzantine Fraction")
    ax.set_ylim(-0.05, 1.05)
    ax.legend()

    _savefig(fig, figures_dir, "byzantine_sweep_finalization")


def plot_byzantine_unresolved(summary_binding, summary_noiso, figures_dir):
    """Unresolved rate vs byzantine_frac for binding vs no-isolation.

    Parameters
    ----------
    summary_binding : list[dict]
    summary_noiso : list[dict]
    figures_dir : str
    """
    xs_b = [r["sweep_value"] for r in summary_binding]
    ys_b = [r["unresolved_rate"] for r in summary_binding]
    xs_n = [r["sweep_value"] for r in summary_noiso]
    ys_n = [r["unresolved_rate"] for r in summary_noiso]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(xs_b, ys_b, "o-", label="Binding (isolation ON)")
    ax.plot(xs_n, ys_n, "s--", label="No-Isolation (isolation OFF)")
    ax.set_xlabel("Byzantine Fraction")
    ax.set_ylabel("Unresolved Rate")
    ax.set_title("Unresolved Rate vs Byzantine Fraction")
    ax.legend()

    _savefig(fig, figures_dir, "byzantine_sweep_unresolved")


def plot_byzantine_capture_risk(summary_binding, summary_noiso, figures_dir):
    """Capture risk vs byzantine_frac for binding vs no-isolation.

    Parameters
    ----------
    summary_binding : list[dict]
    summary_noiso : list[dict]
    figures_dir : str
    """
    xs_b = [r["sweep_value"] for r in summary_binding]
    ys_b = [r.get("capture_risk", 0.0) for r in summary_binding]
    xs_n = [r["sweep_value"] for r in summary_noiso]
    ys_n = [r.get("capture_risk", 0.0) for r in summary_noiso]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(xs_b, ys_b, "o-", label="Binding (isolation ON)")
    ax.plot(xs_n, ys_n, "s--", label="No-Isolation (isolation OFF)")
    ax.set_xlabel("Byzantine Fraction")
    ax.set_ylabel("Capture Risk")
    ax.set_title("Capture Risk vs Byzantine Fraction")
    ax.legend()

    _savefig(fig, figures_dir, "byzantine_sweep_capture_risk")


def plot_byzantine_misfinalization(summary_binding, summary_noiso, figures_dir):
    """Misfinalization rate vs byzantine_frac for binding vs no-isolation.

    Parameters
    ----------
    summary_binding : list[dict]
    summary_noiso : list[dict]
    figures_dir : str
    """
    xs_b = [r["sweep_value"] for r in summary_binding]
    ys_b = [r.get("misfinalization_rate", 0.0) for r in summary_binding]
    xs_n = [r["sweep_value"] for r in summary_noiso]
    ys_n = [r.get("misfinalization_rate", 0.0) for r in summary_noiso]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(xs_b, ys_b, "o-", label="Binding (isolation ON)")
    ax.plot(xs_n, ys_n, "s--", label="No-Isolation (isolation OFF)")
    ax.set_xlabel("Byzantine Fraction")
    ax.set_ylabel("Misfinalization Rate")
    ax.set_title("Misfinalization Rate vs Byzantine Fraction")
    ax.legend()

    _savefig(fig, figures_dir, "byzantine_sweep_misfinalization")


# ------------------------------------------------------------------
# Legacy wrappers (keep old API working, delegate to new functions)
# ------------------------------------------------------------------

def plot_p95_latency_vs_lambda(sweep_rows, out_dir, sweep_param="workload.lambda_tps"):
    return plot_p95_latency(sweep_rows, out_dir, sweep_param)

def plot_throughput_vs_lambda(sweep_rows, out_dir, sweep_param="workload.lambda_tps"):
    return plot_throughput(sweep_rows, out_dir, sweep_param)

def plot_latency_vs_escalation(sweep_rows, out_dir, sweep_param="workload.escalation_prob"):
    return plot_mean_latency(sweep_rows, out_dir, sweep_param)

def plot_finalization_vs_byzantine(sweep_rows, out_dir, sweep_param="adversary.byzantine_frac"):
    return plot_finalization(sweep_rows, out_dir, sweep_param)

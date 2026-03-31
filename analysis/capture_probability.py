"""
Analytic committee capture probability: P(captured | alpha, N, m) via hypergeometric.

A committee of size m is drawn from N nodes; K = floor(alpha * N) are Byzantine.
Captured iff Byzantine count in committee >= ceil(m/3) (BFT threshold).
Generates:
  - capture_probability_vs_alpha.pdf/png: P(captured) vs alpha for several m.
  - two_phase_capture_vs_alpha.pdf/png: P(both validator and arbitrator committees
    captured) with bounded overlap between committees.
"""

import os
import sys
import csv
import numpy as np
from scipy.stats import hypergeom

# Add repo root and src
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

OUT_DIR = os.path.join(REPO_ROOT, "results_for_paper")
os.makedirs(OUT_DIR, exist_ok=True)


def p_captured_hypergeom(N: int, K: int, m: int) -> float:
    """P(committee captured): committee of m from N, K Byzantine. Captured if >= ceil(m/3) Byzantine."""
    if K >= N or m > N or K < 0 or m <= 0:
        return 0.0 if m <= 0 else (1.0 if K >= N else 0.0)
    f = (m + 2) // 3  # min Byzantine for capture (BFT threshold)
    # P(X >= f) where X ~ Hypergeom(N, K, m)
    return float(1.0 - hypergeom.cdf(f - 1, N, K, m))


def run_capture_vs_alpha(N: int = 100, committee_sizes: list = None, alphas: np.ndarray = None):
    if committee_sizes is None:
        committee_sizes = [7, 13, 21, 31]
    if alphas is None:
        alphas = np.linspace(0.05, 0.45, 50)
    rows = []
    for m in committee_sizes:
        for alpha in alphas:
            K = int(round(alpha * N))
            K = min(K, N)
            p = p_captured_hypergeom(N, K, m)
            rows.append({"N": N, "m": m, "alpha": alpha, "K": K, "p_captured": p})
    return rows


def run_two_phase_capture(N: int = 100, m_v: int = 21, m_a: int = 31,
                          overlap_max: int = 5, alphas: np.ndarray = None):
    """Approximate P(both V and A captured) with overlap constraint |V∩A| <= overlap_max.
    Simplified: assume V and A are independent random samples of sizes m_v, m_a;
    then P(both captured) ≈ P(V captured) * P(A captured) when overlap is small.
    With overlap, correlation increases; we use the product as upper-bound proxy.
    """
    if alphas is None:
        alphas = np.linspace(0.05, 0.45, 50)
    rows = []
    for alpha in alphas:
        K = min(int(round(alpha * N)), N)
        p_v = p_captured_hypergeom(N, K, m_v)
        p_a = p_captured_hypergeom(N, K, m_a)
        p_both_independent = p_v * p_a
        rows.append({
            "alpha": alpha, "K": K,
            "p_V_captured": p_v, "p_A_captured": p_a,
            "p_both_approx": p_both_independent,
            "m_v": m_v, "m_a": m_a, "overlap_max": overlap_max,
        })
    return rows


def plot_capture_vs_alpha(rows, out_dir: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "figure.dpi": 150})
    fig, ax = plt.subplots(figsize=(6, 4))
    for m in sorted(set(r["m"] for r in rows)):
        sub = [r for r in rows if r["m"] == m]
        ax.plot([r["alpha"] for r in sub], [r["p_captured"] for r in sub],
                "o-", label=f"m={m}", markersize=3)
    ax.set_xlabel(r"Byzantine fraction $\alpha$")
    ax.set_ylabel("P(committee captured)")
    ax.set_title("Committee capture probability (hypergeometric, N=100)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        path = os.path.join(out_dir, f"capture_probability_vs_alpha.{ext}")
        fig.savefig(path, dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


def plot_two_phase(rows, out_dir: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "figure.dpi": 150})
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([r["alpha"] for r in rows], [r["p_V_captured"] for r in rows],
            "s-", label="P(V captured)", markersize=3)
    ax.plot([r["alpha"] for r in rows], [r["p_A_captured"] for r in rows],
            "^-", label="P(A captured)", markersize=3)
    ax.plot([r["alpha"] for r in rows], [r["p_both_approx"] for r in rows],
            "o-", label="P(both) approx", markersize=3)
    ax.set_xlabel(r"Byzantine fraction $\alpha$")
    ax.set_ylabel("Probability")
    ax.set_title("Two-phase capture (validator + arbitrator committees)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        path = os.path.join(out_dir, f"two_phase_capture_vs_alpha.{ext}")
        fig.savefig(path, dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


def main():
    N = 100
    rows1 = run_capture_vs_alpha(N=N)
    rows2 = run_two_phase_capture(N=N, m_v=21, m_a=31)
    out = OUT_DIR
    with open(os.path.join(out, "capture_probability_vs_alpha.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["N", "m", "alpha", "K", "p_captured"])
        w.writeheader()
        w.writerows(rows1)
    with open(os.path.join(out, "two_phase_capture_vs_alpha.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["alpha", "K", "p_V_captured", "p_A_captured",
                                          "p_both_approx", "m_v", "m_a", "overlap_max"])
        w.writeheader()
        w.writerows(rows2)
    plot_capture_vs_alpha(rows1, out)
    plot_two_phase(rows2, out)
    print(f"Capture probability plots and CSVs written to {out}")


if __name__ == "__main__":
    main()

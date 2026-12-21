# -*- coding: utf-8 -*-
"""Compute exact BNC 1.2 stats + 5-baseline Holm-Bonferroni t-tests & regenerate new_sub/fig5.png."""
from __future__ import annotations

import csv
import sys
import time
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import eigh
from scipy.stats import ttest_rel

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from communitybalance.energy import energy
from communitybalance.generator import generate
from communitybalance.plot_style import ALGO_COLORS, ALGO_LINESTYLES, ALGO_MARKERS, apply_style

TRAJ_CSV = ROOT / "results/exp1/a2/diagnostics/size_128_five_one_sweep/a2_mean_trajectory.csv"
TRIALS_CSV = ROOT / "results/exp1/a2/diagnostics/size_128_five_one_sweep/a2_trials.csv"
OUT_FIG5 = ROOT / "outputs/fig5.png"
OUT_FIG5.parent.mkdir(parents=True, exist_ok=True)


def run_bnc_standard(A, N, E_mask, omega):
    Ap, Am = np.maximum(A, 0.0), np.maximum(-A, 0.0)
    dp, dm = Ap.sum(axis=1), Am.sum(axis=1)
    P = (np.diag(dp) - Ap) + Am
    Q = np.diag(dp + dm) + 1e-9 * np.eye(A.shape[0])
    _, vecs = eigh(P, Q, subset_by_index=[0, 0])
    S = np.where(vecs[:, 0] >= 0.0, 1.0, -1.0)
    h, _, _ = energy(S, A, N, E_mask, omega)
    return h


def main():
    pe_vals = (0.0, 0.1, 0.2, 0.3)
    pn_vals = (0.0, 0.1, 0.2, 0.3)

    # Load existing 16-config means for MA, GA, Greedy, PSO, SA from a2_trials.csv
    by_alg_cfg = defaultdict(list)
    with open(TRIALS_CSV, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            by_alg_cfg[(row["algorithm"], float(row["pe"]), float(row["pn"]))].append(float(row["final_energy"]))

    bnc_means = []
    bnc_times = []
    bnc_cfg = {}
    for pn in pn_vals:
        for pe in pe_vals:
            A, N, _, E_mask = generate(128, 2, mu1=0.2, mu2=0.2, pe=pe, pn=pn, seed=2026)
            t0 = time.perf_counter()
            h = run_bnc_standard(A, N, E_mask, 0.5)
            bnc_times.append(time.perf_counter() - t0)
            bnc_cfg[(pe, pn)] = h
            bnc_means.append(h)

    bnc_arr = np.array(bnc_means)
    ma_arr = np.array([np.mean(by_alg_cfg[("MA", pe, pn)]) for pn in pn_vals for pe in pe_vals])
    print(f"BNC: mean={bnc_arr.mean():.1f}, min={bnc_arr.min():.1f}, max={bnc_arr.max():.1f}, "
          f"mean_time={np.mean(bnc_times):.3f}s")

    # Holm-Bonferroni across 5 baselines: GA, Greedy, PSO, SA, BNC
    baselines = ["GA", "Greedy", "PSO", "SA", "BNC"]
    pvals = []
    stats = {}
    for b in baselines:
        if b == "BNC":
            barr = bnc_arr
        else:
            barr = np.array([np.mean(by_alg_cfg[(b, pe, pn)]) for pn in pn_vals for pe in pe_vals])
        diff = barr - ma_arr
        t_stat, p_val = ttest_rel(ma_arr, barr)
        w = int(np.sum(diff > 1e-9))
        t_cnt = int(np.sum(np.abs(diff) <= 1e-9))
        l = int(np.sum(diff < -1e-9))
        pvals.append((b, float(p_val)))
        stats[b] = (float(diff.mean()), w, t_cnt, l, float(t_stat), float(p_val))

    # Holm-Bonferroni step-down
    sorted_p = sorted(pvals, key=lambda x: x[1])
    m = len(sorted_p)
    holm = {}
    prev = 0.0
    for rank, (b, p) in enumerate(sorted_p):
        adj = min(1.0, max(prev, p * (m - rank)))
        holm[b] = adj
        prev = adj

    for b in baselines:
        dm, w, tc, l, ts, pv = stats[b]
        print(f"  vs {b:6s}: dH={dm:+8.1f} ({w}/{tc}/{l}), t={ts:7.2f}, raw_p={pv:.2e}, p_Holm={holm[b]:.2e}")

    # Regenerate new_sub/fig5.png (matching original 4x4 style + BNC)
    apply_style()
    traj = defaultdict(list)
    with open(TRAJ_CSV, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            traj[(row["algorithm"], float(row["pe"]), float(row["pn"]))].append(
                (float(row["assessments"]), float(row["mean_energy"]))
            )

    fig, axes = plt.subplots(4, 4, figsize=(9.8, 7.6), sharex=True)
    algos = ("MA", "GA", "Greedy", "PSO", "SA")
    for r, pn in enumerate(pn_vals):
        for c, pe in enumerate(pe_vals):
            ax = axes[r, c]
            for alg in algos:
                pts = traj[(alg, pe, pn)]
                xs = np.array([p[0] for p in pts])
                ys = np.array([p[1] for p in pts])
                ax.plot(
                    xs, ys,
                    color=ALGO_COLORS[alg],
                    linestyle=ALGO_LINESTYLES[alg],
                    marker=ALGO_MARKERS[alg],
                    markevery=max(1, len(xs) // 10),
                    markersize=4.0,
                    linewidth=1.8 if alg == "MA" else 1.35,
                    label=alg if (r == 0 and c == 0) else None,
                    zorder=4 if alg == "MA" else 3,
                )
            x_min, x_max = float(xs.min()), float(xs.max())
            ax.plot([x_min, x_max], [bnc_cfg[(pe, pn)]] * 2, color="#0072B2", ls="--", lw=1.9,
                    label="BNC" if (r == 0 and c == 0) else None, zorder=6)
            ax.set_xscale("log")
            ax.set_title(f"$p_e={pe:.1f},\\ p_n={pn:.1f}$", fontsize=12.5, pad=4)
            ax.tick_params(labelsize=10.5)
            ax.grid(True, ls=":", alpha=0.45)
            if r == 3:
                ax.set_xlabel("Assessed candidates (log)", fontsize=11.5)
            if c == 0:
                ax.set_ylabel("Energy $H$", fontsize=11.5)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, frameon=True,
               fontsize=12.5, bbox_to_anchor=(0.5, 0.995))
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.945))
    fig.savefig(OUT_FIG5, dpi=300, facecolor="white")
    plt.close(fig)
    print("Regenerated:", OUT_FIG5)


if __name__ == "__main__":
    main()

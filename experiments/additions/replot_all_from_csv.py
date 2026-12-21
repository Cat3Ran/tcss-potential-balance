# -*- coding: utf-8 -*-
"""Re-plot fig4, fig6, fig7, fig8 from saved 50-gen CSVs with larger legible fonts."""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from communitybalance.plot_style import HEAT_CMAP, INK, SCAN_COLORS, SEQUENCE_CMAP, apply_style

OUT = ROOT / "outputs"
OUT.mkdir(parents=True, exist_ok=True)


def replot_fig4():
    apply_style()
    rows = list(csv.DictReader(open(ROOT / "results/exp1/a1/official/a1_heatmap.csv", encoding="utf-8")))
    pe_vals = sorted({float(r["pe"]) for r in rows})
    pn_vals = sorted({float(r["pn"]) for r in rows})
    grid = np.zeros((len(pe_vals), len(pn_vals)))
    pe_idx = {v: i for i, v in enumerate(pe_vals)}
    pn_idx = {v: i for i, v in enumerate(pn_vals)}
    for r in rows:
        grid[pe_idx[float(r["pe"])], pn_idx[float(r["pn"])]] = float(r["mean_nmi"])

    colours = [SEQUENCE_CMAP(0.06 + 0.88 * i / max(1, len(pn_vals) - 1)) for i in range(len(pn_vals))]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for col, pn in enumerate(pn_vals):
        ax.plot(pe_vals, grid[:, col], color=colours[col], marker="o", markersize=4.2,
                linewidth=1.6, label=rf"$p_n = {pn:.2f}$")
    ax.set_xlabel(r"Potential-edge ratio $p_e$", fontsize=12.0)
    ax.set_ylabel("Mean pairwise NMI", fontsize=12.0)
    ax.set_xlim(pe_vals[0] - 0.015, pe_vals[-1] + 0.015)
    ax.set_ylim(0.0, 1.05)
    ax.set_xticks(pe_vals)
    ax.set_xticklabels([f"{v:.2f}" for v in pe_vals], fontsize=10.5, rotation=35, ha="right")
    ax.tick_params(axis="y", labelsize=10.5)
    ax.grid(True, linestyle="--", alpha=0.28)
    ax.legend(fontsize=9.8, ncol=1, loc="center left", bbox_to_anchor=(1.02, 0.5),
              frameon=True, edgecolor="#CCCCCC", facecolor="white",
              handlelength=1.4, labelspacing=0.28)
    ax.set_title("Output-partition consistency of MA\n"
                 r"$\mu_1=\mu_2=0.2$, $|V|=20$, $\omega=0.5$", fontsize=12.0)
    fig.tight_layout()
    fig.savefig(OUT / "fig4.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Replotted fig4.png")


def _load_exp2_matrices(csv_path, key_col):
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    mu_vals = sorted({float(r["mu"]) for r in rows})
    x_vals = sorted({float(r[key_col]) for r in rows})
    mu_i = {v: i for i, v in enumerate(mu_vals)}
    x_i = {v: i for i, v in enumerate(x_vals)}
    e_vals = defaultdict(list)
    n_vals = defaultdict(list)
    for r in rows:
        k = (mu_i[float(r["mu"])], x_i[float(r[key_col])])
        if r["scan_kind"] == "edge":
            e_vals[k].append(float(r["mean_nmi"]))
        else:
            n_vals[k].append(float(r["mean_nmi"]))
    shape = (len(mu_vals), len(x_vals))
    em, es, nm, ns = np.zeros(shape), np.zeros(shape), np.zeros(shape), np.zeros(shape)
    for (i, j), arr in e_vals.items():
        em[i, j] = np.mean(arr)
        es[i, j] = np.std(arr, ddof=1) if len(arr) > 1 else 0.0
    for (i, j), arr in n_vals.items():
        nm[i, j] = np.mean(arr)
        ns[i, j] = np.std(arr, ddof=1) if len(arr) > 1 else 0.0
    return mu_vals, x_vals, em, es, nm, ns


def replot_fig6():
    apply_style()
    mu_vals, om_vals, em, es, nm, ns = _load_exp2_matrices(
        ROOT / "results/exp2/2a/official/omega_coarse_network_seed.csv", "omega"
    )
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.8))
    colors = list(SCAN_COLORS)
    line_styles = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1))]
    markers = ["o", "s", "^", "D", "v", "P"]
    offsets = np.linspace(-0.008, 0.008, len(om_vals))
    mu_arr = np.asarray(mu_vals, dtype=float)

    def draw(ax, m, s, neg_ctrl=False):
        for j, om in enumerate(om_vals):
            ax.plot(mu_arr, m[:, j], color=colors[j], linestyle=line_styles[j],
                    linewidth=2.5, zorder=2 + j)
            x_off = mu_arr + offsets[j]
            for i in range(len(mu_arr)):
                ax.errorbar(x_off[i], m[i, j], yerr=s[i, j], fmt=markers[j],
                            markersize=6.5, markerfacecolor="white" if om > 0 else colors[j],
                            markeredgewidth=1.5, color=colors[j], capsize=2.5, elinewidth=1.2,
                            zorder=2 + j + 1)
            lbl = rf"$\omega$ = {om:.1f}" + (" (Negative Control)" if (neg_ctrl and om == 0) else "")
            ax.plot([], [], color=colors[j], linestyle=line_styles[j], linewidth=2.5,
                    marker=markers[j], markerfacecolor="white" if om > 0 else colors[j],
                    markeredgewidth=1.5, markersize=6.5, label=lbl)

    draw(axes[0], em, es, False)
    draw(axes[1], nm, ns, True)
    axes[0].set_title(r"Fixed $\mu_2=0$: Edge-Flip Proportion vs. $\omega$", fontsize=15.5)
    axes[1].set_title(r"Fixed $\mu_1=0$: Node-Attribute Flip Proportion vs. $\omega$", fontsize=15.5)
    axes[0].set_xlabel(r"Edge-Flip Proportion $\mu_1$", fontsize=14)
    axes[1].set_xlabel(r"Node-Attribute Flip Proportion $\mu_2$", fontsize=14)
    for ax in axes:
        ax.set_ylabel("Cross-Instance Consistency (Mean NMI)", fontsize=14)
        ax.set_xticks(mu_vals)
        ax.tick_params(labelsize=12.5)
        ax.set_ylim(0, 1.05)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=12.0, loc="lower left")

    fig.suptitle(r"Cross-Instance Solution-Space Consistency at Different $\omega$ Values", fontsize=17.5)
    fig.text(0.5, 0.012,
             "Note: Lines use true coordinates; markers/error bars are slightly offset horizontally to separate overlapping curves.",
             ha="center", fontsize=11.0, color=INK["note"])
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(OUT / "fig6.png", dpi=250, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Replotted fig6.png")


def replot_fig7():
    apply_style()
    mu_vals, om_vals, em, _, nm, _ = _load_exp2_matrices(
        ROOT / "results/exp2/2b/official/omega_fine_network_seed.csv", "omega"
    )
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.8))
    colors = list(SCAN_COLORS)
    line_styles = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1))]
    om_arr = np.asarray(om_vals, dtype=float)
    for i, mu in enumerate(mu_vals):
        axes[0].plot(om_arr, em[i, :], linestyle=line_styles[i], color=colors[i], linewidth=2.4, label=rf"$\mu_1$ = {mu:.1f}")
        axes[1].plot(om_arr, nm[i, :], linestyle=line_styles[i], color=colors[i], linewidth=2.4, label=rf"$\mu_2$ = {mu:.1f}")
    axes[0].set_title(r"Edge Flips: Fine-Grained Responses at Different $\mu_1$", fontsize=15.5)
    axes[1].set_title(r"Node-Attribute Flips: Fine-Grained Responses at Different $\mu_2$", fontsize=15.5)
    major = om_arr[::5]
    if not np.isclose(major[-1], om_arr[-1]):
        major = np.append(major, om_arr[-1])
    for ax in axes:
        ax.set_xlabel(r"Energy-Combination Weight $\omega$", fontsize=14)
        ax.set_ylabel("Cross-Instance Consistency (Mean NMI)", fontsize=14)
        ax.set_xticks(major)
        ax.set_xticklabels([f"{v:.2f}" for v in major], fontsize=12.5)
        ax.set_xticks(om_arr, minor=True)
        ax.tick_params(axis="y", labelsize=12.5)
        ax.tick_params(axis="x", which="minor", length=2.5, color=INK["minor_tick"])
        ax.set_ylim(-0.01, 1.01)
        ax.set_yticks(np.linspace(0, 1, 6))
        ax.grid(axis="y", linestyle="--", alpha=0.28)
        ax.grid(axis="x", which="major", linestyle=":", alpha=0.16)
        ax.legend(fontsize=12.0, loc="best")
    fig.suptitle(rf"Fine-Grained Scan of $\omega \in [0,{om_arr[-1]:.1f}]$", fontsize=17.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "fig7.png", dpi=250, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Replotted fig7.png")


def replot_fig8():
    apply_style()
    rows = list(csv.DictReader(open(ROOT / "results/exp2/2c/official/b2_summary.csv", encoding="utf-8")))
    pvals = np.round(np.linspace(0.0, 0.5, 21), 6)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.8))
    for ax, scan, xl, yl, ttl in (
        (axes[0], "mu2_pn", r"$\mu_2$ (Node-Attribute Flip Probability)",
         r"$p_n$ (Potential-Node Proportion)", r"Heatmap 1: node family ($\mu_2$ vs. $p_n$)"),
        (axes[1], "mu1_pe", r"$\mu_1$ (Edge-Sign Flip Probability)",
         r"$p_e$ (Potential-Edge Proportion)", r"Heatmap 2: edge family ($\mu_1$ vs. $p_e$)"),
    ):
        mat = np.full((len(pvals), len(pvals)), np.nan)
        for r in rows:
            if r["scan"] == scan:
                mat[int(r["col"]), int(r["row"])] = float(r["mean_energy"])
        im = ax.pcolormesh(pvals, pvals, mat, shading="auto", cmap=HEAT_CMAP)
        ax.set_xlabel(xl, fontsize=12.5)
        ax.set_ylabel(yl, fontsize=12.5)
        ax.set_title(ttl, fontsize=13.0)
        ax.tick_params(labelsize=11.0)
        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label("Mean Final Total Energy", fontsize=12.0)
        cbar.ax.tick_params(labelsize=11.0)
    fig.tight_layout()
    fig.savefig(OUT / "fig8.png", dpi=250, facecolor="white")
    plt.close(fig)
    print("Replotted fig8.png")


if __name__ == "__main__":
    replot_fig4()
    replot_fig6()
    replot_fig7()
    replot_fig8()

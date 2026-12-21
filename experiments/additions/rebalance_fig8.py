# -*- coding: utf-8 -*-
"""Rebalance ONLY fig9..fig12 proportions so top and bottom rows have balanced visual weight."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments" / "exp3_real_networks"))

from communitybalance.markers import POTENTIAL_EDGE, POTENTIAL_NODE
import exp3_network_maps as exp3_maps

OUT_SUB = ROOT / "outputs/fig8_panels"
OUT_SUB.mkdir(parents=True, exist_ok=True)

# Slightly higher saturation, clean bright academic palette
PAL = {
    "n_pos": "#DE5246",      # coral red (+1 node)
    "n_neg": "#428BCA",      # steel blue (-1 node)
    "n_zero": "#A8AFB8",     # silver gray (potential node)
    "e_pos": "#38A357",      # sage green (+1 edge)
    "e_neg": "#DE4E47",      # rose red (-1 edge)
    "e_zero": "#A8A8A8",     # soft gray (potential edge)
    "box_pos": "#D6584D",
    "box_neg": "#4A8CC7",
}

def soft_node_colours(N):
    out = []
    for val in N:
        if val == POTENTIAL_NODE:
            out.append(PAL["n_zero"])
        elif val > 0:
            out.append(PAL["n_pos"])
        else:
            out.append(PAL["n_neg"])
    return out

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
})


def norm_box(pos_dict, rx=1.0, ry=1.0):
    keys = list(pos_dict.keys())
    arr = np.array([pos_dict[k] for k in keys], dtype=float)
    cx = 0.5 * (arr[:, 0].min() + arr[:, 0].max())
    cy = 0.5 * (arr[:, 1].min() + arr[:, 1].max())
    sx = max(1e-6, 0.5 * (arr[:, 0].max() - arr[:, 0].min()))
    sy = max(1e-6, 0.5 * (arr[:, 1].max() - arr[:, 1].min()))
    arr[:, 0] = (arr[:, 0] - cx) / sx * rx
    arr[:, 1] = (arr[:, 1] - cy) / sy * ry
    return {k: (float(arr[idx, 0]), float(arr[idx, 1])) for idx, k in enumerate(keys)}


def norm_clusters(pos_dict, S, x_offset=0.82, rx=0.62, ry=0.86):
    out = {}
    for sign, x0 in ((1, -x_offset), (-1, +x_offset)):
        idxs = [i for i in range(len(S)) if (S[i] == sign)]
        if not idxs:
            continue
        arr = np.array([pos_dict[i] for i in idxs], dtype=float)
        cx = 0.5 * (arr[:, 0].min() + arr[:, 0].max())
        cy = 0.5 * (arr[:, 1].min() + arr[:, 1].max())
        sx = max(1e-6, 0.5 * (arr[:, 0].max() - arr[:, 0].min()))
        sy = max(1e-6, 0.5 * (arr[:, 1].max() - arr[:, 1].min()))
        for k_i, node in enumerate(idxs):
            nx_val = x0 + (arr[k_i, 0] - cx) / sx * rx
            ny_val = (arr[k_i, 1] - cy) / sy * ry
            out[node] = (float(nx_val), float(ny_val))
    return out


def main():
    mapping = [
        ("SPP", "fig9.png"),
        ("ISN", "fig10.png"),
        ("EGFR", "fig11.png"),
        ("Macrophage", "fig12.png"),
    ]
    for name, fname in mapping:
        A, N, E_mask = exp3_maps.build_instance(
            exp3_maps.PROCESSED_DIR / exp3_maps.NETWORK_FILES[name], 0.0, 0.0, 0
        )
        v = A.shape[0]
        S, H, _, _, _ = exp3_maps.solve_partition(A, N, E_mask, seed=exp3_maps.SEED)
        n_ze = int(np.sum(np.triu((A == POTENTIAL_EDGE) & E_mask, 1)))
        n_zn = int(np.sum(N == POTENTIAL_NODE))
        n_a, n_b = int(np.sum(S > 0)), int(np.sum(S < 0))

        graph = exp3_maps.build_graph(A, E_mask)
        # Use isotropic clusters (rx == ry) and matching width_ratios with generous xlim so boxes never clip
        r_plain = 0.86 if v < 100 else 0.96
        r_cl = 0.62 if v < 100 else 0.68
        pos_plain = norm_box(exp3_maps.compute_layout(graph, None), rx=r_plain, ry=r_plain)
        pos_cluster = norm_clusters(exp3_maps.compute_layout(graph, S), S, x_offset=0.86, rx=r_cl, ry=r_cl)

        fig, (ax1, ax2) = plt.subplots(
            1, 2, figsize=(3.64, 1.34),
            gridspec_kw={"width_ratios": [1.0, 1.68]},
        )
        if v <= 12:
            nsize, ew, ea = 24.0, 0.52, 0.52
        elif v < 100:
            nsize, ew, ea = 15.0, 0.48, 0.50
        elif v < 400:
            nsize, ew, ea = 5.6, 0.30, 0.34
        else:
            nsize, ew, ea = 3.6, 0.22, 0.26

        for ax, pos, title, show_cl, xlim in (
            (ax1, pos_plain, f"Potential input ($|V_0|={n_zn},\\ |E_0|={n_ze}$)", False, (-1.08, 1.08)),
            (ax2, pos_cluster, f"MA partition ($H={H:.1f}$, ${n_a}/{n_b}$)", True, (-1.82, 1.82)),
        ):
            pos_edges, neg_edges, zero_edges = [], [], []
            for u, w in graph.edges():
                val = A[u, w]
                if val == POTENTIAL_EDGE:
                    zero_edges.append((u, w))
                elif val > 0:
                    pos_edges.append((u, w))
                else:
                    neg_edges.append((u, w))
            if zero_edges:
                nx.draw_networkx_edges(graph, pos, edgelist=zero_edges, ax=ax,
                                       edge_color=PAL["e_zero"], style=":", width=ew, alpha=ea)
            if neg_edges:
                nx.draw_networkx_edges(graph, pos, edgelist=neg_edges, ax=ax,
                                       edge_color=PAL["e_neg"], style="--", width=ew, alpha=ea)
            if pos_edges:
                nx.draw_networkx_edges(graph, pos, edgelist=pos_edges, ax=ax,
                                       edge_color=PAL["e_pos"], style="-", width=ew, alpha=ea)

            latent = set(np.where(N == POTENTIAL_NODE)[0])
            ec = ["#555555" if idx in latent else "#8C9198" for idx in range(v)]
            lw = [0.55 if idx in latent else 0.22 for idx in range(v)]
            nx.draw_networkx_nodes(
                graph, pos, ax=ax, node_color=soft_node_colours(N),
                node_size=[nsize] * v, edgecolors=ec, linewidths=lw, alpha=0.95,
            )
            if show_cl:
                pos_a = [pos[i] for i in range(v) if S[i] == 1]
                pos_b = [pos[i] for i in range(v) if S[i] == -1]
                for cpos, col in ((pos_a, PAL["box_pos"]), (pos_b, PAL["box_neg"])):
                    if not cpos:
                        continue
                    xs = [p[0] for p in cpos]
                    ys = [p[1] for p in cpos]
                    pad = 0.08
                    ax.add_patch(FancyBboxPatch(
                        (min(xs) - pad, min(ys) - pad),
                        (max(xs) - min(xs)) + 2 * pad,
                        (max(ys) - min(ys)) + 2 * pad,
                        boxstyle="round,pad=0.04", edgecolor=col, facecolor="none",
                        linewidth=0.95, linestyle="--", alpha=0.80,
                    ))
                ax.axvline(x=0.0, ymin=0.08, ymax=0.92, color="#777777", ls=":", lw=0.65, alpha=0.55)
            ax.set_xlim(*xlim)
            ax.set_ylim(-1.08, 1.08)
            ax.set_title(title, fontsize=7.2, pad=2.0)
            ax.axis("off")
            ax.set_aspect("equal")

        fig.subplots_adjust(left=0.04, right=0.985, bottom=0.01, top=0.87, wspace=0.03)
        fig.savefig(OUT_SUB / fname, dpi=400, bbox_inches="tight", pad_inches=0.03, facecolor="white")
        plt.close(fig)
        print(f"Rebalanced {fname}")

    # Regenerate matching fig_real_legend.png with the exact same softer palette
    handles = [
        Line2D([], [], marker="o", ls="none", markersize=5.2, markerfacecolor=PAL["n_pos"],
               markeredgecolor="#8C9198", markeredgewidth=0.45, label=r"Node $n_i = +1$"),
        Line2D([], [], marker="o", ls="none", markersize=5.2, markerfacecolor=PAL["n_neg"],
               markeredgecolor="#8C9198", markeredgewidth=0.45, label=r"Node $n_i = -1$"),
        Line2D([], [], marker="o", ls="none", markersize=5.2, markerfacecolor=PAL["n_zero"],
               markeredgecolor="#555555", markeredgewidth=0.75, label=r"Potential node ($n_i = 0$)"),
        Line2D([], [], color=PAL["e_pos"], lw=1.35, ls="-", label=r"Positive edge ($+1$)"),
        Line2D([], [], color=PAL["e_neg"], lw=1.35, ls="--", label=r"Negative edge ($-1$)"),
        Line2D([], [], color=PAL["e_zero"], lw=1.35, ls=":", label=r"Potential edge ($0$)"),
    ]
    lfig = plt.figure(figsize=(7.8, 0.46))
    lfig.legend(handles=handles, loc="center", ncol=6, frameon=True, edgecolor="#CCCCCC",
                facecolor="white", fontsize=9.5, handletextpad=0.45, columnspacing=1.05)
    lfig.savefig(OUT_SUB / "fig_real_legend.png", dpi=400, bbox_inches="tight", pad_inches=0.03, facecolor="white")
    plt.close(lfig)
    print("Rebalanced fig_real_legend.png")


if __name__ == "__main__":
    main()

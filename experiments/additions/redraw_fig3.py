# -*- coding: utf-8 -*-
"""Redraw Fig. 3 (neighbor-voting schematic) with large legible fonts."""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/fig3.png"
OUT.parent.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
})

BLUE_FILL = "#DCEBF7"
BLUE_EDGE = "#1F77B4"
ORANGE_FILL = "#FDE5D4"
ORANGE_EDGE = "#D95F02"
POS_EDGE = "#333333"
NEG_EDGE = "#D95F02"


def draw_panel(ax, center_sign: int, title: str):
    neighbors = [
        (-0.85,  0.75, +1, +1),  # top-left: edge +1, node +1
        ( 0.85,  0.75, -1, -1),  # top-right: edge -1, node -1
        (-0.85, -0.75, -1, +1),  # bottom-left: edge -1, node +1
        ( 0.85, -0.75, +1, +1),  # bottom-right: edge +1, node +1
    ]
    for nx_p, ny_p, esign, nsign in neighbors:
        col = POS_EDGE if esign > 0 else NEG_EDGE
        ls = "-" if esign > 0 else "--"
        ax.plot([0.0, nx_p], [0.0, ny_p], color=col, linestyle=ls, linewidth=1.8, zorder=1)
        mx, my = 0.52 * nx_p, 0.52 * ny_p
        lbl = "+1" if esign > 0 else "−1"
        dx = -0.13 if nx_p < 0 else 0.13
        ax.text(mx + dx, my, lbl, fontsize=11.5, fontweight="bold", color=col,
                ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.85))

    # Neighbor nodes
    for nx_p, ny_p, _, nsign in neighbors:
        fc = BLUE_FILL if nsign > 0 else ORANGE_FILL
        ec = BLUE_EDGE if nsign > 0 else ORANGE_EDGE
        ax.add_patch(Circle((nx_p, ny_p), 0.25, facecolor=fc, edgecolor=ec, linewidth=2.0, zorder=3))
        ax.text(nx_p, ny_p, "+1" if nsign > 0 else "−1", fontsize=12.5, fontweight="bold",
                color="#111111", ha="center", va="center", zorder=4)

    # Center node i
    cfc = BLUE_FILL if center_sign > 0 else ORANGE_FILL
    cec = BLUE_EDGE if center_sign > 0 else ORANGE_EDGE
    ax.add_patch(Circle((0.0, 0.0), 0.34, facecolor=cfc, edgecolor=cec, linewidth=2.3, zorder=3))
    ax.text(0.0, 0.12, r"node $i$", fontsize=11.5, fontweight="bold", color="#111111",
            ha="center", va="center", zorder=4)
    ax.text(0.0, -0.13, "+1" if center_sign > 0 else "−1", fontsize=13.5, fontweight="bold",
            color="#111111", ha="center", va="center", zorder=4)

    ax.set_xlim(-1.22, 1.22)
    ax.set_ylim(-1.12, 1.15)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=13.0, fontweight="bold", pad=6)


def main():
    fig = plt.figure(figsize=(8.6, 3.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 0.78, 1.0], wspace=0.04)

    ax_l = fig.add_subplot(gs[0])
    ax_m = fig.add_subplot(gs[1])
    ax_r = fig.add_subplot(gs[2])

    draw_panel(ax_l, -1, "(a) Current neighborhood")
    draw_panel(ax_r, +1, "(b) Updated neighborhood")

    # Center calculation column with large legible math text
    ax_m.set_xlim(0, 1)
    ax_m.set_ylim(0, 1)
    ax_m.axis("off")

    ax_m.text(0.5, 0.87, r"$v_i = \sum_{j \in N(i)} a_{ij}\, s_j$",
              fontsize=13.5, ha="center", va="center", color="#111111")
    ax_m.text(0.5, 0.73, r"$a_{ij} \quad\ \ s_j$",
              fontsize=12.0, ha="center", va="center", color="#555555")

    terms = [
        (0.62, "(+1)", "(+1)", BLUE_EDGE, " "),
        (0.53, "(−1)", "(−1)", ORANGE_EDGE, "+"),
        (0.44, "(−1)", "(+1)", BLUE_EDGE, "+"),
        (0.35, "(+1)", "(+1)", BLUE_EDGE, "+"),
    ]
    for y, a_s, s_s, scol, op in terms:
        ax_m.text(0.24, y, op, fontsize=12.0, ha="center", va="center", color="#222222")
        ax_m.text(0.40, y, a_s, fontsize=12.0, ha="center", va="center",
                  color=ORANGE_EDGE if "−" in a_s else "#222222")
        ax_m.text(0.54, y, r"$\cdot$", fontsize=12.0, ha="center", va="center", color="#222222")
        ax_m.text(0.69, y, s_s, fontsize=12.0, ha="center", va="center", color=scol)

    ax_m.plot([0.22, 0.78], [0.28, 0.28], color="#222222", linewidth=1.3)
    ax_m.text(0.5, 0.21, r"$v_i = +2$", fontsize=12.5, fontweight="bold",
              ha="center", va="center", color="#111111")
    ax_m.annotate("", xy=(0.5, 0.08), xytext=(0.5, 0.16),
                  arrowprops=dict(arrowstyle="-|>", lw=1.6, color="#222222"))
    ax_m.text(0.5, 0.02, r"$v_i > 0 \ \Rightarrow \ s_i \rightarrow +1$",
              fontsize=12.5, fontweight="bold", ha="center", va="center", color="#111111")

    fig.savefig(OUT, dpi=300, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close(fig)
    print("Redrawn:", OUT)


if __name__ == "__main__":
    main()

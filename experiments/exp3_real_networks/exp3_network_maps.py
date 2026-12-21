# -*- coding: utf-8 -*-
"""Topology panels for the four existing signed networks.

The layout and drawing follow ``archive/code_process/20261209_cleanup/other/data_code/draw_macrophage_topology.py``
verbatim: spring layout with k = 1.0 for the whole network and k = 1.8 per cluster,
nodes coloured by their attribute sign, latent nodes labelled with their index,
positive / negative / potential edges drawn solid / dashed / dotted, dashed cluster
boxes with a label above each box and a dotted separator between the clusters.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_exp3 import NETWORK_FILES, OMEGA, PE, PN, PROCESSED_DIR, TABLE_I, build_instance

from communitybalance.ma import CommunityBalanceMA
from communitybalance.markers import POTENTIAL_EDGE, POTENTIAL_NODE
from communitybalance.paths import RESULTS_DIR
from communitybalance.plot_style import STATE, apply_style

SEED = 42
C_POS_EDGE = STATE["positive_edge"]
C_NEG_EDGE = STATE["negative_edge"]
C_ZERO_EDGE = STATE["potential_edge"]
C_N_POS = STATE["plus"]
C_N_NEG = STATE["minus"]
C_N_ZERO = STATE["potential_node"]


def build_graph(A, E_mask):
    v = A.shape[0]
    graph = nx.Graph()
    for i in range(v):
        graph.add_node(i)
    rows, cols = np.where(np.triu(E_mask, 1))
    for i, j in zip(rows, cols):
        graph.add_edge(int(i), int(j), val=A[i, j])
    return graph


def grid_dims(n):
    cols = int(math.ceil(math.sqrt(n))) if n else 0
    rows = int(math.ceil(n / cols)) if cols else 0
    return cols, rows


def grid_layout(nodes, seed=SEED, spacing=1.0):
    """Radial-warped grid, ported from the collaborator's _gen_community_scatter.py.

    Nodes fill the disc instead of sitting on a ring: a square grid is jittered,
    radially warped, then the cells outside the inscribed circle are re-drawn
    inside it, which produces the filled circular cloud of the reference figure.
    """
    rng = random.Random(seed)
    nodes = list(nodes)
    n = len(nodes)
    if n == 0:
        return {}
    cols, rows = grid_dims(n)
    d = spacing
    ox, oy = -(cols - 1) * d / 2.0, -(rows - 1) * d / 2.0
    col_shift = {col: rng.uniform(-0.15 * d, 0.15 * d) for col in range(cols)}
    row_shift = {row: rng.uniform(-0.15 * d, 0.15 * d) for row in range(rows)}
    jitter = 0.06 * d
    gc, gr = (cols - 1) / 2.0, (rows - 1) / 2.0
    max_dist = math.hypot(gc, gr) or 1.0

    order = list(nodes)
    rng.shuffle(order)
    cells = {(idx % cols, idx // cols): node for idx, node in enumerate(order)}

    pos = {}
    for (col, row), node in cells.items():
        dist = math.hypot(col - gc, row - gr) / max_dist
        warp = dist * rng.uniform(-0.4 * d, 0.4 * d)
        dx, dy = col - gc, row - gr
        norm = math.hypot(dx, dy)
        wx, wy = (dx / norm * warp, dy / norm * warp) if norm else (0.0, 0.0)
        pos[node] = np.array([
            ox + col * d + col_shift[col] + rng.uniform(-jitter, jitter) + wx,
            oy + row * d + row_shift[row] + rng.uniform(-jitter, jitter) + wy,
        ])

    radius = 0.5 * min(cols, rows) * d
    outside = [node for node, point in pos.items() if math.hypot(*point) > radius]
    placed = [tuple(point) for node, point in pos.items() if node not in outside]
    for node in outside:
        point = np.array([0.0, 0.0])
        for _ in range(150):
            angle = rng.uniform(0.0, 2.0 * math.pi)
            r = radius * math.sqrt(rng.random())
            point = np.array([r * math.cos(angle), r * math.sin(angle)])
            if min((np.hypot(*(point - q)) for q in placed), default=1e9) >= 0.85 * d:
                break
        pos[node] = point
        placed.append(tuple(point))

    keys = list(pos)
    xy = np.array([pos[k] for k in keys], dtype=float)
    min_sep = 0.92 * d
    for _ in range(40):
        delta = xy[:, None, :] - xy[None, :, :]
        dist = np.sqrt((delta ** 2).sum(axis=-1))
        np.fill_diagonal(dist, np.inf)
        close = dist < min_sep
        if not close.any():
            break
        safe = np.where(close, np.maximum(dist, 1e-9), 1.0)
        push = np.where(close, (min_sep - safe) / safe / 2.0, 0.0)
        xy = xy + (delta * push[..., None]).sum(axis=1)
    return {node: xy[i] for i, node in enumerate(keys)}


def normalise(pos, span=2.0):
    xy = np.array(list(pos.values()), dtype=float)
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    centre = (lo + hi) / 2.0
    scale = span / max(float((hi - lo).max()), 1e-9)
    return {node: (point - centre) * scale for node, point in pos.items()}


def circular_layout(nodes, radius=0.92):
    nodes = sorted(nodes)
    n = max(len(nodes), 1)
    return {node: np.array([radius * np.cos(2.0 * np.pi * k / n),
                            radius * np.sin(2.0 * np.pi * k / n)])
            for k, node in enumerate(nodes)}


def _disc_layout(layout_graph):
    """spring keeps the paper's look; on very large sparse graphs it degenerates
    into filaments, so kamada-kawai is used there instead."""
    if layout_graph.number_of_nodes() > 500:
        return nx.kamada_kawai_layout(layout_graph)
    return nx.spring_layout(layout_graph, k=1.0, iterations=100, seed=SEED)


def spring_disc_layout(graph):
    """compact disc layout; small components are packed inside the giant one."""
    comps = sorted(nx.connected_components(graph), key=len, reverse=True)
    if len(comps) == 1:
        return _disc_layout(graph)
    pos = dict(_disc_layout(graph.subgraph(comps[0])))
    xy = np.array(list(pos.values()), dtype=float)
    centre = (xy.max(axis=0) + xy.min(axis=0)) / 2.0
    scale = 2.0 / max(float((xy.max(axis=0) - xy.min(axis=0)).max()), 1e-9)
    pos = {node: (point - centre) * scale for node, point in pos.items()}
    rng = random.Random(SEED)
    for comp in comps[1:]:
        for node in comp:
            point = np.array([0.0, 0.0])
            for _ in range(200):
                angle = rng.uniform(0.0, 2.0 * np.pi)
                r = 0.85 * math.sqrt(rng.random())
                point = np.array([r * math.cos(angle), r * math.sin(angle)])
                if min((np.hypot(*(point - q)) for q in pos.values()), default=9) > 0.04:
                    break
            pos[node] = point
    return pos


def compute_layout(graph, S=None):
    """Large networks: collaborator's spring (disc). Small networks: circular ring."""
    v = graph.number_of_nodes()
    if S is None:
        if v > 500:
            return normalise(grid_layout(sorted(graph.nodes())))
        if v >= 100:
            return _disc_layout(graph)
        return circular_layout(graph.nodes())

    idx_a = [i for i in range(v) if S[i] == 1]
    idx_b = [i for i in range(v) if S[i] == -1]

    if v >= 100:
        pos_a = nx.spring_layout(graph.subgraph(idx_a), k=1.8, iterations=100, seed=SEED)
        pos_b = nx.spring_layout(graph.subgraph(idx_b), k=1.8, iterations=100, seed=SEED)
        wa = max(p[0] for p in pos_a.values()) - min(p[0] for p in pos_a.values())
        wb = max(p[0] for p in pos_b.values()) - min(p[0] for p in pos_b.values())
        gap = max(wa, wb) * 1.2
        ya = (max(p[1] for p in pos_a.values()) + min(p[1] for p in pos_a.values())) / 2
        yb = (max(p[1] for p in pos_b.values()) + min(p[1] for p in pos_b.values())) / 2
        shift_a = -gap / 2 - max(p[0] for p in pos_a.values())
        shift_b = gap / 2 - min(p[0] for p in pos_b.values())
        pos = {}
        for node, point in pos_a.items():
            pos[node] = np.array([point[0] + shift_a, point[1] - ya])
        for node, point in pos_b.items():
            pos[node] = np.array([point[0] + shift_b, point[1] - yb])
        return pos

    pos_a = grid_layout(idx_a, seed=SEED, spacing=1.3)
    pos_b = grid_layout(idx_b, seed=SEED + 1, spacing=1.3)

    def width(local):
        if not local:
            return 0.0
        xs = [p[0] for p in local.values()]
        return max(xs) - min(xs)

    wa, wb = width(pos_a), width(pos_b)
    gap = 0.55 * max(wa, wb, 1e-9)
    shift_a = -(wa / 2.0) - gap / 2.0
    shift_b = (wb / 2.0) + gap / 2.0
    pos = {}
    for node, point in pos_a.items():
        pos[node] = np.array([point[0] + shift_a, point[1]])
    for node, point in pos_b.items():
        pos[node] = np.array([point[0] + shift_b, point[1]])
    return normalise(pos)


def marker_size(pos, n, panel_points=620.0, fraction=0.55, cap=900.0):
    """Marker area (pt^2) so dots fill roughly `fraction` of the local grid step."""
    xy = np.array(list(pos.values()), dtype=float)
    span = float((xy.max(axis=0) - xy.min(axis=0)).max())
    step = 2.0 * span / max(math.sqrt(max(n, 1)), 1.0) / 2.0
    step = max(step, 1e-9)
    dia = fraction * step * panel_points / span
    return float(np.clip(0.785 * dia * dia, 8.0, cap))


def figure_legend(N):
    """One legend per figure, built from the symbols actually drawn."""
    handles = [Line2D([], [], marker="o", linestyle="none", markersize=7,
                      markerfacecolor=C_N_POS, markeredgecolor="#333333",
                      markeredgewidth=0.4, label="N = +1")]
    if any(value < 0 for value in N):
        handles.append(Line2D([], [], marker="o", linestyle="none", markersize=7,
                              markerfacecolor=C_N_NEG, markeredgecolor="#333333",
                              markeredgewidth=0.4, label="N = -1"))
    handles += [
        Line2D([], [], marker="o", linestyle="none", markersize=8,
               markerfacecolor=C_N_ZERO, markeredgecolor="#333333",
               markeredgewidth=0.6, label="N = 0 (latent)"),
        Line2D([], [], color=C_POS_EDGE, linewidth=1.5, label="+1 edge"),
        Line2D([], [], color=C_NEG_EDGE, linewidth=1.5, linestyle="--",
               label="-1 edge"),
        Line2D([], [], color=C_ZERO_EDGE, linewidth=1.5, linestyle=":",
               label="0 edge (potential)"),
    ]
    return handles


def node_colours(N):
    colours = []
    for value in N:
        if value == POTENTIAL_NODE:
            colours.append(C_N_ZERO)
        elif value > 0:
            colours.append(C_N_POS)
        else:
            colours.append(C_N_NEG)
    return colours


def draw_network(axis, graph, pos, A, N, E_mask, S, title, show_clusters,
                 panel_points=620.0, node_size=None):
    v = A.shape[0]
    edge_width = 0.2 if v >= 150 else 0.7
    edges_pos = [(u, w) for u, w in graph.edges() if E_mask[u, w] and A[u, w] > 0]
    edges_neg = [(u, w) for u, w in graph.edges() if E_mask[u, w] and A[u, w] < 0]
    edges_zero = [(u, w) for u, w in graph.edges()
                  if E_mask[u, w] and A[u, w] == POTENTIAL_EDGE]

    if edges_zero:
        nx.draw_networkx_edges(graph, pos, ax=axis, edgelist=edges_zero,
                               edge_color=C_ZERO_EDGE, style="dotted",
                               width=edge_width, alpha=0.35)
    if edges_neg:
        nx.draw_networkx_edges(graph, pos, ax=axis, edgelist=edges_neg,
                               edge_color=C_NEG_EDGE, style="dashed",
                               width=edge_width, alpha=0.45)
    if edges_pos:
        nx.draw_networkx_edges(graph, pos, ax=axis, edgelist=edges_pos,
                               edge_color=C_POS_EDGE, style="solid",
                               width=edge_width, alpha=0.45)

    latent = [i for i in range(v) if N[i] == POTENTIAL_NODE]
    base = (node_size if node_size is not None
            else marker_size(pos, v, panel_points=panel_points, fraction=0.45,
                             cap=10.0 if v >= 100 else 120.0))
    sizes = [base] * v
    edge_colour = ["#333333" if i in latent else "#AAAAAA" for i in range(v)]
    widths = [0.45 if i in latent else 0.25 for i in range(v)]
    nx.draw_networkx_nodes(graph, pos, ax=axis, node_color=node_colours(N),
                           node_size=sizes, edgecolors=edge_colour,
                           linewidths=widths, alpha=0.9)
    if latent and v < 100:
        nx.draw_networkx_labels(graph, pos, ax=axis,
                                labels={i: str(i + 1) for i in latent},
                                font_size=4.0 if v > 100 else 6.0,
                                font_color="white", font_weight="bold")

    if show_clusters and S is not None:
        pos_a = [pos[i] for i in range(v) if S[i] == 1]
        pos_b = [pos[i] for i in range(v) if S[i] == -1]
        for cluster_pos, name, colour in ((pos_a, "Cluster A\n(S=+1)", C_N_POS),
                                          (pos_b, "Cluster B\n(S=-1)", C_N_NEG)):
            if not cluster_pos:
                continue
            xs = [p[0] for p in cluster_pos]
            ys = [p[1] for p in cluster_pos]
            margin = 0.05 * max(max(xs) - min(xs), max(ys) - min(ys)) + 0.03
            x0, x1 = min(xs) - margin, max(xs) + margin
            y0, y1 = min(ys) - margin, max(ys) + margin
            axis.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                                          boxstyle="round,pad=0.1", edgecolor=colour,
                                          facecolor="none", linewidth=1.5,
                                          linestyle="--", alpha=0.6))
        if pos_a and pos_b:
            mid_x = (max(p[0] for p in pos_a) + min(p[0] for p in pos_b)) / 2
            axis.axvline(x=mid_x, ymin=0, ymax=1, color="#555555",
                         linestyle=":", linewidth=0.7, alpha=0.4)

    axis.set_title(title, fontsize=13, fontweight="bold", pad=10)
    axis.axis("off")
    axis.set_aspect("equal")


def solve_partition(A, N, E_mask, seed):
    solver = CommunityBalanceMA(A, node_attr=N, edge_mask=E_mask, omega=OMEGA,
                                seed=seed, **TABLE_I["MA"])
    S, H, Ee, En = solver.run()
    return S, H, Ee, En, int(solver.n_assessments)


def render_network(name, trial, output_dir):
    A, N, E_mask = build_instance(PROCESSED_DIR / NETWORK_FILES[name], 0.0, 0.0, trial)
    v = A.shape[0]
    S, H, Ee, En, assessments = solve_partition(A, N, E_mask, seed=SEED)
    n_zero_edges = int(np.sum(np.triu((A == POTENTIAL_EDGE) & E_mask, 1)))
    n_zero_nodes = int(np.sum(N == POTENTIAL_NODE))
    n_a, n_b = int(np.sum(S > 0)), int(np.sum(S < 0))

    graph = build_graph(A, E_mask)
    pos_plain = compute_layout(graph, None)
    pos_cluster = compute_layout(graph, S)

    if v >= 100:
        fig_size = (24.0, 11.0)
    else:
        fig_size = (13.0, 6.0)
    figure, (ax1, ax2) = plt.subplots(1, 2, figsize=fig_size)
    panel_points = min(fig_size[0] / 2.0, fig_size[1]) * 72.0 * 0.85
    node_size = marker_size(pos_plain, v, panel_points=panel_points,
                            fraction=0.45,
                            cap=10.0 if v >= 100 else 120.0)
    draw_network(ax1, graph, pos_plain, A, N, E_mask, S,
                 f"{name}: Latent points & zero edges  (pe={PE}, pn={PN})\n"
                 f"({n_zero_nodes} latent nodes, {n_zero_edges} zero edges)",
                 show_clusters=False, panel_points=panel_points,
                 node_size=node_size)
    draw_network(ax2, graph, pos_cluster, A, N, E_mask, S,
                 f"{name}: MA Community Partition  (H={H:.0f})\n"
                 f"Cluster A (S=+1): {n_a} nodes    Cluster B (S=-1): {n_b} nodes",
                 show_clusters=True, panel_points=panel_points,
                 node_size=node_size)
    figure.legend(handles=figure_legend(N), loc="lower center", ncol=6,
                  fontsize=8, framealpha=0.9)
    plt.tight_layout(rect=(0, 0.05, 1, 1))
    out = output_dir / f"topology_{name.lower()}.png"
    plt.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return {"network": name, "nodes": v, "edges": int(np.sum(np.triu(E_mask, 1))),
            "potential_edges": n_zero_edges, "potential_nodes": n_zero_nodes,
            "energy": float(H), "edge_energy": float(Ee), "node_energy": float(En),
            "cluster_sizes": [n_a, n_b], "ma_assessments": assessments,
            "figure": out.name}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--networks", nargs="*", default=list(NETWORK_FILES),
                        choices=list(NETWORK_FILES))
    parser.add_argument("--trial", type=int, default=0)
    parser.add_argument("--output-dir",
                        default=str(RESULTS_DIR / "exp3_real_networks" / "official"))
    args = parser.parse_args()
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    apply_style()
    started = time.time()
    records = [render_network(name, args.trial, out) for name in args.networks]
    for record in records:
        print(f"  {record['network']:>11}  V={record['nodes']:4d}  H={record['energy']:8.1f}  "
              f"clusters={record['cluster_sizes']}  -> {record['figure']}")
    (out / "topology_metadata.json").write_text(json.dumps({
        "experiment": "Experiment III topology panels",
        "layout": "large: spring k=1.0 disc (kamada-kawai for >500 nodes; small "
                  "components packed inside) / spring k=1.8 per cluster as in "
                  "archive/code_process/20261209_cleanup/other/data_code/draw_macrophage_topology.py; small: circular ring",
        "perturbation": {"mu1": 0.0, "mu2": 0.0, "pe": PE, "pn": PN},
        "ma_parameters": TABLE_I["MA"], "trial": args.trial, "networks": records,
        "elapsed_seconds": round(time.time() - started, 1),
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print("written to", out.resolve())


if __name__ == "__main__":
    main()

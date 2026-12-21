# -*- coding: utf-8 -*-
"""Single plotting style shared by every experiment figure.

Colour rules (the only authority for colour in this repository)
---------------------------------------------------------------
1. ``PRIMARY`` (``#e41a1c``) is the colour of the proposed method.  MA is drawn
   with it in every figure, always with the thickest line and the highest zorder,
   and no other series may use it.
2. Comparison algorithms take the remaining Dark2 entries in the fixed order of
   ``ALGO_ORDER``; the mapping never changes between figures.
3. Network semantics are fixed by ``STATE`` / ``TOPOLOGY``: positive edge green,
   negative edge red, potential edge grey, attribute or label +1 red, -1 blue,
   potential node grey with a black ring.  ``TOPOLOGY_LEGACY`` reproduces the
   submitted Fig. 9-10 panels and is only reachable through an explicit flag.
4. Non-data ink (captions, notes, minor ticks, unknown series) comes from ``INK``.
5. Multi-series scans use ``SCAN_COLORS`` in order; two-group plots use
   ``GROUP_COLORS``; heatmaps use ``HEAT_CMAP``.
6. No experiment script may contain a hex colour literal.  Anything not in this
   module does not exist.

Provenance of the values, kept so the palette cannot drift away from the
manuscript:

* algorithm curves follow the Dark2 set used by Fig. 5
  (``archive/code_process/20261209_cleanup/other/data_code/exp1_2_reproduce.py``);
* the two A1 groups follow the hollow blue circle / hollow red square style of
  Fig. 4 (``archive/code_process/20261209_cleanup/other/data_code/experiment_diversity.py``);
* multi-series scans follow the six-colour Okabe-Ito list already used by
  Fig. 7 and ``experiments/exp2``;
* heatmaps reuse the black-navy-darkgreen-gold-red map of Fig. 6.
"""
from __future__ import annotations

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


PRIMARY = '#e41a1c'          # the proposed method, in every figure
ALGO_ORDER = ('MA', 'GA', 'Greedy', 'PSO', 'SA')

ALGO_COLORS = {
    'MA': PRIMARY,
    'GA': '#377eb8',
    'Greedy': '#4daf4a',
    'PSO': '#984ea3',
    'SA': '#ff7f00',
}

ALGO_LINESTYLES = {
    'MA': '-',
    'GA': '-',
    'Greedy': '--',
    'PSO': '-.',
    'SA': ':',
}

ALGO_MARKERS = {
    'MA': 'o',
    'GA': 'v',
    'Greedy': 's',
    'PSO': '^',
    'SA': 'D',
}

GROUP_COLORS = {
    'edge': '#1f77b4',
    'node': '#d62728',
}

GROUP_MARKERS = {
    'edge': 'o',
    'node': 's',
}

# Fixed network semantics: sign of an edge and state of a node attribute/label.
STATE = {
    'positive_edge': '#2CA02C',
    'negative_edge': '#D62728',
    'potential_edge': '#B0B0B0',
    'plus': '#E41A1C',
    'minus': '#377EB8',
    'potential_node': '#888888',
    'node_ring': '#000000',
    'legacy_potential_node': '#000000',
}

# Non-data ink.
INK = {
    'note': '#444444',
    'minor_tick': '#888888',
    'fallback': '#555555',
    'grid': '#999999',
    'reference_line': '#666666',
}

# Topology figure styles built from STATE.  `weight`/`style` differ only by the
# density of the network being drawn.
TOPOLOGY = {
    'positive_edge': (STATE['positive_edge'], 0.5, '-'),
    'negative_edge': (STATE['negative_edge'], 0.5, '-'),
    'potential_edge': (STATE['potential_edge'], 0.5, '-'),
    'sign': {1: STATE['plus'], -1: STATE['minus'], 0: STATE['potential_node']},
    'cluster_box': {1: STATE['plus'], -1: STATE['minus']},
    'cluster_style': {1: '--', -1: '--'},
    'node_size': 14,
    'show_labels': False,
    'edge_alpha': 0.34,
    'node_linewidth': 0.35,
}
TOPOLOGY_DENSE = dict(TOPOLOGY, **{          # small networks: labelled, thicker
    'positive_edge': (STATE['positive_edge'], 1.0, '-'),
    'negative_edge': (STATE['negative_edge'], 0.8, '--'),
    'potential_edge': (STATE['potential_edge'], 0.7, ':'),
    'cluster_box': {1: INK['fallback'], -1: INK['fallback']},
    'cluster_style': {1: 'dashed', -1: 'dashdot'},
    'node_size': 620,
    'show_labels': True,
    'edge_alpha': 0.85,
    'node_linewidth': 0.6,
})
# The submitted Fig. 9-10 panels drew positive edges in black and potential nodes
# in solid black; kept only for reproducing those exact panels.
TOPOLOGY_LEGACY = {
    'positive_edge': ('black', 1.0, '-'),
    'negative_edge': (STATE['negative_edge'], 0.8, '--'),
    'potential_edge': ((0.25, 0.25, 0.25), 0.7, ':'),
    'sign': {1: STATE['plus'], -1: STATE['minus'],
             0: STATE['legacy_potential_node']},
    'cluster_box': {1: 'gray', -1: 'gray'},
    'cluster_style': {1: 'dashed', -1: 'dashdot'},
    'node_size': 620,
    'show_labels': True,
    'edge_alpha': 0.85,
    'node_linewidth': 0.6,
}

SCAN_COLORS = (
    '#222222',
    '#0072B2',
    '#009E73',
    '#D55E00',
    '#CC79A7',
    '#7A5C00',
)

# Ordered parameters (a scanned ratio, a cost, ...) use a perceptually ordered ramp so
# that the direction of the parameter is readable from the colour itself.
SEQUENCE_CMAP = matplotlib.colormaps["viridis"]


HEAT_CMAP = LinearSegmentedColormap.from_list(
    'black_blue_green_yellow_red',
    ['black', 'navy', 'darkgreen', 'gold', 'red'],
)


def apply_style():
    """Apply the manuscript fonts and defaults once per process."""
    matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
    matplotlib.rcParams['axes.unicode_minus'] = False


def algorithm_line_kwargs(algorithm):
    return {
        'color': ALGO_COLORS.get(algorithm, INK['fallback']),
        'linestyle': ALGO_LINESTYLES.get(algorithm, '-'),
        'marker': ALGO_MARKERS.get(algorithm, 'o'),
        'linewidth': 2.0 if algorithm == 'MA' else 1.2,
        'zorder': 5 if algorithm == 'MA' else 3,
    }


def topology_style(dense=False, legacy=False):
    """The single accessor for network-drawing colours."""
    if legacy:
        return TOPOLOGY_LEGACY
    return TOPOLOGY_DENSE if dense else TOPOLOGY


def group_line_kwargs(group):
    """Fig. 4 style: coloured line with hollow markers.

    The marker symbol is left to the caller so this helper cannot collide
    with an explicit ``marker=`` argument.
    """
    return {
        'color': GROUP_COLORS.get(group, INK['fallback']),
        'markerfacecolor': 'white',
        'markeredgewidth': 1.6,
        'linewidth': 1.8,
    }

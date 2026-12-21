#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A1 output-partition consistency over the joint (pe, pn) plane.

The manuscript scans pe and pn one at a time.  Because the two scans behave very
differently, this companion experiment evaluates both ratios jointly on a grid
over [0, 0.5] with step 0.05, so the consistency surface can be read directly
instead of being inferred from two crossing curves.

For every (pe, pn) cell, K potential-state configurations are drawn on the same
20-node base network with mu1 = mu2 = 0.2, MA is run once per configuration, and
M partition pairs are sampled to give the mean pairwise NMI.  The mean final
energy is reported as a companion panel.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import normalized_mutual_info_score

from communitybalance.generator import generate, inject_potential_states
from communitybalance.ma import MA
from communitybalance.io import write_table
from communitybalance.markers import POTENTIAL_EDGE, POTENTIAL_NODE
from communitybalance.paths import RESULTS_DIR
from communitybalance.plot_style import HEAT_CMAP, SEQUENCE_CMAP, apply_style


BASE_SEED = 42
N_NODES = 20
N_COMMUNITIES = 2
MU = 0.2
R_VALUES = tuple(round(value * 0.05, 2) for value in range(11))
N_CONFIGS = 100
N_PAIRS = 200
POP_SIZE = 200
POOL_SIZE = 100
MAX_GEN = 50
PC = 0.9
PM = 0.1
TOURNAMENT_SIZE = 2
OMEGA = 0.5


def config_seed(pe_index, pn_index, config_id):
    return 4_000_000 + pe_index * 100_000 + pn_index * 1_000 + config_id


def ma_seed(pe_index, pn_index, config_id):
    return 5_000_000 + pe_index * 100_000 + pn_index * 1_000 + config_id


def pair_seed(pe_index, pn_index):
    return 6_000_000 + pe_index * 100 + pn_index


def base_network():
    adjacency, node_attr, _, edge_mask = generate(
        num_nodes=N_NODES, num_communities=N_COMMUNITIES,
        mu1=MU, mu2=MU, pe=0.0, pn=0.0, seed=BASE_SEED,
    )
    return adjacency, node_attr, edge_mask


def make_problem(pe, pn, pe_index, pn_index, config_id):
    adjacency_base, node_attr_base, edge_mask = base_network()
    rng = np.random.RandomState(config_seed(pe_index, pn_index, config_id))
    adjacency, node_attr = inject_potential_states(
        adjacency_base, node_attr_base, pe=pe, pn=pn, rng=rng,
    )
    edge_potential = int(np.sum(adjacency[np.triu_indices(N_NODES, 1)] == POTENTIAL_EDGE))
    node_potential = int(np.sum(node_attr == POTENTIAL_NODE))
    return adjacency, node_attr, edge_mask, pe, pn, edge_potential, node_potential


def run_one(task):
    pe, pn, pe_index, pn_index, config_id, pop_size, max_gen = task
    adjacency, node_attr, edge_mask, pe, pn, edge_potential, node_potential = make_problem(
        pe, pn, pe_index, pn_index, config_id,
    )
    seed = ma_seed(pe_index, pn_index, config_id)
    solution, total_energy, edge_energy, node_energy = MA(
        adjacency, node_attr=node_attr, edge_mask=edge_mask, omega=OMEGA,
        pop_size=pop_size, pool_size=POOL_SIZE, max_gen=max_gen,
        pc=PC, pm=PM, tournament_size=TOURNAMENT_SIZE, seed=seed,
    ).run()
    return {
        'pe': float(pe),
        'pn': float(pn),
        'config_id': config_id,
        'config_seed': config_seed(pe_index, pn_index, config_id),
        'ma_seed': seed,
        'edge_potential': edge_potential,
        'node_potential': node_potential,
        'total_energy': float(total_energy),
        'edge_energy': float(edge_energy),
        'node_energy': float(node_energy),
        'solution': ' '.join(str(int(value)) for value in solution),
    }


def parse_solution(text):
    return np.fromstring(text, sep=' ', dtype=int)


def sample_pairs(n_solutions, n_pairs, seed):
    all_pairs = [(i, j) for i in range(n_solutions) for j in range(i + 1, n_solutions)]
    rng = np.random.RandomState(seed)
    selected = rng.choice(len(all_pairs), size=n_pairs, replace=True)
    return [all_pairs[int(index)] for index in selected]


def write_csv(path, rows, fieldnames):
    """Emit a standard data file (communitybalance.io.write_table)."""
    write_table(path, rows, fieldnames)


def _is_dark(values, column, value):
    """Pick a readable annotation colour for the shared heat colormap."""
    panel = np.asarray(values[column], dtype=float)
    low, high = float(panel.min()), float(panel.max())
    if high <= low:
        return True
    return (value - low) / (high - low) < 0.55


def describe(nmi, std, ratios):
    """Derived statements the manuscript can quote directly from the surface."""
    interior = std[:, 1:] if std.shape[1] > 1 else std
    spread = []
    for j in range(len(ratios)):
        column = nmi[:, j]
        spread.append(float(column.max() - column.min()))
    return {
        'mean_nmi_range': f'{nmi.min():.4f} - {nmi.max():.4f}',
        'pairwise_std_range_pn_gt_0': f'{interior.min():.4f} - {interior.max():.4f}',
        'column_spread_across_pe_max': f'{max(spread):.4f} at pn={ratios[int(np.argmax(spread))]:.2f}',
        'column_spread_across_pe_median': f'{float(np.median(spread)):.4f}',
        'nmi_at_pe0_pn005': f'{nmi[0, 1]:.4f}' if nmi.shape[1] > 1 else 'n/a',
        'nmi_plateau_pn_ge_030': f'{nmi[:, 6:].mean():.4f}' if nmi.shape[1] > 6 else 'n/a',
    }


def plot_consistency_lines(nmi_matrix, values, path):
    """Main 1A figure: mean pairwise NMI against p_e, one line per p_n.

    The same 11x11 surface as the heatmap, read along the p_e axis.  A heatmap hides
    which of the two potential ratios drives the loss of consistency; plotting p_e on
    the abscissa with one curve per p_n makes the answer direct: the curves are almost
    horizontal, so p_n sets the level and p_e barely moves it.
    """
    apply_style()
    pe_axis = np.asarray(values["pe"], dtype=float)
    pn_axis = np.asarray(values["pn"], dtype=float)
    n_curves = len(pn_axis)
    colours = [SEQUENCE_CMAP(0.06 + 0.88 * index / max(1, n_curves - 1))
               for index in range(n_curves)]

    figure, axis = plt.subplots(figsize=(6.6, 4.4))
    for row, pn in enumerate(pn_axis):
        axis.plot(
            pe_axis, nmi_matrix[:, row],
            color=colours[row], marker="o", markersize=3.4,
            linewidth=1.25, label=rf"$p_n$ = {pn:.2f}",
        )
    axis.set_xlabel(r"Potential-edge ratio $p_e$")
    axis.set_ylabel("Mean pairwise NMI")
    axis.set_xlim(pe_axis[0] - 0.01, pe_axis[-1] + 0.01)
    axis.set_ylim(0.0, 1.05)
    axis.set_xticks(pe_axis)
    axis.set_xticklabels([f"{value:.2f}" for value in pe_axis], fontsize=7, rotation=45)
    axis.grid(True, linestyle="--", alpha=0.28)
    axis.tick_params(labelsize=8)
    axis.legend(fontsize=7.0, ncol=4, loc="upper center",
                bbox_to_anchor=(0.5, -0.22), frameon=False,
                handlelength=1.5, columnspacing=1.1)
    axis.set_title("Output-partition consistency of MA\n"
                   rf"$\mu_1=\mu_2={MU}$, $V={N_NODES}$, $\omega={OMEGA}$",
                   fontsize=9)
    figure.tight_layout()
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def draw(output_dir, nmi_matrix, std_matrix, values):
    """Write the manuscript figure and the heatmap diagnostics.

    ``a1_consistency_lines.png`` is the Fig. 4 replacement (NMI against p_e, one
    curve per p_n); the two heatmaps are kept as diagnostics of the same surface.
    ``std_matrix`` is accepted for the shared call signature but is not needed by
    the line chart, whose dispersion stays in ``a1_heatmap.csv``.
    """
    del std_matrix
    heatmap_dir = (output_dir.parent / 'diagnostics' / 'heatmap_pe_pn'
                   if output_dir.name == 'official' else output_dir)
    heatmap_dir.mkdir(parents=True, exist_ok=True)
    plot_heatmap(nmi_matrix, values, heatmap_dir / 'a1_consistency_heatmap.png',
                 layout='wide')
    plot_heatmap(nmi_matrix, values, heatmap_dir / 'a1_consistency_heatmap_single.png',
                 layout='single')
    plot_consistency_lines(nmi_matrix, values, output_dir / 'a1_consistency_lines.png')
    print('line chart ->', (output_dir / 'a1_consistency_lines.png').resolve())
    print('heatmaps   ->', heatmap_dir.resolve())


def plot_heatmap(matrix, values, path, layout='wide'):
    """Draw the joint (pe, pn) consistency heatmaps.

    layout='wide'   two panels (consistency + energy), full text width;
    layout='single' the consistency panel alone, sized for one manuscript column.
    """
    apply_style()
    pe_axis = np.asarray(values['pe'], dtype=float)
    pn_axis = np.asarray(values['pn'], dtype=float)
    pe_half = (pe_axis[1] - pe_axis[0]) / 2.0 if len(pe_axis) > 1 else 0.5
    pn_half = (pn_axis[1] - pn_axis[0]) / 2.0 if len(pn_axis) > 1 else 0.5
    if layout == 'single':
        figure, axes = plt.subplots(1, 1, figsize=(4.6, 3.9))
        axes = [axes]
        titles = ('Mean pairwise NMI (consistency)',)
        formats = ('{:.2f}',)
        columns = ('nmi',)
    else:
        figure, axes = plt.subplots(1, 2, figsize=(12.4, 5.4))
        titles = ('Mean pairwise NMI (consistency)', 'Mean final energy H')
        formats = ('{:.2f}', '{:.0f}')
        columns = ('nmi', 'energy')
    for axis, title, column, fmt in zip(axes, titles, columns, formats):
        source = values[column]
        image = axis.imshow(source, origin='lower', cmap=HEAT_CMAP,
                            extent=(pn_axis[0] - pn_half, pn_axis[-1] + pn_half,
                                    pe_axis[0] - pe_half, pe_axis[-1] + pe_half),
                            aspect='auto')
        if column == 'nmi':
            image.set_clim(0.0, 1.0)
        figure.colorbar(image, ax=axis, label=title)
        for i in range(len(pe_axis)):
            for j in range(len(pn_axis)):
                axis.text(pn_axis[j], pe_axis[i], fmt.format(source[i, j]),
                          ha='center', va='center',
                          fontsize=4.4 if layout == 'single' else 5.5,
                          color='white' if _is_dark(values, column, source[i, j]) else 'black')
        axis.set_xlabel('Potential-node ratio pn')
        axis.set_ylabel('Potential-edge ratio pe')
        axis.set_title(title, fontsize=11)
        axis.set_xticks(pn_axis[::max(1, len(pn_axis) // 10)])
        axis.set_yticks(pe_axis[::max(1, len(pe_axis) // 10)])
        axis.tick_params(labelsize=7)
    subtitle = (f'mu1=mu2={MU}, V={N_NODES}, omega={OMEGA}, '
                f'K={values["n_configs"]} configurations per cell, '
                f'M={values["n_pairs"]} pairs per cell')
    if layout == 'single':
        # the parameter line belongs in the caption at this size; a two-line title
        # would be clipped inside one manuscript column
        axes[0].set_title('A1 consistency over the joint (pe, pn) plane', fontsize=8.5)
        figure.tight_layout()
    else:
        figure.suptitle('A1 output-partition consistency over the joint (pe, pn) plane\n'
                        + subtitle, fontsize=12)
        figure.tight_layout(rect=(0, 0, 1, 0.9))
    figure.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(figure)


def parse_args():
    parser = argparse.ArgumentParser(description='A1 joint (pe, pn) consistency heatmap')
    parser.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 1) // 2))
    parser.add_argument('--configs-per-cell', type=int, default=N_CONFIGS)
    parser.add_argument('--pairs-per-cell', type=int, default=N_PAIRS)
    parser.add_argument('--output-dir',
                        default=str(RESULTS_DIR / 'exp1' / 'a1' / 'official'))
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--replot', action='store_true',
                        help='redraw the figure from a1_heatmap.csv without recomputing')
    return parser.parse_args()


def replot_from_csv(output_dir):
    """Redraw the heatmap from stored cell statistics."""
    with (output_dir / 'a1_heatmap.csv').open('r', encoding='utf-8', newline='') as handle:
        rows = list(csv.DictReader(handle))
    pe_values = sorted({float(row['pe']) for row in rows})
    pn_values = sorted({float(row['pn']) for row in rows})
    lookup = {(float(row['pe']), float(row['pn'])): row for row in rows}
    nmi = np.zeros((len(pe_values), len(pn_values)))
    energy = np.zeros_like(nmi)
    std = np.zeros_like(nmi)
    for i, pe in enumerate(pe_values):
        for j, pn in enumerate(pn_values):
            row = lookup[(pe, pn)]
            nmi[i, j] = float(row['mean_nmi'])
            energy[i, j] = float(row['mean_energy'])
    std = np.zeros_like(nmi)
    metadata = json.loads((output_dir / 'a1_heatmap_metadata.json').read_text(encoding='utf-8'))
    grid = metadata['grid']
    for i, pe in enumerate(pe_values):
        for j, pn in enumerate(pn_values):
            std[i, j] = float(lookup[(pe, pn)]['std_nmi'])
    draw(
        output_dir,
        nmi,
        std,
        {
            'pe': pe_values, 'pn': pn_values, 'nmi': nmi, 'energy': energy,
            'n_configs': grid['configurations_per_cell'],
            'n_pairs': grid['pairs_per_cell'],
        },
    )


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.replot:
        replot_from_csv(output_dir)
        return

    ratios = (0.0, 0.25, 0.5) if args.quick else R_VALUES
    n_configs = 4 if args.quick else args.configs_per_cell
    n_pairs = 6 if args.quick else args.pairs_per_cell
    pop_size = 20 if args.quick else POP_SIZE
    max_gen = 3 if args.quick else MAX_GEN

    tasks = [
        (pe, pn, pe_index, pn_index, config_id, pop_size, max_gen)
        for pe_index, pe in enumerate(ratios)
        for pn_index, pn in enumerate(ratios)
        for config_id in range(n_configs)
    ]

    started = time.time()
    rows = []
    workers = 1 if args.quick else max(1, args.workers)
    if workers == 1:
        rows = [run_one(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(run_one, task) for task in tasks]
            for future in as_completed(futures):
                rows.append(future.result())

    rows.sort(key=lambda row: (row['pe'], row['pn'], row['config_id']))
    write_csv(
        output_dir / 'a1_heatmap_trials.csv',
        rows,
        ['pe', 'pn', 'config_id', 'config_seed', 'ma_seed', 'edge_potential',
         'node_potential', 'total_energy', 'edge_energy', 'node_energy', 'solution'],
    )

    nmi_matrix = np.zeros((len(ratios), len(ratios)))
    std_matrix = np.zeros((len(ratios), len(ratios)))
    energy_matrix = np.zeros((len(ratios), len(ratios)))
    cell_rows = []
    pair_rows = []
    for pe_index, pe in enumerate(ratios):
        for pn_index, pn in enumerate(ratios):
            cell = sorted(
                [row for row in rows if row['pe'] == pe and row['pn'] == pn],
                key=lambda row: row['config_id'],
            )
            nmis = []
            for pair_id, (i, j) in enumerate(
                sample_pairs(len(cell), n_pairs, pair_seed(pe_index, pn_index))
            ):
                nmi = float(normalized_mutual_info_score(
                    parse_solution(cell[i]['solution']), parse_solution(cell[j]['solution']),
                ))
                nmis.append(nmi)
                pair_rows.append({
                    'pe': float(pe), 'pn': float(pn), 'pair_id': pair_id,
                    'i': i, 'j': j, 'nmi': nmi,
                })
            energies = [row['total_energy'] for row in cell]
            nmi_matrix[pe_index, pn_index] = float(np.mean(nmis))
            std_matrix[pe_index, pn_index] = float(np.std(nmis))
            energy_matrix[pe_index, pn_index] = float(np.mean(energies))
            cell_rows.append({
                'pe': float(pe),
                'pn': float(pn),
                'n_configs': len(cell),
                'n_pairs': len(nmis),
                'mean_nmi': float(np.mean(nmis)),
                'std_nmi': float(np.std(nmis)),
                'mean_energy': float(np.mean(energies)),
                'std_energy': float(np.std(energies)),
            })

    write_csv(
        output_dir / 'a1_heatmap.csv',
        cell_rows,
        ['pe', 'pn', 'n_configs', 'n_pairs', 'mean_nmi', 'std_nmi', 'mean_energy', 'std_energy'],
    )
    write_csv(output_dir / 'a1_heatmap_pairs.csv', pair_rows, ['pe', 'pn', 'pair_id', 'i', 'j', 'nmi'])

    draw(
        output_dir,
        nmi_matrix,
        std_matrix,
        {
            'pe': np.asarray(ratios, dtype=float),
            'pn': np.asarray(ratios, dtype=float),
            'nmi': nmi_matrix,
            'energy': energy_matrix,
            'n_configs': n_configs,
            'n_pairs': n_pairs,
        },
    )

    metadata = {
        'experiment': '1A output-partition consistency over the joint (pe, pn) plane',
        'paper_section': 'IV-A1',
        'paper_figure': 'fig4.png (line chart: mean NMI vs p_e, one curve per p_n)',
        'network': {
            'nodes': N_NODES, 'communities': N_COMMUNITIES,
            'topology': 'signed complete graph with imbalance noise',
            'mu1': MU, 'mu2': MU, 'base_seed': BASE_SEED,
        },
        'grid': {
            'pe_values': list(ratios),
            'pn_values': list(ratios),
            'step': round(float(ratios[1] - ratios[0]), 4) if len(ratios) > 1 else None,
            'configurations_per_cell': n_configs,
            'pairs_per_cell': n_pairs,
        },
        'ma': {
            'population_size': pop_size, 'pool_size': POOL_SIZE, 'max_generations': max_gen,
            'crossover_probability': PC, 'mutation_probability': PM,
            'tournament_size': TOURNAMENT_SIZE, 'omega': OMEGA,
        },
        'derived': describe(nmi_matrix, std_matrix, ratios),
        'quick_mode': bool(args.quick),
        'elapsed_seconds': round(time.time() - started, 2),
    }
    (output_dir / 'a1_heatmap_metadata.json').write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding='utf-8'
    )
    for key, value in describe(nmi_matrix, std_matrix, ratios).items():
        print(f'  {key}: {value}')


if __name__ == '__main__':
    main()

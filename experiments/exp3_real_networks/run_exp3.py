#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Experiment III - existing signed networks (manuscript IV-C, Table IV).

Protocol as written in the manuscript:

* four inputs: SPP, ISN (illustrative signed network), EGFR and Macrophage.
  Their relational topology and edge signs come from the published networks and
  the node attribute signs are the artificial ones produced by the three
  pre-partitioning runs of Section IV-C (see tools/data/generate_classified.py,
  omega 0.5, population 200, mating pool 100, 80 generations, lowest-energy
  partition kept).
* pe = pn = 0.2 fixed; mu1 scanned with mu2 = 0 and mu2 scanned with mu1 = 0,
  step 0.1 over 0-0.4; five independent runs per configuration; mean and minimum
  of the final energy reported.
* order of the two perturbation steps follows the text: sign flips first
  (mu1/mu2), potential states afterwards (pe/pn), with E_mask untouched.
* the five algorithms and their parameters are exactly Table I, the same set used
  by experiment IV-A2.

Every run also reports the number of assessed candidate solutions so the table can
be read together with the computational budget, and the wall-clock time.

Audit of the collaborator's own scripts (archive/code_process/20261209_cleanup/other/data_code/) is recorded in
experiments/exp3_real_networks/README.md; this file is the interfaced, paper-literal
replacement for experiment_algorithm_comparison.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from communitybalance.io import write_table
from communitybalance.energy import energy, interaction_matrix
from communitybalance.generator import inject_potential_states
from communitybalance.ma import CommunityBalanceMA
from communitybalance.paths import DATA_DIR, RESULTS_DIR
from communitybalance.solvers import GASolver, GreedySolver, PSOSolver, SASolver

sys.stdout.reconfigure(line_buffering=True) if hasattr(sys.stdout, 'reconfigure') else None

BASE_SEED = 42
DISTORTION_SEED = 100
OMEGA = 0.5
PE = 0.2
PN = 0.2
MU_VALUES = (0.0, 0.1, 0.2, 0.3, 0.4)
N_TRIALS = 5
ALGORITHMS = ('MA', 'GA', 'Greedy', 'PSO', 'SA')

SA_T0 = 1.0
SA_T_MIN = 1e-6

# Table I of the manuscript, taken literally.  The mating pool is not printed in
# Table I, so it equals the population size, which keeps |P_off| = S_pop as
# Algorithm 1 assumes.
TABLE_I = {
    'MA': {'pop_size': 50, 'pool_size': 50, 'max_gen': 50, 'pc': 0.9, 'pm': 0.1,
           'tournament_size': 2, 'use_delta_local_search': True},
    'GA': {'pop_size': 50, 'pool_size': 50, 'max_gen': 50, 'pc': 0.9, 'pm': 0.1,
           'tournament_size': 2},
    'Greedy': {'max_restarts': 5, 'max_sweeps': 1},
    'PSO': {'n_particles': 100, 'max_iter': 50},
    'SA': {'max_iter': 2500, 'T0': SA_T0, 'T_min': SA_T_MIN,
           'alpha': float((SA_T_MIN / SA_T0) ** (1.0 / 2500.0))},
}

NETWORK_FILES = {
    'SPP': 'SPP(1)_classified.txt',
    'ISN': 'illustrate(1)_classified.txt',
    'EGFR': 'EGFR_symm(1)_adj_mat_classified.txt',
    'Macrophage': 'macrophage_symm_adj_mat_classified.txt',
}
PROCESSED_DIR = DATA_DIR / 'processed'
OUTPUT_DIR = RESULTS_DIR / 'exp3_real_networks' / 'official'


def load_classified_network(filepath):
    """Read an (n+1) x n classified file: n adjacency rows plus one attribute row."""
    raw = np.loadtxt(filepath, dtype=float)
    v = raw.shape[1]
    if raw.shape[0] == v + 1:
        A = raw[:-1].copy()
        N = raw[-1].copy()
    else:
        A = raw.copy()
        N = np.ones(v, dtype=float)
    E_mask = (A != 0)
    return A, N, E_mask


def flip_signs(A, N, mu1, mu2, rng):
    """Apply the imbalance perturbation of Section IV-C to existing signs only."""
    A_flip = np.array(A, dtype=float, copy=True)
    N_flip = np.array(N, dtype=float, copy=True)
    if mu1 > 0:
        rows, cols = np.triu_indices(A_flip.shape[0], k=1)
        for i, j in zip(rows, cols):
            if rng.random() < mu1 and A_flip[i, j] in (-1.0, 1.0):
                A_flip[i, j] = -A_flip[i, j]
                A_flip[j, i] = A_flip[i, j]
    if mu2 > 0:
        for i in range(N_flip.size):
            if rng.random() < mu2 and N_flip[i] in (-1.0, 1.0):
                N_flip[i] = -N_flip[i]
    return A_flip, N_flip


def build_instance(filepath, mu1, mu2, trial):
    """Return the processed (A, N, E_mask) of one configuration and trial."""
    A, N, E_mask = load_classified_network(filepath)
    rng = np.random.RandomState(DISTORTION_SEED + trial)
    A_flip, N_flip = flip_signs(A, N, mu1, mu2, rng)
    A_pot, N_pot = inject_potential_states(A_flip, N_flip, pe=PE, pn=PN, rng=rng)
    return A_pot, N_pot, E_mask


SOLVER_CLASSES = {'MA': CommunityBalanceMA, 'GA': GASolver, 'Greedy': GreedySolver,
                  'PSO': PSOSolver, 'SA': SASolver}


def run_cell(task):
    """Solve one (network, algorithm, mu, trial) cell and report its cost."""
    net_name, algorithm, scan_type, mu_value, trial = task
    mu1 = mu_value if scan_type == 'mu1' else 0.0
    mu2 = 0.0 if scan_type == 'mu1' else mu_value
    A, N, E_mask = build_instance(PROCESSED_DIR / NETWORK_FILES[net_name], mu1, mu2, trial)
    params = dict(TABLE_I[algorithm])
    solver = SOLVER_CLASSES[algorithm](
        A, node_attr=N, edge_mask=E_mask, omega=OMEGA,
        seed=BASE_SEED + trial, **params)
    started = time.perf_counter()
    S, H, Ee, En = solver.run()
    wall = float(time.perf_counter() - started)
    return {
        'network': net_name, 'algorithm': algorithm, 'scan': scan_type,
        'mu': float(mu_value), 'trial': trial,
        'final_energy': float(H), 'edge_energy': float(Ee), 'node_energy': float(En),
        'n_assessments': int(solver.n_assessments),
        'n_energy_calls': int(solver.n_energy_calls),
        'n_neighbor_checks': int(getattr(solver, 'n_neighbor_checks', 0)),
        'restarts_used': int(getattr(solver, 'restarts_used', 0)),
        'wall_seconds': wall,
        'solution': ' '.join(str(int(value)) for value in np.asarray(S).ravel()),
    }


def network_summary():
    info = {}
    for name, filename in NETWORK_FILES.items():
        A, N, E_mask = load_classified_network(PROCESSED_DIR / filename)
        tri = np.triu(np.ones(A.shape, dtype=bool), 1)
        info[name] = {
            'nodes': int(A.shape[0]),
            'edges': int(np.sum(E_mask & tri)),
            'positive_edges': int(np.sum((A == 1) & tri)),
            'negative_edges': int(np.sum((A == -1) & tri)),
            'plus_attributes': int(np.sum(N == 1)),
            'minus_attributes': int(np.sum(N == -1)),
        }
    return info


def aggregate(rows):
    buckets = {}
    for row in rows:
        buckets.setdefault((row['network'], row['algorithm'], row['scan'], row['mu']),
                           []).append(row)
    return buckets


def summarise(bucket_rows):
    """One row per (network, algorithm, scan, mu): the data behind Table III."""
    rows = []
    for (network, algorithm, scan, mu), items in sorted(bucket_rows.items()):
        energies = [item['final_energy'] for item in items]
        rows.append({
            'network': network,
            'algorithm': algorithm,
            'scan': scan,
            'mu': float(mu),
            'n_runs': len(items),
            'mean_energy': float(np.mean(energies)),
            'min_energy': float(np.min(energies)),
            'max_energy': float(np.max(energies)),
            'std_energy': float(np.std(energies)),
            'mean_edge_energy': float(np.mean([item['edge_energy'] for item in items])),
            'mean_node_energy': float(np.mean([item['node_energy'] for item in items])),
            'mean_assessments': float(np.mean([item['n_assessments'] for item in items])),
            'mean_wall_seconds': float(np.mean([item['wall_seconds'] for item in items])),
        })
    return rows


SUMMARY_FIELDS = ['network', 'algorithm', 'scan', 'mu', 'n_runs', 'mean_energy',
                  'min_energy', 'max_energy', 'std_energy', 'mean_edge_energy',
                  'mean_node_energy', 'mean_assessments', 'mean_wall_seconds']


def write_latex_fragment(summary_rows, output_path, scan_type, table_networks):
    """Presentation only: the Table III fragment. Data lives in the CSV."""
    lines = [
        "% generated by experiments/exp3_real_networks/run_exp3.py",
        "%% cells: mean over minimum of the final energy, %d runs per cell" % (
            max(row['n_runs'] for row in summary_rows) if summary_rows else 0),
        "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}l l c c c c c@{}}",
        "\\hline",
        f"Network & Algorithm & \\multicolumn{{5}}{{c}}{{Scanned parameter ${scan_type}$}} \\\\",
        "\\cline{3-7}",
        " &  & 0 & 0.1 & 0.2 & 0.3 & 0.4 \\\\",
        "\\hline",
    ]
    lookup = {(row['network'], row['algorithm'], row['scan'], row['mu']): row
              for row in summary_rows}
    for network in table_networks:
        first = True
        for algorithm in ALGORITHMS:
            cells = []
            for mu in MU_VALUES:
                row = lookup.get((network, algorithm, scan_type, float(mu)))
                cells.append('' if row is None
                             else f"\\shortstack{{{row['mean_energy']:.1f}\n{row['min_energy']:.1f}}}")
            label = network if first else ''
            lines.append(f" {label} & {algorithm} & " + " & ".join(cells) + " \\\\")
            first = False
        lines.append("\\noalign{\\vskip 1.5pt}\\cline{1-7}")
    lines += ["\\hline", "\\end{tabular*}", ""]
    output_path.write_text("\n".join(lines), encoding='utf-8')
    return output_path


def main():
    parser = argparse.ArgumentParser(description='Experiment III on existing signed networks')
    parser.add_argument('--networks', nargs='*', default=list(NETWORK_FILES),
                        choices=list(NETWORK_FILES))
    parser.add_argument('--table-networks', nargs='*', default=['EGFR', 'Macrophage'],
                        help='networks written to the Table III LaTeX fragment')
    parser.add_argument('--trials', type=int, default=N_TRIALS)
    parser.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 1) // 2))
    parser.add_argument('--output-dir', default=str(OUTPUT_DIR))
    parser.add_argument('--quick', action='store_true', help='SPP and ISN only, one trial')
    args = parser.parse_args()

    networks = ['SPP', 'ISN'] if args.quick else list(args.networks)
    trials = 1 if args.quick else args.trials
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tasks = [(name, algorithm, scan, mu, trial)
             for name in networks
             for algorithm in ALGORITHMS
             for scan in ('mu1', 'mu2')
             for mu in MU_VALUES
             for trial in range(trials)]

    info = network_summary()
    print('=' * 96)
    print('  Experiment III - existing signed networks (manuscript IV-C)')
    print('=' * 96)
    for name in networks:
        item = info[name]
        print(f"  {name:>11}  V={item['nodes']:4d}  E={item['edges']:5d} "
              f"(+{item['positive_edges']:4d}/-{item['negative_edges']:4d})  "
              f"N+{item['plus_attributes']:4d}/N-{item['minus_attributes']:4d}")
    print(f"  tasks={len(tasks)}  workers={args.workers}  trials={trials}")
    print('=' * 96)

    started = time.time()
    rows = []
    if args.quick or args.workers == 1:
        rows = [run_cell(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(run_cell, task) for task in tasks]
            for done, future in enumerate(as_completed(futures), 1):
                rows.append(future.result())
                if done % 100 == 0 or done == len(tasks):
                    print(f'[progress] {done}/{len(tasks)}  {time.time()-started:.0f}s', flush=True)

    bucket_rows = aggregate(rows)
    fields = [key for key in rows[0] if key != 'scheme']
    write_table(output_dir / 'exp3_trials.csv', rows, fields)
    summary_rows = summarise(bucket_rows)
    write_table(output_dir / 'exp3_scan_summary.csv', summary_rows, SUMMARY_FIELDS)

    table_networks = [n for n in args.table_networks if n in networks] or networks
    for scan in ('mu1', 'mu2'):
        write_latex_fragment([row for row in summary_rows if row['scan'] == scan],
                             output_dir / f'table_iii_{scan}.tex', scan, table_networks)
        print(f"  {scan}: exp3_scan_summary.csv rows="
              f"{sum(1 for row in summary_rows if row['scan'] == scan)}")

    metadata = {
        'experiment': 'Experiment III - existing signed networks',
        'paper_section': 'IV-C',
        'paper_table': 'Table IV',
        'inputs': {name: info[name] for name in networks},
        'input_construction': ('edge signs and node attribute signs of the published '
                              'networks, attribute signs produced by three MA '
                              'pre-partitioning runs (omega 0.5, pop 200, pool 100, '
                              'gen 80) - tools/data/generate_classified.py'),
        'perturbation': {'mu_scanned': list(MU_VALUES), 'mu_other_end': 0.0,
                         'pe': PE, 'pn': PN,
                         'order': 'sign flips (mu) then potential states (pe, pn)',
                         'edge_mask_untouched': True},
        'algorithm_parameters': TABLE_I,
        'runs_per_configuration': trials,
        'seed_scheme': {'algorithm': 'BASE_SEED + trial',
                        'perturbation': 'DISTORTION_SEED + trial'},
        'quick_mode': bool(args.quick),
        'elapsed_seconds': float(time.time() - started),
    }
    (output_dir / 'exp3_metadata.json').write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'elapsed {time.time()-started:.0f}s -> {output_dir.resolve()}')


if __name__ == '__main__':
    main()

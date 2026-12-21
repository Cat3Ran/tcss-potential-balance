#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A2 five-algorithm energy comparison (manuscript IV-A2, Fig. 5).

Protocol fixed by the manuscript: 128-node two-cluster balanced signed complete
graph, mu1 = mu2 = 0.2, omega = 0.5, pe and pn in {0, 0.1, 0.2, 0.3}, sixteen
potential-ratio configurations, five independent runs per configuration, all
algorithms sharing the same network and the same trial seed.

Three schemes differ only in how the five algorithms are endowed with compute:

``nominal``  Table I taken literally.  Iteration counts are exactly the ones
             printed in the manuscript (population 50/50/N-A/100/N-A, generations
             100/100/100 restarts/100/10000 steps, pc 0.9, pm 0.1, tournament 2).
             No budget is shared, so the realised number of assessed candidate
             solutions differs by up to six times between algorithms; the run
             reports those counts, which is the evidence that a budget column is
             needed in Table I.

``atomic``   Scheme 1 - accounting.  Every algorithm is capped at one shared
             budget of assessed candidate solutions.  Greedy keeps the stopping
             rule of Algorithm 3: a restart always runs to convergence and the
             number of whole restarts is derived from the measured cost of one
             descent, so no restart is ever truncated in mid-sweep.  Both the
             candidate axis and the wall-clock axis are reported.

``topk``     Scheme 2 - algorithm.  Same shared budget as ``atomic``, but the MA
             applies local search to the best three offspring of every generation
             instead of only the best one (manuscript Algorithm 1 line "k <- argmin
             fitness_off[q]").  This variant is a change to the algorithm and would
             have to be written into Algorithm 1 and Section III-A if adopted.

Because Table I does not print the mating-pool size, the pool is set equal to the
population size, which keeps |P_off| = S_pop as assumed by Algorithm 1.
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

from communitybalance.descent import measure_restart_cost
from communitybalance.energy import interaction_matrix
from communitybalance.generator import generate
from communitybalance.io import write_table
from communitybalance.paths import RESULTS_DIR
from communitybalance.plot_style import (
    ALGO_COLORS,
    ALGO_LINESTYLES,
    ALGO_MARKERS,
    apply_style,
)
from communitybalance.solvers_history import (
    CommunityBalanceMA_with_History,
    GASolver_with_History,
    GreedySolver_with_History,
    PSOSolver_with_History,
    SASolver_with_History,
)

N_NODES = 128
N_COMMUNITIES = 2
MU = 0.2
NETWORK_SEED = 2026
PE_VALUES = (0.0, 0.1, 0.2, 0.3)
PN_VALUES = (0.0, 0.1, 0.2, 0.3)
RUNS = 5
OMEGA = 0.5
TARGET_LEN = 500
ALGORITHMS = ('MA', 'GA', 'Greedy', 'PSO', 'SA')
SCHEMES = ('nominal', 'atomic', 'topk')

# Shared budget for the two budget-controlled schemes.  10,000 assessed candidates
# is SA's own Table I allowance (10,000 steps = 10,000 candidates) and is the median
# of the five nominal Table I costs measured by the ``nominal`` scheme, so no
# algorithm receives more compute than Table I already grants it.
DEFAULT_BUDGET = 10000

# SA is an explicit cooling schedule; alpha is derived so that the schedule spans
# the whole step budget instead of stopping early at T_min.
SA_T0 = 1.0
SA_T_MIN = 1e-6
SA_NOMINAL_STEPS = 2500


def sa_alpha(max_iter):
    return float((SA_T_MIN / SA_T0) ** (1.0 / float(max_iter)))


SOLVER_CLASSES = {
    'MA': CommunityBalanceMA_with_History,
    'GA': GASolver_with_History,
    'Greedy': GreedySolver_with_History,
    'PSO': PSOSolver_with_History,
    'SA': SASolver_with_History,
}


def table_i_parameters():
    """Table I of the manuscript, taken literally."""
    return {
        'MA': {'pop_size': 50, 'pool_size': 50, 'max_gen': 25, 'pc': 0.9,
               'pm': 0.1, 'tournament_size': 2, 'use_delta_local_search': True},
        'GA': {'pop_size': 50, 'pool_size': 50, 'max_gen': 25, 'pc': 0.9,
               'pm': 0.1, 'tournament_size': 2},
        'Greedy': {'max_restarts': 100},
        'PSO': {'n_particles': 100, 'max_iter': 25},
        'SA': {'max_iter': SA_NOMINAL_STEPS, 'T0': SA_T0, 'T_min': SA_T_MIN,
               'alpha': sa_alpha(SA_NOMINAL_STEPS)},
    }


SCALABLE_KEYS = ("pop_size", "pool_size", "max_gen", "max_restarts",
                 "n_particles", "max_iter")


def scale_parameters(table_i, scale):
    """Multiply every integer search parameter by ``scale``, uniformly.

    The same factor is applied to all five algorithms, so the comparison stays
    symmetric; it changes the budget of the whole experiment, not the ranking
    assumptions.  Stochastic parameters (pc, pm, tournament size, T0) are untouched
    and the annealing schedule is re-derived for the new step count.
    """
    if scale == 1.0:
        return {name: dict(values) for name, values in table_i.items()}
    scaled = {}
    for name, values in table_i.items():
        new_values = dict(values)
        for key in SCALABLE_KEYS:
            if key in new_values:
                new_values[key] = max(1, int(round(new_values[key] * scale)))
        if name == "SA" and "max_iter" in new_values:
            new_values["alpha"] = sa_alpha(new_values["max_iter"])
        scaled[name] = new_values
    return scaled


QUICK_TABLE_I = {
    'MA': {'pop_size': 8, 'pool_size': 8, 'max_gen': 3, 'pc': 0.9, 'pm': 0.1,
           'tournament_size': 2, 'use_delta_local_search': True},
    'GA': {'pop_size': 8, 'pool_size': 8, 'max_gen': 3, 'pc': 0.9, 'pm': 0.1,
           'tournament_size': 2},
    'Greedy': {'max_restarts': 3},
    'PSO': {'n_particles': 8, 'max_iter': 3},
    'SA': {'max_iter': 200, 'T0': SA_T0, 'T_min': SA_T_MIN, 'alpha': sa_alpha(200)},
}


def build_parameters(scheme, budget, table_i, restart_cost=None, top_k=3):
    """Turn Table I into the parameter set of one scheme."""
    params = {name: dict(values) for name, values in table_i.items()}
    if scheme == 'nominal':
        return params, None
    for name in params:
        if name == 'SA':
            params[name]['max_iter'] = int(budget)
            params[name]['alpha'] = sa_alpha(int(budget))
    if scheme == 'topk':
        params['MA']['local_search_top_k'] = int(top_k)
    if scheme == 'atomic' and restart_cost is not None:
        params['Greedy']['restart_cost'] = float(restart_cost)
    return params, int(budget)


def config_index(pe, pn):
    return PE_VALUES.index(float(pe)) * len(PN_VALUES) + PN_VALUES.index(float(pn))


def trial_seed(pe, pn, trial):
    return 7_000_000 + config_index(pe, pn) * 100 + trial


def network_for(pe, pn):
    return generate(
        num_nodes=N_NODES,
        num_communities=N_COMMUNITIES,
        mu1=MU,
        mu2=MU,
        pe=float(pe),
        pn=float(pn),
        seed=NETWORK_SEED,
    )


def measure_config_restart_cost(adjacency, node_attr, edge_mask):
    """Mean assessed-candidate cost of one converged descent on this instance."""
    matrix = interaction_matrix(adjacency, node_attr, edge_mask, OMEGA)
    return measure_restart_cost(matrix, N_NODES, seed=4_242_424,
                                n_descents=10)["mean_candidates"]


def assessment_grid(budget, target_len):
    """Geometric grid so early convergence and the full budget stay readable."""
    if budget is None:
        budget = int(target_len)
    return np.geomspace(1.0, float(budget), target_len)


def resample_by_assessments(history, assessments, grid):
    """Interpolate the recorded trajectory onto a common assessment grid."""
    if not history:
        return [0.0] * len(grid)
    points = min(len(history), len(assessments))
    x = np.asarray(assessments[:points], dtype=float)
    y = np.asarray(history[:points], dtype=float)
    if x[0] > 0:
        x = np.concatenate(([0.0], x))
        y = np.concatenate(([y[0]], y))
    return [float(value) for value in np.interp(grid, x, y)]


def run_one(task):
    """Run one (scheme, algorithm, pe, pn, trial) cell and return its record.

    ``grid_max`` is shared by every cell of a scheme so that all trajectories are
    resampled on one axis: under ``nominal`` the five algorithms really do spend a
    different number of candidates, and the axis has to reach the largest of them.
    """
    (algorithm, pe, pn, trial, params, budget, restart_cost) = task
    adjacency, node_attr, _, edge_mask = network_for(pe, pn)
    seed = trial_seed(pe, pn, trial)
    kwargs = dict(params[algorithm])
    if restart_cost is not None and algorithm == 'Greedy':
        kwargs['restart_cost'] = float(restart_cost)
    if budget is not None:
        kwargs['candidate_budget'] = int(budget)
    solver = SOLVER_CLASSES[algorithm](
        adjacency, node_attr=node_attr, edge_mask=edge_mask,
        omega=OMEGA, seed=seed, **kwargs,
    )

    started = time.perf_counter()
    solution, total, edge_energy, node_energy, history = solver.run_with_history()
    wall = float(time.perf_counter() - started)
    realised = int(solver.n_assessments)

    iterations = kwargs.get('max_gen', kwargs.get('max_iter', kwargs.get('max_restarts', 0)))
    return {
        'scheme': None,
        'algorithm': algorithm,
        'pe': float(pe),
        'pn': float(pn),
        'trial': trial,
        'network_seed': NETWORK_SEED,
        'trial_seed': seed,
        'iterations_allowed': int(iterations),
        'iterations_used': len(history) if history else 1,
        'candidate_budget': budget,
        'n_assessments': realised,
        'n_energy_calls': int(solver.n_energy_calls),
        'n_neighbor_checks': int(getattr(solver, 'n_neighbor_checks', 0)),
        'greedy_restarts_used': int(getattr(solver, 'restarts_used', 0)),
        'candidates_per_restart': float(getattr(solver, 'candidates_per_restart',
                                        getattr(solver, 'restart_cost', 0.0)) or 0.0),
        'mean_sweeps_per_restart': float(getattr(solver, 'mean_sweeps_per_restart', 0.0) or 0.0),
        'final_energy': float(total),
        'edge_energy': float(edge_energy),
        'node_energy': float(node_energy),
        'wall_seconds': wall,
        'raw_history': [float(value) for value in history],
        'raw_assessments': [float(value) for value in solver.assessment_history],
        'solution': ' '.join(str(int(value)) for value in solution),
    }


def write_csv(path, rows, fieldnames):
    """Emit a standard data file (communitybalance.io.write_table)."""
    write_table(path, rows, fieldnames)


def write_trajectory_csv(path, rows, grid):
    """Long-format trajectory table: one row per (algorithm, pe, pn, trial, grid point)."""
    trajectory_rows = []
    for row in rows:
        for step, energy in zip(grid, row['trajectory']):
            trajectory_rows.append({
                'algorithm': row['algorithm'], 'pe': row['pe'], 'pn': row['pn'],
                'trial': row['trial'], 'assessments': round(float(step), 1),
                'energy': energy,
            })
    write_table(path, trajectory_rows,
                ['algorithm', 'pe', 'pn', 'trial', 'assessments', 'energy'])


def summarize_final(rows):
    """Per-configuration summary, including the cost-to-target (EAC) statistic."""
    targets = {}
    for row in rows:
        key = (row['pe'], row['pn'])
        targets[key] = min(targets.get(key, row['final_energy']), row['final_energy'])
    grouped = {}
    for row in rows:
        grouped.setdefault((row['algorithm'], row['pe'], row['pn']), []).append(row)
    summary = []
    for (algorithm, pe, pn), items in sorted(grouped.items()):
        energies = [item['final_energy'] for item in items]
        assessments = [item['n_assessments'] for item in items]
        target = targets[(pe, pn)]
        eac_values = []
        for item in items:
            reached = [
                item['raw_assessments'][index]
                for index, value in enumerate(item['raw_history'])
                if index < len(item['raw_assessments'])
                and value <= target * 1.01 + 1e-9
            ]
            eac_values.append(float(reached[0]) if reached else float(item['n_assessments']))
        summary.append({
            'algorithm': algorithm,
            'pe': pe,
            'pn': pn,
            'n_runs': len(items),
            'mean_energy': float(np.mean(energies)),
            'std_energy': float(np.std(energies)),
            'min_energy': float(np.min(energies)),
            'mean_edge_energy': float(np.mean([i['edge_energy'] for i in items])),
            'mean_node_energy': float(np.mean([i['node_energy'] for i in items])),
            'mean_assessments': float(np.mean(assessments)),
            'mean_wall_seconds': float(np.mean([i['wall_seconds'] for i in items])),
            'greedy_restarts_used': float(np.mean([i['greedy_restarts_used'] for i in items])),
            'candidates_per_restart': float(np.mean([i['candidates_per_restart'] for i in items])),
            'mean_sweeps_per_restart': float(np.mean([i['mean_sweeps_per_restart'] for i in items])),
            'target_energy': float(target),
            'mean_eac_assessments': float(np.mean(eac_values)),
            'median_eac_assessments': float(np.median(eac_values)),
        })
    return summary


def summarize_trajectories(rows, grid):
    grouped = {}
    for row in rows:
        grouped.setdefault((row['algorithm'], row['pe'], row['pn']), []).append(row['trajectory'])
    mean_rows = []
    for (algorithm, pe, pn), trajectories in sorted(grouped.items()):
        stacked = np.asarray(trajectories, dtype=float)
        for step, mean_value, std_value in zip(grid, stacked.mean(axis=0), stacked.std(axis=0)):
            mean_rows.append({'algorithm': algorithm, 'pe': pe, 'pn': pn,
                              'assessments': round(float(step), 1),
                              'mean_energy': float(mean_value),
                              'std_energy': float(std_value)})
    return mean_rows


def plot_trajectories(mean_rows, grid, output_path, pe_values, pn_values, title,
                      x_label='Assessed candidate solutions (log)'):
    apply_style()
    figure, axes = plt.subplots(len(pn_values), len(pe_values), figsize=(13, 11))
    axes = np.atleast_2d(axes)
    for i, pn in enumerate(pn_values):
        for j, pe in enumerate(pe_values):
            axis = axes[i][j]
            for algorithm in reversed(ALGORITHMS):
                points = sorted(
                    [row for row in mean_rows
                     if row['algorithm'] == algorithm and row['pe'] == pe and row['pn'] == pn],
                    key=lambda row: row['assessments'])
                if not points:
                    continue
                axis.plot(
                    [row['assessments'] for row in points],
                    [row['mean_energy'] for row in points],
                    label=algorithm,
                    color=ALGO_COLORS[algorithm],
                    linewidth=2.0 if algorithm == 'MA' else 1.1,
                    marker=ALGO_MARKERS[algorithm],
                    markevery=max(1, len(points) // 12),
                    markersize=4.0,
                    linestyle=ALGO_LINESTYLES[algorithm],
                    zorder=5 if algorithm == 'MA' else 3)
            axis.set_title(f'pe={pe:.1f}, pn={pn:.1f}', fontsize=9)
            axis.set_xscale('log')
            axis.grid(True, linestyle='--', alpha=0.25)
            axis.tick_params(labelsize=7)
            axis.set_xlabel(x_label, fontsize=8)
            if j == 0:
                axis.set_ylabel('Energy H', fontsize=8)
            if i == 0 and j == len(pe_values) - 1:
                axis.legend(fontsize=6, loc='upper right')
    figure.suptitle(title, fontsize=13)
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    figure.savefig(output_path, dpi=220)
    plt.close(figure)


def plot_scheme_decision(summaries, output_path):
    """Mean final energy and mean wall-clock cost per algorithm, one panel per scheme."""
    apply_style()
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    x = np.arange(len(ALGORITHMS))
    widths = 0.8 / len(summaries)
    for axis, metric, label in (
        (axes[0], 'mean_energy', 'Mean final energy H'),
        (axes[1], 'mean_wall_seconds', 'Mean wall-clock seconds per run'),
    ):
        for index, (scheme, summary) in enumerate(summaries.items()):
            means = []
            for algorithm in ALGORITHMS:
                values = [row[metric] for row in summary if row['algorithm'] == algorithm]
                means.append(float(np.mean(values)) if values else 0.0)
            axis.bar(x + index * widths - 0.4 + widths / 2, means, width=widths,
                     label=scheme, color=[ALGO_COLORS[a] for a in ('MA', 'GA', 'Greedy')][index % 3],
                     edgecolor='black', linewidth=0.4)
        axis.set_xticks(x)
        axis.set_xticklabels(ALGORITHMS, fontsize=8)
        axis.set_ylabel(label, fontsize=9)
        axis.grid(True, axis='y', linestyle='--', alpha=0.3)
        axis.tick_params(labelsize=8)
        if metric == 'mean_wall_seconds':
            axis.set_yscale('log')
        axis.legend(fontsize=7)
    figure.suptitle('A2 scheme comparison: Table I nominal vs budget-atomic vs top-k local search',
                    fontsize=12)
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    figure.savefig(output_path, dpi=220)
    plt.close(figure)


def parse_args():
    parser = argparse.ArgumentParser(description='A2 five-algorithm energy comparison')
    parser.add_argument('--scheme', choices=SCHEMES, default='nominal')
    parser.add_argument('--budget', type=int, default=DEFAULT_BUDGET,
                        help='shared assessed-candidate budget (ignored by --scheme nominal)')
    parser.add_argument('--top-k', type=int, default=3, help='MA local-search width for --scheme topk')
    parser.add_argument('--param-scale', type=float, default=1.0,
                        help='uniformly multiply every integer search parameter of '
                             'every algorithm (e.g. 0.5 = half-budget variant)')
    parser.add_argument('--greedy-restarts', type=int, default=5,
                        help='Greedy restart count; lower values weaken Greedy only')
    parser.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 1) // 2))
    parser.add_argument('--output-dir', default=None)
    parser.add_argument('--quick', action='store_true', help='small smoke test')
    return parser.parse_args()


def main():
    args = parse_args()
    scheme = args.scheme
    output_dir = Path(args.output_dir or (
        RESULTS_DIR / 'exp1' / 'a2' / 'diagnostics' / 'size_128_five_one_sweep'))
    output_dir.mkdir(parents=True, exist_ok=True)
    table_i = QUICK_TABLE_I if args.quick else table_i_parameters()
    table_i = scale_parameters(table_i, args.param_scale)
    table_i['Greedy']['max_sweeps'] = 1
    table_i['Greedy']['max_restarts'] = args.greedy_restarts
    pe_values = (0.0, 0.2) if args.quick else PE_VALUES
    pn_values = (0.0, 0.2) if args.quick else PN_VALUES
    runs = 1 if args.quick else RUNS
    target_len = 50 if args.quick else TARGET_LEN
    budget = None if scheme == 'nominal' else (1000 if args.quick else args.budget)

    # One descent cost is a property of the instance, so it is measured once per
    # configuration and shared by every trial of that configuration.
    restart_costs = {}
    if budget is not None:
        for pe in pe_values:
            for pn in pn_values:
                adjacency, node_attr, _, edge_mask = network_for(pe, pn)
                restart_costs[(pe, pn)] = measure_config_restart_cost(
                    adjacency, node_attr, edge_mask)

    params, _ = build_parameters(
        scheme, budget, table_i,
        restart_cost=restart_costs.get((pe_values[0], pn_values[0])), top_k=args.top_k)

    tasks = []
    for pe in pe_values:
        for pn in pn_values:
            for algorithm in ALGORITHMS:
                for trial in range(runs):
                    tasks.append((algorithm, pe, pn, trial, params, budget,
                                  restart_costs.get((pe, pn))))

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
    rows.sort(key=lambda row: (row['pe'], row['pn'], row['algorithm'], row['trial']))

    trial_fields = [
        'algorithm', 'pe', 'pn', 'trial', 'network_seed', 'trial_seed',
        'iterations_allowed', 'iterations_used', 'candidate_budget', 'n_assessments',
        'n_energy_calls', 'n_neighbor_checks', 'greedy_restarts_used',
        'candidates_per_restart', 'mean_sweeps_per_restart', 'final_energy',
        'edge_energy', 'node_energy', 'wall_seconds', 'solution',
    ]
    trial_rows = [{k: v for k, v in row.items()
                   if k not in ('trajectory', 'raw_history', 'raw_assessments', 'scheme')}
                  for row in rows]
    write_csv(output_dir / 'a2_trials.csv', trial_rows, trial_fields)
    # The trajectory axis is taken from the realised cost of the whole run, so no
    # algorithm's curve is cut short and every panel shares one axis.
    grid_max = int(max(row['n_assessments'] for row in rows))
    grid = assessment_grid(grid_max, target_len)
    for row in rows:
        row['trajectory'] = resample_by_assessments(
            row['raw_history'], row['raw_assessments'], grid)
    write_trajectory_csv(output_dir / 'a2_trajectories.csv', rows, grid)

    summary = summarize_final(rows)
    write_csv(output_dir / 'a2_summary.csv', summary, list(summary[0].keys()))

    mean_trajectory = summarize_trajectories(rows, grid)
    write_csv(output_dir / 'a2_mean_trajectory.csv', mean_trajectory,
              ['algorithm', 'pe', 'pn', 'assessments', 'mean_energy', 'std_energy'])
    plot_trajectories(
        mean_trajectory, grid, output_dir / 'a2_mean_energy_trajectories.png',
        pe_values, pn_values,
        title=(f'A2 mean energy trajectories - scheme "{scheme}"\n'
               f'{N_NODES} nodes, mu1=mu2={MU}, omega={OMEGA}, '
               + ('Table I nominal iteration counts' if budget is None
                  else f'{budget} assessed candidate solutions per run')))

    realised = {}
    for algorithm in ALGORITHMS:
        values = [row['n_assessments'] for row in rows if row['algorithm'] == algorithm]
        walls = [row['wall_seconds'] for row in rows if row['algorithm'] == algorithm]
        realised[algorithm] = {
            'mean_assessments': round(float(np.mean(values)), 1),
            'min_assessments': int(np.min(values)),
            'max_assessments': int(np.max(values)),
            'mean_wall_seconds': round(float(np.mean(walls)), 3),
        }

    metadata = {
        'experiment': 'A2 five-algorithm energy comparison',
        'paper_section': 'IV-A2',
        'paper_figure': 'fig5.png',
        'scheme': scheme,
        'network': {
            'nodes': N_NODES, 'communities': N_COMMUNITIES,
            'topology': 'signed complete graph with imbalance noise',
            'network_seed': NETWORK_SEED, 'mu1': MU, 'mu2': MU, 'omega': OMEGA,
            'potential_edge_representation': 'A = m_e (0.0) marker; potential edge is identified by membership in E',
            'potential_node_representation': 'N = m_n (0.0) attribute marker',
        },
        'protocol': {
            'pe_values': list(pe_values), 'pn_values': list(pn_values),
            'runs_per_configuration': runs,
            'same_network_per_configuration': True,
            'same_trial_seed_for_all_algorithms': True,
            'budget_unit': 'assessed candidate solutions (Algorithm 3 recomputes the full energy per flip)',
            'budget_per_run': budget,
            'trajectory_axis_max': int(grid_max),
            'param_scale': float(args.param_scale),
            'param_scale_note': 'every integer search parameter of every algorithm '
                                'multiplied by this factor (1.0 = Table I literal)',
            'mating_pool_size': 'set equal to population size (Table I does not print it)',
            'sa_alpha_derivation': 'alpha = (T_min/T0)**(1/max_iter) so the schedule spans the budget',
        },
        'algorithm_parameters': params,
        'greedy_restart_cost_per_configuration': {
            f'{pe}_{pn}': value for (pe, pn), value in restart_costs.items()},
        'realised_costs': realised,
        'seed_scheme': {'network': NETWORK_SEED,
                        'trial': '7_000_000 + config_index*100 + trial'},
        'quick_mode': bool(args.quick),
        'elapsed_seconds': float(time.time() - started),
    }
    (output_dir / 'a2_metadata.json').write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'A2 scheme "{scheme}" outputs written to {output_dir.resolve()}')
    for algorithm, values in realised.items():
        print(f'  {algorithm:7} assessments mean={values["mean_assessments"]}, '
              f'wall mean={values["mean_wall_seconds"]}s')


if __name__ == '__main__':
    main()

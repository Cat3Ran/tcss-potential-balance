#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""B2 interaction heatmaps of imbalance and potential-state ratios.

The two scans are mu1 x pn (mu2=0, pe=0) and mu2 x pe (mu1=0, pn=0).
Each grid point uses three independently generated networks and five MA runs
per network, with all per-run values written to CSV.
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

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from communitybalance.generator import generate
from communitybalance.ma import MA
from communitybalance.io import write_table
from communitybalance.paths import RESULTS_DIR
from communitybalance.plot_style import HEAT_CMAP, apply_style


N_NODES = 128
NET_SEEDS = (42, 43, 44)
# Manuscript IV-B2: a 21x21 grid over [0, 0.5] with a step of 0.025.
PARAM_VALUES = tuple(round(float(value), 4) for value in np.linspace(0.0, 0.5, 21))
RUNS_PER_NETWORK = 5
OMEGA = 0.5
SCANS = ("mu2_pn", "mu1_pe")

# Table I of the manuscript: population 50, maximum generation 100, pc 0.9, pm 0.1,
# tournament 2.  Section IV-B2 repeats population 50 and generation 100 explicitly.
# The mating pool is not printed, so it equals the population size.
FULL_MA = {
    "pop_size": 50,
    "pool_size": 50,
    "max_gen": 50,
    "pc": 0.9,
    "pm": 0.1,
    "tournament_size": 2,
    # Algorithm 3 recomputes the full energy per flip; the shared delta primitive in
    # communitybalance.descent gives bit-identical solutions, identical energies and
    # identical assessment counts (tests/test_shared_descent.py) at a fraction of the
    # wall-clock cost, so the production path uses it.
    "use_delta_local_search": True,
}
QUICK_MA = {
    "pop_size": 10,
    "pool_size": 10,
    "max_gen": 2,
    "pc": 0.9,
    "pm": 0.1,
    "tournament_size": 2,
    "use_delta_local_search": True,
}


def scan_params(scan, row, col, param_values):
    """Same-side pairing: the imbalance and the potential ratio of one family.

    ``mu2_pn`` varies the node-attribute flip probability and the potential-node
    ratio with the edge family switched off (mu1 = pe = 0), so only the node term
    is active.  ``mu1_pe`` varies the edge family with the node family switched off.
    """
    if scan == "mu2_pn":
        return 0.0, param_values[row], param_values[col], 0.0
    if scan == "mu1_pe":
        return param_values[row], 0.0, 0.0, param_values[col]
    raise ValueError(f"unknown scan: {scan}")


def ma_seed(scan, net_seed, row, col, trial):
    scan_offset = 0 if scan == "mu2_pn" else 1_000_000
    return (
        10_000_000
        + scan_offset
        + int(net_seed) * 10_000
        + row * 1_000
        + col * 10
        + trial
    )


def run_one(task):
    scan, net_seed, row, col, trial, ma_params, param_values = task
    mu1, mu2, pn, pe = scan_params(scan, row, col, param_values)
    adjacency, node_attr, _, edge_mask = generate(
        num_nodes=N_NODES,
        num_communities=2,
        mu1=mu1,
        mu2=mu2,
        pe=pe,
        pn=pn,
        seed=net_seed,
    )
    started = time.perf_counter()
    solver = MA(
        adjacency,
        node_attr=node_attr,
        edge_mask=edge_mask,
        omega=OMEGA,
        seed=ma_seed(scan, net_seed, row, col, trial),
        **ma_params,
    )
    solution, total, edge_energy, node_energy = solver.run()
    return {
        "scan": scan,
        "net_seed": int(net_seed),
        "trial": trial,
        "row": row,
        "col": col,
        "mu1": float(mu1),
        "mu2": float(mu2),
        "pn": float(pn),
        "pe": float(pe),
        "ma_seed": ma_seed(scan, net_seed, row, col, trial),
        "total_energy": float(total),
        "edge_energy": float(edge_energy),
        "node_energy": float(node_energy),
        "n_assessments": int(solver.n_assessments),
        "wall_seconds": float(time.perf_counter() - started),
        "solution": " ".join(str(int(value)) for value in solution),
    }


def write_csv(path, rows, fieldnames):
    """Emit a standard data file (communitybalance.io.write_table)."""
    write_table(path, rows, fieldnames)


def summarize(rows):
    grouped = {}
    for row in rows:
        key = (row["scan"], row["row"], row["col"])
        grouped.setdefault(key, []).append(row)
    summary = []
    for (scan, row, col), values in sorted(grouped.items()):
        energies = np.array([item["total_energy"] for item in values], dtype=float)
        summary.append(
            {
                "scan": scan,
                "row": row,
                "col": col,
                "mu1": values[0]["mu1"],
                "mu2": values[0]["mu2"],
                "pn": values[0]["pn"],
                "pe": values[0]["pe"],
                "n_runs": len(values),
                "mean_energy": float(np.mean(energies)),
                "std_energy": float(np.std(energies, ddof=1)) if len(energies) > 1 else 0.0,
                "min_energy": float(np.min(energies)),
                "mean_edge_energy": float(np.mean([item["edge_energy"] for item in values])),
                "mean_node_energy": float(np.mean([item["node_energy"] for item in values])),
            }
        )
    return summary


def plot_heatmaps(summary, path, param_values):
    """Submitted Fig. 7 layout: imbalance on the x axis, potential ratio on the y axis."""
    apply_style()
    figure, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for axis, scan, xlabel, ylabel, title in (
        (axes[0], "mu2_pn", r"$\mu_2$ (Node-Attribute Flip Probability)",
         r"$p_n$ (Potential-Node Proportion)",
         r"Heatmap 1: node family, $\mu_2$ vs. $p_n$ (Mean Final Total Energy)"),
        (axes[1], "mu1_pe", r"$\mu_1$ (Edge-Sign Flip Probability)",
         r"$p_e$ (Potential-Edge Proportion)",
         r"Heatmap 2: edge family, $\mu_1$ vs. $p_e$ (Mean Final Total Energy)"),
    ):
        matrix = np.full((len(param_values), len(param_values)), np.nan)
        for item in summary:
            if item["scan"] == scan:
                # row indexes the imbalance parameter (x axis), col the potential
                # ratio (y axis), so the cell has to be stored transposed.
                matrix[item["col"], item["row"]] = item["mean_energy"]
        image = axis.pcolormesh(
            param_values,
            param_values,
            matrix,
            shading="auto",
            cmap=HEAT_CMAP,
        )
        axis.set_xlabel(xlabel)
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        figure.colorbar(image, ax=axis, label="Mean Final Total Energy")
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def parse_args():
    parser = argparse.ArgumentParser(description="2C interaction heatmaps (Fig. 7)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 1) // 2))
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--step", type=float, default=0.025, choices=(0.025, 0.1),
                        help="0.025 gives the 21x21 grid of the manuscript; "
                             "0.1 gives the 6x6 grid of the collaborator reference tables")
    parser.add_argument("--quick", action="store_true", help="small smoke test")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.output_dir:
        output_dir = Path(args.output_dir)
    elif args.quick:
        output_dir = RESULTS_DIR / "exp2" / "2c" / "diagnostics" / "quick_smoke"
    else:
        output_dir = RESULTS_DIR / "exp2" / "2c" / "official"
    output_dir.mkdir(parents=True, exist_ok=True)
    ma_params = QUICK_MA if args.quick else FULL_MA
    if args.quick:
        values = (0.0, 0.25, 0.5)
    else:
        count = int(round(0.5 / args.step)) + 1
        values = tuple(round(index * args.step, 4) for index in range(count))
    net_seeds = (42,) if args.quick else NET_SEEDS
    runs = 1 if args.quick else RUNS_PER_NETWORK
    tasks = [
        (scan, net_seed, row, col, trial, ma_params, values)
        for scan in SCANS
        for net_seed in net_seeds
        for row in range(len(values))
        for col in range(len(values))
        for trial in range(runs)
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

    rows.sort(key=lambda item: (item["scan"], item["row"], item["col"], item["net_seed"], item["trial"]))
    write_csv(
        output_dir / "b2_trials.csv",
        rows,
        [
            "scan", "net_seed", "trial", "row", "col", "mu1", "mu2", "pn", "pe",
            "ma_seed", "total_energy", "edge_energy", "node_energy",
            "n_assessments", "wall_seconds", "solution",
        ],
    )
    summary = summarize(rows)
    write_csv(
        output_dir / "b2_summary.csv",
        summary,
        [
            "scan", "row", "col", "mu1", "mu2", "pn", "pe", "n_runs",
            "mean_energy", "std_energy", "min_energy",
            "mean_edge_energy", "mean_node_energy",
        ],
    )
    plot_heatmaps(summary, output_dir / "interaction_heatmaps.png", values)
    print_grid(summary, values)

    metadata = {
        "experiment_id": "2C",
        "experiment": "Interaction heatmaps of imbalance and potential-state ratios",
        "paper_section": "IV-B2",
        "paper_figure": "Fig. 7",
        "algorithm": "MA",
        "energy_definition": "E_e = 0.5*sum_(i<j)in E (|a_ij| - a_ij s_i s_j) "
                             "(no |n_i n_j| factor in the edge term); "
                             "E_n = 0.5*sum_(i!=j) (|n_i n_j| - n_i n_j s_i s_j)",
        "network": {
            "nodes": N_NODES,
            "communities": 2,
            "network_seeds": list(net_seeds),
            "mu1_mu2_fixed_in_each_scan": True,
        },
        "protocol": {
            "scan_1": "mu2 x pn (node family) with mu1=0 and pe=0",
            "scan_2": "mu1 x pe (edge family) with mu2=0 and pn=0",
            "design": "same-side pairing: each heatmap activates exactly one energy term",
            "parameter_values": list(values),
            "runs_per_network": runs,
            "networks_per_grid_point": len(net_seeds),
            "total_runs_per_grid_point": len(net_seeds) * runs,
            "omega": OMEGA,
            "grid_step": float(values[1] - values[0]) if len(values) > 1 else 0.0,
            "color_semantics": "mean of the final energy over all runs of the grid point "
                               "(the manuscript text says mean final energy; the submitted "
                               "Fig. 7 colour bar says Mean Minimum - to be reconciled)",
        },
        "ma": dict(ma_params, parameter_source="Table I / IV-B2 (population 50, 100 generations)"),
        "seed_scheme": {
            "network": "net_seed from network_seeds",
            "ma": "10_000_000 + scan_offset + net_seed*10000 + row*1000 + col*10 + trial",
        },
        "quick_mode": bool(args.quick),
        "elapsed_seconds": float(time.time() - started),
    }
    (output_dir / "b2_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"2C outputs written to {output_dir.resolve()}")


def print_grid(summary, values):
    """Print one mean-energy grid per scan, for reading against the reference tables."""
    for scan, x_name, y_name in (("mu2_pn", "mu2", "pn"), ("mu1_pe", "mu1", "pe")):
        print("\n" + "=" * 78)
        print(f"  {scan}: rows {y_name}, columns {x_name}, cell = mean final energy")
        print("=" * 78)
        header = f"  {y_name:>6}" + "".join(f"{value:>11.3f}" for value in values)
        print(header)
        for row_index, x_value in enumerate(values):
            line = f"  {x_value:>6.3f}"
            for col_index, y_value in enumerate(values):
                cell = [item["mean_energy"] for item in summary
                        if item["scan"] == scan and item["row"] == row_index
                        and item["col"] == col_index]
                line += f"{cell[0]:>11.1f}" if cell else f"{'--':>11}"
            print(line)


if __name__ == "__main__":
    main()

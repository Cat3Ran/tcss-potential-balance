#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""128-node synthetic ablation for the A2 experiment.

The study isolates the two MA components on one 128-node two-cluster
balanced signed complete graph:

    MA-Base : no neighbor voting, no local search
    MA-Vote : voting only
    MA-LS   : local search only
    MA-Full : voting + local search

No real-network scenario is included.  Two budget regimes are available:
``nominal`` (Table I, 100 generations) and ``iso_budget`` (all variants share
the number of candidate assessments used by MA-Full in the nominal regime).

Outputs go to ``results/exp1/a2/diagnostics/ablation_128/`` by default.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import normalized_mutual_info_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from communitybalance.generator import generate
from communitybalance.io import write_table
from communitybalance.ma import CommunityBalanceMA
from communitybalance.plot_style import (
    ALGO_COLORS,
    SCAN_COLORS,
    apply_style,
)

N_NODES = 128
N_COMMUNITIES = 2
MU1 = 0.2
MU2 = 0.2
OMEGA = 0.5
NETWORK_SEED = 2026
PE_VALUES = (0.0, 0.1, 0.2, 0.3)
PN_VALUES = (0.0, 0.1, 0.2, 0.3)
TRIALS = 5
BASE_SEED = 7_000_000
MAX_GEN = 50
ISO_MAX_GEN = 500

VARIANTS = {
    "MA-Base": {"use_voting": False, "use_local_search": False},
    "MA-Vote": {"use_voting": True, "use_local_search": False},
    "MA-LS": {"use_voting": False, "use_local_search": True},
    "MA-Full": {"use_voting": True, "use_local_search": True},
}

STYLE = {
    "MA-Base": (SCAN_COLORS[2], ":"),
    "MA-Vote": (SCAN_COLORS[1], "--"),
    "MA-LS": (SCAN_COLORS[3], "-."),
    "MA-Full": (ALGO_COLORS["MA"], "-"),
}

OUT_DEFAULT = ROOT / "results/exp1/a2/diagnostics/ablation_128"


def parse_args():
    parser = argparse.ArgumentParser(description="128-node synthetic MA ablation")
    parser.add_argument("--regime", choices=("nominal", "iso_budget", "both"),
                        default="both",
                        help="nominal = Table I generations; iso_budget = shared assessments")
    parser.add_argument("--workers", type=int,
                        default=max(1, (os.cpu_count() or 1) // 2))
    parser.add_argument("--quick", action="store_true",
                        help="4 corners, one trial, 5 generations, nominal only")
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def config_index(pe, pn):
    return PE_VALUES.index(pe) * len(PN_VALUES) + PN_VALUES.index(pn)


def trial_seed(pe, pn, trial):
    return BASE_SEED + config_index(pe, pn) * 100 + trial


def build_instance(pe, pn):
    return generate(
        num_nodes=N_NODES,
        num_communities=N_COMMUNITIES,
        mu1=MU1,
        mu2=MU2,
        pe=pe,
        pn=pn,
        seed=NETWORK_SEED,
    )


def solver_kwargs(variant, pe, pn, trial, budget, max_gen):
    return dict(
        adj=None,
        node_attr=None,
        edge_mask=None,
        omega=OMEGA,
        pop_size=50,
        pool_size=50,
        max_gen=max_gen,
        pc=0.9,
        pm=0.1,
        tournament_size=2,
        local_search_top_k=1,
        candidate_budget=budget,
        seed=trial_seed(pe, pn, trial),
        use_delta_local_search=True,
        **VARIANTS[variant],
    )


def run_task(task):
    regime, variant, pe, pn, trial, budget, max_gen = task
    adjacency, node_attr, _, edge_mask = build_instance(pe, pn)
    kwargs = solver_kwargs(variant, pe, pn, trial, budget, max_gen)
    kwargs["adj"] = adjacency
    kwargs["node_attr"] = node_attr
    kwargs["edge_mask"] = edge_mask
    solver = CommunityBalanceMA(**kwargs)

    started = time.perf_counter()
    solution, total, edge_energy, node_energy, history = solver.run_with_history()
    wall = float(time.perf_counter() - started)

    return {
        "regime": regime,
        "variant": variant,
        "pe": float(pe),
        "pn": float(pn),
        "trial": int(trial),
        "trial_seed": trial_seed(pe, pn, trial),
        "iterations_used": len(history),
        "n_assessments": int(solver.n_assessments),
        "n_energy_calls": int(solver.n_energy_calls),
        "n_neighbor_checks": int(solver.n_neighbor_checks),
        "final_energy": float(total),
        "edge_energy": float(edge_energy),
        "node_energy": float(node_energy),
        "wall_seconds": wall,
        "raw_history": [float(value) for value in history],
        "raw_assessments": [float(value) for value in solver.assessment_history],
        "solution": " ".join(str(int(value)) for value in solution),
    }


def probe_full_budget(pe, pn):
    """Return MA-Full nominal assessments for one configuration."""
    adjacency, node_attr, _, edge_mask = build_instance(pe, pn)
    kwargs = solver_kwargs("MA-Full", pe, pn, 0, None, MAX_GEN)
    kwargs["adj"] = adjacency
    kwargs["node_attr"] = node_attr
    kwargs["edge_mask"] = edge_mask
    solver = CommunityBalanceMA(**kwargs)
    solver.run_with_history()
    return int(solver.n_assessments)


def parse_solution(text):
    return np.fromstring(text, sep=" ", dtype=int)


def pairwise_nmi(records):
    if len(records) < 2:
        return None
    solutions = [parse_solution(record["solution"]) for record in records]
    values = []
    for i in range(len(solutions)):
        for j in range(i + 1, len(solutions)):
            values.append(float(normalized_mutual_info_score(solutions[i], solutions[j])))
    return float(np.mean(values)) if values else None


def resample(history, assessments, grid):
    history = np.asarray(history, dtype=float)
    assessments = np.asarray(assessments, dtype=float)
    if history.size == 0:
        return np.full_like(grid, np.nan, dtype=float)
    if history.size == 1:
        return np.full_like(grid, history[0], dtype=float)
    x = np.log1p(np.maximum(assessments, 1.0))
    return np.interp(np.log1p(grid), x, history, left=history[0], right=history[-1])


def write_outputs(records, budgets, args, pe_values, pn_values, regimes):
    output_dir = Path(args.output_dir) if args.output_dir else (
        OUT_DEFAULT.with_name(OUT_DEFAULT.name + "_quick") if args.quick else OUT_DEFAULT
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    trials_fields = [
        "regime", "variant", "pe", "pn", "trial", "trial_seed",
        "iterations_used", "n_assessments", "n_energy_calls",
        "n_neighbor_checks", "final_energy", "edge_energy", "node_energy",
        "wall_seconds", "solution",
    ]
    write_table(output_dir / "ablation_trials.csv", records, trials_fields)

    trajectory_rows = []
    for record in records:
        for assessment, energy_value in zip(record["raw_assessments"], record["raw_history"]):
            trajectory_rows.append({
                "regime": record["regime"],
                "pe": record["pe"],
                "pn": record["pn"],
                "variant": record["variant"],
                "trial": record["trial"],
                "assessment": assessment,
                "energy": energy_value,
            })
    trajectory_fields = ["regime", "pe", "pn", "variant", "trial", "assessment", "energy"]
    write_table(output_dir / "ablation_trajectories.csv", trajectory_rows, trajectory_fields)

    groups = defaultdict(list)
    for record in records:
        groups[(record["regime"], record["pe"], record["pn"], record["variant"])].append(record)

    summary_rows = []
    means = defaultdict(dict)
    for (regime, pe, pn, variant), items in sorted(groups.items()):
        energies = np.asarray([item["final_energy"] for item in items], dtype=float)
        edge = np.asarray([item["edge_energy"] for item in items], dtype=float)
        node = np.asarray([item["node_energy"] for item in items], dtype=float)
        assessments = np.asarray([item["n_assessments"] for item in items], dtype=float)
        wall = np.asarray([item["wall_seconds"] for item in items], dtype=float)
        row = {
            "regime": regime,
            "pe": pe,
            "pn": pn,
            "variant": variant,
            "n_runs": len(items),
            "mean_energy": float(np.mean(energies)),
            "std_energy": float(np.std(energies)),
            "min_energy": float(np.min(energies)),
            "max_energy": float(np.max(energies)),
            "mean_edge_energy": float(np.mean(edge)),
            "mean_node_energy": float(np.mean(node)),
            "mean_assessments": float(np.mean(assessments)),
            "mean_wall_seconds": float(np.mean(wall)),
            "mean_pairwise_nmi": pairwise_nmi(items),
        }
        summary_rows.append(row)
        means[(regime, pe, pn)][variant] = row["mean_energy"]

    summary_fields = [
        "regime", "pe", "pn", "variant", "n_runs", "mean_energy", "std_energy",
        "min_energy", "max_energy", "mean_edge_energy", "mean_node_energy",
        "mean_assessments", "mean_wall_seconds", "mean_pairwise_nmi",
    ]
    write_table(output_dir / "ablation_summary.csv", summary_rows, summary_fields)

    delta_rows = []
    for (regime, pe, pn), values in sorted(means.items()):
        if not all(name in values for name in VARIANTS):
            continue
        base = values["MA-Base"]
        delta_rows.append({
            "regime": regime,
            "pe": pe,
            "pn": pn,
            "base_mean": base,
            "vote_mean": values["MA-Vote"],
            "ls_mean": values["MA-LS"],
            "full_mean": values["MA-Full"],
            "delta_vote": base - values["MA-Vote"],
            "delta_ls": base - values["MA-LS"],
            "delta_full": base - values["MA-Full"],
        })
    delta_fields = [
        "regime", "pe", "pn", "base_mean", "vote_mean", "ls_mean", "full_mean",
        "delta_vote", "delta_ls", "delta_full",
    ]
    write_table(output_dir / "ablation_deltas.csv", delta_rows, delta_fields)

    plot_regime = "iso_budget" if "iso_budget" in regimes else "nominal"
    corners = [
        (pe_values[0], pn_values[0]),
        (pe_values[-1], pn_values[0]),
        (pe_values[0], pn_values[-1]),
        (pe_values[-1], pn_values[-1]),
    ]
    apply_style()
    figure, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=False, sharey=False)
    for axis, (pe, pn) in zip(axes.ravel(), corners):
        for variant in VARIANTS:
            items = groups.get((plot_regime, pe, pn, variant), [])
            if not items:
                continue
            max_assessment = max(item["n_assessments"] for item in items)
            grid = np.geomspace(1.0, float(max(max_assessment, 1)), 80)
            curves = [
                resample(item["raw_history"], item["raw_assessments"], grid)
                for item in items
            ]
            mean = np.nanmean(np.asarray(curves, dtype=float), axis=0)
            color, linestyle = STYLE[variant]
            axis.plot(
                grid, mean, color=color, linestyle=linestyle,
                linewidth=2.0 if variant == "MA-Full" else 1.3,
                label=variant,
            )
        axis.set_xscale("log")
        axis.set_title(f"pe={pe:.1f}, pn={pn:.1f}", fontsize=9)
        axis.tick_params(labelsize=8)
        axis.grid(True, linestyle=":", linewidth=0.4, alpha=0.5)
        axis.set_xlabel("Assessed candidate solutions (log)", fontsize=8)
        axis.set_ylabel("Mean energy H", fontsize=8)
    axes[0, 0].legend(fontsize=8, frameon=False)
    figure.suptitle(
        f"128-node synthetic ablation - {plot_regime} regime",
        fontsize=11,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    figure.savefig(output_dir / "ablation_128_trajectories_2x2.png",
                   dpi=220, bbox_inches="tight")
    plt.close(figure)

    metadata = {
        "experiment": "128-node synthetic MA ablation",
        "paper_section": "IV-A2 / Fig. 5",
        "nodes": N_NODES,
        "communities": N_COMMUNITIES,
        "mu1": MU1,
        "mu2": MU2,
        "omega": OMEGA,
        "network_seed": NETWORK_SEED,
        "pe_values": list(pe_values),
        "pn_values": list(pn_values),
        "trials": args.quick and 1 or TRIALS,
        "variants": VARIANTS,
        "regimes": list(regimes),
        "common_parameters": {
            "pop_size": 50,
            "pool_size": 50,
            "pc": 0.9,
            "pm": 0.1,
            "tournament_size": 2,
            "local_search_top_k": 1,
            "use_delta_local_search": True,
            "max_gen_nominal": MAX_GEN,
            "max_gen_iso": ISO_MAX_GEN,
        },
        "budget_source": "MA-Full nominal n_assessments per (pe, pn)",
        "budgets": {f"{pe:.1f},{pn:.1f}": budgets[(pe, pn)]
                    for pe in pe_values for pn in pn_values if (pe, pn) in budgets},
        "plot_regime": plot_regime,
    }
    (output_dir / "ablation_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"ablation outputs written to {output_dir.resolve()}")


def main():
    args = parse_args()
    if args.quick:
        pe_values = (0.0, 0.3)
        pn_values = (0.0, 0.3)
        trials = 1
        regimes = ("nominal",)
    else:
        pe_values = PE_VALUES
        pn_values = PN_VALUES
        trials = TRIALS
        regimes = (("nominal", "iso_budget") if args.regime == "both"
                   else (args.regime,))

    tasks = []
    budgets = {}
    for regime in regimes:
        for pe in pe_values:
            for pn in pn_values:
                budget = None
                if regime == "iso_budget":
                    if (pe, pn) not in budgets:
                        budgets[(pe, pn)] = probe_full_budget(pe, pn)
                    budget = budgets[(pe, pn)]
                max_gen = ((5 if args.quick else MAX_GEN)
                           if regime == "nominal" else ISO_MAX_GEN)
                for variant in VARIANTS:
                    for trial in range(trials):
                        tasks.append((regime, variant, pe, pn, trial, budget, max_gen))

    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_task, task) for task in tasks]
        for done, future in enumerate(as_completed(futures), 1):
            records.append(future.result())
            if done % 40 == 0 or done == len(tasks):
                print(f"[progress] {done}/{len(tasks)}", flush=True)

    write_outputs(records, budgets, args, pe_values, pn_values, regimes)


if __name__ == "__main__":
    main()

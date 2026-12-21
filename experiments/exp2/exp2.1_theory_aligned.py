#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""实验 2.1：不同 omega 下的跨实例解空间一致性。

理论对齐原则：
1. 使用论文展示的每代邻居投票 MA；
2. 使用 sklearn 标准 NMI；
3. 不同 mu 和 omega 共享配对的扰动随机流与 MA 随机种子；
4. 保留 ω=0 作为节点翻转实验的负对照，并强制校验其平坦性；
5. 保存逐解对数据、按网络种子统计、汇总数据和完整参数。
"""

import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import normalized_mutual_info_score

from communitybalance.ma import MA
from communitybalance.paths import RESULTS_DIR
from communitybalance.io import write_table
from communitybalance.plot_style import INK, SCAN_COLORS, apply_style


def compute_pairwise_nmi(solutions):
    """返回全部无序解对的 sklearn NMI。"""
    pair_values = []
    for i in range(len(solutions)):
        for j in range(i + 1, len(solutions)):
            pair_values.append(
                (i, j, float(normalized_mutual_info_score(solutions[i], solutions[j])))
            )
    if not pair_values:
        raise ValueError("At least two solutions are required for pairwise NMI.")
    return pair_values


# ==================== 网络生成 ====================

def _random_regular_graph(n, d, rng):
    max_attempts = 200
    for _ in range(max_attempts):
        stubs = np.repeat(np.arange(n), d)
        rng.shuffle(stubs)
        edges = stubs.reshape(-1, 2)
        valid = True
        edge_set = set()
        for u, v in edges:
            if u == v or (u, v) in edge_set or (v, u) in edge_set:
                valid = False
                break
            edge_set.add((min(u, v), max(u, v)))
        if valid and len(edge_set) == n * d // 2:
            return edge_set
    # 退化方案
    edge_set = set()
    for i in range(n):
        for k in range(1, d // 2 + 1):
            j = (i + k) % n
            edge_set.add((min(i, j), max(i, j)))
    return edge_set


def _random_biregular_graph(n_left, n_right, d, rng):
    max_attempts = 200
    for _ in range(max_attempts):
        left_stubs = np.repeat(np.arange(n_left), d)
        right_stubs = np.repeat(np.arange(n_right), d)
        rng.shuffle(left_stubs)
        rng.shuffle(right_stubs)
        edge_set = set()
        valid = True
        for u, v in zip(left_stubs, right_stubs):
            if (u, v) in edge_set:
                valid = False
                break
            edge_set.add((u, v))
        if valid and len(edge_set) == n_left * d:
            return edge_set
    edge_set = set()
    for i in range(n_left):
        for k in range(d):
            j = (i * d + k) % n_right
            edge_set.add((i, j))
    return edge_set


def generate_balanced_network(V=64, seed=None):
    rng = np.random.RandomState(seed)
    half = V // 2
    true_labels = np.zeros(V, dtype=int)
    true_labels[half:] = 1
    N = np.ones(V, dtype=float)
    N[half:] = -1.0
    A = np.zeros((V, V), dtype=float)
    for cluster in range(2):
        offset = cluster * half
        intra_edges = _random_regular_graph(half, 8, rng)
        for u, v in intra_edges:
            A[u + offset, v + offset] = 1.0
            A[v + offset, u + offset] = 1.0
    inter_edges = _random_biregular_graph(half, half, 8, rng)
    for u, v in inter_edges:
        A[u, v + half] = -1.0
        A[v + half, u] = -1.0
    return A, N, true_labels


def inject_edge_noise(A, mu1, rng):
    if mu1 <= 0:
        return A.copy()
    A_noisy = A.copy()
    rows, cols = np.where(np.triu(A != 0, k=1))
    for idx in range(len(rows)):
        i, j = rows[idx], cols[idx]
        if rng.random() < mu1:
            A_noisy[i, j] = -A_noisy[i, j]
            A_noisy[j, i] = -A_noisy[j, i]
    return A_noisy


def inject_node_noise(N, mu2, rng):
    if mu2 <= 0:
        return N.copy()
    N_noisy = N.copy()
    for i in range(len(N)):
        if rng.random() < mu2:
            N_noisy[i] = -N_noisy[i]
    return N_noisy


def paired_noise_seed(scan_kind, net_seed, trial):
    """同一扫描内，不同 mu/omega 共用同一扰动随机流。"""
    scan_offset = 0 if scan_kind == "edge" else 50_000_000
    return 100_000_000 + scan_offset + net_seed * 100_000 + trial * 7_919


def paired_ma_seed(net_seed, trial):
    """不同 mu/omega 共用同一 MA 随机种子。"""
    return 300_000_000 + net_seed * 100_000 + trial * 31_337


def normalize_solution(solution):
    """消除二社区标签整体翻转带来的等价表示。"""
    normalized = np.asarray(solution, dtype=int).copy()
    if normalized[0] < 0:
        normalized *= -1
    return tuple(int(value) for value in normalized)


def run_configuration(args):
    (
        scan_kind,
        net_seed,
        mu,
        omega,
        pop_size,
        pool_size,
        max_gen,
        pc,
        pm,
        tournament_size,
        num_runs,
    ) = args

    A_base, N_base, _ = generate_balanced_network(V=64, seed=net_seed)
    edge_mask = A_base != 0
    solutions = []
    trial_rows = []

    for trial in range(num_runs):
        noise_seed = paired_noise_seed(scan_kind, net_seed, trial)
        noise_rng = np.random.RandomState(noise_seed)
        if scan_kind == "edge":
            mu1, mu2 = mu, 0.0
            A_use = inject_edge_noise(A_base, mu1, noise_rng)
            N_use = N_base.copy()
        elif scan_kind == "node":
            mu1, mu2 = 0.0, mu
            A_use = A_base.copy()
            N_use = inject_node_noise(N_base, mu2, noise_rng)
        else:
            raise ValueError(f"Unknown scan kind: {scan_kind}")

        ma_seed = paired_ma_seed(net_seed, trial)
        model = MA(
            adj=A_use,
            node_attr=N_use,
            edge_mask=edge_mask,
            omega=omega,
            pop_size=pop_size,
            pool_size=pool_size,
            max_gen=max_gen,
            pc=pc,
            pm=pm,
            tournament_size=tournament_size,
            seed=ma_seed,
            use_delta_local_search=True,
        )
        solution, total_energy, edge_energy, node_energy = model.run()
        assessments = int(model.n_assessments)
        solutions.append(solution.copy())
        edge_flips = int(np.count_nonzero(np.triu(A_use != A_base, k=1)))
        node_flips = int(np.count_nonzero(N_use != N_base))
        trial_rows.append(
            {
                "trial": trial,
                "noise_seed": noise_seed,
                "ma_seed": ma_seed,
                "edge_flips": edge_flips,
                "node_flips": node_flips,
                "total_energy": float(total_energy),
                "edge_energy": float(edge_energy),
                "node_energy": float(node_energy),
                "n_assessments": assessments,
            }
        )

    pair_values = compute_pairwise_nmi(solutions)
    nmi_values = [value for _, _, value in pair_values]
    return {
        "scan_kind": scan_kind,
        "net_seed": net_seed,
        "mu": float(mu),
        "omega": float(omega),
        "mean_nmi": float(np.mean(nmi_values)),
        "pair_std": float(np.std(nmi_values)),
        "pair_values": pair_values,
        "trial_rows": trial_rows,
        "normalize_solutions": [normalize_solution(solution) for solution in solutions],
    }


def execute_tasks(tasks, workers, label):
    start = time.time()
    if workers == 1:
        results = [run_configuration(task) for task in tasks]
    else:
        results = []
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(run_configuration, task) for task in tasks]
            for completed, future in enumerate(as_completed(futures), start=1):
                results.append(future.result())
                if completed % 25 == 0 or completed == len(futures):
                    print(
                        f"\r  {label}: {completed}/{len(futures)} "
                        f"({completed / len(futures) * 100:.1f}%)",
                        end="",
                        flush=True,
                    )
        print()
    results.sort(key=lambda row: (row["scan_kind"], row["mu"], row["omega"], row["net_seed"]))
    print(f"  {label}完成，耗时 {time.time() - start:.1f}s")
    return results


def summarize(results, mu_values, omega_values, net_seeds):
    mean = np.zeros((len(mu_values), len(omega_values)))
    std = np.zeros_like(mean)
    summary_rows = []
    for i, mu in enumerate(mu_values):
        for j, omega in enumerate(omega_values):
            values = [
                row["mean_nmi"]
                for row in results
                if row["mu"] == mu and row["omega"] == omega
            ]
            if len(values) != len(net_seeds):
                raise RuntimeError(
                    f"Expected {len(net_seeds)} network-seed results for mu={mu}, "
                    f"omega={omega}; got {len(values)}."
                )
            mean[i, j] = np.mean(values)
            std[i, j] = np.std(values)
            summary_rows.append(
                {
                    "scan_kind": results[0]["scan_kind"],
                    "mu": mu,
                    "omega": omega,
                    "mean_nmi": float(mean[i, j]),
                    "network_seed_std": float(std[i, j]),
                    "network_seed_min": float(np.min(values)),
                    "network_seed_max": float(np.max(values)),
                }
            )
    return mean, std, summary_rows


def validate_node_negative_control(node_results, mu_values, tolerance=1e-12):
    """omega=0 时，节点翻转不得改变配对运行的输出。"""
    failures = []
    for net_seed in sorted({row["net_seed"] for row in node_results}):
        rows = {
            row["mu"]: row
            for row in node_results
            if row["net_seed"] == net_seed and row["omega"] == 0.0
        }
        baseline = rows[mu_values[0]]
        for mu in mu_values[1:]:
            current = rows[mu]
            if current["normalize_solutions"] != baseline["normalize_solutions"]:
                failures.append(f"net_seed={net_seed}, mu={mu}: solutions differ")
            if abs(current["mean_nmi"] - baseline["mean_nmi"]) > tolerance:
                failures.append(f"net_seed={net_seed}, mu={mu}: NMI differs")
    if failures:
        details = "\n".join(failures[:10])
        raise RuntimeError(f"omega=0 node-noise negative control failed:\n{details}")
    print("  理论负对照通过：节点翻转实验的 ω=0 输出在配对条件下保持不变。")


def write_csv(path, fieldnames, rows):
    """Emit a standard data file (communitybalance.io.write_table)."""
    write_table(path, rows, fieldnames)


def save_results(
    output_dir,
    all_results,
    summary_rows,
    metadata,
    prefix_name="exp2.1_theory_aligned",
):
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = output_dir / prefix_name

    network_rows = []
    pair_rows = []
    trial_rows = []
    for result in all_results:
        common = {
            "scan_kind": result["scan_kind"],
            "mu": result["mu"],
            "omega": result["omega"],
            "net_seed": result["net_seed"],
        }
        network_rows.append(
            {
                **common,
                "mean_nmi": result["mean_nmi"],
                "pair_std": result["pair_std"],
                "num_pairs": len(result["pair_values"]),
            }
        )
        for trial_i, trial_j, nmi in result["pair_values"]:
            pair_rows.append({**common, "trial_i": trial_i, "trial_j": trial_j, "nmi": nmi})
        for trial_row in result["trial_rows"]:
            trial_rows.append({**common, **trial_row})

    write_csv(
        prefix.with_name(prefix.name + "_summary.csv"),
        [
            "scan_kind",
            "mu",
            "omega",
            "mean_nmi",
            "network_seed_std",
            "network_seed_min",
            "network_seed_max",
        ],
        summary_rows,
    )
    write_csv(
        prefix.with_name(prefix.name + "_network_seed.csv"),
        ["scan_kind", "mu", "omega", "net_seed", "mean_nmi",
         "pair_std", "num_pairs"],
        network_rows,
    )
    write_csv(
        prefix.with_name(prefix.name + "_pairs.csv"),
        ["scan_kind", "mu", "omega", "net_seed", "trial_i", "trial_j", "nmi"],
        pair_rows,
    )
    write_csv(
        prefix.with_name(prefix.name + "_trials.csv"),
        [
            "scan_kind",
            "mu",
            "omega",
            "net_seed",
            "trial",
            "noise_seed",
            "ma_seed",
            "edge_flips",
            "node_flips",
            "total_energy",
            "edge_energy",
            "node_energy",
            "n_assessments",
        ],
        trial_rows,
    )
    with prefix.with_name(prefix.name + "_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)
    return prefix


def print_table(label, mean, std, mu_values, omega_values):
    print(f"\n{label}（跨网络种子 mean +/- std）")
    header = "mu      " + "  ".join(f"ω={omega:.1f}" for omega in omega_values)
    print(header)
    for i, mu in enumerate(mu_values):
        values = "  ".join(
            f"{mean[i, j]:.4f}+/-{std[i, j]:.4f}" for j in range(len(omega_values))
        )
        print(f"{mu:.2f}  {values}")


def plot_results(output_path, mu_values, omega_values, edge_mean, edge_std, node_mean, node_std):
    """Submitted Fig. 6(a): representative omega values, two panels, mean NMI."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.2))
    apply_style()
    colors = list(SCAN_COLORS)
    markers = ["D", "o", "s", "^", "v", "P"]
    line_styles = [
        (0, (6, 2)),
        (0, (2, 8)),
        (2, (2, 8)),
        (4, (2, 8)),
        (6, (2, 8)),
        (8, (2, 8)),
    ]
    marker_offsets = np.linspace(-0.009, 0.009, len(omega_values))
    mu_array = np.asarray(mu_values, dtype=float)

    def draw_panel(axis, mean, std, mark_negative_control=False):
        interior_indices = np.arange(1, len(mu_array) - 1)
        endpoint_indices = np.array([0, len(mu_array) - 1])
        for j, omega in enumerate(omega_values):
            zorder = 5 if omega == 0 else 3
            axis.plot(
                mu_array,
                mean[:, j],
                color=colors[j],
                linestyle=line_styles[j],
                linewidth=2.8 if omega == 0 else 2.5,
                zorder=zorder,
            )
            axis.errorbar(
                mu_array[interior_indices] + marker_offsets[j],
                mean[interior_indices, j],
                yerr=std[interior_indices, j],
                fmt=markers[j],
                linestyle="none",
                color=colors[j],
                markerfacecolor="white" if omega > 0 else colors[j],
                markeredgewidth=1.7,
                capsize=3,
                elinewidth=1.4,
                markersize=7,
                zorder=zorder + 1,
            )
            nonzero_endpoint_indices = endpoint_indices[
                std[endpoint_indices, j] > 1e-12
            ]
            if len(nonzero_endpoint_indices) > 0:
                axis.errorbar(
                    mu_array[nonzero_endpoint_indices] + marker_offsets[j] * 0.35,
                    mean[nonzero_endpoint_indices, j],
                    yerr=std[nonzero_endpoint_indices, j],
                    fmt="none",
                    color=colors[j],
                    capsize=2.5,
                    elinewidth=1.2,
                    zorder=zorder + 1,
                )
            label = rf"$\omega$ = {omega:.1f}"
            if mark_negative_control and omega == 0:
                label += " (Negative Control)"
            axis.plot(
                [],
                [],
                color=colors[j],
                linestyle=line_styles[j],
                linewidth=2.5,
                marker=markers[j],
                markerfacecolor="white" if omega > 0 else colors[j],
                markeredgewidth=1.5,
                markersize=6.5,
                label=label,
            )

    draw_panel(axes[0], edge_mean, edge_std)
    draw_panel(axes[1], node_mean, node_std, mark_negative_control=True)

    axes[0].set_title(r"Fixed $\mu_2=0$: Edge-Flip Proportion vs. $\omega$", fontsize=15)
    axes[1].set_title(r"Fixed $\mu_1=0$: Node-Attribute Flip Proportion vs. $\omega$", fontsize=15)
    axes[0].set_xlabel(r"Edge-Flip Proportion $\mu_1$", fontsize=13)
    axes[1].set_xlabel(r"Node-Attribute Flip Proportion $\mu_2$", fontsize=13)
    for axis in axes:
        axis.set_ylabel("Cross-Instance Solution-Space Consistency (Mean NMI)", fontsize=13)
        axis.set_xticks(mu_values)
        axis.set_ylim(0, 1.05)
        axis.grid(True, linestyle="--", alpha=0.35)
        axis.legend(fontsize=10, loc="lower left")

    fig.suptitle(r"Cross-Instance Solution-Space Consistency at Different $\omega$ Values",
                 fontsize=17)
    fig.text(
        0.5,
        0.012,
        "Note: Lines use the true parameter coordinates; markers and error bars are "
        "horizontally offset slightly only to display overlapping curves.",
        ha="center",
        fontsize=9.5,
        color=INK["note"],
    )
    fig.tight_layout(rect=(0, 0.045, 1, 0.96))
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_fine_omega_results(
    output_path,
    omega_values,
    mu_values,
    edge_mean,
    edge_std,
    node_mean,
    node_std,
):
    """Submitted Fig. 6(b): fine-grained omega scan, one curve per mu."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.0))
    apply_style()
    colors = list(SCAN_COLORS)
    line_styles = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1))]
    omega_array = np.asarray(omega_values, dtype=float)

    for i, mu in enumerate(mu_values):
        axes[0].plot(
            omega_array,
            edge_mean[i, :],
            linestyle=line_styles[i],
            color=colors[i],
            linewidth=2.3,
            label=rf"$\mu_1$ = {mu:.1f}",
        )
        axes[1].plot(
            omega_array,
            node_mean[i, :],
            linestyle=line_styles[i],
            color=colors[i],
            linewidth=2.3,
            label=rf"$\mu_2$ = {mu:.1f}",
        )

    axes[0].set_title(r"Edge Flips: Fine-Grained Responses at Different $\mu_1$", fontsize=15)
    axes[1].set_title(r"Node-Attribute Flips: Fine-Grained Responses at Different $\mu_2$",
                      fontsize=15)
    major_ticks = omega_array[::5]
    if not np.isclose(major_ticks[-1], omega_array[-1], rtol=0, atol=1e-12):
        major_ticks = np.append(major_ticks, omega_array[-1])
    for axis in axes:
        axis.set_xlabel(r"Energy-Combination Weight $\omega$", fontsize=13)
        axis.set_ylabel("Cross-Instance Solution-Space Consistency (Mean NMI)", fontsize=13)
        axis.set_xticks(major_ticks)
        axis.set_xticklabels([f"{value:.2f}" for value in major_ticks])
        axis.set_xticks(omega_array, minor=True)
        axis.tick_params(axis="x", which="major", labelsize=9.5)
        axis.tick_params(axis="x", which="minor", length=2.5, color=INK["minor_tick"])
        axis.set_ylim(-0.01, 1.01)
        axis.set_yticks(np.linspace(0, 1, 6))
        axis.grid(axis="y", linestyle="--", alpha=0.28)
        axis.grid(axis="x", which="major", linestyle=":", alpha=0.16)
        axis.legend(fontsize=9.5, loc="best")

    omega_max = omega_values[-1]
    fig.suptitle(
        rf"Supplementary Experiment: Fine-Grained Scan of $\omega \in [0,{omega_max:.1f}]$",
        fontsize=17,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def run_fine_omega_subexperiment(
    output_dir,
    net_seeds,
    mu_values,
    pop_size,
    pool_size,
    max_gen,
    num_runs,
    workers,
    quick_mode,
    omega_max,
):
    omega_step = 0.05 if quick_mode else 0.02
    step_count = int(round(omega_max / omega_step))
    if not np.isclose(step_count * omega_step, omega_max, rtol=0, atol=1e-12):
        raise ValueError(f"omega_max={omega_max} 必须是步长 {omega_step} 的整数倍")
    fine_omega_values = [round(step * omega_step, 2) for step in range(step_count + 1)]

    pc, pm, tournament_size = 0.9, 0.1, 2
    common = (
        pop_size,
        pool_size,
        max_gen,
        pc,
        pm,
        tournament_size,
        num_runs,
    )
    edge_tasks = [
        ("edge", net_seed, mu, omega, *common)
        for net_seed in net_seeds
        for mu in mu_values
        for omega in fine_omega_values
    ]
    node_tasks = [
        ("node", net_seed, mu, omega, *common)
        for net_seed in net_seeds
        for mu in mu_values
        for omega in fine_omega_values
    ]

    print("\n" + "=" * 72)
    print(f"副实验：ω=0.00–{omega_max:.2f} 细粒度扫描")
    print(f"mu={mu_values}, ω={fine_omega_values}")
    print("其余网络、MA、NMI 与主实验保持一致")
    print("=" * 72)

    edge_results = execute_tasks(edge_tasks, workers, "细扫：边翻转")
    node_results = execute_tasks(node_tasks, workers, "细扫：节点翻转")
    if 0.0 in fine_omega_values:
        validate_node_negative_control(node_results, mu_values)
    else:
        print("  跳过 ω=0 负对照：当前为单点 ω 扫描，未包含 ω=0。")

    edge_mean, edge_std, edge_summary = summarize(
        edge_results, mu_values, fine_omega_values, net_seeds
    )
    node_mean, node_std, node_summary = summarize(
        node_results, mu_values, fine_omega_values, net_seeds
    )

    metadata = {
        "experiment_id": "2B",
        "subexperiment": "fine omega scan",
        "paper_figure": "Fig. 6(b)",
        "algorithm": "communitybalance.ma.MA (the single manuscript implementation)",
        "paper_section": "IV-B1",
        "metric": "sklearn.metrics.normalized_mutual_info_score",
        "network": {
            "nodes": 64,
            "communities": 2,
            "intra_degree_per_node": 8,
            "inter_degree_per_node": 8,
            "network_seeds": net_seeds,
        },
        "mu_values": mu_values,
        "omega_values": fine_omega_values,
        "ma": {
            "population_size": pop_size,
            "pool_size": pool_size,
            "max_generations": max_gen,
            "crossover_probability": pc,
            "mutation_probability": pm,
            "tournament_size": tournament_size,
            "runs_per_configuration": num_runs,
            "parameter_source": "Table I of the manuscript",
        },
        "random_design": {
            "noise_seed": "paired across mu and omega within each scan",
            "ma_seed": "paired across mu and omega",
            "node_omega_zero_control": "paired outputs must be identical across mu2",
        },
        "quick_mode": quick_mode,
    }
    prefix_name = "omega_fine"

    prefix = save_results(
        output_dir,
        edge_results + node_results,
        edge_summary + node_summary,
        metadata,
        prefix_name=prefix_name,
    )
    plot_path = prefix.with_name(prefix.name + ".png")
    plot_fine_omega_results(
        plot_path,
        fine_omega_values,
        mu_values,
        edge_mean,
        edge_std,
        node_mean,
        node_std,
    )
    print(f"细扫结果已保存到：{plot_path.parent.resolve()}")
    print(f"细扫图：{plot_path.name}")
    return prefix


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="运行小规模快速校验")
    parser.add_argument(
        "--part",
        choices=("2A", "2B", "both"),
        default="both",
        help="2A = omega 粗粒度对比（Fig. 6(a)）；2B = omega 细粒度扫描（Fig. 6(b)）",
    )
    parser.add_argument(
        "--omega",
        type=float,
        default=None,
        help="只运行一个 ω 取值（例如 0.5）；不传则使用原有扫描列表",
    )
    parser.add_argument(
        "--fine-omega-max",
        type=float,
        choices=[0.2, 0.4, 0.6, 0.8, 1.0],
        default=0.4,
        help="细粒度 ω 扫描的上限（论文 §IV-B1 为 0.4，步长 0.02）",
    )
    parser.add_argument("--workers", type=int, default=12, help="并行进程数")
    parser.add_argument("--output-dir", default=None,
                        help="结果根目录，默认 results/exp2；2A 写入 <root>/2a/official，"
                             "2B 写入 <root>/2b/official")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.quick:
        net_seeds = [42]
        mu_values = [0.0, 0.2, 0.5]
        omega_values = [0.0, 0.5, 1.0]
        pop_size, pool_size, max_gen, num_runs = 12, 12, 4, 2
        workers = 1
    else:
        net_seeds = [42, 43, 44]
        mu_values = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
        omega_values = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        # Table I of the manuscript: population 50, maximum generation 100, pc 0.9,
        # pm 0.1, tournament 2.  The mating pool is not printed there, so it equals
        # the population size, which keeps |P_off| = S_pop as Algorithm 1 assumes.
        pop_size, pool_size, max_gen, num_runs = 50, 50, 50, 5
        workers = max(1, args.workers)

    if args.omega is not None:
        if not 0.0 <= args.omega <= 1.0:
            parser.error("--omega 必须在 [0, 1] 内")
        omega_values = [float(args.omega)]

    root = Path(args.output_dir) if args.output_dir else (RESULTS_DIR / "exp2")
    coarse_dir = root / "2a" / "official"
    fine_dir = root / "2b" / "official"
    if args.quick:
        coarse_dir = root / "2a" / "diagnostics" / "quick_smoke"
        fine_dir = root / "2b" / "diagnostics" / "quick_smoke"

    if args.part in ("2B", "both"):
        run_fine_omega_subexperiment(
            fine_dir,
            net_seeds,
            mu_values,
            pop_size,
            pool_size,
            max_gen,
            num_runs,
            workers,
            args.quick,
            args.fine_omega_max,
        )
    if args.part == "2B":
        return

    pc, pm, tournament_size = 0.9, 0.1, 2
    common = (
        pop_size,
        pool_size,
        max_gen,
        pc,
        pm,
        tournament_size,
        num_runs,
    )
    edge_tasks = [
        ("edge", net_seed, mu, omega, *common)
        for net_seed in net_seeds
        for mu in mu_values
        for omega in omega_values
    ]
    node_tasks = [
        ("node", net_seed, mu, omega, *common)
        for net_seed in net_seeds
        for mu in mu_values
        for omega in omega_values
    ]

    print("=" * 72)
    print("实验 2A：不同 omega 下的跨实例解空间一致性（粗粒度，Fig. 6(a)）")
    print("算法：每代邻居投票 MA；指标：sklearn 标准 NMI")
    print(f"网络种子={net_seeds}, mu={mu_values}, ω={omega_values}")
    print(
        f"MA: pop={pop_size}, pool={pool_size}, gen={max_gen}, "
        f"pc={pc}, pm={pm}, runs={num_runs}"
    )
    print("随机设计：不同 mu/omega 使用配对扰动随机流和配对 MA 种子")
    print("=" * 72)

    edge_results = execute_tasks(edge_tasks, workers, "边翻转实验")
    node_results = execute_tasks(node_tasks, workers, "节点翻转实验")
    if 0.0 in omega_values:
        validate_node_negative_control(node_results, mu_values)
    else:
        print("  跳过 ω=0 负对照：当前为单点 ω 扫描，未包含 ω=0。")

    edge_mean, edge_std, edge_summary = summarize(
        edge_results, mu_values, omega_values, net_seeds
    )
    node_mean, node_std, node_summary = summarize(
        node_results, mu_values, omega_values, net_seeds
    )
    print_table("边翻转实验", edge_mean, edge_std, mu_values, omega_values)
    print_table("节点翻转实验", node_mean, node_std, mu_values, omega_values)

    metadata = {
        "experiment_id": "2A",
        "paper_figure": "Fig. 6(a)",
        "algorithm": "communitybalance.ma.MA (the single manuscript implementation)",
        "paper_section": "IV-B1",
        "metric": "sklearn.metrics.normalized_mutual_info_score",
        "network": {
            "nodes": 64,
            "communities": 2,
            "intra_degree_per_node": 8,
            "inter_degree_per_node": 8,
            "network_seeds": net_seeds,
        },
        "mu_values": mu_values,
        "omega_values": omega_values,
        "ma": {
            "population_size": pop_size,
            "pool_size": pool_size,
            "max_generations": max_gen,
            "crossover_probability": pc,
            "mutation_probability": pm,
            "tournament_size": tournament_size,
            "runs_per_configuration": num_runs,
            "parameter_source": "Table I of the manuscript",
        },
        "random_design": {
            "noise_seed": "depends on scan_kind, net_seed, trial; independent of mu and omega",
            "ma_seed": "depends on net_seed and trial; independent of mu and omega",
            "node_omega_zero_control": "paired outputs must be identical across mu2",
        },
        "quick_mode": args.quick,
    }
    prefix = save_results(
        coarse_dir,
        edge_results + node_results,
        edge_summary + node_summary,
        metadata,
        prefix_name="omega_coarse",
    )
    plot_path = prefix.with_name(prefix.name + ".png")
    plot_results(
        plot_path,
        mu_values,
        omega_values,
        edge_mean,
        edge_std,
        node_mean,
        node_std,
    )
    print(f"\n结果已保存到：{plot_path.parent.resolve()}")
    print(f"主图：{plot_path.name}")


if __name__ == "__main__":
    main()

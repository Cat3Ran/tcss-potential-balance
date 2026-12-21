#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
四种求解器：贪心 / 遗传算法 / PSO / 模拟退火

全部复用 CommunityBalance.energy 作为目标函数，
接口统一：与 CommunityBalanceMA 兼容，可作为 drop-in 替换。

用法示例：
    from .solvers import GreedySolver, GASolver, PSOSolver, SASolver
    from .generator import generate

    A, N, s_gt, E_mask = generate(num_nodes=100, mu1=0.1, pe=0.1, pn=0.1)

    for name, cls in [("Greedy", GreedySolver), ("GA", GASolver),
                       ("PSO", PSOSolver), ("SA", SASolver)]:
        solver = cls(A, N, edge_mask=E_mask, omega=0.5)
        S, H, Ee, En = solver.run()
        print(f"{name}: H={H:.1f}")
"""

import numpy as np
from .descent import descent, measure_restart_cost
from .energy import energy, interaction_matrix


# ==================== 基类 ====================
class BaseSolver:
    def __init__(self, adj, node_attr=None, edge_mask=None, omega=0.5, seed=None,
                 initial_solution=None, candidate_budget=None):
        self.A = np.array(adj, dtype=float)
        self.v = self.A.shape[0]
        self.N = np.array(node_attr, dtype=float).ravel() if node_attr is not None else np.ones(self.v)
        if edge_mask is not None:
            self.E_mask = np.array(edge_mask, dtype=bool)
        else:
            self.E_mask = (self.A != 0)
        self.omega = omega
        self.rng = np.random.RandomState(seed)
        self.candidate_budget = candidate_budget
        # Budget accounting only: counters do not influence the search stream.
        self.n_energy_calls = 0
        self.n_neighbor_checks = 0
        if initial_solution is None:
            self.initial_solution = None
        else:
            initial = np.asarray(initial_solution, dtype=int).ravel()
            if initial.size != self.v:
                raise ValueError("initial_solution length must equal the number of nodes")
            self.initial_solution = initial.copy()

    def _eval(self, S):
        """返回 (H_total, Ee, En)"""
        self.n_energy_calls += 1
        return energy(S, self.A, self.N, self.E_mask, self.omega)

    @property
    def n_assessments(self):
        """Candidate solutions assessed so far (full energies plus greedy deltas)."""
        return self.n_energy_calls + self.n_neighbor_checks

    def _out_of_budget(self):
        """True once the shared assessed-candidate budget is spent.

        The budget is checked at iteration boundaries only, because one generation,
        one descent or one annealing step is the smallest unit that returns a usable
        solution.  Overshoot is therefore at most one iteration.
        """
        return (self.candidate_budget is not None
                and self.n_assessments >= self.candidate_budget)

    def run(self):
        raise NotImplementedError


# ==================== 1. 贪心算法 ====================
class GreedySolver(BaseSolver):
    """多起点贪心局部搜索。

    每次从随机 S 出发，反复遍历所有节点：翻转后能量下降则接受，
    直到一轮内无改进为止。重复 max_restarts 次，取最优。
    """
    def __init__(self, adj, node_attr=None, edge_mask=None, omega=0.5,
                 max_restarts=10, seed=None, initial_solution=None,
                 assessment_budget=None, candidate_budget=None,
                 restart_cost=None, max_sweeps=None):
        super().__init__(adj, node_attr, edge_mask, omega, seed, initial_solution,
                         candidate_budget)
        self.max_restarts = max_restarts
        self.assessment_budget = assessment_budget
        self.restart_cost = restart_cost
        # Sweeps allowed per restart.  None keeps Algorithm 3's rule (sweep until no
        # single flip improves); an integer caps the repeated scans inside one restart,
        # which bounds the work of a restart to max_sweeps * V assessed candidates.
        self.max_sweeps = max_sweeps
        self.n_local_search_calls = 0
        self.n_sweeps = 0
        self.restarts_used = 0
        self.candidates_per_restart = None
        self.mean_sweeps_per_restart = None
        self._M = interaction_matrix(self.A, self.N, self.E_mask, self.omega)

    def _planned_restarts(self):
        """Number of whole descents that fit into ``candidate_budget``.

        A restart is atomic: a descent always runs until no single flip improves,
        because a truncated descent does not return a local optimum, so it is neither
        a legitimate Greedy result nor comparable with one GA or SA step.  The restart
        count is therefore derived from the measured cost of one converged descent.
        """
        if self.restart_cost is None:
            self.restart_cost = measure_restart_cost(
                self._M, self.v, seed=int(self.rng.randint(1 << 30)),
                max_sweeps=self.max_sweeps,
            )["mean_candidates"]
        self.candidates_per_restart = float(self.restart_cost)
        return max(1, int(self.candidate_budget // float(self.restart_cost)))

    def _budget_left(self):
        if self.assessment_budget is None:
            return None
        return max(0, self.assessment_budget - self.n_assessments)

    def _local_search(self, S_init):
        self.n_local_search_calls += 1
        cap = None if self.candidate_budget is not None else self._budget_left()
        S, assessments, sweeps = descent(
            S_init, self._M, self.rng, assessment_budget=cap,
            max_sweeps=self.max_sweeps,
        )
        self.n_neighbor_checks += assessments
        self.n_sweeps += sweeps
        H, _, _ = self._eval(S)
        return S, H

    def run(self):
        best_S, best_H = None, np.inf
        restarts = (self._planned_restarts() if self.candidate_budget is not None
                    else self.max_restarts)
        for restart in range(restarts):
            if self._out_of_budget():
                break
            if self.assessment_budget is not None and self.n_assessments >= self.assessment_budget:
                break
            if restart == 0 and self.initial_solution is not None:
                S_init = self.initial_solution.copy()
            else:
                S_init = self.rng.choice([1, -1], self.v)
            S, H = self._local_search(S_init)
            self.restarts_used += 1
            if H < best_H:
                best_H = H
                best_S = S.copy()
        if self.n_local_search_calls:
            self.mean_sweeps_per_restart = self.n_sweeps / self.n_local_search_calls
        if best_S is None:
            best_S = np.ones(self.v, dtype=int)
        H, Ee, En = self._eval(best_S)
        return best_S, H, Ee, En


# ==================== 2. 遗传算法（普通，无局部搜索） ====================
class GASolver(BaseSolver):
    """标准遗传算法：锦标赛选择 + 单点交叉 + 按位变异 + 精英保留。

    不含局部搜索——这与 CommunityBalanceMA（memetic）形成对照。
    """
    def __init__(self, adj, node_attr=None, edge_mask=None, omega=0.5,
                 pop_size=200, max_gen=50, pc=0.9, pm=0.1,
                 tournament_size=2, seed=None, initial_solution=None,
                 pool_size=None, candidate_budget=None):
        super().__init__(adj, node_attr, edge_mask, omega, seed, initial_solution,
                         candidate_budget)
        self.pop_size = pop_size
        self.pool_size = pop_size if pool_size is None else pool_size
        self.max_gen = max_gen
        self.pc = pc
        self.pm = pm
        self.tournament_size = tournament_size

    def _fits(self, pop):
        return np.array([self._eval(s)[0] for s in pop])

    def _init_pop(self):
        pop = self.rng.choice([1, -1], (self.pop_size, self.v))
        if self.initial_solution is not None:
            pop[0] = self.initial_solution
        return pop

    def _select(self, pop, fits):
        """锦标赛选择，生成 pool_size 个亲本"""
        selected = np.zeros((self.pool_size, self.v), dtype=int)
        for i in range(self.pool_size):
            candidates = self.rng.choice(self.pop_size, self.tournament_size, replace=False)
            winner = candidates[np.argmin(fits[candidates])]
            selected[i] = pop[winner].copy()
        return selected

    def _crossover(self, parents):
        n_pool = len(parents)
        offspring = np.zeros_like(parents)
        for i in range(0, n_pool, 2):
            p1 = parents[i].copy()
            p2 = parents[min(i + 1, n_pool - 1)].copy()
            if self.rng.random() < self.pc:
                pt = self.rng.randint(0, self.v)
                p1[pt:], p2[pt:] = p2[pt:].copy(), p1[pt:].copy()
            offspring[i] = p1
            if i + 1 < n_pool:
                offspring[i + 1] = p2
        return offspring

    def _mutate(self, off):
        mask = self.rng.random(off.shape) < self.pm
        off[mask] *= -1
        return off

    def run(self):
        pop = self._init_pop()
        fits = self._fits(pop)
        best_idx = np.argmin(fits)
        best_S, best_H = pop[best_idx].copy(), fits[best_idx]

        for _ in range(self.max_gen):
            if self._out_of_budget():
                break
            parents = self._select(pop, fits)
            off = self._crossover(parents)
            off = self._mutate(off)
            off_fits = self._fits(off)

            # 精英保留：合并父代和子代，取前 pop_size
            combined = np.vstack([pop, off])
            combined_fits = np.hstack([fits, off_fits])
            elite_idx = np.argsort(combined_fits)[:self.pop_size]
            pop = combined[elite_idx]
            fits = combined_fits[elite_idx]

            if fits[0] < best_H:
                best_H = fits[0]
                best_S = pop[0].copy()

        H, Ee, En = self._eval(best_S)
        return best_S, H, Ee, En


# ==================== 3. 粒子群优化 ====================
class PSOSolver(BaseSolver):
    """离散二进制 PSO，适配 ±1 搜索空间。

    速度连续更新 → sigmoid 映射为翻转概率。
    """
    def __init__(self, adj, node_attr=None, edge_mask=None, omega=0.5,
                 n_particles=200, max_iter=50,
                 w=0.7, c1=1.5, c2=1.5, v_max=6.0,
                 seed=None, initial_solution=None, candidate_budget=None):
        super().__init__(adj, node_attr, edge_mask, omega, seed, initial_solution,
                         candidate_budget)
        self.n_particles = n_particles
        self.max_iter = max_iter
        self.w = w          # 惯性权重
        self.c1 = c1        # 个体认知系数
        self.c2 = c2        # 社会认知系数
        self.v_max = v_max  # 速度裁剪上限

    def _sigmoid(self, x):
        return 1.0 / (1.0 + np.exp(-x))

    def run(self):
        n = self.n_particles
        v_dim = self.v

        # 初始化粒子位置（±1）和速度
        S = self.rng.choice([1, -1], (n, v_dim)).astype(float)
        V = self.rng.uniform(-1, 1, (n, v_dim))
        if self.initial_solution is not None:
            S[0] = self.initial_solution

        # 评估初始能量
        H_vals = np.array([self._eval(S[i])[0] for i in range(n)])

        # 个体最优
        S_pbest = S.copy()
        H_pbest = H_vals.copy()

        # 全局最优
        gbest_idx = np.argmin(H_pbest)
        S_gbest = S_pbest[gbest_idx].copy()
        H_gbest = H_pbest[gbest_idx]

        for _ in range(self.max_iter):
            if self._out_of_budget():
                break
            for i in range(n):
                r1 = self.rng.random(v_dim)
                r2 = self.rng.random(v_dim)

                # 速度更新
                V[i] = (self.w * V[i]
                        + self.c1 * r1 * (S_pbest[i] - S[i])
                        + self.c2 * r2 * (S_gbest - S[i]))

                # 裁剪速度
                V[i] = np.clip(V[i], -self.v_max, self.v_max)

                # 位置更新：sigmoid(V) 作为取 +1 的概率
                prob = self._sigmoid(V[i])
                S[i] = np.where(self.rng.random(v_dim) < prob, 1, -1)

                # 评估并更新个体/全局最优
                H_new, _, _ = self._eval(S[i])
                if H_new < H_pbest[i]:
                    H_pbest[i] = H_new
                    S_pbest[i] = S[i].copy()
                    if H_new < H_gbest:
                        H_gbest = H_new
                        S_gbest = S[i].copy()

        H, Ee, En = self._eval(S_gbest)
        return S_gbest, H, Ee, En



# ==================== 4. 模拟退火 ====================
class SASolver(BaseSolver):
    """模拟退火：从随机 S 出发，每次随机翻转一个节点。

    Metropolis 准则：ΔH ≤ 0 接受；ΔH > 0 以 exp(-ΔH/T) 概率接受。
    温度按指数衰减 T ← α·T。
    """
    def __init__(self, adj, node_attr=None, edge_mask=None, omega=0.5,
                 max_iter=5000, T0=1.0, alpha=0.995, T_min=1e-6,
                 seed=None, initial_solution=None, candidate_budget=None):
        super().__init__(adj, node_attr, edge_mask, omega, seed, initial_solution,
                         candidate_budget)
        self.max_iter = max_iter
        self.T0 = T0
        self.alpha = alpha
        self.T_min = T_min
        self.temperature_steps_used = 0

    def run(self):
        if self.initial_solution is None:
            S = self.rng.choice([1, -1], self.v).astype(float)
        else:
            S = self.initial_solution.astype(float).copy()
        H, Ee, En = self._eval(S)

        best_S = S.copy()
        best_H = H

        T = self.T0
        for _ in range(self.max_iter):
            if T < self.T_min or self._out_of_budget():
                break

            # 随机翻转一个节点
            i = self.rng.randint(0, self.v)
            S[i] = -S[i]

            H_new, Ee_new, En_new = self._eval(S)
            dH = H_new - H

            if dH <= 0 or self.rng.random() < np.exp(-dH / T):
                # 接受
                H, Ee, En = H_new, Ee_new, En_new
                if H < best_H:
                    best_H = H
                    best_S = S.copy()
            else:
                # 拒绝，翻回去
                S[i] = -S[i]

            T *= self.alpha
            self.temperature_steps_used += 1

        H, Ee, En = self._eval(best_S)
        return best_S, H, Ee, En


# ==================== 一次性运行四个求解器 ====================
def run_all_solvers(A, N, E_mask, omega=0.5, seed=None):
    """依次运行四个求解器，打印对比结果。

    返回 dict: {求解器名: (S, H, Ee, En)}
    """
    solvers = {
        "Greedy": GreedySolver,
        "GA":     GASolver,
        "PSO":    PSOSolver,
        "SA":     SASolver,
    }
    results = {}
    for name, cls in solvers.items():
        solver = cls(A, N, edge_mask=E_mask, omega=omega, seed=seed)
        S, H, Ee, En = solver.run()
        results[name] = (S, H, Ee, En)
        print(f"  {name:>8}: H={H:.2f}  Ee={Ee:.2f}  En={En:.2f}")
    return results


# ==================== 演示 ====================
if __name__ == '__main__':
    from .generator import generate, CONFIG

    print("=" * 50)
    print("生成网络 & 运行四种求解器")
    print("=" * 50)

    A, N, s_gt, E_mask = generate(**CONFIG)
    print(f"\n网络: {CONFIG['num_nodes']} 节点, "
          f"μ1={CONFIG['mu1']}, μ2={CONFIG['mu2']}, "
          f"pe={CONFIG['pe']}, pn={CONFIG['pn']}")
    print(f"真实社区: {np.bincount(s_gt.astype(int) + 1)[1:]}")  # +1 / -1 计数
    print()

    run_all_solvers(A, N, E_mask, omega=0.5, seed=CONFIG['seed'])

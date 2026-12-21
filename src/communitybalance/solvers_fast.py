#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
四种求解器的向量化加速版：贪心 / 遗传算法 / PSO / 模拟退火

所有优化保持数学等价，仅使用numpy向量化替代Python循环。
接口与solvers.py完全一致，可作为drop-in替换。

主要优化：
1. Greedy: 向量化局部搜索（numpy点积替代生成器表达式）
2. GA: 批量适应度计算 + 向量化选择/交叉/变异
3. PSO: 全向量化粒子更新 + 批量适应度评估
4. SA: 增量能量计算（O(v)替代O(v²)）
"""

import numpy as np
from .energy import energy


# ==================== 批量能量函数 ====================
def energy_batch(pop, A, N, E_mask, omega=0.5):
    """批量计算种群适应度，数学等价于逐个调用energy。
    
    Parameters
    ----------
    pop : ndarray, shape (batch_size, v)
    A, N, E_mask, omega : 同energy函数
    
    Returns
    -------
    H_vals : ndarray, shape (batch_size,)
    """
    batch_size, v = pop.shape
    
    # 批量计算 S_i * S_j: (batch_size, v, v)
    Sp = pop[:, :, np.newaxis] * pop[:, np.newaxis, :]
    
    # 点能量
    Np = np.outer(N, N)
    np.fill_diagonal(Np, 0)
    abs_Np = np.abs(Np)
    Sp_diag0 = Sp.copy()
    Sp_diag0[:, np.arange(v), np.arange(v)] = 0
    En_batch = 0.25 * np.sum(abs_Np[np.newaxis, :, :] - Np[np.newaxis, :, :] * Sp_diag0, axis=(1, 2))
    
    # 边能量：对全部 i<j 求和，非边 a=0 自然贡献 0，潜在边按标记值参与
    tri = np.triu(np.ones((v, v), bool), 1)
    A_valid = A[tri]
    Ee_batch = 0.5 * np.sum(
        np.abs(A_valid)[np.newaxis, :] - A_valid[np.newaxis, :] * Sp[:, tri],
        axis=1
    )
    
    return omega * En_batch + (1 - omega) * Ee_batch


# ==================== 基类 ====================
class BaseSolver:
    def __init__(self, adj, node_attr=None, edge_mask=None, omega=0.5, seed=None):
        self.A = np.array(adj, dtype=float)
        self.v = self.A.shape[0]
        self.N = np.array(node_attr, dtype=float).ravel() if node_attr is not None else np.ones(self.v)
        if edge_mask is not None:
            self.E_mask = np.array(edge_mask, dtype=bool)
        else:
            self.E_mask = (self.A != 0)
        self.omega = omega
        self.rng = np.random.RandomState(seed)
        
        # 预计算常量矩阵（用于增量计算）
        self._Np = np.outer(self.N, self.N)
        np.fill_diagonal(self._Np, 0)
        self._A_masked = self.A.copy()
        np.fill_diagonal(self._A_masked, 0.0)
        self._tri = np.triu(np.ones((self.v, self.v), bool), 1)
        self._valid = self._tri
        self._A_valid = self.A[self._valid]

    def _eval(self, S):
        """返回 (H_total, Ee, En)"""
        return energy(S, self.A, self.N, self.E_mask, self.omega)

    def _fits_batch(self, pop):
        """批量计算适应度"""
        return energy_batch(pop, self.A, self.N, self.E_mask, self.omega)

    def run(self):
        raise NotImplementedError


# ==================== 1. 贪心算法（向量化） ====================
class GreedySolver(BaseSolver):
    """多起点贪心局部搜索（向量化加速版）。
    
    数学等价于solvers.py中的GreedySolver，但使用numpy向量化点积。
    """
    def __init__(self, adj, node_attr=None, edge_mask=None, omega=0.5,
                 max_restarts=10, seed=None):
        super().__init__(adj, node_attr, edge_mask, omega, seed)
        self.max_restarts = max_restarts
        
        # 预计算用于局部搜索的常量
        self._N_prod = np.outer(self.N, self.N)

    def _local_search(self, S_init):
        S = S_init.copy()
        H, _, _ = self._eval(S)
        improved = True
        while improved:
            improved = False
            for i in self.rng.permutation(self.v):
                # 向量化计算dEe和dEn
                # dEe = Σ A[i,j]*S[i]*S[j] (对有边的j，不含属性符号因子)
                dEe = np.sum(self._A_masked[i, :] * S[i] * S)
                # dEn = sum_{j != i} N[i]*N[j]*S[i]*S[j] (for E_n = 0.25 * sum_{i != j})
                dEn = np.sum(self._N_prod[i, :] * S[i] * S) - self._N_prod[i, i] * S[i] * S[i]
                
                dH = self.omega * dEn + (1 - self.omega) * dEe
                if dH < 0:
                    S[i] = -S[i]
                    H += dH
                    improved = True
        return S, H

    def run(self):
        best_S, best_H = None, np.inf
        for _ in range(self.max_restarts):
            S_init = self.rng.choice([1, -1], self.v)
            S, H = self._local_search(S_init)
            if H < best_H:
                best_H = H
                best_S = S.copy()
        H, Ee, En = self._eval(best_S)
        return best_S, H, Ee, En


# ==================== 2. 遗传算法（批量向量化） ====================
class GASolver(BaseSolver):
    """标准遗传算法（批量向量化加速版）。
    
    数学等价于solvers.py中的GASolver，但使用批量能量计算和向量化操作。
    """
    def __init__(self, adj, node_attr=None, edge_mask=None, omega=0.5,
                 pop_size=200, max_gen=50, pc=0.9, pm=0.1,
                 tournament_size=2, seed=None):
        super().__init__(adj, node_attr, edge_mask, omega, seed)
        self.pop_size = pop_size
        self.max_gen = max_gen
        self.pc = pc
        self.pm = pm
        self.tournament_size = tournament_size

    def _init_pop(self):
        return self.rng.choice([1, -1], (self.pop_size, self.v))

    def _select(self, pop, fits):
        """向量化锦标赛选择"""
        n = self.pop_size
        k = self.tournament_size
        candidates = np.zeros((n, k), dtype=int)
        for i in range(k):
            candidates[:, i] = self.rng.randint(0, n, n)
        candidate_fits = fits[candidates]
        winners = np.argmin(candidate_fits, axis=1)
        winner_indices = candidates[np.arange(n), winners]
        return pop[winner_indices].copy()

    def _crossover(self, parents):
        """向量化单点交叉"""
        offspring = parents.copy()
        n = self.pop_size
        for pair_idx in range(n // 2):
            if self.rng.random() < self.pc:
                i1 = 2 * pair_idx
                i2 = 2 * pair_idx + 1
                if i2 < n:
                    pt = self.rng.randint(0, self.v)
                    temp = offspring[i1, pt:].copy()
                    offspring[i1, pt:] = offspring[i2, pt:]
                    offspring[i2, pt:] = temp
        return offspring

    def _mutate(self, off):
        mask = self.rng.random(off.shape) < self.pm
        off[mask] *= -1
        return off

    def run(self):
        pop = self._init_pop()
        fits = self._fits_batch(pop)
        best_idx = np.argmin(fits)
        best_S, best_H = pop[best_idx].copy(), fits[best_idx]

        for _ in range(self.max_gen):
            parents = self._select(pop, fits)
            off = self._crossover(parents)
            off = self._mutate(off)
            off_fits = self._fits_batch(off)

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


# ==================== 3. 粒子群优化（全向量化） ====================
class PSOSolver(BaseSolver):
    """离散二进制PSO（全向量化加速版）。
    
    数学等价于solvers.py中的PSOSolver，但使用全向量化粒子更新。
    """
    def __init__(self, adj, node_attr=None, edge_mask=None, omega=0.5,
                 n_particles=200, max_iter=50,
                 w=0.7, c1=1.5, c2=1.5, v_max=6.0,
                 seed=None):
        super().__init__(adj, node_attr, edge_mask, omega, seed)
        self.n_particles = n_particles
        self.max_iter = max_iter
        self.w = w
        self.c1 = c1
        self.c2 = c2
        self.v_max = v_max

    def _sigmoid(self, x):
        return 1.0 / (1.0 + np.exp(-x))

    def run(self):
        n = self.n_particles
        v_dim = self.v

        S = self.rng.choice([1, -1], (n, v_dim)).astype(float)
        V = self.rng.uniform(-1, 1, (n, v_dim))
        H_vals = self._fits_batch(S)

        S_pbest = S.copy()
        H_pbest = H_vals.copy()
        gbest_idx = np.argmin(H_pbest)
        S_gbest = S_pbest[gbest_idx].copy()
        H_gbest = H_pbest[gbest_idx]

        for _ in range(self.max_iter):
            # 向量化随机数
            r1 = self.rng.random((n, v_dim))
            r2 = self.rng.random((n, v_dim))

            # 向量化速度更新
            V = (self.w * V 
                 + self.c1 * r1 * (S_pbest - S)
                 + self.c2 * r2 * (S_gbest[np.newaxis, :] - S))
            V = np.clip(V, -self.v_max, self.v_max)

            # 向量化位置更新
            prob = self._sigmoid(V)
            S = np.where(self.rng.random((n, v_dim)) < prob, 1, -1)

            # 批量评估
            H_new = self._fits_batch(S)

            # 向量化更新个体最优
            improved = H_new < H_pbest
            S_pbest[improved] = S[improved]
            H_pbest[improved] = H_new[improved]

            # 更新全局最优
            min_idx = np.argmin(H_new)
            if H_new[min_idx] < H_gbest:
                H_gbest = H_new[min_idx]
                S_gbest = S[min_idx].copy()

        H, Ee, En = self._eval(S_gbest)
        return S_gbest, H, Ee, En


# ==================== 4. 模拟退火（增量计算） ====================
class SASolver(BaseSolver):
    """模拟退火（增量能量计算加速版）。
    
    数学等价于solvers.py中的SASolver，但使用增量能量计算。
    每次翻转节点i后，只计算与i相关的能量变化，复杂度O(v)替代O(v²)。
    """
    def __init__(self, adj, node_attr=None, edge_mask=None, omega=0.5,
                 max_iter=5000, T0=1.0, alpha=0.995, T_min=1e-6,
                 seed=None):
        super().__init__(adj, node_attr, edge_mask, omega, seed)
        self.max_iter = max_iter
        self.T0 = T0
        self.alpha = alpha
        self.T_min = T_min
        
        # 预计算用于增量计算的向量
        self._N_prod_row = self._Np  # N[i]*N[j] for all j

    def run(self):
        S = self.rng.choice([1, -1], self.v).astype(float)
        H, Ee, En = self._eval(S)

        best_S = S.copy()
        best_H = H

        T = self.T0
        for _ in range(self.max_iter):
            if T < self.T_min:
                break

            i = self.rng.randint(0, self.v)
            
            # 增量计算能量变化（O(v)复杂度）
            # dEn = S[i] * sum_{j != i} (N[i]*N[j]*S[j]) (for E_n = 0.25 * sum_{i != j})
            dEn = S[i] * np.dot(self._N_prod_row[i, :], S)
            # dEe = S[i] * Σ_j (A[i,j]*S[j])，边项不受属性符号门控
            dEe = S[i] * np.dot(self._A_masked[i, :], S)
            
            dH = self.omega * dEn + (1 - self.omega) * dEe
            H_new = H + dH

            if dH <= 0 or self.rng.random() < np.exp(-dH / T):
                S[i] = -S[i]
                H = H_new
                if H < best_H:
                    best_H = H
                    best_S = S.copy()
            # 注意：这里不需要else翻回去，因为我们先计算dH再决定是否翻转

            T *= self.alpha

        H, Ee, En = self._eval(best_S)
        return best_S, H, Ee, En


# ==================== 一次性运行四个求解器 ====================
def run_all_solvers(A, N, E_mask, omega=0.5, seed=None):
    """依次运行四个求解器，打印对比结果。"""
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
    import time
    from .generator import generate, CONFIG

    print("=" * 50)
    print("性能对比：solvers.py vs solvers_fast.py")
    print("=" * 50)

    A, N, s_gt, E_mask = generate(**CONFIG)
    print(f"\n网络: {CONFIG['num_nodes']} 节点")
    
    # 测试原始版本
    from .solvers import GreedySolver as GS_orig, GASolver as GA_orig, PSOSolver as PSO_orig, SASolver as SA_orig
    
    print("\n--- 原始版本 ---")
    t0 = time.time()
    for name, cls in [("Greedy", GS_orig), ("GA", GA_orig), ("PSO", PSO_orig), ("SA", SA_orig)]:
        solver = cls(A, N, edge_mask=E_mask, omega=0.5, seed=CONFIG['seed'])
        S, H, Ee, En = solver.run()
        print(f"  {name:>8}: H={H:.2f}  Ee={Ee:.2f}  En={En:.2f}")
    t_orig = time.time() - t0
    
    # 测试加速版本
    print("\n--- 加速版本 ---")
    t0 = time.time()
    for name, cls in [("Greedy", GreedySolver), ("GA", GASolver), ("PSO", PSOSolver), ("SA", SASolver)]:
        solver = cls(A, N, edge_mask=E_mask, omega=0.5, seed=CONFIG['seed'])
        S, H, Ee, En = solver.run()
        print(f"  {name:>8}: H={H:.2f}  Ee={Ee:.2f}  En={En:.2f}")
    t_fast = time.time() - t0
    
    print(f"\n总耗时: 原始={t_orig:.2f}s, 加速={t_fast:.2f}s, 加速比={t_orig/t_fast:.1f}x")

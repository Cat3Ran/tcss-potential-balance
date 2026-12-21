#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""History-recording interfaces for the standard solvers.

The MA entry point is an alias of the single MA implementation in
``communitybalance.ma``.  No experimental MA variant is defined here.
"""

import numpy as np

from .solvers import GASolver, GreedySolver, PSOSolver, SASolver
from .ma import CommunityBalanceMA


# Compatibility name only; it points to the one MA implementation.
CommunityBalanceMA_with_History = CommunityBalanceMA


# ==================== Greedy 副本（带历史） ====================
class GreedySolver_with_History(GreedySolver):
    """Inherits GreedySolver and adds run_with_history()."""

    def run_with_history(self):
        """返回 (best_S, H, Ee, En, history)，history[i] = 第 i 次重启后的当前最优能量。"""
        best_S, best_H = None, np.inf
        history = []
        assessments = []
        restarts = (self._planned_restarts() if self.candidate_budget is not None
                    else self.max_restarts)
        for _ in range(restarts):
            if self._out_of_budget():
                break
            if (
                self.assessment_budget is not None
                and self.n_assessments >= self.assessment_budget
            ):
                break
            S_init = self.rng.choice([1, -1], self.v)
            S, H = self._local_search(S_init)
            if H < best_H:
                best_H = H
                best_S = S.copy()
            self.restarts_used += 1
            history.append(best_H)
            assessments.append(self.n_assessments)
        if self.n_local_search_calls:
            self.mean_sweeps_per_restart = self.n_sweeps / self.n_local_search_calls
        if best_S is None:
            best_S = np.ones(self.v, dtype=int)
            best_H, _, _ = self._eval(best_S)
        H, Ee, En = self._eval(best_S)
        self.assessment_history = assessments
        return best_S, H, Ee, En, history


# ==================== GA 副本（带历史） ====================
class GASolver_with_History(GASolver):
    """继承 GASolver，添加 run_with_history()。"""

    def run_with_history(self):
        """返回 (best_S, H, Ee, En, history)，history[gen] = 第 gen 代种群最优能量。"""
        pop = self._init_pop()
        fits = self._fits(pop)
        best_idx = np.argmin(fits)
        best_S, best_H = pop[best_idx].copy(), fits[best_idx]
        history = [best_H]
        assessments = [self.n_assessments]

        for gen in range(self.max_gen):
            if self._out_of_budget():
                break
            parents = self._select(pop, fits)
            off = self._crossover(parents)
            off = self._mutate(off)
            off_fits = self._fits(off)

            combined = np.vstack([pop, off])
            combined_fits = np.hstack([fits, off_fits])
            elite_idx = np.argsort(combined_fits)[:self.pop_size]
            pop = combined[elite_idx]
            fits = combined_fits[elite_idx]

            if fits[0] < best_H:
                best_H = fits[0]
                best_S = pop[0].copy()
            history.append(best_H)
            assessments.append(self.n_assessments)

        H, Ee, En = self._eval(best_S)
        self.assessment_history = assessments
        return best_S, H, Ee, En, history


# ==================== PSO 副本（带历史） ====================
class PSOSolver_with_History(PSOSolver):
    """继承 PSOSolver，添加 run_with_history()。"""

    def run_with_history(self):
        """返回 (S_gbest, H, Ee, En, history)，history[iter] = 第 iter 代全局最优能量。"""
        n = self.n_particles
        v_dim = self.v

        S = self.rng.choice([1, -1], (n, v_dim)).astype(float)
        V = self.rng.uniform(-1, 1, (n, v_dim))

        H_vals = np.array([self._eval(S[i])[0] for i in range(n)])

        S_pbest = S.copy()
        H_pbest = H_vals.copy()

        gbest_idx = np.argmin(H_pbest)
        S_gbest = S_pbest[gbest_idx].copy()
        H_gbest = H_pbest[gbest_idx]
        history = [H_gbest]
        assessments = [self.n_assessments]

        for _ in range(self.max_iter):
            if self._out_of_budget():
                break
            for i in range(n):
                r1 = self.rng.random(v_dim)
                r2 = self.rng.random(v_dim)

                V[i] = (self.w * V[i]
                        + self.c1 * r1 * (S_pbest[i] - S[i])
                        + self.c2 * r2 * (S_gbest - S[i]))

                V[i] = np.clip(V[i], -self.v_max, self.v_max)

                prob = self._sigmoid(V[i])
                S[i] = np.where(self.rng.random(v_dim) < prob, 1, -1)

                H_new, _, _ = self._eval(S[i])
                if H_new < H_pbest[i]:
                    H_pbest[i] = H_new
                    S_pbest[i] = S[i].copy()
                    if H_new < H_gbest:
                        H_gbest = H_new
                        S_gbest = S[i].copy()
            history.append(H_gbest)
            assessments.append(self.n_assessments)

        H, Ee, En = self._eval(S_gbest)
        self.assessment_history = assessments
        return S_gbest, H, Ee, En, history


# ==================== SA 副本（带历史） ====================
class SASolver_with_History(SASolver):
    """继承 SASolver，添加 run_with_history()。"""

    def run_with_history(self):
        """返回 (best_S, H, Ee, En, history)。
        history 记录每 sample_interval 步的当前最优能量（约 1000 个采样点）。"""
        S = self.rng.choice([1, -1], self.v).astype(float)
        H, Ee, En = self._eval(S)

        best_S = S.copy()
        best_H = H

        history = [best_H]
        assessments = [self.n_assessments]
        sample_interval = max(1, self.max_iter // 1000)

        T = self.T0
        for step in range(self.max_iter):
            if T < self.T_min or self._out_of_budget():
                break

            i = self.rng.randint(0, self.v)
            S[i] = -S[i]

            H_new, Ee_new, En_new = self._eval(S)
            dH = H_new - H

            if dH <= 0 or self.rng.random() < np.exp(-dH / T):
                H, Ee, En = H_new, Ee_new, En_new
                if H < best_H:
                    best_H = H
                    best_S = S.copy()
            else:
                S[i] = -S[i]

            if (step + 1) % sample_interval == 0:
                history.append(best_H)
                assessments.append(self.n_assessments)

            T *= self.alpha

        if len(history) == 0 or history[-1] != best_H:
            history.append(best_H)
            assessments.append(self.n_assessments)

        H, Ee, En = self._eval(best_S)
        self.assessment_history = assessments
        return best_S, H, Ee, En, history

# -*- coding: utf-8 -*-
"""One shared coordinate-descent primitive for every algorithm.

Greedy descent and the MA local search used to differ in two ways that made the
comparison unfair:

* the unit of work (an O(V) incremental delta versus an O(V^2) full energy
  recomputation), and
* the stopping rule (greedy ran sweeps until no improvement, i.e. an unbounded
  amount of work, while the population algorithms stopped after a fixed number
  of generations or steps).

This module fixes both.  Every inspected neighbour costs the same, and every
algorithm can be given the same assessment budget.  Acceptance uses the exact
single-flip delta, so the trajectory is identical to recomputing the objective
for each candidate.
"""
import numpy as np


def descent(S, M, rng, assessment_budget=None, max_sweeps=None):
    """Run first-improvement coordinate descent on label vector ``S``.

    Parameters
    ----------
    S : ndarray
        Current labels in {-1, +1}; modified in place and returned.
    M : ndarray
        Interaction matrix from :func:`communitybalance.energy.interaction_matrix`.
    rng : np.random.RandomState
        Shared generator; one permutation is drawn per sweep.
    assessment_budget : int or None
        Maximum number of neighbours to inspect.  ``None`` means run sweeps
        until no single flip improves, which is the classical rule.
    max_sweeps : int or None
        Optional cap on the number of sweeps, used only by the budget audit
        that reports how many sweeps convergence needs.

    Returns
    -------
    (S, assessments, sweeps)
    """
    S = np.asarray(S, dtype=float)
    v = S.shape[0]
    deltas = S * (M @ S)
    assessments = 0
    sweeps = 0
    improved = True
    while improved and (max_sweeps is None or sweeps < max_sweeps):
        improved = False
        sweeps += 1
        for i in rng.permutation(v):
            if assessment_budget is not None and assessments >= assessment_budget:
                return S, assessments, sweeps
            assessments += 1
            if deltas[i] < 0:
                old = S[i]
                deltas = deltas - 2.0 * old * (M[:, i] * S)
                deltas[i] = -deltas[i]
                S[i] = -old
                improved = True
    return S, assessments, sweeps

def measure_restart_cost(M, v, seed=None, n_descents=10, max_sweeps=None):
    """Measure how many assessed candidates one converged descent costs.

    Algorithm 3 recomputes the full energy after every trial flip, so one inspected
    neighbour is one assessed candidate and one descent costs
    ``1 + V * sweeps`` candidates.  A driver measures this once per instance and
    converts a shared candidate budget into a whole number of atomic restarts.

    Returns
    -------
    dict with mean/max candidates per descent and the mean/max sweep count.
    """
    rng = np.random.RandomState(seed)
    candidates = []
    sweeps_list = []
    for _ in range(n_descents):
        S = rng.choice([1.0, -1.0], v)
        _, assessments, sweeps = descent(S, M, rng, max_sweeps=max_sweeps)
        candidates.append(1.0 + float(assessments))
        sweeps_list.append(float(sweeps))
    return {
        "n_descents": int(n_descents),
        "mean_candidates": float(np.mean(candidates)),
        "std_candidates": float(np.std(candidates)),
        "max_candidates": float(np.max(candidates)),
        "mean_sweeps": float(np.mean(sweeps_list)),
        "max_sweeps": float(np.max(sweeps_list)),
    }

"""Shared energy function used by every solver in this package.

The implementation is intentionally kept in one place.  It is the function
reported in Eqs. (2)--(4) of the manuscript; changing it changes every
algorithm and every experiment at once.
"""
import numpy as np


def energy(S, A, N, E_mask, omega=0.5):
    """Return ``(H, E_e, E_n)`` for a binary cluster-label vector.

    Potential states are encoded directly in the matrices by marker values
    (``markers.POTENTIAL_EDGE`` / ``markers.POTENTIAL_NODE``); no edge mask is used.
    ``A[i, j] = 0`` means that no edge exists, ``A[i, j] in {-1, +1}`` is an explicit
    sign, and the marker denotes a potential edge.  The marker value enters the
    formula unchanged.
    """
    v = len(S)
    Sp = np.outer(S, S)
    tri = np.triu(np.ones((v, v), bool), 1)

    # E_node = 0.25 * sum_{i != j} (|n_i n_j| - n_i n_j s_i s_j) = 0.5 * sum_{i < j} (...)
    Np = np.outer(N, N)
    np.fill_diagonal(Np, 0)
    Sp_diag0 = Sp.copy()
    np.fill_diagonal(Sp_diag0, 0)
    En = 0.25 * np.sum(np.abs(Np) - Np * Sp_diag0)

    # E_edge = 0.5 * sum_{i<j} (|a_ij| - a_ij s_i s_j)
    # Every pair is summed; a non-edge has a_ij = 0 and contributes nothing, and a
    # potential edge contributes its marker value through the same expression.
    Ee = 0.5 * np.sum(np.abs(A[tri]) - A[tri] * Sp[tri])
    return omega * En + (1 - omega) * Ee, Ee, En


def flip_deltas(S, A, N, E_mask, omega=0.5):
    """Return the exact energy change caused by flipping each single label.

    ``deltas[i]`` equals ``energy(flip_i(S)) - energy(S)`` for every node, so any
    algorithm can use one shared O(V) neighbourhood primitive instead of mixing
    incremental deltas with full energy recomputation.  Keeping this in a single
    place is what makes the per-assessment cost of Greedy and of the MA local
    search directly comparable.
    """
    S = np.asarray(S, dtype=float)
    N = np.asarray(N, dtype=float)
    outer_N = np.outer(N, N)
    np.fill_diagonal(outer_N, 0.0)
    node_term = (outer_N @ S) * S
    edge_term = (A @ S) * S
    return omega * node_term + (1.0 - omega) * edge_term


def interaction_matrix(A, N, E_mask, omega=0.5):
    """Return M such that the flip delta of node i is ``S[i] * (M @ S)[i]``.

    ``flip_deltas`` is ``S * (M @ S)``.  Sharing this matrix lets the greedy
    descent and the MA local search inspect one neighbour in O(V) work, so a
    counted assessment means the same amount of computation for every
    algorithm.
    """
    A = np.asarray(A, dtype=float)
    N = np.asarray(N, dtype=float)
    S_shape = A.shape[0]
    outer_N = np.outer(N, N)
    np.fill_diagonal(outer_N, 0.0)
    weighted_A = A.copy()
    np.fill_diagonal(weighted_A, 0.0)
    return omega * outer_N + (1.0 - omega) * weighted_A

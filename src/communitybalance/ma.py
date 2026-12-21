# pyright: reportMissingParameterType=false, reportUnknownParameterType=false, reportUnknownVariableType=false, reportUnknownMemberType=false, reportUnknownArgumentType=false, reportUnannotatedClassAttribute=false, reportAny=false, reportUnusedVariable=false
"""MA implementation for the manuscript.

This module is the only MA implementation in the package.  Its control flow
follows Algorithm 1 of the manuscript: random initialization, tournament
selection, single-point crossover, bitwise mutation, a neighbor-voting update
on every offspring population, energy evaluation, local search on the single
lowest-energy offspring, and elitist preservation.

The node marker ``n_i = 0`` is an attribute-sign marker, not a missing-node
indicator.  Potential edges are represented by ``E_mask[i, j] = True`` together
with ``A[i, j] = 0``; they participate in the topology but contribute zero
sign evidence.
"""
import numpy as np

from .descent import descent
from .energy import energy, interaction_matrix
from .io import load_adj_from_txt

__all__ = ["MA", "CommunityBalanceMA", "energy", "load_adj_from_txt"]


class CommunityBalanceMA:
    """Memetic algorithm with neighbor voting and greedy local search.

    Parameters follow Algorithm 1.  Numeric values are deliberately supplied
    by each experiment rather than inferred from the paper's examples, because
    the manuscript uses different search budgets in different experiment
    groups.
    """

    def __init__(
        self,
        adj,
        node_attr=None,
        edge_mask=None,
        omega=0.5,
        pop_size=200,
        pool_size=100,
        max_gen=50,
        pc=0.9,
        pm=0.1,
        tournament_size=2,
        local_search_top_k=1,
        candidate_budget=None,
        seed=None,
        initial_solution=None,
        use_voting=True,
        use_local_search=True,
        use_delta_local_search=False,
    ):
        self.A = np.array(adj, dtype=float)
        if self.A.ndim != 2 or self.A.shape[0] != self.A.shape[1]:
            raise ValueError("adj must be a square matrix")
        self.v = self.A.shape[0]
        self.N = (
            np.array(node_attr, dtype=float).ravel()
            if node_attr is not None
            else np.ones(self.v, dtype=float)
        )
        if self.N.size != self.v:
            raise ValueError("node_attr length must equal the number of nodes")

        if edge_mask is not None:
            self.E_mask = np.array(edge_mask, dtype=bool)
        else:
            self.E_mask = self.A != 0
        if self.E_mask.shape != self.A.shape:
            raise ValueError("edge_mask shape must equal adj shape")

        self.omega = omega
        self.pop_size = pop_size
        self.pool_size = pool_size
        self.max_gen = max_gen
        self.pc = pc
        self.pm = pm
        self.tournament_size = tournament_size
        self.local_search_top_k = max(1, int(local_search_top_k))
        self.candidate_budget = candidate_budget
        self.seed = seed
        self.rng = np.random.RandomState(seed)
        # Budget accounting only: these counters never affect the search stream.
        self.n_energy_calls = 0
        self.n_local_search_calls = 0
        self.assessment_history = []
        if initial_solution is None:
            self.initial_solution = None
        else:
            initial = np.asarray(initial_solution, dtype=int).ravel()
            if initial.size != self.v:
                raise ValueError("initial_solution length must equal the number of nodes")
            self.initial_solution = initial.copy()
        self.use_voting = bool(use_voting)
        self.use_local_search = bool(use_local_search)
        self.use_delta_local_search = bool(use_delta_local_search)
        self.n_neighbor_checks = 0
        self._M = interaction_matrix(self.A, self.N, self.E_mask, self.omega)

        # Joint vote matrix v_i = omega * sum_{j!=i} n_i n_j s_j + (1 - omega) * sum_{j!=i} a_ij s_j.
        # For potential nodes (n_i = 0), this reduces to (1 - omega) * sum_{j!=i} a_ij s_j;
        # for explicit nodes, it balances relational ties and attribute compatibility under omega.
        self._vote_matrix = self._M

    @property
    def n_assessments(self):
        """Candidate solutions assessed so far.

        The full-energy local search counts one energy call per inspected neighbour,
        and the shared delta local search counts one neighbour check per inspected
        neighbour, so both paths report the same amount of work.
        """
        return self.n_energy_calls + self.n_neighbor_checks

    def _energy(self, S):
        """Single accounting point for every energy evaluation."""
        self.n_energy_calls += 1
        return energy(S, self.A, self.N, self.E_mask, self.omega)

    def _fits(self, pop):
        return np.array(
            [
                self._energy(s)[0]
                for s in pop
            ],
            dtype=float,
        )

    def init_pop(self):
        """Randomly initialize chromosomes with entries in {-1, +1}."""
        pop = self.rng.choice([1, -1], size=(self.pop_size, self.v)).astype(int)
        if self.initial_solution is not None:
            pop[0] = self.initial_solution
        return pop

    def neighbor_voting_update(self, pop):
        """Apply Algorithm 2 to every chromosome in ``pop``.

        Votes are computed from each chromosome before that chromosome is
        changed.  A zero vote retains the current label.
        """
        updated = np.array(pop, dtype=int, copy=True)
        for p in range(len(updated)):
            old = updated[p].copy()
            votes = self._vote_matrix @ old
            updated[p, votes > 0] = 1
            updated[p, votes < 0] = -1
        return updated

    def select(self, pop, fits):
        """Tournament selection with replacement at the population level."""
        pool = np.zeros((self.pool_size, self.v), dtype=int)
        for i in range(self.pool_size):
            candidates = self.rng.choice(
                self.pop_size, self.tournament_size, replace=False
            )
            pool[i] = pop[candidates[np.argmin(fits[candidates])]].copy()
        return pool

    def crossover(self, pool):
        """Single-point crossover with probability ``pc``."""
        offspring = np.zeros_like(pool)
        for i in range(0, self.pool_size, 2):
            first = pool[i].copy()
            second = pool[min(i + 1, self.pool_size - 1)].copy()
            if self.rng.random() < self.pc:
                point = self.rng.randint(0, self.v)
                first[point:], second[point:] = (
                    second[point:].copy(),
                    first[point:].copy(),
                )
            offspring[i] = first
            if i + 1 < self.pool_size:
                offspring[i + 1] = second
        return offspring

    def mutate(self, off):
        """Flip each gene independently with probability ``pm``."""
        off[self.rng.random(off.shape) < self.pm] *= -1
        return off

    def local_search(self, S):
        """Greedy local search from Algorithm 3.

        The neighborhood is a single-label flip.  After each flip the *full*
        energy is recomputed, as specified in the manuscript; a flip is kept
        only when the new energy is strictly lower.
        """
        S = np.array(S, dtype=int, copy=True)
        self.n_local_search_calls += 1
        if self.use_delta_local_search:
            float_labels = S.astype(float)
            _, assessments, _ = descent(float_labels, self._M, self.rng, max_sweeps=1)
            # the initial delta vector costs one full energy evaluation
            self.n_neighbor_checks += assessments + 1
            return np.rint(float_labels).astype(int)
        current = self._energy(S)[0]

        for i in self.rng.permutation(self.v):
            S[i] *= -1
            candidate = self._energy(S)[0]
            if candidate < current:
                current = candidate
            else:
                S[i] *= -1
        return S

    def _run(self, record_history=False):
        pop = self.init_pop()
        fits = self._fits(pop)
        history = []
        assessments = []

        for _ in range(self.max_gen):
            if (self.candidate_budget is not None
                    and self.n_assessments >= self.candidate_budget):
                break
            pool = self.select(pop, fits)
            off = self.crossover(pool)
            off = self.mutate(off)
            if self.use_voting:
                off = self.neighbor_voting_update(off)
            off_fits = self._fits(off)

            if self.use_local_search:
                top_k = min(self.local_search_top_k, len(off_fits))
                for index in np.argsort(off_fits)[:top_k]:
                    index = int(index)
                    off[index] = self.local_search(off[index].copy())
                    off_fits[index] = self._energy(off[index])[0]

            combined = np.vstack([pop, off])
            combined_fits = np.hstack([fits, off_fits])
            elite = np.argsort(combined_fits)[: self.pop_size]
            pop = combined[elite]
            fits = combined_fits[elite]

            if record_history:
                history.append(float(fits[0]))
                assessments.append(self.n_assessments)

        best_index = int(np.argmin(fits))
        best_S = pop[best_index].copy()
        H_total, Ee, En = self._energy(best_S)
        if record_history:
            self.assessment_history = assessments
            return best_S, H_total, Ee, En, history
        return best_S, H_total, Ee, En

    def run(self):
        """Run Algorithm 1 and return ``(S, H, Ee, En)``."""
        return self._run(record_history=False)

    def run_with_history(self):
        """Run the same Algorithm 1 while recording the elite energy.

        This is a diagnostic interface for convergence plots; it does not
        change the algorithm or its random stream.
        """
        return self._run(record_history=True)

MA = CommunityBalanceMA

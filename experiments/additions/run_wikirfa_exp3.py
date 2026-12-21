# -*- coding: utf-8 -*-
"""Run Section IV-C noise-scan benchmark on SNAP Wiki-RfA (11,381 nodes, 181,906 edges)
using mathematically exact O(|E| + |V|) sparse energy, voting, and local search.
"""
from __future__ import annotations

import gzip
import json
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh

ROOT = Path(__file__).resolve().parents[2]
WIKI_PATH = ROOT / "data/raw/wiki-RfA.txt.gz"
OUT_JSON = ROOT / "outputs/wikirfa_exp3_results.json"
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

MU_VALUES = (0.0, 0.1, 0.2, 0.3, 0.4)
N_TRIALS = 5
PE = 0.2
PN = 0.2
OMEGA = 0.5


def load_wikirfa():
    edge_votes = defaultdict(int)
    edge_seen = set()
    nodes = set()
    src = tgt = vot = None
    with gzip.open(WIKI_PATH, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                if src is not None and tgt is not None and vot is not None and src != tgt:
                    nodes.add(src); nodes.add(tgt)
                    u, v = (src, tgt) if src < tgt else (tgt, src)
                    edge_votes[(u, v)] += vot
                    edge_seen.add((u, v))
                src = tgt = vot = None
            elif line.startswith("SRC:"):
                src = line[4:]
            elif line.startswith("TGT:"):
                tgt = line[4:]
            elif line.startswith("VOT:"):
                vot = int(line[4:])

    idx_map = {name: i for i, name in enumerate(sorted(nodes))}
    n = len(idx_map)
    u_list, v_list, w_list = [], [], []
    n_pos = n_neg = n_zero = 0
    for (u, v), s in edge_votes.items():
        iu, iv = idx_map[u], idx_map[v]
        if s > 0:
            val = 1.0; n_pos += 1
        elif s < 0:
            val = -1.0; n_neg += 1
        else:
            val = 0.0; n_zero += 1
        u_list.append(iu); v_list.append(iv); w_list.append(val)
    return n, np.array(u_list, dtype=np.int32), np.array(v_list, dtype=np.int32), np.array(w_list, dtype=float), n_pos, n_neg, n_zero


class SparseInstance:
    """Exact O(|E| + |V|) evaluator for H(S) = omega*E_n(S) + (1-omega)*E_e(S)."""
    def __init__(self, n: int, u: np.ndarray, v: np.ndarray, w: np.ndarray, N: np.ndarray, omega: float):
        self.n = n
        self.N = N.astype(float, copy=False)
        self.omega = float(omega)
        self.k = int(np.sum(self.N != 0.0))
        self.const_En = 0.25 * (self.k * self.k - float(np.sum(self.N != 0.0)))  # note: sum_{i<j}(|n_i n_j| - n_i n_j s_i s_j) = 0.25*(k^2 - (sum n_i s_i)^2)
        # Wait: sum_{i<j} |n_i n_j| = k*(k-1)/2, and sum_{i<j} n_i n_j s_i s_j = 0.5*((sum n_i s_i)^2 - k)
        # So exact E_n = 0.25 * (k^2 - (sum n_i s_i)^2) !! Let's use exact 0.25 * (k^2 - dot^2).
        rows = np.concatenate([u, v])
        cols = np.concatenate([v, u])
        vals = np.concatenate([w, w])
        self.A_sp = sp.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=float)
        self.A_sp.sum_duplicates()
        self.const_Ee = 0.5 * float(np.sum(np.abs(w)))
        self.indptr = self.A_sp.indptr
        self.indices = self.A_sp.indices
        self.data = self.A_sp.data

    def energy(self, S: np.ndarray) -> float:
        ee = self.const_Ee - 0.25 * float(S @ (self.A_sp @ S))
        if self.omega == 0.0 or self.k == 0:
            return (1.0 - self.omega) * ee
        dot = float(np.dot(self.N, S))
        en = 0.25 * (self.k * self.k - dot * dot)
        return self.omega * en + (1.0 - self.omega) * ee

    def energy_batch(self, P: np.ndarray) -> np.ndarray:
        # P: (pop, n)
        AP = (self.A_sp @ P.T).T  # (pop, n)
        ee = self.const_Ee - 0.25 * np.einsum("ij,ij->i", P, AP)
        if self.omega == 0.0 or self.k == 0:
            return (1.0 - self.omega) * ee
        dots = P @ self.N
        en = 0.25 * (self.k * self.k - dots * dots)
        return self.omega * en + (1.0 - self.omega) * ee

    def vote_batch(self, P: np.ndarray) -> np.ndarray:
        # v_i = omega * n_i * (sum_j n_j s_j - n_i s_i) + (1-omega) * (A S)_i
        edge_part = (self.A_sp @ P.T).T
        if self.omega == 0.0 or self.k == 0:
            v = (1.0 - self.omega) * edge_part
        else:
            dots = (P @ self.N)[:, None]
            node_part = self.N[None, :] * (dots - P * self.N[None, :])
            v = self.omega * node_part + (1.0 - self.omega) * edge_part
        out = P.copy()
        out[v > 0.0] = 1.0
        out[v < 0.0] = -1.0
        return out

    def local_search_single_pass(self, S: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, float, int]:
        S = S.copy()
        cur_h = self.energy(S)
        dot = float(np.dot(self.N, S))
        indptr, indices, data = self.indptr, self.indices, self.data
        N = self.N
        om = self.omega
        one_om = 1.0 - om
        order = rng.permutation(self.n)
        for i in order:
            si = S[i]
            # Edge delta: S[i] * sum_j a_ij s_j
            st, en = indptr[i], indptr[i + 1]
            d_ee = si * float(np.dot(data[st:en], S[indices[st:en]])) if st < en else 0.0
            # Node delta: dot_new = dot - 2 * N[i] * si
            ni = N[i]
            if om > 0.0 and ni != 0.0:
                new_dot = dot - 2.0 * ni * si
                d_en = 0.25 * (dot * dot - new_dot * new_dot)
                delta = om * d_en + one_om * d_ee
            else:
                new_dot = dot
                delta = one_om * d_ee
            if delta < -1e-12:
                S[i] = -si
                cur_h += delta
                dot = new_dot
        return S, cur_h, self.n


def run_ma(inst: SparseInstance, pop_size=50, pool_size=50, max_gen=50, pc=0.9, pm=0.1, seed=42):
    rng = np.random.default_rng(seed)
    n = inst.n
    P = rng.choice([-1.0, 1.0], size=(pop_size, n))
    fit = inst.energy_batch(P)
    evals = pop_size
    for _ in range(max_gen):
        # Tournament size 2
        idx1 = rng.integers(0, pop_size, size=pool_size)
        idx2 = rng.integers(0, pop_size, size=pool_size)
        win = np.where(fit[idx1] <= fit[idx2], idx1, idx2)
        parents = P[win].copy()
        # Single-point crossover
        off = parents.copy()
        for q in range(0, pool_size - 1, 2):
            if rng.random() < pc:
                pt = int(rng.integers(1, n))
                off[q, pt:], off[q + 1, pt:] = parents[q + 1, pt:], parents[q, pt:]
        # Bitwise mutation
        mut_mask = rng.random(size=off.shape) < pm
        off[mut_mask] = -off[mut_mask]
        # Neighbor voting
        off = inst.vote_batch(off)
        fit_off = inst.energy_batch(off)
        evals += pool_size
        best_q = int(np.argmin(fit_off))
        s_ls, h_ls, ls_ev = inst.local_search_single_pass(off[best_q], rng)
        off[best_q] = s_ls
        fit_off[best_q] = h_ls
        evals += ls_ev
        # Elitist replacement
        comb_P = np.vstack([P, off])
        comb_f = np.concatenate([fit, fit_off])
        keep = np.argsort(comb_f)[:pop_size]
        P, fit = comb_P[keep], comb_f[keep]
    best = int(np.argmin(fit))
    return P[best], float(fit[best]), evals


def run_ga(inst: SparseInstance, pop_size=50, pool_size=50, max_gen=50, pc=0.9, pm=0.1, seed=42):
    rng = np.random.default_rng(seed)
    n = inst.n
    P = rng.choice([-1.0, 1.0], size=(pop_size, n))
    fit = inst.energy_batch(P)
    evals = pop_size
    for _ in range(max_gen):
        idx1 = rng.integers(0, pop_size, size=pool_size)
        idx2 = rng.integers(0, pop_size, size=pool_size)
        win = np.where(fit[idx1] <= fit[idx2], idx1, idx2)
        parents = P[win].copy()
        off = parents.copy()
        for q in range(0, pool_size - 1, 2):
            if rng.random() < pc:
                pt = int(rng.integers(1, n))
                off[q, pt:], off[q + 1, pt:] = parents[q + 1, pt:], parents[q, pt:]
        mut_mask = rng.random(size=off.shape) < pm
        off[mut_mask] = -off[mut_mask]
        fit_off = inst.energy_batch(off)
        evals += pool_size
        comb_P = np.vstack([P, off])
        comb_f = np.concatenate([fit, fit_off])
        keep = np.argsort(comb_f)[:pop_size]
        P, fit = comb_P[keep], comb_f[keep]
    best = int(np.argmin(fit))
    return P[best], float(fit[best]), evals


def run_greedy(inst: SparseInstance, restarts=5, seed=42):
    rng = np.random.default_rng(seed)
    best_S, best_h = None, float("inf")
    evals = 0
    for _ in range(restarts):
        S = rng.choice([-1.0, 1.0], size=inst.n)
        s_ls, h_ls, ls_ev = inst.local_search_single_pass(S, rng)
        evals += 1 + ls_ev
        if h_ls < best_h:
            best_h, best_S = h_ls, s_ls
    return best_S, float(best_h), evals


def run_pso(inst: SparseInstance, n_particles=100, max_iter=50, seed=42):
    rng = np.random.default_rng(seed)
    n = inst.n
    X = rng.choice([-1.0, 1.0], size=(n_particles, n))
    V = rng.uniform(-1.0, 1.0, size=(n_particles, n))
    fit = inst.energy_batch(X)
    evals = n_particles
    pbest = X.copy()
    pbest_f = fit.copy()
    g_idx = int(np.argmin(pbest_f))
    gbest = pbest[g_idx].copy()
    gbest_f = float(pbest_f[g_idx])
    for _ in range(max_iter):
        r1 = rng.random(size=X.shape)
        r2 = rng.random(size=X.shape)
        V = 0.7 * V + 1.5 * r1 * (pbest - X) + 1.5 * r2 * (gbest[None, :] - X)
        V = np.clip(V, -6.0, 6.0)
        sig = 1.0 / (1.0 + np.exp(-V))
        X = np.where(rng.random(size=X.shape) < sig, 1.0, -1.0)
        fit = inst.energy_batch(X)
        evals += n_particles
        improved = fit < pbest_f
        pbest[improved] = X[improved]
        pbest_f[improved] = fit[improved]
        g_idx = int(np.argmin(pbest_f))
        if pbest_f[g_idx] < gbest_f:
            gbest_f = float(pbest_f[g_idx])
            gbest = pbest[g_idx].copy()
    return gbest, gbest_f, evals


def run_sa(inst: SparseInstance, max_iter=2500, seed=42):
    rng = np.random.default_rng(seed)
    n = inst.n
    S = rng.choice([-1.0, 1.0], size=n)
    cur_h = inst.energy(S)
    best_h = cur_h
    best_S = S.copy()
    dot = float(np.dot(inst.N, S))
    T = 1.0
    alpha = float((1e-6 / 1.0) ** (1.0 / max_iter))
    indptr, indices, data = inst.indptr, inst.indices, inst.data
    N, om, one_om = inst.N, inst.omega, 1.0 - inst.omega
    for _ in range(max_iter):
        i = int(rng.integers(0, n))
        si = S[i]
        st, en = indptr[i], indptr[i + 1]
        d_ee = si * float(np.dot(data[st:en], S[indices[st:en]])) if st < en else 0.0
        ni = N[i]
        if om > 0.0 and ni != 0.0:
            new_dot = dot - 2.0 * ni * si
            d_en = 0.25 * (dot * dot - new_dot * new_dot)
            delta = om * d_en + one_om * d_ee
        else:
            new_dot = dot
            delta = one_om * d_ee
        if delta <= 0.0 or rng.random() < np.exp(-delta / max(T, 1e-12)):
            S[i] = -si
            cur_h += delta
            dot = new_dot
            if cur_h < best_h:
                best_h = cur_h
                best_S = S.copy()
        T *= alpha
    return best_S, float(best_h), max_iter + 1


def build_perturbed(n, u, v, w_orig, N_orig, mu1, mu2, pe, pn, seed):
    rng = np.random.default_rng(seed)
    w = w_orig.copy()
    N = N_orig.copy()
    if mu1 > 0.0:
        nz = w != 0.0
        fl = nz & (rng.random(len(w)) < mu1)
        w[fl] = -w[fl]
    if mu2 > 0.0:
        nz_n = N != 0.0
        fl_n = nz_n & (rng.random(n) < mu2)
        N[fl_n] = -N[fl_n]
    if pe > 0.0:
        nz = w != 0.0
        mk = nz & (rng.random(len(w)) < pe)
        w[mk] = 0.0
    if pn > 0.0:
        mk_n = rng.random(n) < pn
        N[mk_n] = 0.0
    return w, N


def _run_one_config(args):
    n, u, v, w_orig, best_N, scan_name, mu1, mu2 = args
    runners = {
        "MA": lambda inst, sd: run_ma(inst, seed=sd),
        "GA": lambda inst, sd: run_ga(inst, seed=sd),
        "Greedy": lambda inst, sd: run_greedy(inst, seed=sd),
        "PSO": lambda inst, sd: run_pso(inst, seed=sd),
        "SA": lambda inst, sd: run_sa(inst, seed=sd),
    }
    key = f"mu1={mu1:.1f}_mu2={mu2:.1f}"
    out = {}
    for alg, fn in runners.items():
        hs, ts, evs = [], [], []
        for tr in range(N_TRIALS):
            w_p, N_p = build_perturbed(n, u, v, w_orig, best_N, mu1, mu2, PE, PN, seed=100 + tr)
            inst = SparseInstance(n, u, v, w_p, N_p, omega=OMEGA)
            ts0 = time.perf_counter()
            _, h_val, ev = fn(inst, 42 + tr)
            ts.append(time.perf_counter() - ts0)
            hs.append(h_val)
            evs.append(ev)
        out[alg] = {
            "mean": float(np.mean(hs)),
            "std": float(np.std(hs)),
            "min": float(np.min(hs)),
            "evals": float(np.mean(evs)),
            "median_time": float(np.median(ts)),
        }
    return scan_name, key, out


def main():
    t0 = time.perf_counter()
    n, u, v, w_orig, n_pos, n_neg, n_zero = load_wikirfa()
    print(f"Wiki-RfA loaded: |V|={n}, |E|={len(w_orig)} (+1:{n_pos}, -1:{n_neg}, 0:{n_zero}) in {time.perf_counter()-t0:.2f}s", flush=True)

    # Pre-partitioning (omega=0, 5 runs)
    pre_inst = SparseInstance(n, u, v, w_orig, np.zeros(n), omega=0.0)
    best_N, best_pre_h = None, float("inf")
    for r in range(5):
        S_p, h_p, _ = run_ma(pre_inst, pop_size=200, pool_size=100, max_gen=50, seed=42 + r)
        if h_p < best_pre_h:
            best_pre_h, best_N = h_p, S_p
    print(f"Pre-partitioning (omega=0, 5 runs): best E_e={best_pre_h:.1f}, Init(+1/-1)={int(np.sum(best_N>0))}/{int(np.sum(best_N<0))}", flush=True)

    tasks = (
        [(n, u, v, w_orig, best_N, "mu1_scan", m, 0.0) for m in MU_VALUES]
        + [(n, u, v, w_orig, best_N, "mu2_scan", 0.0, m) for m in MU_VALUES]
    )
    summary = {"mu1_scan": {}, "mu2_scan": {}}
    with ProcessPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_run_one_config, tk) for tk in tasks]
        for fut in as_completed(futs):
            scan_name, key, out = fut.result()
            summary[scan_name][key] = out
            print(f"Done {scan_name} {key}: MA={out['MA']['mean']:.1f} ({out['MA']['median_time']:.2f}s), "
                  f"SA={out['SA']['mean']:.1f}, Greedy={out['Greedy']['mean']:.1f}, "
                  f"GA={out['GA']['mean']:.1f}, PSO={out['PSO']['mean']:.1f}", flush=True)

    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Saved:", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()

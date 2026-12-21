# -*- coding: utf-8 -*-
"""1) Unified sparse O(|V|+|E|) exp3 on EGFR, Macrophage, Wiki-RfA (all 6 algos incl. BNC)
   2) 2x2 orthogonal ablation on Macrophage (nominal + iso_budget)
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh

ROOT = Path(r"e:\codebuddy code\code for paper")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/exp3_real_networks"))

import run_exp3 as exp3
from communitybalance.markers import POTENTIAL_EDGE, POTENTIAL_NODE

SCRATCH = Path(r"C:\Users\zhq52\.gemini\antigravity\brain\99879869-4473-4156-8168-0848381e4737\scratch")
sys.path.insert(0, str(SCRATCH))
from run_wikirfa_exp3 import SparseInstance, run_ma, run_ga, run_greedy, run_pso, run_sa, load_wikirfa, build_perturbed


def run_bnc_sparse(inst: SparseInstance) -> tuple[np.ndarray, float, float]:
    """Adapted BNC(M) on sparse/dense interaction matrix M = omega*N*N^T + (1-omega)*A."""
    n = inst.n
    # For EGFR (329) and Macrophage (678), exact dense eigensolve on M; for Wiki-RfA (11381), sparse A_sp
    if n <= 1500:
        A_dense = inst.A_sp.toarray()
        M = inst.omega * np.outer(inst.N, inst.N) + (1.0 - inst.omega) * A_dense
        np.fill_diagonal(M, 0.0)
        Ap, Am = np.maximum(M, 0.0), np.maximum(-M, 0.0)
        dp, dm = Ap.sum(axis=1), Am.sum(axis=1)
        P = (np.diag(dp) - Ap) + Am
        Q = np.diag(dp + dm) + 1e-9 * np.eye(n)
        _, vecs = eigh(P, Q, subset_by_index=[0, 0])
        S = np.where(vecs[:, 0] >= 0.0, 1.0, -1.0)
    else:
        # Sparse BNC on (1-omega)*A_sp (plus rank-1 node matrix via LinearOperator? Use A_sp for standard edge BNC)
        Ap = inst.A_sp.maximum(0.0)
        Am = (-inst.A_sp).maximum(0.0)
        dp = np.asarray(Ap.sum(axis=1)).ravel()
        dm = np.asarray(Am.sum(axis=1)).ravel()
        P = (sp.diags(dp) - Ap) + Am
        Q = sp.diags(dp + dm) + 1e-8 * sp.eye(n)
        _, vecs = eigsh(P, k=1, M=Q, which="SM", tol=1e-4, maxiter=2000)
        S = np.where(vecs[:, 0] >= 0.0, 1.0, -1.0)
    return S, inst.energy(S), 0.0


def run_ma_variant(inst: SparseInstance, use_voting=True, use_ls=True, pop_size=50, pool_size=50,
                   max_gen=25, candidate_budget=None, seed=42):
    rng = np.random.default_rng(seed)
    n = inst.n
    P = rng.choice([-1.0, 1.0], size=(pop_size, n))
    fit = inst.energy_batch(P)
    evals = pop_size
    for _ in range(max_gen):
        if candidate_budget is not None and evals >= candidate_budget:
            break
        idx1 = rng.integers(0, pop_size, size=pool_size)
        idx2 = rng.integers(0, pop_size, size=pool_size)
        win = np.where(fit[idx1] <= fit[idx2], idx1, idx2)
        parents = P[win].copy()
        off = parents.copy()
        for q in range(0, pool_size - 1, 2):
            if rng.random() < 0.9:
                pt = int(rng.integers(1, n))
                off[q, pt:], off[q + 1, pt:] = parents[q + 1, pt:], parents[q, pt:]
        mut_mask = rng.random(size=off.shape) < 0.1
        off[mut_mask] = -off[mut_mask]
        if use_voting:
            off = inst.vote_batch(off)
        fit_off = inst.energy_batch(off)
        evals += pool_size
        if use_ls:
            best_q = int(np.argmin(fit_off))
            s_ls, h_ls, ls_ev = inst.local_search_single_pass(off[best_q], rng)
            off[best_q] = s_ls
            fit_off[best_q] = h_ls
            evals += ls_ev
        comb_P = np.vstack([P, off])
        comb_f = np.concatenate([fit, fit_off])
        keep = np.argsort(comb_f)[:pop_size]
        P, fit = comb_P[keep], comb_f[keep]
    best = int(np.argmin(fit))
    S = P[best]
    dot = float(np.dot(inst.N, S))
    en = 0.25 * (inst.k * inst.k - dot * dot) if inst.k > 0 else 0.0
    ee = inst.const_Ee - 0.25 * float(S @ (inst.A_sp @ S))
    return S, float(fit[best]), ee, en, evals


def run_macrophage_ablation():
    print("=== Macrophage 2x2 Ablation ===", flush=True)
    A, N, E_mask = exp3.build_instance(exp3.PROCESSED_DIR / exp3.NETWORK_FILES["Macrophage"], 0.0, 0.0, 0)
    rows, cols = np.where(np.triu(E_mask, 1))
    w = np.array([A[i, j] for i, j in zip(rows, cols)], dtype=float)
    n = A.shape[0]
    inst = SparseInstance(n, rows.astype(np.int32), cols.astype(np.int32), w, N, omega=0.5)

    variants = [
        ("MA-Base", False, False),
        ("MA-Vote", True, False),
        ("MA-LS", False, True),
        ("MA-Full", True, True),
    ]
    from sklearn.metrics import normalized_mutual_info_score
    out = {}
    # Measure nominal MA-Full budget
    nom_evals = []
    for tr in range(5):
        _, _, _, _, ev = run_ma_variant(inst, True, True, max_gen=25, seed=7000 + tr)
        nom_evals.append(ev)
    B_full = int(round(np.mean(nom_evals)))
    print(f"Macrophage nominal MA-Full evals = {B_full}", flush=True)

    for regime, budget in [("nominal", None), ("iso_budget", B_full)]:
        out[regime] = {}
        for vname, uv, uls in variants:
            hs, ees, ens, evs, sols = [], [], [], [], []
            mg = 25 if budget is None else 500
            for tr in range(5):
                S, h, ee, en, ev = run_ma_variant(inst, uv, uls, max_gen=mg, candidate_budget=budget, seed=7000 + tr)
                hs.append(h); ees.append(ee); ens.append(en); evs.append(ev); sols.append(S)
            nmis = []
            for i in range(5):
                for j in range(i + 1, 5):
                    nmis.append(normalized_mutual_info_score(sols[i], sols[j]))
            rec = {
                "mean_H": float(np.mean(hs)),
                "mean_Ee": float(np.mean(ees)),
                "mean_En": float(np.mean(ens)),
                "evals": float(np.mean(evs)),
                "nmi": float(np.mean(nmis)),
            }
            out[regime][vname] = rec
            print(f"  {regime:10s} | {vname:8s}: H={rec['mean_H']:8.2f} (Ee={rec['mean_Ee']:7.1f}, En={rec['mean_En']:7.1f}), "
                  f"evals={rec['evals']:7.0f}, NMI={rec['nmi']:.3f}", flush=True)
    return out


def run_unified_egfr_macro_bnc():
    """Run unified sparse timing + BNC on EGFR & Macrophage for mu1 and mu2 scans."""
    out = {}
    for net in ("EGFR", "Macrophage"):
        out[net] = {"mu1_scan": {}, "mu2_scan": {}}
        for scan_name, pairs in [
            ("mu1_scan", [(m, 0.0) for m in (0.0, 0.1, 0.2, 0.3, 0.4)]),
            ("mu2_scan", [(0.0, m) for m in (0.0, 0.1, 0.2, 0.3, 0.4)]),
        ]:
            for mu1, mu2 in pairs:
                key = f"mu1={mu1:.1f}_mu2={mu2:.1f}"
                out[net][scan_name][key] = {}
                runners = {
                    "MA": lambda inst, sd: run_ma(inst, seed=sd),
                    "GA": lambda inst, sd: run_ga(inst, seed=sd),
                    "Greedy": lambda inst, sd: run_greedy(inst, seed=sd),
                    "PSO": lambda inst, sd: run_pso(inst, seed=sd),
                    "SA": lambda inst, sd: run_sa(inst, seed=sd),
                    "BNC": lambda inst, sd: run_bnc_sparse(inst),
                }
                for alg, fn in runners.items():
                    hs, ts, evs = [], [], []
                    for tr in range(5):
                        A, N, E_mask = exp3.build_instance(exp3.PROCESSED_DIR / exp3.NETWORK_FILES[net], mu1, mu2, tr)
                        rows, cols = np.where(np.triu(E_mask, 1))
                        w = np.array([A[i, j] for i, j in zip(rows, cols)], dtype=float)
                        inst = SparseInstance(A.shape[0], rows.astype(np.int32), cols.astype(np.int32), w, N, omega=0.5)
                        t0 = time.perf_counter()
                        _, h_val, ev = fn(inst, 42 + tr)
                        ts.append(time.perf_counter() - t0)
                        hs.append(h_val); evs.append(ev)
                    out[net][scan_name][key][alg] = {
                        "mean": float(np.mean(hs)), "std": float(np.std(hs)), "min": float(np.min(hs)),
                        "evals": float(np.mean(evs)), "median_time": float(np.median(ts)),
                    }
        print(f"Done unified sparse {net} (all 6 algos).", flush=True)
    return out


if __name__ == "__main__":
    macro_abl = run_macrophage_ablation()
    unified_exp3 = run_unified_egfr_macro_bnc()
    res_path = SCRATCH / "unified_sparse_and_macro_ablation.json"
    res_path.write_text(json.dumps({"macro_ablation": macro_abl, "unified_exp3": unified_exp3}, indent=2), encoding="utf-8")
    print("Saved:", res_path, flush=True)

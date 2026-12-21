# -*- coding: utf-8 -*-
"""Run BNC on Wiki-RfA mu1/mu2 scans & print formatted LaTeX rows for Tables V & VI."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh

SCRATCH = Path(r"C:\Users\zhq52\.gemini\antigravity\brain\99879869-4473-4156-8168-0848381e4737\scratch")
sys.path.insert(0, str(SCRATCH))
from run_wikirfa_exp3 import SparseInstance, load_wikirfa, run_ma, build_perturbed

UNIFIED_JSON = SCRATCH / "unified_sparse_and_macro_ablation.json"
WIKI_JSON = SCRATCH / "wikirfa_exp3_results.json"


def run_bnc_wiki():
    n, u, v, w_orig, _, _, _ = load_wikirfa()
    pre_inst = SparseInstance(n, u, v, w_orig, np.zeros(n), omega=0.0)
    best_N, best_pre_h = None, float("inf")
    for r in range(5):
        S_p, h_p, _ = run_ma(pre_inst, pop_size=50, pool_size=50, max_gen=25, seed=42 + r)
        if h_p < best_pre_h:
            best_pre_h, best_N = h_p, S_p

    wiki_res = json.loads(WIKI_JSON.read_text(encoding="utf-8"))
    for scan_name, pairs in [
        ("mu1_scan", [(m, 0.0) for m in (0.0, 0.1, 0.2, 0.3, 0.4)]),
        ("mu2_scan", [(0.0, m) for m in (0.0, 0.1, 0.2, 0.3, 0.4)]),
    ]:
        for mu1, mu2 in pairs:
            key = f"mu1={mu1:.1f}_mu2={mu2:.1f}"
            hs, ts = [], []
            for tr in range(5):
                w_p, N_p = build_perturbed(n, u, v, w_orig, best_N, mu1, mu2, 0.2, 0.2, seed=100 + tr)
                inst = SparseInstance(n, u, v, w_p, N_p, omega=0.5)
                t0 = time.perf_counter()
                Ap = inst.A_sp.maximum(0.0)
                Am = (-inst.A_sp).maximum(0.0)
                dp = np.asarray(Ap.sum(axis=1)).ravel()
                dm = np.asarray(Am.sum(axis=1)).ravel()
                P = (sp.diags(dp) - Ap) + Am
                q_diag = np.maximum(dp + dm, 1e-8)
                q_isq = sp.diags(1.0 / np.sqrt(q_diag))
                P_norm = q_isq @ P @ q_isq
                _, u_vecs = eigsh(P_norm, k=1, which="SA", tol=1e-3, maxiter=5000)
                vecs = q_isq @ u_vecs
                S = np.where(vecs[:, 0] >= 0.0, 1.0, -1.0)
                ts.append(time.perf_counter() - t0)
                hs.append(inst.energy(S))
            wiki_res[scan_name][key]["BNC"] = {
                "mean": float(np.mean(hs)), "std": float(np.std(hs)), "min": float(np.min(hs)),
                "evals": 0.0, "median_time": float(np.median(ts)),
            }
            print(f"Wiki BNC {scan_name} {key}: {np.mean(hs):.1f} ({np.median(ts):.2f}s)", flush=True)
    WIKI_JSON.write_text(json.dumps(wiki_res, indent=2), encoding="utf-8")


def fmt_cell(rec, bold=False, is_int=False):
    if is_int:
        m = f"{rec['mean']:.0f}"
        s = f"{rec['std']:.0f}"
        mn = f"{rec['min']:.0f}"
    else:
        m = f"{rec['mean']:.1f}"
        s = f"{rec['std']:.1f}"
        mn = f"{rec['min']:.1f}"
    if bold:
        return f"$\\mathbf{{{m}{{\\pm}}{s}}}\\ [{mn}]$"
    return f"${m}{{\\pm}}{s}\\ [{mn}]$"


def print_tables():
    unified = json.loads(UNIFIED_JSON.read_text(encoding="utf-8"))["unified_exp3"]
    wiki = json.loads(WIKI_JSON.read_text(encoding="utf-8"))
    all_data = {"EGFR": unified["EGFR"], "Macrophage": unified["Macrophage"], "Wiki-RfA": wiki}

    for scan_name, mus in [
        ("mu1_scan", [(m, 0.0) for m in (0.0, 0.1, 0.2, 0.3, 0.4)]),
        ("mu2_scan", [(0.0, m) for m in (0.0, 0.1, 0.2, 0.3, 0.4)]),
    ]:
        print(f"\n=== LATEX ROWS FOR {scan_name} ===")
        for net in ("EGFR", "Macrophage", "Wiki-RfA"):
            for i_alg, alg in enumerate(("MA", "GA", "Greedy", "PSO", "SA", "BNC")):
                cells = []
                evs, ts = [], []
                for mu1, mu2 in mus:
                    key = f"mu1={mu1:.1f}_mu2={mu2:.1f}"
                    rec = all_data[net][scan_name][key][alg]
                    is_int = (net == "Wiki-RfA" and alg in ("GA", "PSO", "SA", "BNC"))
                    cells.append(fmt_cell(rec, bold=(alg == "MA"), is_int=is_int))
                    evs.append(rec["evals"]); ts.append(rec["median_time"])
                ev_str = "---" if alg == "BNC" else f"{int(round(np.mean(evs))):,}"
                t_str = f"{np.median(ts):.3f}" if np.median(ts) < 1.0 else f"{np.median(ts):.2f}"
                net_col = net if i_alg == 0 else ""
                alg_col = "\\textbf{MA}" if alg == "MA" else alg
                print(f"{net_col} & {alg_col} & " + " & ".join(cells) + f" & {ev_str} & {t_str} \\\\")
            print("\\hline")


if __name__ == "__main__":
    run_bnc_wiki()
    print_tables()

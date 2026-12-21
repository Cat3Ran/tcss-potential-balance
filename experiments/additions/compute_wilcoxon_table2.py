# -*- coding: utf-8 -*-
"""Compute exact two-sided Wilcoxon signed-rank tests + Holm-Bonferroni for Table II."""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.stats import wilcoxon

import sys
ROOT = Path(r"e:\codebuddy code\code for paper")
sys.path.insert(0, str(ROOT / "src"))
from communitybalance.energy import energy
from communitybalance.generator import generate

TRIALS_CSV = ROOT / "results/exp1/a2/diagnostics/size_128_five_one_sweep/a2_trials.csv"


def run_bnc_standard(A, N, E_mask, omega):
    Ap, Am = np.maximum(A, 0.0), np.maximum(-A, 0.0)
    dp, dm = Ap.sum(axis=1), Am.sum(axis=1)
    P = (np.diag(dp) - Ap) + Am
    Q = np.diag(dp + dm) + 1e-9 * np.eye(A.shape[0])
    _, vecs = eigh(P, Q, subset_by_index=[0, 0])
    S = np.where(vecs[:, 0] >= 0.0, 1.0, -1.0)
    h, _, _ = energy(S, A, N, E_mask, omega)
    return h


def main():
    pe_vals = (0.0, 0.1, 0.2, 0.3)
    pn_vals = (0.0, 0.1, 0.2, 0.3)
    by_alg_cfg = defaultdict(list)
    with open(TRIALS_CSV, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            by_alg_cfg[(row["algorithm"], float(row["pe"]), float(row["pn"]))].append(float(row["final_energy"]))

    ma_arr = np.array([np.mean(by_alg_cfg[("MA", pe, pn)]) for pn in pn_vals for pe in pe_vals])
    bnc_arr = np.array([
        run_bnc_standard(*generate(128, 2, mu1=0.2, mu2=0.2, pe=pe, pn=pn, seed=2026)[:2],
                         generate(128, 2, mu1=0.2, mu2=0.2, pe=pe, pn=pn, seed=2026)[3], 0.5)
        for pn in pn_vals for pe in pe_vals
    ])

    baselines = ["GA", "Greedy", "PSO", "SA", "BNC"]
    pvals = []
    res = {}
    for b in baselines:
        barr = bnc_arr if b == "BNC" else np.array([np.mean(by_alg_cfg[(b, pe, pn)]) for pn in pn_vals for pe in pe_vals])
        diff = barr - ma_arr
        # Wilcoxon signed-rank on nonzero diffs
        nz = diff[np.abs(diff) > 1e-9]
        if len(nz) > 0:
            stat, pval = wilcoxon(ma_arr, barr, zero_method="wilcox", alternative="two-sided")
        else:
            stat, pval = 0.0, 1.0
        pvals.append((b, float(pval)))
        res[b] = (float(diff.mean()), int(np.sum(diff > 1e-9)), int(np.sum(np.abs(diff) <= 1e-9)),
                  int(np.sum(diff < -1e-9)), float(stat), float(pval))

    sorted_p = sorted(pvals, key=lambda x: x[1])
    m = len(sorted_p)
    holm = {}
    prev = 0.0
    for rank, (b, p) in enumerate(sorted_p):
        adj = min(1.0, max(prev, p * (m - rank)))
        holm[b] = adj
        prev = adj

    for b in baselines:
        dm, w, tc, l, ws, pv = res[b]
        print(f"{b:6s} | dH={dm:+8.1f} ({w}/{tc}/{l}) | W={ws:5.1f} | raw_p={pv:.2e} | p_Holm={holm[b]:.2e}")


if __name__ == "__main__":
    main()

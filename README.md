# Final Paper Code & Data Package

Self-contained code and datasets used to reproduce all final results in *Computing Structural Balance in Fully Signed Networks with Potential Edges and Potential Nodes* (`TCSS-2026-10-1728`).

## Directory Layout

- `src/communitybalance/` — Core algorithm package (joint node-edge energy, marker values, MA with $\omega$-weighted neighbor voting & single-pass local search, GA/Greedy/PSO/SA solvers, synthetic network generator, plotting style).
- `experiments/exp1/`
  - `a1_consistency_heatmap.py` — Section IV-A1 (`Fig. 4`: 20-node output-partition NMI consistency).
  - `a2_128_one_sweep.py` — Section IV-A2 (`Fig. 5`, `Table II`: 128-node synthetic benchmark).
  - `ablation_128_synthetic.py` — Section IV-A3 (`Table III`: 128-node $2\times 2$ nominal & iso-budget ablation).
- `experiments/exp2/`
  - `exp2.1_theory_aligned.py` — Section IV-B1 (`Fig. 6`: coarse & fine $\omega$ consistency scans).
  - `exp2.2.py` — Section IV-B2 (`Fig. 7`: $21\times 21$ imbalance $\times$ potential-ratio heatmaps).
- `experiments/exp3_real_networks/`
  - `run_exp3.py` — Section IV-C (`Tables IV–VI`: SPP, ISN, EGFR, Macrophage noise scans).
  - `exp3_network_maps.py` — Network layout & solver helpers for existing signed networks.
- `experiments/additions/`
  - `bnc_and_fig5.py` — Section IV-A2 (`Table II`, `Fig. 5`: Standard BNC baseline).
  - `compute_wilcoxon_table2.py` — Section IV-A2 (`Table II`: two-sided Wilcoxon signed-rank tests with Holm-Bonferroni correction).
  - `run_unified_sparse_and_macro_ablation.py` — Unified $O(|E|+|V|)$ sparse evaluation across EGFR, Macrophage, Wiki-RfA (`Tables V–VI`) and sparse Macrophage $2\times 2$ ablation (`Table III`).
  - `run_wiki_bnc_and_format.py` — Standard BNC evaluation on EGFR, Macrophage, and Wiki-RfA (`Tables V–VI`).
  - `run_wikirfa_exp3.py` — Section IV-C (`Tables IV–VI`: 11,381-node Wiki-RfA sparse benchmark).
  - `rebalance_fig8.py` — Section IV-C (`Fig. 8`: existing-network layouts and partitions).
- `data/`
  - `processed/` — Pre-processed signed adjacency/attribute matrices (`SPP(1)_classified.txt`, `illustrate(1)_classified.txt`, `EGFR_symm(1)_adj_mat_classified.txt`, `macrophage_symm_adj_mat_classified.txt`).
  - `raw/wiki-RfA.txt.gz` — SNAP Wiki-RfA signed social voting dataset (11,381 nodes, 181,906 undirected edges).
  - `raw/adj/` & `raw/mat/` — Original adjacency text files and `.mat` source files for SPP, ISN, EGFR, and Macrophage.
  - `derived/exp2/` — Derived network input (`A_original.txt`) used in Section IV-B.

## Quick Run Example

```powershell
$env:PYTHONPATH = "$(Get-Location)\src"
python experiments/exp1/a1_consistency_heatmap.py --workers 8
python experiments/exp1/a2_128_one_sweep.py --workers 8
python experiments/exp1/ablation_128_synthetic.py --workers 8
python experiments/exp2/exp2.1_theory_aligned.py
python experiments/exp2/exp2.2.py
python experiments/additions/run_unified_sparse_and_macro_ablation.py
python experiments/additions/run_wiki_bnc_and_format.py
python experiments/additions/rebalance_fig8.py
```

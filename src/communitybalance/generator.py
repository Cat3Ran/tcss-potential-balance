#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Newman 基准网络生成器（含噪声 + 0值注入）

流程：
  1. 生成完全平衡网络：节点按编号均分到 k 个社区，社区交替赋值 +1/-1
     同社区边 = +1，异社区边 = -1，全连通 → 能量 = 0
  2. μ₁ 噪声：社区内部边以概率 μ₁ 翻转符号
  3. μ₂ 噪声：每个节点的属性以概率 μ₂ 翻转
  4. pe 注入：所有非零边以概率 pe 变为 0 边（边存在但符号未知）
  5. pn 注入：所有非零节点以概率 pn 变为 0 点（节点存在但属性未知）

输出：A (邻接矩阵), N (节点属性), s_gt (真实社区标签), E_mask (边存在掩码)
"""

import numpy as np

from .markers import POTENTIAL_EDGE, POTENTIAL_NODE

# ==================== 调试面板（修改这里即可） ====================
CONFIG = {
    'num_nodes':       20,   # 节点总数
    'num_communities':   2,   # 社区数量
    'mu1':             0.0,   # 社区内边翻转概率（边噪声）
    'mu2':             0.0,   # 节点属性翻转概率（属性噪声）
    'pe':              0.0,   # 边 → 0边 概率
    'pn':              0.0,   # 点 → 0点 概率
    'seed':             42,   # 随机种子
}
# =============================================================


def inject_potential_states(A, N, pe=0.0, pn=0.0, rng=None):
    """注入潜在边与潜在节点，返回新的 A 与 N。

    先按 pe 把边符号置 0，再按 pn 把节点属性置 0，顺序与 generate() 一致。
    E_mask 保持不变：潜在边仍然是真实存在的边，只是符号未知。
    """
    if rng is None:
        rng = np.random.RandomState()
    A_out = np.array(A, dtype=float, copy=True)
    N_out = np.array(N, dtype=float, copy=True)

    if pe > 0:
        known_edges = np.where(np.triu((A_out != 0) & (A_out != POTENTIAL_EDGE), k=1))
        num_known = len(known_edges[0])
        if num_known > 0:
            n_zero = max(1, int(num_known * pe))
            n_zero = min(n_zero, num_known)
            chosen = rng.choice(num_known, n_zero, replace=False)
            for k in chosen:
                i, j = known_edges[0][k], known_edges[1][k]
                A_out[i, j] = A_out[j, i] = POTENTIAL_EDGE

    if pn > 0:
        known_nodes = np.where((N_out != 0) & (N_out != POTENTIAL_NODE))[0]
        num_known = len(known_nodes)
        if num_known > 0:
            n_zero = max(1, int(num_known * pn))
            n_zero = min(n_zero, num_known)
            chosen = rng.choice(known_nodes, n_zero, replace=False)
            N_out[chosen] = POTENTIAL_NODE

    return A_out, N_out


def generate(num_nodes=20, num_communities=2,
             mu1=0.0, mu2=0.0,
             pe=0.0, pn=0.0,
             seed=42, density=1.0):
    """
    生成 Newman 基准网络。

    参数
    ----
    num_nodes : int
        节点总数，会被均分到各社区（余数进最后一组）。
    num_communities : int
        社区数量。
    mu1 : float, [0,1]
        社区内部边的符号翻转概率（边噪声）。
    mu2 : float, [0,1]
        节点属性翻转概率（属性噪声）。
    pe : float, [0,1]
        边变为"0边"的概率（边存在但符号未知）。
    pn : float, [0,1]
        节点变为"0点"的概率（节点存在但属性未知）。
    seed : int or None
        随机种子，传入后内部状态可复现。

    返回
    ----
    A : ndarray (num_nodes, num_nodes)
        邻接矩阵，取值 +1 / -1 / 0。
    N : ndarray (num_nodes,)
        节点属性，取值 +1 / -1 / 0。
    s_gt : ndarray (num_nodes,)
        真实社区标签（+1 / -1），不受噪声和 0 值影响。
    E_mask : ndarray (num_nodes, num_nodes), bool
        True=有边（含 0 边），False=无边。
    """
    rng = np.random.RandomState(seed)

    # ==================== 1. 平衡网络 ====================
    # 社区划分：节点按编号均分
    nodes_per_comm = num_nodes // num_communities
    remainder = num_nodes % num_communities

    community_of = np.empty(num_nodes, dtype=int)
    start = 0
    for c in range(num_communities):
        size = nodes_per_comm + (1 if c < remainder else 0)
        community_of[start:start + size] = c
        start += size

    # 社区交替符号
    comm_sign = np.array([1 if c % 2 == 0 else -1 for c in range(num_communities)])
    s_gt = comm_sign[community_of]          # 真实社区标签
    N_bal = s_gt.copy().astype(float)       # 初始节点属性 = 社区标签

    # 建图：同社区 +1，异社区 -1
    A_bal = np.zeros((num_nodes, num_nodes))
    for i in range(num_nodes):
        for j in range(i + 1, num_nodes):
            val = 1 if s_gt[i] == s_gt[j] else -1
            A_bal[i, j] = A_bal[j, i] = val

    # 稀疏化：只保留给定比例的候选边，被删掉的边在 E_mask 中为 False
    if density < 1.0:
        keep = np.triu(rng.rand(num_nodes, num_nodes) < density, k=1)
        keep = keep | keep.T
        A_bal = np.where(keep, A_bal, 0.0)

    # E_mask：原始网络中真实存在的边（稠密时为非对角全 True）
    E_mask = (A_bal != 0)
    A = A_bal.copy()

    # ==================== 2. μ₁ 噪声：所有边以概率 μ₁ 翻转符号 ====================
    if mu1 > 0:
        for i in range(num_nodes):
            for j in range(i + 1, num_nodes):
                if rng.random() < mu1 and A[i, j] in (-1.0, 1.0):
                    A[i, j] = -A[i, j]
                    A[j, i] = -A[j, i]

    # ==================== 3. μ₂ 噪声：节点属性翻转 ====================
    N = N_bal.copy()
    if mu2 > 0:
        for i in range(num_nodes):
            if rng.random() < mu2 and N[i] in (-1.0, 1.0):
                N[i] = -N[i]

    # ==================== 4-5. 潜在状态注入 ====================
    # E_mask 不变：0 边仍然是真实存在的边，只是符号未知
    A, N = inject_potential_states(A, N, pe=pe, pn=pn, rng=rng)

    return A, N, s_gt, E_mask


# ==================== 演示 ====================
if __name__ == '__main__':
    A, N, s_gt, E_mask = generate(**CONFIG)
    print("s_gt:", s_gt)
    print("N:   ", N.astype(int))
    print("A:")
    print(A.astype(int))
    print("E_mask (边存在):")
    print(E_mask.astype(int))

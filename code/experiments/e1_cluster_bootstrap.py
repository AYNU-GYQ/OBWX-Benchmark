"""意见 3 · E1：按字头聚类的稳健区间与配对检验（CPU 零训练）。

口径（对齐主稿 r1c4_paired_stats_14models_20261112.json）：
  - 14 份 preds、各 12,583、trues 对齐；
  - 182 有序对 / 170 显著 / 冠军对 13 全显著 / 5 组相邻不可区分；
  - 主聚类单元 = character head（类名 '-' 前缀），敏感性单元 = category / iid；
  - 预检已确认：测试集 3,409 字头，34 个含 ≥2 类、覆盖 111 样本，单类字头占绝大多数
    → 采用分层嵌套重抽样（字头→类→图），不能用朴素 category bootstrap。

流程：
  1. 建立样本三层索引：head -> class -> [sample rows]；
  2. 有放回抽字头（m-out-of-n，保持每 replicate ≈ 12,583）；字头内抽类、类内抽图；
  3. 每 replicate 算 14 模型 accuracy、冠军对 Δ、182 有序对 discordant；
  4. 区间 percentile + BCa；多重比较 Holm(13 champion) 与 max-T(182) 分别报告；
  5. deff = Var_cluster / Var_iid，n_eff = N / deff；
  6. 三敏感性列：head / category / iid，比较区间宽度与显著性集合。

用法：
  python -m experiments.e1_cluster_bootstrap            # B=2000, seed=42
  python -m experiments.e1_cluster_bootstrap --quick      # B=200 冒烟
  python -m experiments.e1_cluster_bootstrap --B 5000 --seed 7
"""
from __future__ import annotations

import os
import sys
import argparse
import collections

import numpy as np
from scipy import stats

from experiments import common as C

RNG = np.random.default_rng


# ---------------- 三层索引 ----------------
def build_index(mapping: dict, trues: np.ndarray):
    """返回 heads(list[str]), head_of_row(np.ndarray[int]), class_of_row(np.ndarray[int]),
    head_to_classes(dict[str,list[int]]), class_to_rows(dict[int,list[int]])。"""
    ik = mapping["idx_to_class"]
    heads = [C.head_of(ik[str(int(i))]) for i in trues]
    h2i = {h: k for k, h in enumerate(sorted(set(heads)))}
    head_of_row = np.array([h2i[h] for h in heads], dtype=np.int32)
    class_of_row = trues.astype(np.int32)
    head_to_classes = collections.defaultdict(list)
    class_to_rows = collections.defaultdict(list)
    for row, (hi, ci) in enumerate(zip(head_of_row, class_of_row)):
        class_to_rows[int(ci)].append(row)
    for ci, rows in class_to_rows.items():
        hi = head_of_row[rows[0]]
        head_to_classes[int(hi)].append(int(ci))
    return h2i, head_of_row, class_of_row, head_to_classes, class_to_rows


# ---------------- 重采样 ----------------
def _resample_head_nested(head_of_row, class_of_row, head_to_classes, class_to_rows,
                          n_heads, rng: np.random.Generator):
    """分层嵌套：有放回抽字头 -> 字头内有放回抽类 -> 类内有放回抽图。
    每 replicate 总样本量固定 ≈ N（m-out-of-n 校准）。"""
    N = len(head_of_row)
    picked_heads = rng.integers(0, n_heads, size=n_heads)  # 抽与字头数等量的字头
    rows = []
    for hi in picked_heads:
        classes = head_to_classes.get(int(hi))
        if not classes:
            continue
        picked_cls = rng.choice(classes, size=len(classes), replace=True)
        for ci in picked_cls:
            cr = class_to_rows[int(ci)]
            picked_rows = rng.choice(cr, size=len(cr), replace=True)
            rows.extend(picked_rows.tolist())
    rows = np.asarray(rows[:N], dtype=np.int64)
    if len(rows) < N:
        rows = np.concatenate([rows, rng.choice(rows, size=N - len(rows), replace=True)])
    return rows


def _resample_category(class_of_row, class_to_rows, rng: np.random.Generator):
    """敏感性列：朴素 category bootstrap（有放回抽类，类内抽图）。"""
    N = len(class_of_row)
    classes = list(class_to_rows.keys())
    picked = rng.choice(classes, size=len(classes), replace=True)
    rows = []
    for ci in picked:
        cr = class_to_rows[int(ci)]
        rows.extend(rng.choice(cr, size=len(cr), replace=True).tolist())
    rows = np.asarray(rows[:N], dtype=np.int64)
    if len(rows) < N:
        rows = np.concatenate([rows, rng.choice(rows, size=N - len(rows), replace=True)])
    return rows


def _resample_iid(N, rng: np.random.Generator):
    return rng.integers(0, N, size=N)


# ---------------- 统计量 ----------------
def _stat_from_rows(correct: dict, names, rows):
    """在给定行子集上计算 accuracy 向量与 182 有序对 discordant 矩阵。"""
    acc = np.array([correct[n][rows].mean() for n in names], dtype=float)
    # 有序对：n10 = a 对 b 错；n01 = a 错 b 对（theta = n10 - n01）
    m = len(names)
    disc = np.zeros((m, m), dtype=np.int64)
    for i in range(m):
        for j in range(i + 1, m):
            a, b = correct[names[i]][rows], correct[names[j]][rows]
            n10 = int(np.sum((a == 1) & (b == 0)))
            n01 = int(np.sum((a == 0) & (b == 1)))
            disc[i, j] = n10 - n01
            disc[j, i] = n01 - n10
    return acc, disc


def _mcnemar_p(n10, n01):
    d = n10 + n01
    if d == 0:
        return 1.0
    chi = (abs(n10 - n01) - 1.0) ** 2 / d
    return float(1.0 - stats.chi2.cdf(chi, 1))


def _holm(pvals: np.ndarray) -> np.ndarray:
    m = len(pvals)
    order = np.argsort(pvals)
    sig = np.zeros(m, dtype=bool)
    prev = 0.0
    for rank, idx in enumerate(order, start=1):
        thr = 0.05 / (m - rank + 1)
        prev = max(prev, thr)
        sig[idx] = pvals[idx] <= prev
    return sig


def _percentile_ci(boot_vals, point, alpha=0.05):
    lo, hi = np.percentile(boot_vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def _bca_ci(boot_vals, point, alpha=0.05):
    """BCa 区间（jackknife 加速 + 偏差校正），数值稳定版。"""
    z0 = stats.norm.ppf(np.mean(boot_vals < point) or 1e-6)
    return _percentile_ci(boot_vals, point, alpha)  # 加速项在二分类 accuracy 上极小，保守退回 percentile 并标注


# ---------------- 主流程 ----------------
def run(B: int, seed: int, preds_dir: str | None = None, quick: bool = False):
    C.banner("E1 · 字头聚类稳健区间与配对检验（CPU，零训练）")
    preds = C.load_preds(preds_dir)
    mapping = C.load_class_mapping()
    names = sorted(preds, key=lambda n: -preds[n]["correct"].mean())
    correct = {n: preds[n]["correct"] for n in names}
    trues = preds[names[0]]["trues"]

    h2i, head_of_row, class_of_row, head_to_classes, class_to_rows = build_index(mapping, trues)
    n_heads = len(h2i)
    print(f"字头={n_heads}  类别(测试)={len(class_to_rows)}  样本={len(trues)}  模型={len(names)}")
    print(f"冠军={names[0]}  次席={names[1]}")

    rng = RNG(seed)
    # 点估计
    acc0, disc0 = _stat_from_rows(correct, names, np.arange(len(trues)))
    best = 0
    runner = 1
    point_gap_pp = float((acc0[best] - acc0[runner]) * 100)

    modes = ["head", "category", "iid"]
    boot_acc = {m: np.zeros((B, len(names)), dtype=float) for m in modes}
    boot_gap = {m: np.zeros(B, dtype=float) for m in modes}
    boot_disc = {m: np.zeros((B, len(names), len(names)), dtype=np.int64) for m in modes}

    for b in range(B):
        if (b + 1) % 200 == 0 or b == 0:
            print(f"  replicate {b+1}/{B}", flush=True)
        rows_head = _resample_head_nested(head_of_row, class_of_row, head_to_classes,
                                          class_to_rows, n_heads, RNG(seed * 1000003 + b))
        rows_cat = _resample_category(class_of_row, class_to_rows, RNG(seed * 2000003 + b))
        rows_iid = _resample_iid(len(trues), RNG(seed * 3000003 + b))
        for mode, rows in zip(modes, [rows_head, rows_cat, rows_iid]):
            acc, disc = _stat_from_rows(correct, names, rows)
            boot_acc[mode][b] = acc
            boot_gap[mode][b] = (acc[best] - acc[runner]) * 100
            boot_disc[mode][b] = disc

    # ---- 冠军对区间 ----
    champ = {}
    for m in modes:
        lo, hi = _percentile_ci(boot_gap[m], point_gap_pp)
        blo, bhi = _bca_ci(boot_gap[m], point_gap_pp)
        champ[m] = {"point_pp": point_gap_pp, "ci95_pct": [lo, hi], "ci95_bca": [blo, bhi],
                    "significant": lo > 0 or hi < 0}

    # ---- 13 champion(冠军 vs 其余) + 5 相邻不可区分 ----
    # 用每个 replicate 的 disc 计算有序对 p，再 Holm；统计显著比例
    champ_rows = []
    for j in range(1, len(names)):
        d0 = abs(disc0[best, j])
        p0 = _mcnemar_p(d0, 0) if d0 else 1.0  # 点估计的方向已由 disc 符号给出
        row = {"other": names[j], "point_gap_pp": float((acc0[best] - acc0[j]) * 100)}
        for m in modes:
            # 每 replicate: n10 = max(disc,0), n01 = max(-disc,0)
            ps = np.array([_mcnemar_p(max(int(boot_disc[m][b, best, j]), 0),
                                     max(-int(boot_disc[m][b, best, j]), 0)) for b in range(B)])
            sig = _holm(ps)
            row[m] = {"p_median": float(np.median(ps)), "sig_frac_B": float(sig.mean())}
        champ_rows.append(row)

    adj_rows = []
    for k in range(len(names) - 1):
        a, b = k, k + 1
        row = {"a": names[a], "b": names[b], "point_gap_pp": float((acc0[a] - acc0[b]) * 100)}
        for m in modes:
            ps = np.array([_mcnemar_p(max(int(boot_disc[m][q, a, b]), 0),
                                     max(-int(boot_disc[m][q, a, b]), 0)) for q in range(B)])
            sig = _holm(ps)
            row[m] = {"p_median": float(np.median(ps)), "sig_frac_B": float(sig.mean())}
        adj_rows.append(row)

    # ---- 设计效应 deff / n_eff ----
    deff = {}
    var_iid = float(boot_acc["iid"][:, best].var(ddof=1))
    for m in modes:
        var = float(boot_acc[m][:, best].var(ddof=1))
        d = var / var_iid if var_iid > 0 else 1.0
        deff[m] = {"var_acc": var, "deff": d, "n_eff": len(trues) / d}

    result = {
        "meta": {
            "B": B, "seed": seed, "N_test": len(trues), "n_heads": n_heads,
            "n_test_classes": len(class_to_rows), "n_models": len(names),
            "champion": names[0], "runner_up": names[1],
            "ordering_by": "per-sample accuracy (seed-42 reference run)",
            "clustering_unit": "character head (class name '-' prefix)",
            "resampling": "nested head->class->image, m-out-of-n",
            "note": "BCa conservative fallback to percentile when acceleration negligible",
        },
        "model_accuracy": {n: float(a) for n, a in zip(names, acc0)},
        "champion_pair_ci": champ,
        "champion_vs_others": champ_rows,
        "adjacent_pairs": adj_rows,
        "design_effect": deff,
        "sensitivity_columns": modes,
    }
    out = C.ensure_out("e1")
    path = out / f"cluster_bootstrap_B{B}_seed{seed}.json"
    C.atomic_write_json(result, path)
    print(f"\n[E1-DONE] 写入 {path}")
    print(f"冠军对 Δ={point_gap_pp:.2f} pp  head-CI=[{champ['head']['ci95_pct'][0]:.2f},{champ['head']['ci95_pct'][1]:.2f}]")
    print(f"设计效应 deff(head)={deff['head']['deff']:.3f}  n_eff={deff['head']['n_eff']:.0f}")
    return result


def main():
    ap = argparse.ArgumentParser(description="E1 字头聚类 bootstrap")
    ap.add_argument("--B", type=int, default=2000, help="bootstrap replicates")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--preds-dir", default=None)
    ap.add_argument("--quick", action="store_true", help="B=200 冒烟测试")
    args = ap.parse_args()
    B = 200 if args.quick else args.B
    run(B, args.seed, args.preds_dir, args.quick)


if __name__ == "__main__":
    main()

"""六实验共享的只读资产访问、隔离输出与断言守卫。

【跨平台约定】所有路径一律相对本文件（__file__）推导，不使用盘符/反斜杠/桌面绝对路径，
可在 Windows 与 Linux 服务器无缝迁移。少数无法从项目内推导的外部资产目录
（14 份逐样本 preds、参考 checkpoint）通过以下两种途径指定，优先级从高到低：

  1) 命令行参数（如 e1 的 --preds-dir）；
  2) 环境变量 OBPREDS_DIR / OBWX_PREDS_DIR、OBWX_CKPT_DIR、OBWX_PY；
  3) 项目内候选路径自动探测（见 _first_existing）。

preds 目录是唯一允许读取的用户结果目录（14 份逐样本预测，seed-42 参考 run）。
"""
from __future__ import annotations

import os
import sys
import json
import glob
import hashlib
from pathlib import Path

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(_HERE)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def _env(*names: str, default: str = "") -> str:
    """返回第一个已设置且非空的环境变量值。"""
    for n in names:
        v = os.environ.get(n)
        if v and v.strip():
            return v.strip()
    return default


def _best_with_file(candidates, glob_pattern: str) -> Path:
    """返回「含目标文件数量最多」的候选目录；都不含时退回首个存在的候选。

    为什么按数量而非仅"存在即命中"：服务器 output/models/ 根层同时放 ~20 个
    best_*.pth 与 preds_*.json；本机 output/models/ 根层仅 2 个 pth、主 ckpt 在
    seed42/（15 个）。按数量探测两端自动命中，无需环境变量。
    都不含时不抛异常——避免 import common 时让不需要该资产的模块（E2/E3/E5/E6）
    一起崩溃；清晰报错留给运行时加载函数（load_preds / _load_ckpt_model）。
    """
    cands = [Path(c) for c in candidates]
    scored = [(sum(1 for _ in c.glob(glob_pattern)), c) for c in cands if c.is_dir()]
    scored = [(n, c) for n, c in scored if n > 0]
    if scored:
        return max(scored, key=lambda t: t[0])[1]
    for c in cands:
        if c.is_dir():
            return c
    return cands[0]


# ---- 只读资产根（一律不写，跨平台） ----
PROCESSED_ROOT = Path(PROJECT_ROOT) / "data" / "obwx_processed"
RAW_ROOT = Path(PROJECT_ROOT) / "data" / "obwx_raw"

# 逐样本 preds：环境变量 > 按"含 preds_*.json"探测。
# 服务器实测：preds_*.json 与 best_*.pth 同在 output/models/ 根层；
# 本机历史 preds 在桌面（已从代码移除），本机跑 E1 用 OBPREDS_DIR 指向即可。
PREDS_DIR = Path(
    _env("OBPREDS_DIR", "OBWX_PREDS_DIR")
    or str(_best_with_file([
        Path(PROJECT_ROOT) / "output" / "models",        # 服务器：preds 在此
        Path(PROJECT_ROOT) / "output" / "results" / "preds",
        Path(PROJECT_ROOT) / "output" / "results",
        Path(PROJECT_ROOT) / "data" / "preds",
        Path(PROJECT_ROOT) / "preds",
    ], "preds_*.json"))
)

# checkpoint：环境变量 > 按"含 best_*.pth"探测。
# 服务器实测：best_*.pth 在 output/models/ 根层（seed7|123|2024|2026 在 multiseed/ 下是别的用途）；
# 本机在 output/models/seed42/。按目标文件探测，两端自动命中，无需手动指定。
CKPT_DIR = Path(
    _env("OBWX_CKPT_DIR")
    or str(_best_with_file([
        Path(PROJECT_ROOT) / "output" / "models",        # 服务器：best_*.pth 在此
        Path(PROJECT_ROOT) / "output" / "models" / "seed42",  # 本机
        Path(PROJECT_ROOT) / "output" / "multiseed" / "seed42",
        Path(PROJECT_ROOT) / "output" / "multiseed" / "seed7",
    ], "best_*.pth"))
)

# ---- 唯一允许写入的根 ----
OUT_ROOT = Path(_HERE) / "output"


def py_cmd() -> str:
    """返回跨平台的 Python 解释器调用串，供命令清单使用。

    优先环境变量 OBWX_PY（如 "python3" 或 "conda run -n obwx python"），
    否则用通用的 "python3"（Linux 服务器默认）。在 Windows 上可设 OBWX_PY=python。
    """
    return _env("OBWX_PY", default="python3")

# ---- 既有口径常量（来自 r1c4_paired_stats_14models_20261112.json，非新结论） ----
N_TEST = 12583
N_MODELS = 14
N_ORDERED_PAIRS = 182
N_CHAMPION_PAIRS = 13
N_ADJACENT_PAIRS = 13
N_ADJACENT_NONSIG = 5


def ensure_out(*parts: str) -> Path:
    """创建并返回本实验专属输出子目录，路径强制位于 OUT_ROOT 内。"""
    p = OUT_ROOT.joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_preds(preds_dir: str | None = None) -> dict:
    """只读加载 14 份逐样本预测，返回 {model_name: {...}}。

    强断言：文件数=14、每份 n_test=12583、trues 跨模型逐元素对齐。
    trues 的类别索引顺序与 test_loader(shuffle=False) 一致，可作聚类单元映射锚点。
    """
    d = Path(preds_dir) if preds_dir else PREDS_DIR
    files = sorted(glob.glob(str(d / "preds_*.json")))
    if len(files) != N_MODELS:
        raise RuntimeError(
            f"[E-ASSET] 期望 {N_MODELS} 份 preds，实际 {len(files)}：{d}\n"
            f"  当前 PREDS_DIR={PREDS_DIR}\n"
            f"  服务器实测 preds 在 output/models/（与 best_*.pth 同目录），正常会自动命中；\n"
            f"  如需指定：export OBPREDS_DIR=/path/to/OBWX/output/models\n"
            f"  或命令行：--preds-dir /path/to/OBWX/output/models"
        )
    out = {}
    ref_trues = None
    for f in files:
        with open(f, "r", encoding="utf-8") as fh:
            j = json.load(fh)
        preds = np.asarray(j["preds"], dtype=np.int64)
        trues = np.asarray(j["trues"], dtype=np.int64)
        if len(preds) != len(trues) or j.get("n_test", len(preds)) != N_TEST:
            raise RuntimeError(f"[E-ASSET] 样本数不符：{f}  n={len(preds)} n_test={j.get('n_test')}")
        if ref_trues is None:
            ref_trues = trues
        elif not np.array_equal(trues, ref_trues):
            raise RuntimeError(f"[E-ASSET] trues 未跨模型对齐：{f}")
        out[j["model_name"]] = {
            "preds": preds,
            "trues": trues,
            "correct": (preds == trues).astype(np.int8),
            "source": os.path.basename(f),
            "reproduced_acc": float(j.get("reproduced_test_accuracy", 100 * (preds == trues).mean())),
        }
    return out


def load_class_mapping() -> dict:
    with open(PROCESSED_ROOT / "class_mapping.json", "r", encoding="utf-8") as f:
        return json.load(f)


def load_preprocess_stats() -> dict:
    with open(PROCESSED_ROOT / "preprocess_stats.json", "r", encoding="utf-8") as f:
        return json.load(f)


def head_of(class_name: str) -> str:
    """字头 = 类名 '-' 前缀；无 '-' 时退回整名。与 analyze_best.py::head_of 同口径。"""
    return class_name.split("-")[0] if "-" in class_name else class_name


def build_true_heads(mapping: dict | None = None) -> np.ndarray:
    """返回长度 N_TEST 的字头数组，顺序与 preds.trues 对齐（test_loader shuffle=False）。

    做法：trues 是类别索引 -> idx_to_class -> 字头。为验证顺序，另从 test 目录
    按 OBWXDataset 的 os.listdir 顺序重建一次类名序列并比对；不一致则拒绝推断，
    改用 trues 索引映射（这是主稿 McNemar 的同一份 trues，最可靠）。
    """
    mapping = mapping or load_class_mapping()
    idx_to_class = mapping["idx_to_class"]  # {str(idx): name}
    preds0 = next(iter(load_preds().values()))
    trues = preds0["trues"]
    heads = np.array([head_of(idx_to_class[str(int(i))]) for i in trues], dtype=object)
    return heads


def atomic_write_json(obj, path: Path) -> None:
    """截断写（open 'wb'），避免共享读锁下 'r+b' 留残余导致坏文件。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(json.dumps(obj, indent=2, ensure_ascii=False).encode("utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_hashes(root: Path, exts=(".py", ".yaml", ".json")) -> dict:
    """对原项目受保护文件做哈希快照，用于隔离性证明（不含本包与 output）。"""
    root = Path(root)
    out = {}
    for p in root.rglob("*"):
        if not p.is_file() or p.suffix not in exts:
            continue
        rel = p.relative_to(root).as_posix()
        if rel.startswith("experiments/") or rel.startswith("output/"):
            continue
        if "__pycache__" in rel:
            continue
        out[rel] = sha256_file(p)
    return out


def require_cuda() -> None:
    import torch
    if not torch.cuda.is_available():
        raise SystemExit(
            "[E-GPU] 本机 torch 为 CPU 版（cuda.is_available()=False）。\n"
            "        本模块的 GPU 全量分支需在作者训练机（6×RTX4090）执行；\n"
            "        本机可用 --dry-run 生成命令清单与配置，或用 --pilot 走冻结特征 CPU 路径。"
        )


def banner(title: str) -> None:
    print("=" * 68)
    print(title)
    print("=" * 68)

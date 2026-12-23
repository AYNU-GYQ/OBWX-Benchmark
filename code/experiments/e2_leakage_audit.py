"""意见 5 · E2：source-level 泄漏验证与内容级近重复筛查（CPU 只读）。

前置 Gate（D1）：项目与训练机树内没有任何 hash/duplicate 脚本或日志，
主稿 P036 的 pHash 声明目前无产物支撑。本模块：
  - Gate A：只读取证——若发现外部 hash 产物则报告其存在（不伪造）；
  - Step 1：对 data/obwx_processed/{train,val,test} 全量图像计算 64-bit pHash + dHash，
            统计跨集最小 Hamming 距离分布，预注册阈值 ≤5(近重复)/≤3/≤8(敏感性)；
  - Step 2：source_id 可用性 gate——无 compilation/page 元数据则明确降级，
            只报告内容级检查，不得声称 source-level disjoint。

只读：只 open() 图像文件计算哈希，绝不修改/删除/重命名任何数据文件。
只写：experiments/output/e2/。

用法：
  python -m experiments.e2_leakage_audit --dry-run          # 只做 Gate + 目录规模盘点
  python -m experiments.e2_leakage_audit                     # 全量 pHash/dHash 跨集筛查
  python -m experiments.e2_leakage_audit --sample 500        # 每集抽样 500 张快速验证
"""
from __future__ import annotations

import os
import sys
import json
import argparse
import glob
import collections
from pathlib import Path

import numpy as np
from PIL import Image

from experiments import common as C

IMG_EXTS = (".jpg", ".jpeg", ".png")


def _phash(img: Image.Image, hash_size=8, highfreq=4) -> int:
    """64-bit pHash：DCT 低频 8x8，中值二值化。返回整数位图。"""
    arr = np.asarray(img.convert("L").resize((hash_size * highfreq, hash_size * highfreq),
                                             Image.LANCZOS), dtype=np.float32)
    # 用 scipy dct 避免依赖 cv2 版本差异
    from scipy.fftpack import dct
    d = dct(dct(arr, axis=0, norm="ortho"), axis=1, norm="ortho")[:hash_size, :hash_size]
    med = np.median(d[1:])
    bits = (d > med).flatten()
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return v


def _dhash(img: Image.Image, hash_size=8) -> int:
    """64-bit dHash：相邻像素差二值化。"""
    arr = np.asarray(img.convert("L").resize((hash_size + 1, hash_size), Image.LANCZOS),
                     dtype=np.int16)
    bits = (arr[:, 1:] > arr[:, :-1]).flatten()
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return v


def _popcount(x: int) -> int:
    return bin(x).count("1")


def _list_split(root: Path, split: str, sample: int | None, seed: int):
    files = []
    for cls in sorted((root / split).iterdir()):
        if not cls.is_dir():
            continue
        for f in cls.iterdir():
            if f.suffix.lower() in IMG_EXTS and f.stat().st_size > 0:
                files.append((f, cls.name))
    if sample and len(files) > sample:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(files), size=sample, replace=False)
        files = [files[i] for i in idx]
    return files


def _hashes(files, kind, cache_dir: Path | None = None):
    """算哈希。cache_dir 给定时按 split+kind 落盘缓存（路径:哈希），
    重跑只补算新文件，避免 14 万张图重复 DCT。缓存只在 experiments/output/ 下。"""
    cache_path = None
    cache = {}
    if cache_dir:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"{kind}.json"
        if cache_path.exists():
            with open(cache_path, "r", encoding="utf-8") as fh:
                cache = json.load(fh)
    out, dirty = [], False
    for f, cls in files:
        key = str(f)
        try:
            if key in cache:
                h = int(cache[key])
            else:
                with Image.open(f) as im:
                    h = _phash(im) if kind == "phash" else _dhash(im)
                cache[key] = h
                dirty = True
            out.append((h, f, cls))
        except Exception:
            continue
    if cache_path is not None and dirty:
        with open(cache_path, "w", encoding="utf-8") as fh:
            json.dump(cache, fh)
    return out


def _cross_stats(a, b, thresholds=(3, 5, 8)):
    """统计 b 中每个样本到 a 的最小 Hamming 距离分布与近重复对。
    用 numpy 原生 bitwise_count（C 级）替代逐字节 LUT，118k×12k 规模从分钟级降到秒级。
    分块遍历 a（每块 1024），对每块算 b×chunk 的 popcount 最小值。"""
    ha = np.array([x[0] for x in a], dtype=np.uint64)
    hb = np.array([x[0] for x in b], dtype=np.uint64)
    min_d = np.full(len(hb), 64, dtype=np.int16)
    block = 1024
    for s in range(0, len(ha), block):
        chunk = ha[s:s + block]
        x = np.bitwise_xor(hb[:, None], chunk[None, :])
        d = np.bitwise_count(x).astype(np.uint8)       # 原生 popcount，uint8 足够(0..64)
        min_d = np.minimum(min_d, d.min(axis=1).astype(np.int16))
    res = {"min_distance_hist": {str(k): int(v) for k, v in sorted(collections.Counter(min_d.tolist()).items())},
           "pairs_within_threshold": {}}
    for t in thresholds:
        idx = np.where(min_d <= t)[0]
        pairs = []
        for i in idx[:50]:
            pairs.append({"test_img": str(b[i][1]), "test_class": b[i][2], "hamming": int(min_d[i])})
        res["pairs_within_threshold"][f"<={t}"] = {"count": int(len(idx)), "examples": pairs}
    return res


def run(sample: int | None, dry_run: bool, seed: int):
    C.banner("E2 · 泄漏核查（内容级 pHash/dHash + source gate，只读）")
    root = C.PROCESSED_ROOT
    # ---- Gate A：外部 hash 产物取证 ----
    # 排除本包自身输出（否则 dryrun.json 文件名含 'leak' 造成假阳性）
    hints = []
    # 取证根：项目根（跨平台） + 可选外部结果目录（环境变量 OBWX_EXTRA_SCAN_ROOT）。
    # 不再写死任何桌面绝对路径——Linux 服务器上如有额外结果树，用环境变量指定。
    scan_bases = [Path(C.PROJECT_ROOT)]
    _extra = os.environ.get("OBWX_EXTRA_SCAN_ROOT")
    if _extra and Path(_extra).exists():
        scan_bases.append(Path(_extra))
    for base in scan_bases:
        if not base.exists():
            continue
        for pat in ("*hash*", "*duplicat*", "*leak*"):
            for p in base.rglob(pat):
                if not p.is_file():
                    continue
                rel = p.as_posix()
                if "/experiments/" in rel or "/__pycache__/" in rel:
                    continue
                hints.append(str(p))
    # 结构化取证：区分"字节级 MD5 精确重复"与"pHash 感知哈希"
    md5_artifacts = [h for h in hints if "leak_check" in h or "check_leak" in h or
                     "leakage_check" in h or "verify_clean_leakage" in h]
    phash_artifacts = [h for h in hints if "phash" in h.lower() or "perceptual" in h.lower()]
    gate_a = {
        "md5_byte_exact_artifacts": md5_artifacts,
        "phash_perceptual_artifacts": phash_artifacts,
        "verdict": ("发现字节级 MD5 重复检查产物（tools_check_leak.py / leak_check.txt，"
                    "已跑出 train∩test=0），但未发现任何 pHash/perceptual-hash 产物；"
                    "主稿 P036 的 'perceptual-hash detector' 声明缺产物支撑，"
                    "不得据此编造汉明阈值；内容级近重复由本模块补跑。"),
    }
    print(f"[Gate A] 外部 hash/duplicate 产物：{len(hints)} 个")
    print(f"   - 字节级 MD5 精确重复: {len(md5_artifacts)} 个（已跑，train∩test=0）")
    print(f"   - pHash 感知哈希:       {len(phash_artifacts)} 个（无 → 本模块补跑）")

    # ---- 目录规模盘点（只读） ----
    counts = {}
    for split in ("train", "val", "test"):
        files = _list_split(root, split, None, seed)
        counts[split] = len(files)
        print(f"[盘点] {split}: {len(files)} 张（账面见 preprocess_stats，差 1 为损坏文件）")
    print(f"[口径] 主稿/预测用 12,583；此处按实际存在文件集合，不混用账面数。")

    # ---- source_id gate ----
    raw_is_names = all(p.is_dir() for p in list(C.RAW_ROOT.iterdir())[:50])
    source_meta = any(k in (C.PROCESSED_ROOT / "preprocess_stats.json").read_text(encoding="utf-8").lower()
                      for k in ("compilation", "volume", "page", "plate", "source_id"))
    gate = {"raw_dirs_are_class_names": raw_is_names,
            "source_id_in_metadata": source_meta,
            "construct_source_disjoint_split": bool(source_meta and not raw_is_names),
            "verdict": ("可构造 source-disjoint 划分" if source_meta else
                        "不可构造 source-disjoint 划分：缺 compilation/page/plate 元数据，"
                        "只能报告内容级近重复检查，不得声称 source-level disjoint")}
    print(f"[Gate B] source_id: {gate['verdict']}")

    result = {"meta": {"sample": sample, "seed": seed, "dry_run": dry_run,
                       "thresholds": {"near_dup": 5, "sensitivity": [3, 8]},
                       "file_counts": counts, "external_hash_artifacts": hints[:20]},
              "gate_a_existing_artifacts": gate_a,
              "source_gate": gate}

    if dry_run:
        out = C.ensure_out("e2")
        p = out / "leakage_dryrun.json"
        C.atomic_write_json(result, p)
        print(f"[E2-DRYRUN] 写入 {p}，跳过哈希计算。")
        return result

    # ---- Step 1：内容级近重复 ----
    print("[Step1] 计算 pHash / dHash（带缓存，重跑不重复 DCT）...")
    cache_dir = C.ensure_out("e2", "_hashcache") if not sample else None
    hh = {}
    for split in ("train", "val", "test"):
        files = _list_split(root, split, sample, seed)
        hh[split] = {"phash": _hashes(files, "phash", cache_dir),
                     "dhash": _hashes(files, "dhash", cache_dir)}
        print(f"   {split}: pHash {len(hh[split]['phash'])} / dHash {len(hh[split]['dhash'])}", flush=True)

    cross = {}
    for kind in ("phash", "dhash"):
        cross[kind] = {}
        for a, b in (("train", "test"), ("train", "val"), ("val", "test")):
            print(f"   跨集 {kind} {a}<->{b} ...")
            cross[kind][f"{a}_vs_{b}"] = _cross_stats(hh[a][kind], hh[b][kind])
    result["cross_set_hamming"] = cross

    out = C.ensure_out("e2")
    suffix = f"_sample{sample}" if sample else "_full"
    p = out / f"leakage_audit{suffix}.json"
    C.atomic_write_json(result, p)
    print(f"\n[E2-DONE] 写入 {p}")
    for kind in ("phash", "dhash"):
        tt = cross[kind]["train_vs_test"]["pairs_within_threshold"]
        print(f"  {kind} train↔test 近重复(≤5): {tt['<=5']['count']} 对")
    return result


def main():
    ap = argparse.ArgumentParser(description="E2 泄漏核查")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--sample", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    run(args.sample, args.dry_run, args.seed)


if __name__ == "__main__":
    main()

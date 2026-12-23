"""隔离性守卫：证明六个实验模块对原代码 / 原命令 / 原数据零改动。

原理：对受保护路径集合做 SHA256 快照，落在本包 output/ 下。
  - snapshot：写入 baseline（首次）；
  - verify ：对比当前与 baseline，任一变化即 FAIL 并列出差异。

受保护集：
  - 源码：data/ models/ training/ utils/ 下所有 .py，根 config.yaml
  - 数据：data/obwx_processed/{class_mapping,preprocess_stats}.json + train/val/test 目录
           文件清单与总数（对图像只做路径+大小清单，不全量哈希以免太慢；可 --deep 全量哈希）
  - 结果：output/results/ output/models/ 的文件清单（实验不得覆盖它们）

用法：
  python -m experiments.isolation_guard --snapshot
  python -m experiments.isolation_guard --verify
  python -m experiments.isolation_guard --verify --deep
"""
from __future__ import annotations

import os
import sys
import argparse
import hashlib
from pathlib import Path

from experiments import common as C

SNAP = C.ensure_out("_isolation") / "baseline.json"
SRC_DIRS = ["data", "models", "training", "utils"]


def _files_hash(root: Path, exts=None, max_bytes=None) -> dict:
    root = Path(root)
    out = {}
    if not root.exists():
        return out
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        if "__pycache__" in p.as_posix() or p.suffix == ".pyc":
            continue
        if exts and p.suffix not in exts:
            continue
        if max_bytes and p.stat().st_size > max_bytes:
            continue
        out[p.relative_to(C.PROJECT_ROOT).as_posix()] = C.sha256_file(p)
    return out


def build_snapshot(deep: bool) -> dict:
    snap = {}
    # 1) 源码
    for d in SRC_DIRS:
        snap.update(_files_hash(Path(C.PROJECT_ROOT) / d, exts={".py"}))
    snap["config.yaml"] = C.sha256_file(Path(C.PROJECT_ROOT) / "config.yaml")
    # 2) 数据元数据 json
    snap.update(_files_hash(C.PROCESSED_ROOT, exts={".json"}))
    # 3) 图像清单：路径+大小（deep 时全量哈希）
    if deep:
        for split in ("train", "val", "test"):
            for p in (C.PROCESSED_ROOT / split).rglob("*"):
                if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                    snap[f"__deep__{p.relative_to(C.PROJECT_ROOT).as_posix()}"] = C.sha256_file(p)
    else:
        for split in ("train", "val", "test"):
            entries = []
            for p in sorted((C.PROCESSED_ROOT / split).rglob("*")):
                if p.is_file():
                    entries.append(f"{p.relative_to(C.PROJECT_ROOT).as_posix()}:{p.stat().st_size}")
            h = hashlib.sha256("\n".join(entries).encode("utf-8")).hexdigest()
            snap[f"__manifest__{split}"] = f"{len(entries)}:{h}"
    # 4) 原结果/模型目录清单（不含内容，防止实验覆盖）
    for d in ("output/results", "output/models"):
        entries = []
        base = Path(C.PROJECT_ROOT) / d
        if base.exists():
            for p in sorted(base.rglob("*")):
                if p.is_file():
                    entries.append(f"{p.relative_to(C.PROJECT_ROOT).as_posix()}:{p.stat().st_size}")
        snap[f"__manifest__{d}"] = hashlib.sha256("\n".join(entries).encode("utf-8")).hexdigest()
    return snap


def main():
    ap = argparse.ArgumentParser(description="实验隔离性守卫")
    ap.add_argument("--snapshot", action="store_true", help="写入 baseline")
    ap.add_argument("--verify", action="store_true", help="对比 baseline")
    ap.add_argument("--deep", action="store_true", help="图像级全量哈希")
    args = ap.parse_args()

    cur = build_snapshot(args.deep)
    if args.snapshot:
        C.atomic_write_json({"deep": args.deep, "n": len(cur), "files": cur}, SNAP)
        print(f"[ISOLATION] baseline 写入 {SNAP}（{len(cur)} 项, deep={args.deep}）")
        return
    if args.verify:
        if not SNAP.exists():
            raise SystemExit("[ISOLATION] 无 baseline，请先 --snapshot")
        base = json_load(SNAP)
        bf = base["files"]
        added = sorted(set(cur) - set(bf))
        removed = sorted(set(bf) - set(cur))
        changed = sorted(k for k in set(cur) & set(bf) if cur[k] != bf[k])
        ok = not added and not removed and not changed
        print(f"[ISOLATION] 对比 {base['n']} 项 → {'PASS 零改动' if ok else 'FAIL 存在差异'}")
        for tag, xs in (("新增", added), ("删除", removed), ("改动", changed)):
            if xs:
                print(f"  {tag} {len(xs)} 项：{xs[:8]}")
        sys.exit(0 if ok else 1)


def json_load(p):
    import json
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


if __name__ == "__main__":
    main()

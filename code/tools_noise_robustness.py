# -*- coding: utf-8 -*-
"""
OBWX 噪声鲁棒性评测 (P0-5 实证)
================================
对发布的 6650 类检查点施加受控噪声扰动，量化准确率退化。

覆盖论文 §4 基准中的全部 14 个骨干（按主种子 seed=42 的干净准确率降序排列）。
每个模型在 seed42 目录均存在「头层 out_features == 6650」的检查点，脚本自动
定位并校验。评测在 clean test split (obwx_processed/test) 上进行。

噪声类型（与论文计划一致）：
  - gaussian       : 加性高斯噪声，sigma ∈ {15,30,50}（0-255 像素尺度）
  - salt_pepper    : 椒盐噪声，比例 p ∈ {0.03,0.07,0.12}
  - stroke_erosion : 笔画侵蚀（模拟笔画缺失/墨迹洇散），核大小 k ∈ {2,3,5}

同一 (noise,level) 条件下所有模型共享同一随机种子，保证噪声图案一致、可比。
为加速全量评测，测试样本列表（路径+标签）只构建一次，limit 仅做一次分层抽样。

用法：
  python tools_noise_robustness.py --limit 256 --device cpu   # 冒烟测试 + 计时
  python tools_noise_robustness.py --device cuda             # 训练机 GPU 全量
  python tools_noise_robustness.py --device cpu              # 本机 CPU 全量
"""
import os
import re
import sys
import json
import time
import argparse
import collections
import random

import numpy as np
import torch
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2  # noqa: E402

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from training.benchmark import MODELS_CONFIG          # noqa: E402

NUM_CLASSES = 6650
IMAGE_SIZE = 224
SEED = 42
BATCH_SIZE = 64

# 14 个基线骨干（按主种子 seed=42 干净准确率降序，与论文表 5/6 排名一致）
MODEL_CANDIDATES = [
    "EfficientNetV2-S",      # 74.51 (Modern CNN)
    "MaxViT-T",              # 72.31 (Hybrid CNN-Transformer)
    "Swin Transformer",      # 71.57 (Hierarchical Transformer)
    "PVTv2-B2",              # 68.75 (Hierarchical Transformer)
    "EfficientFormerV2-S",   # 66.14 (Hybrid CNN-Transformer)
    "EfficientNet-B3",       # 65.59 (Modern CNN)
    "ViT-B/16",              # 65.44 (Pure Transformer)
    "InceptionNeXt-Small",   # 62.51 (Modern CNN)
    "ConvNeXt-V2-Tiny",      # 59.86 (Modern CNN)
    "MobileNetV3-Large",     # 51.21 (Lightweight CNN)
    "MobileViT-V2-S",        # 49.54 (Hybrid CNN-Transformer)
    "RepViT-M1.1",           # 45.18 (Lightweight CNN)
    "WideResNet-50",         # 36.68 (Classical CNN)
    "ResNeXt-50",            # 36.31 (Classical CNN)
]
FAMILY = {
    "EfficientNetV2-S": "Modern CNN",
    "MaxViT-T": "Hybrid CNN-Transformer",
    "Swin Transformer": "Hierarchical Transformer",
    "PVTv2-B2": "Hierarchical Transformer",
    "EfficientFormerV2-S": "Hybrid CNN-Transformer",
    "EfficientNet-B3": "Modern CNN",
    "ViT-B/16": "Pure Transformer",
    "InceptionNeXt-Small": "Modern CNN",
    "ConvNeXt-V2-Tiny": "Modern CNN",
    "MobileNetV3-Large": "Lightweight CNN",
    "MobileViT-V2-S": "Hybrid CNN-Transformer",
    "RepViT-M1.1": "Lightweight CNN",
    "WideResNet-50": "Classical CNN",
    "ResNeXt-50": "Classical CNN",
}
# 论文五大架构族（用于聚合分析）
FAMILY_GROUPS = {
    "Pure Transformer": ["ViT-B/16", "Swin Transformer", "PVTv2-B2"],
    "Modern CNN": ["EfficientNetV2-S", "EfficientNet-B3",
                   "InceptionNeXt-Small", "ConvNeXt-V2-Tiny"],
    "Hybrid CNN-Transformer": ["MaxViT-T", "EfficientFormerV2-S", "MobileViT-V2-S"],
    "Lightweight CNN": ["MobileNetV3-Large", "RepViT-M1.1"],
    "Classical CNN": ["WideResNet-50", "ResNeXt-50"],
}

# 候选 6650 类检查点目录（全部 14 个均位于 seed42）
CKPT_CANDIDATE_DIRS = [
    os.path.join(PROJECT_ROOT, "output", "models", "seed42"),
    os.path.join(PROJECT_ROOT, "output", "models"),
    os.path.join(PROJECT_ROOT, "output", "models", "seed123"),
    os.path.join(PROJECT_ROOT, "output", "models", "seed2024"),
]
TEST_ROOT = os.path.join(PROJECT_ROOT, "data", "obwx_processed")
CLASS_MAP = os.path.join(TEST_ROOT, "class_mapping.json")

NOISE_LEVELS = {
    "gaussian": [15, 30, 50],
    "salt_pepper": [0.03, 0.07, 0.12],
    "stroke_erosion": [2, 3, 5],
}


def safe_name(m):
    return re.sub(r"[^a-z0-9]+", "_", m.lower()).strip("_")


def apply_noise(img, noise_type, level, rng):
    if noise_type == "clean":
        return img
    if noise_type == "gaussian":
        sigma = float(level)
        noise = rng.normal(0.0, sigma, img.shape).astype(np.float32)
        return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if noise_type == "salt_pepper":
        p = float(level)
        out = img.copy()
        mask = rng.random(img.shape[:2])
        out[mask < p / 2] = (0, 0, 0)
        out[mask > 1 - p / 2] = (255, 255, 255)
        return out
    if noise_type == "stroke_erosion":
        k = int(level)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        _, bin_img = cv2.threshold(gray, 128, 255, cv2.THRESH_BINARY_INV)
        kernel = np.ones((k, k), np.uint8)
        eroded = cv2.erode(bin_img, kernel, iterations=1)
        out = (255 - eroded).astype(np.uint8)
        return np.stack([out, out, out], axis=2)
    raise ValueError(noise_type)


def build_sample_list(root, class_to_idx, limit=None):
    """构建 (path, label) 列表一次；limit 仅做一次分层抽样。"""
    samples = []
    split_dir = os.path.join(root, "test")
    for cls in sorted(os.listdir(split_dir)):
        cp = os.path.join(split_dir, cls)
        if not os.path.isdir(cp) or cls not in class_to_idx:
            continue
        ci = class_to_idx[cls]
        for fn in os.listdir(cp):
            if os.path.splitext(fn)[1].lower() in (".jpg", ".jpeg", ".png"):
                samples.append((os.path.join(cp, fn), ci))
    if limit and limit < len(samples):
        by_cls = collections.defaultdict(list)
        for s in samples:
            by_cls[s[1]].append(s)
        r = random.Random(SEED)
        per = max(1, limit // max(1, len(by_cls)))
        picked = []
        for ci, lst in by_cls.items():
            r.shuffle(lst)
            picked.extend(lst[:per])
        if len(picked) > limit:
            picked = picked[:limit]
        samples = picked
    return samples


class NoiseTestDataset(torch.utils.data.Dataset):
    def __init__(self, samples, noise_type, level, rng):
        self.samples = samples
        self.noise_type, self.level, self.rng = noise_type, level, rng
        self.resize = A.Resize(IMAGE_SIZE, IMAGE_SIZE)
        self.normalize = A.Normalize(mean=[0.485, 0.456, 0.406],
                                    std=[0.229, 0.224, 0.225])
        self.to_tensor = ToTensorV2()

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        try:
            img = np.array(Image.open(path).convert("RGB"))
            img = self.resize(image=img)["image"]
            img = apply_noise(img, self.noise_type, self.level, self.rng)
            img = self.normalize(image=img)["image"]
            img = self.to_tensor(image=img)["image"]
            return img, label
        except Exception:
            return self.__getitem__((idx + 1) % len(self.samples))


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    for inputs, targets in loader:
        inputs = inputs.to(device)
        preds = model(inputs).argmax(1).cpu()
        correct += int((preds == targets).sum())
        total += int(targets.shape[0])
    return 100.0 * correct / total if total else 0.0


def condition_seed(noise_type, level):
    return int(abs(hash(f"{noise_type}:{level}"))) % (2 ** 31)


def find_6650_checkpoints(models):
    """返回 {model_name: ckpt_path}，仅保留头层 out_features==6650 的。"""
    found = {}
    for m in models:
        fn = f"best_{safe_name(m)}.pth"
        for d in CKPT_CANDIDATE_DIRS:
            p = os.path.join(d, fn)
            if not os.path.exists(p):
                continue
            try:
                sd = torch.load(p, map_location="cpu")
            except Exception:
                continue
            max_out = 0
            for k, v in sd.items():
                if k.endswith("weight") and v.dim() == 2:
                    max_out = max(max_out, v.shape[0])
            if max_out == NUM_CLASSES:
                found[m] = p
                break
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--out", default=os.path.join(
        PROJECT_ROOT, "output", "results", "noise_robustness.json"))
    args = ap.parse_args()

    device = torch.device(args.device)
    with open(CLASS_MAP, "r", encoding="utf-8") as f:
        class_to_idx = json.load(f)["class_to_idx"]

    ckpts = find_6650_checkpoints(MODEL_CANDIDATES)
    # 保持候选顺序排列（即论文排名顺序）
    chosen = [m for m in MODEL_CANDIDATES if m in ckpts]
    missing = [m for m in MODEL_CANDIDATES if m not in ckpts]
    if missing:
        print(f"WARNING: no 6650-class checkpoint for: {missing}")
    if not chosen:
        print("ERROR: no 6650-class checkpoints found.")
        return
    print(f"6650-class checkpoints found ({len(chosen)}/{len(MODEL_CANDIDATES)}):")
    for m in chosen:
        print(f"  {m:20s} <- {os.path.relpath(ckpts[m], PROJECT_ROOT)}")
    print(f"test split: {TEST_ROOT}/test | limit={args.limit} | device={args.device}\n")

    # 样本列表只构建一次
    samples = build_sample_list(TEST_ROOT, class_to_idx, limit=args.limit)
    print(f"sample pool: {len(samples)} images\n")

    conditions = [("clean", None)] + [
        (nt, lv) for nt, lvs in NOISE_LEVELS.items() for lv in lvs
    ]

    results = {m: {} for m in chosen}
    t_total0 = time.perf_counter()
    for m in chosen:
        cfg = MODELS_CONFIG[m]
        model = cfg["class"](NUM_CLASSES, config=cfg.get("config", {}))
        state = torch.load(ckpts[m], map_location=device)
        model.load_state_dict(state)
        model.to(device)
        print(f"\n### model {m}  (ckpt {os.path.relpath(ckpts[m], PROJECT_ROOT)}) ###")
        for noise_type, level in conditions:
            key = "clean" if noise_type == "clean" else f"{noise_type}_{level}"
            rng = np.random.default_rng(condition_seed(noise_type, level))
            ds = NoiseTestDataset(samples, noise_type, level, rng)
            loader = torch.utils.data.DataLoader(
                ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
            t0 = time.perf_counter()
            acc = evaluate(model, loader, device)
            dt = time.perf_counter() - t0
            results[m][key] = round(acc, 2)
            print(f"  {key:22s} n={len(ds):5d}  {acc:6.2f}%   ({dt:.1f}s)")
        del model
        if args.device == "cuda":
            torch.cuda.empty_cache()

    out = {
        "meta": {
            "test_split": "obwx_processed/test",
            "num_classes_space": NUM_CLASSES,
            "limit": args.limit,
            "batch_size": BATCH_SIZE,
            "seed": SEED,
            "device": args.device,
            "models": chosen,
            "checkpoints": {m: os.path.relpath(ckpts[m], PROJECT_ROOT) for m in chosen},
            "families": FAMILY,
            "family_groups": FAMILY_GROUPS,
            "noise_levels": NOISE_LEVELS,
        },
        "results": results,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\nSaved -> {args.out}  (total {time.perf_counter()-t_total0:.1f}s)")

    base = {m: results[m].get("clean") for m in chosen}
    print("\n--- accuracy drop vs clean (%) ---")
    cols = [f"g_{v}" for v in NOISE_LEVELS['gaussian']] + \
           [f"s_{v}" for v in NOISE_LEVELS['salt_pepper']] + \
           [f"e_{v}" for v in NOISE_LEVELS['stroke_erosion']]
    print("model".ljust(20) + "clean".rjust(8) + "".join(c.rjust(12) for c in cols))
    for m in chosen:
        row = f"{m:18s}{base[m]:8.2f}"
        for nt, lvs in NOISE_LEVELS.items():
            for lv in lvs:
                v = results[m].get(f"{nt}_{lv}")
                drop = (base[m] - v) if v is not None else float('nan')
                row += f"{drop:11.2f}"
        print(row)


if __name__ == "__main__":
    main()

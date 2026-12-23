"""意见 2 · E3：长尾策略四臂消融（CB loss / decoupled / 无增强 / 当前增强）。

前置：必须先用 experiments/config_paper_table3.yaml（论文 Table 3 配方），
      消除根 config.yaml 的 lr_scale/hidden_dims/frozen 漂移。

四臂（同一 split / 同一 head / 同一评测）：
  A0 无增强   : augmentation 关闭（raw 原始图，无 offline 15 张、无 online 随机变换），
                类别均匀 sampler（ClassUniformSampler）真正接入，loss=ce
  A1 当前增强 : 主稿基线，offline 补到 15 张，loss=ce
  A2 CB loss  : A1 + CrossEntropyLoss(weight∝1/n_c^β, ls=0.1)
  A3 Decoupled: stage1 A1 训 backbone；stage2 从 stage1 best 重载权重 + 冻结全部 backbone
                （只训 head）+ balanced sampler + logit adjustment(τ，训练/推理均应用)

实现说明（2026-12-02 修复）：此前 A0 的 aug_target=0 与 ClassUniformSampler 均为死代码，
A3 未冻结 backbone/未重载 stage1 best/只训练时做 τ 校正，已被上述代码真正落地。

代表模型（跨五族）：EfficientNetV2-S / MaxViT-T / Swin Transformer / MobileNetV3-Large / ResNeXt-50
规模：screening 4臂×5模型×40ep×1seed；confirmation A1/A2/A3×5模型×80ep×3seed。

判定（预注册）：top-1 不变且 Kendall τ ≥ 0.8 → 排名对长尾策略稳健；
                否则所有结论限定为「在 A1 单一策略下的比较」。

用法：
  python -m experiments.e3_longtail_ablation --dry-run       # 生成本机命令清单，不训练
  python -m experiments.e3_longtail_ablation --arm A2 --model EfficientNetV2-S --epochs 40
  python -m experiments.e3_longtail_ablation --all            # GPU 全量（作者机）
"""
from __future__ import annotations

import os
import argparse
import json
import yaml
import collections
from pathlib import Path

import numpy as np
import torch

from experiments import common as C
from experiments import training_hooks as H

IMG_EXTS = (".jpg", ".jpeg", ".png")

PAPER_CFG = Path(__file__).parent / "config_paper_table3.yaml"
REP_MODELS = ["EfficientNetV2-S", "MaxViT-T", "Swin Transformer",
              "MobileNetV3-Large", "ResNeXt-50"]
ARMS = {
    "A0": {"loss": "ce", "aug_target": 0},
    "A1": {"loss": "ce", "aug_target": 15},
    "A2": {"loss": "cb", "aug_target": 15},
    "A3": {"loss": "ce", "aug_target": 15, "decoupled": True},
}


def load_cfg():
    with open(PAPER_CFG, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    # 相对路径锚定项目根（不修改根 config.yaml）
    for sec in ("data", "output"):
        for k, v in list(cfg.get(sec, {}).items()):
            if isinstance(v, str) and not os.path.isabs(v):
                cfg[sec][k] = os.path.normpath(os.path.join(C.PROJECT_ROOT, v))
    return cfg


def build_no_aug_train_loader(cfg, seed):
    """A0：只用 raw 原始图（不做 offline 15 张增广、不做 online 随机变换）+ 类别均匀 sampler。

    为什么不能靠 aug_target=0 过滤 processed/train：
      预处理已把每类原始图 augment_images_to_target 到 15 张并重编号为 0000..0014，
      processed/train 里已无法区分哪几张来自哪张原图。必须在 raw 层重建（与 E5 同理）。
    离线/在线增强都关掉：transform 用 train=False（仅 Resize + ImageNet 归一化）。
    """
    from data.dataset import OBWXDataset, get_transform
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset

    class _RawDataset(Dataset):
        def __init__(self, samples, transform):
            self.samples = samples
            self.transform = transform

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, idx):
            path, label = self.samples[idx]
            img = np.array(Image.open(path).convert("RGB"))
            if self.transform is not None:
                img = self.transform(image=img)["image"]
            return img, label

    cmap = C.load_class_mapping()
    class_to_idx = cmap["class_to_idx"]
    max_classes = cfg["data"].get("max_classes")
    if max_classes:
        class_to_idx = dict(sorted(class_to_idx.items(), key=lambda kv: kv[0])[:int(max_classes)])
    idx_to_cls = {v: k for k, v in class_to_idx.items()}

    # 只用原 processed/train 中出现的类，保证与 A1/A2/A3 完全同一 split
    orig = OBWXDataset(str(C.PROCESSED_ROOT), "train", class_to_idx, transform=None)
    train_labels = sorted({int(y) for _, y in orig.samples})

    samples, detail = [], []
    for idx in train_labels:
        cls = idx_to_cls.get(idx)
        if cls is None:
            continue
        raw_dir = C.RAW_ROOT / cls
        if not raw_dir.exists():
            continue
        imgs = sorted(p for p in raw_dir.iterdir()
                      if p.suffix.lower() in IMG_EXTS and p.stat().st_size > 0)
        if not imgs:
            continue
        samples.extend((str(p), idx) for p in imgs)
        detail.append({"class": cls, "idx": idx, "raw_images": len(imgs)})

    if not samples:
        raise SystemExit(f"[E3-A0] raw 目录无原始图：{C.RAW_ROOT}，无法构建无增强臂。")

    transform = get_transform(train=False,
                              image_size=int(cfg["augmentation"]["train"]["image_size"]))
    ds = _RawDataset(samples, transform)
    sampler = H.ClassUniformSampler(ds, seed=seed)   # 真正接入类别均匀采样
    pin = bool(torch.cuda.is_available())
    loader = DataLoader(ds, batch_size=int(cfg["training"]["batch_size"]),
                        sampler=sampler, num_workers=0, pin_memory=pin)
    meta = {
        "arm": "A0", "offline_aug": False, "online_aug": False,
        "source": "data/obwx_raw originals (no augment_images_to_target)",
        "sampler": "ClassUniformSampler", "cap_per_class": int(sampler.cap),
        "n_samples": len(samples), "n_classes": len(detail),
        "same_split_as_A1": True, "seed": seed, "class_detail": detail,
    }
    C.atomic_write_json(meta, C.ensure_out("e3", "data_manifest") / "A0_no_aug.json")
    print(f"[E3-A0] 无增强数据：{len(samples)} 张原始图 / {len(detail)} 类；"
          f"ClassUniformSampler cap={sampler.cap}", flush=True)
    return loader, meta


def build_one(arm: str, model_name: str, epochs: int, seed: int):
    from training.benchmark import MODELS_CONFIG
    from data.dataset import get_dataloaders

    C.banner(f"E3 · 臂={arm} 模型={model_name} ep={epochs} seed={seed}")
    if model_name not in MODELS_CONFIG:
        raise SystemExit(f"[E3] 未知模型 {model_name}；可选：{list(MODELS_CONFIG)[:5]}...")
    cfg = load_cfg()
    rx = cfg["review_experiments"]
    arm_cfg = ARMS[arm]
    rx["loss"] = arm_cfg["loss"]
    rx["aug_target"] = arm_cfg["aug_target"]

    tr, va, te, ncls = get_dataloaders(cfg)
    arm_meta = None
    if int(arm_cfg["aug_target"]) == 0:
        # A0 真实无增强：raw 原始图 + 类别均匀 sampler（不再依赖死参数 aug_target）
        tr, arm_meta = build_no_aug_train_loader(cfg, seed)
    mcfg = MODELS_CONFIG[model_name]
    base_model_cfg = dict(mcfg.get("config", {}))
    # 论文 Table 3：统一 head/full/lr=1.0（消除模型专属漂移）
    base_model_cfg.update({
        "freeze_strategy": "full", "hidden_dims": [512, 256],
        "dropout_rates": [0.2, 0.1], "activation": "gelu",
        "lr_scale_backbone": 1.0, "lr_scale_head": 1.0,
    })
    model = mcfg["class"](ncls, config=base_model_cfg)

    # class counts 从 train 统计（CB loss 与 decoupled 前验收敛一致）
    cnt = {}
    for _, lab in tr.dataset.samples:
        cnt[int(lab)] = cnt.get(int(lab), 0) + 1
    out = C.ensure_out("e3", arm, H.C_safe(model_name), f"seed{seed}")

    if arm_cfg.get("decoupled"):
        # ---- stage1：标准 CE + A1 当前增强数据（与 A1 完全同起点）----
        crit = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
        s1 = H.train_one(model, model_name + "_s1", tr, va, te, cfg,
                         mcfg["optimizer"], mcfg.get("scheduler"), crit, out,
                         epochs=epochs, seed=seed)
        s1_ckpt = out / f"best_{H.C_safe(model_name + '_s1')}.pth"
        if not s1_ckpt.exists() or s1_ckpt.stat().st_size == 0:
            raise SystemExit(f"[E3-A3] stage1 best checkpoint 无效：{s1_ckpt}，stage2 拒绝续训。")

        # ---- stage2：balanced sampler + 从 stage1 best 重载 + 冻结 backbone + τ 校正 ----
        from torch.utils.data import DataLoader
        s2_sampler = H.ClassUniformSampler(tr.dataset, seed=seed)
        s2_loader = DataLoader(
            tr.dataset, batch_size=int(cfg["training"]["batch_size"]),
            sampler=s2_sampler, num_workers=0, pin_memory=bool(torch.cuda.is_available()))
        model_s2 = mcfg["class"](ncls, config=base_model_cfg)  # 全新对象，杜绝同对象续训
        s2 = H.train_one(
            model_s2, model_name + "_s2", s2_loader, va, te, cfg,
            mcfg["optimizer"], mcfg.get("scheduler"),
            torch.nn.CrossEntropyLoss(label_smoothing=0.1),
            out, epochs=max(10, epochs // 4), seed=seed,
            tau=float(rx.get("decoupled_tau", 1.0)),
            init_from=s1_ckpt, freeze_head_only=True)
        s2["balanced_sampler"] = {
            "type": "ClassUniformSampler", "cap_per_class": int(s2_sampler.cap),
            "n_samples": len(s2_loader.dataset),
        }
        res = {"arm": arm, "stage1": s1, "stage2": s2}
    else:
        crit = H.build_criterion(cfg, cnt, ncls)
        res = H.train_one(model, model_name, tr, va, te, cfg,
                          mcfg["optimizer"], mcfg.get("scheduler"), crit, out,
                          epochs=epochs, seed=seed)
        res["arm"] = arm
    res["implementation"] = {
        "arm": arm,
        "aug_target": int(arm_cfg["aug_target"]),
        "data_manifest": arm_meta,
        "decoupled": bool(arm_cfg.get("decoupled")),
        "note": ("A0: raw 原始图 + ClassUniformSampler; "
                 "A3: stage1 best 重载 + backbone 冻结 + balanced sampler + τ(train/eval)"),
    }
    C.atomic_write_json(res, out / "summary.json")
    final_acc = (res.get("stage2", {}).get("test_accuracy")
                 if arm_cfg.get("decoupled") else res.get("test_accuracy"))
    acc_str = f"{final_acc:.2f}%" if final_acc is not None else "see summary.json"
    print(f"[E3-DONE] {arm}/{model_name} test={acc_str}")
    return res


def dry_run():
    C.banner("E3 · dry-run：生成四臂 × 五模型命令清单（不训练、不改数据）")
    py = C.py_cmd()
    lines = ["# E3 长尾四臂消融 — 命令清单（作者 GPU 机执行）",
             "# 前置：experiments/config_paper_table3.yaml 已固化论文 Table 3 配方",
             "# 2026-12-02 修复：A0 真无增强(raw+ClassUniformSampler)；"
             "A3 真 decoupled(stage1 best 重载+冻结 backbone+sampler+τ train/eval)",
             "# 旧 A0/A3 结果作废须重跑；重跑前禁称 A3 decoupled / A0 τ 稳健"]
    for arm in ARMS:
        for m in REP_MODELS:
            lines.append(f"{py} -m experiments.e3_longtail_ablation --arm {arm} --model \"{m}\" --epochs 40 --seed 42")
    out = C.ensure_out("e3")
    p = out / "commands_screening.txt"
    p.write_text("\n".join(lines), encoding="utf-8")
    print(f"生成 {len(ARMS)*len(REP_MODELS)} 条 screening 命令 → {p}")
    print("\n".join(lines[:6]) + "\n  ...")


def main():
    ap = argparse.ArgumentParser(description="E3 长尾四臂消融")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--arm", choices=list(ARMS), default="A1")
    ap.add_argument("--model", default="EfficientNetV2-S")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--all", action="store_true", help="GPU 全量 screening")
    args = ap.parse_args()
    if args.dry_run:
        dry_run()
        return
    if args.all:
        C.require_cuda()
        for a in ARMS:
            for m in REP_MODELS:
                build_one(a, m, args.epochs, args.seed)
        return
    C.require_cuda()
    build_one(args.arm, args.model, args.epochs, args.seed)


if __name__ == "__main__":
    main()

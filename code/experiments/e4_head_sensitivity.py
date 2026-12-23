"""意见 6 · E4：共享 MLP 头 vs 线性头敏感性。

H0 = MLP [512,256] GELU dropout 0.2/0.1（主表）
H1 = 单层线性 6650-way（hidden_dims=[], dropout_rates=[] → MLPHead 退化为 nn.Linear）
H2 = 各架构原生头（多数维度不匹配，本轮不承诺）

两层协议：
  P1 冻结特征 pilot（CPU 可行）：加载 seed42 checkpoint，冻结 backbone，
     只训线性头 vs MLP 头做 readout 敏感性探测（不是等价主协议）。
  P2 全量微调（GPU 金标准）：5 个跨家族代表模型换线性头按 Table 3 重训 80ep。

判定：H1 的 Kendall τ ≥ 0.8 且 top-1 不变 → 共享头不是排名驱动因素；
      否则结论限定为「在 MLP readout 下」。产出独立 sensitivity 表，不进 Table 6。

用法：
  python -m experiments.e4_head_sensitivity --dry-run        # GPU 全量命令清单
  python -m experiments.e4_head_sensitivity --pilot           # CPU 冻结特征 pilot（小样本）
  python -m experiments.e4_head_sensitivity --model EfficientNetV2-S --epochs 80  # GPU 全量
"""
from __future__ import annotations

import os
import argparse
import json
import yaml
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from experiments import common as C
from experiments import training_hooks as H

PAPER_CFG = Path(__file__).parent / "config_paper_table3.yaml"
# 5 个跨家族代表架构：CNN（EfficientNetV2-S / MobileNetV3-Large / ResNeXt-50）
# / Transformer（Swin Transformer）/ 混合（MaxViT-T）
REP_MODELS = ["EfficientNetV2-S", "MaxViT-T", "Swin Transformer",
              "MobileNetV3-Large", "ResNeXt-50"]


def load_cfg():
    with open(PAPER_CFG, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _load_ckpt_model(model_name: str, num_classes: int):
    from training.benchmark import MODELS_CONFIG
    cfg = MODELS_CONFIG[model_name]
    model = cfg["class"](num_classes, config=cfg.get("config", {}))
    tag = H.C_safe(model_name)
    ckpt = C.CKPT_DIR / f"best_{tag}.pth"
    if not ckpt.exists():
        raise FileNotFoundError(f"checkpoint 不存在：{ckpt}")
    try:
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
    except TypeError:  # torch < 2.0 无 weights_only 参数
        state = torch.load(ckpt, map_location="cpu")
    try:
        model.load_state_dict(state)
    except RuntimeError as e:
        raise RuntimeError(
            f"[E4-PILOT] checkpoint 与模型结构不匹配：{ckpt}\n"
            f"  原始错误：{e}\n"
            f"  该模型的 head 维度/结构可能与 trained ckpt 不一致，请核对 MODELS_CONFIG。"
        ) from e
    return model, cfg


def _freeze_backbone(model):
    for p in model.parameters():
        p.requires_grad = False


def pilot(model_name: str, sample_n: int, epochs: int, seed: int):
    """CPU 冻结特征 pilot：把现有模型的分类头换成 Identity 抽特征，
    然后在同一批特征上分别训 MLP 头 / 线性头，比较 readout 敏感性。"""
    C.banner(f"E4 · P1 冻结特征 pilot 模型={model_name}（CPU，readout 敏感性）")
    torch.manual_seed(seed)
    from training.benchmark import MODELS_CONFIG
    from data.dataset import get_dataloaders

    cfg = load_cfg()
    cfg["output"]["model_save_path"] = str(C.ensure_out("e4", "pilot", "models"))
    cfg["output"]["results_path"] = str(C.ensure_out("e4", "pilot", "results"))
    # 用 max_classes 做小样本探针：不修改数据，只在 loader 层限制类别
    cfg["data"]["max_classes"] = min(60, cfg["data"].get("max_classes", 60))
    tr, va, te, ncls_small = get_dataloaders(cfg)
    # 关键：checkpoint 的头维度是完整 6,650，模型必须用 6,650 构建才能加载；
    # 小样本只体现在 loader（max_classes），不体现在模型输出维度。
    full_classes = len(C.load_class_mapping()["class_to_idx"])
    model, mcfg = _load_ckpt_model(model_name, full_classes)
    model.eval()
    _freeze_backbone(model)

    # 抽特征：对分类头做前向 hook，取头的输入作为特征
    feats_tr, labels_tr = [], []
    feats_te, labels_te = [], []
    handle = {}

    def grab(module, inp, out):
        x = inp[0]
        if x.dim() == 4:
            x = x.mean(dim=(-2, -1))
        handle["feat"] = x.detach()

    # 找头：CNN 用 backbone.fc / backbone.classifier；timm 系（Swin 等）用 backbone.head。
    # hook 取头的「输入」作为特征，与 head 具体类型无关，故以下任一层皆可。
    head = None
    mb = getattr(model, "backbone", None)
    if mb is not None and hasattr(mb, "fc"):
        head = mb.fc
    elif mb is not None and hasattr(mb, "classifier"):
        head = mb.classifier
    elif mb is not None and hasattr(mb, "head"):
        head = mb.head                      # timm 系（Swin Transformer 等）
    elif isinstance(getattr(model, "head", None), nn.Module):
        head = model.head
    elif isinstance(getattr(model, "classifier", None), nn.Module):
        head = model.classifier
    if head is None:
        raise SystemExit(f"[E4-PILOT] 无法定位 {model_name} 的分类头，跳过（不改模型定义）。")
    hook = head.register_forward_hook(grab)

    try:
        with torch.no_grad():
            for i, (x, y) in enumerate(tr):
                if sample_n and len(labels_tr) >= sample_n:
                    break
                model(x)
                if "feat" in handle:
                    feats_tr.append(handle["feat"].cpu())
                    labels_tr.append(y)
            for i, (x, y) in enumerate(te):
                if sample_n and len(labels_te) >= max(64, sample_n // 4):
                    break
                model(x)
                if "feat" in handle:
                    feats_te.append(handle["feat"].cpu())
                    labels_te.append(y)
    finally:
        hook.remove()
    if not feats_tr:
        raise SystemExit("[E4-PILOT] 未抽到特征（头前向未触发 hook），终止。")
    Xtr = torch.cat(feats_tr)
    Ytr = torch.cat(labels_tr).long()
    Xte = torch.cat(feats_te)
    Yte = torch.cat(labels_te).long()
    dim = Xtr.shape[1]
    # 小样本探针的类别数（max_classes 限制），头输出维度需匹配
    out_dim = int(max(Ytr.max().item(), Yte.max().item())) + 1
    print(f"特征维度={dim}  train={len(Xtr)}  test={len(Xte)}  out_dim={out_dim}")

    def fit_head(kind):
        if kind == "linear":
            head_new = nn.Linear(dim, out_dim)
        else:
            head_new = nn.Sequential(nn.Linear(dim, 256), nn.GELU(),
                                     nn.Dropout(0.1), nn.Linear(256, out_dim))
        opt = torch.optim.AdamW(head_new.parameters(), lr=1e-3, weight_decay=1e-4)
        crit = nn.CrossEntropyLoss(label_smoothing=0.1)
        for _ in range(epochs):
            head_new.train()
            for s in range(0, len(Xtr), 128):
                xb, yb = Xtr[s:s+128], Ytr[s:s+128]
                opt.zero_grad()
                loss = crit(head_new(xb), yb)
                loss.backward()
                opt.step()
        head_new.eval()
        with torch.no_grad():
            acc = float((head_new(Xte).argmax(1) == Yte).float().mean() * 100)
        return acc

    res = {"model_name": model_name, "protocol": "frozen-feature pilot (NOT full protocol)",
           "sample_train": len(Xtr), "sample_test": len(Xte), "feature_dim": dim,
           "out_dim": out_dim, "epochs": epochs, "seed": seed,
           "mlp_head_acc": fit_head("mlp"), "linear_head_acc": fit_head("linear")}
    out = C.ensure_out("e4", "pilot")
    C.atomic_write_json(res, out / f"pilot_{H.C_safe(model_name)}.json")
    print(f"[E4-PILOT-DONE] MLP={res['mlp_head_acc']:.2f}%  Linear={res['linear_head_acc']:.2f}%")
    return res


def full_finetune(model_name: str, epochs: int, seed: int):
    """GPU 全量：线性头 + Table 3 重训。"""
    C.require_cuda()
    from training.benchmark import MODELS_CONFIG
    from data.dataset import get_dataloaders
    C.banner(f"E4 · P2 全量微调（线性头）模型={model_name} ep={epochs}")
    cfg = load_cfg()
    for sec in ("data", "output"):
        for k, v in list(cfg.get(sec, {}).items()):
            if isinstance(v, str) and not os.path.isabs(v):
                cfg[sec][k] = os.path.normpath(os.path.join(C.PROJECT_ROOT, v))
    tr, va, te, ncls = get_dataloaders(cfg)
    mcfg = MODELS_CONFIG[model_name]
    base_cfg = dict(mcfg.get("config", {}))
    base_cfg.update({"freeze_strategy": "full", "hidden_dims": [512, 256],
                     "dropout_rates": [0.2, 0.1], "activation": "gelu",
                     "lr_scale_backbone": 1.0, "lr_scale_head": 1.0})
    model = mcfg["class"](ncls, config=H.linear_head_config(base_cfg))
    out = C.ensure_out("e4", "full", H.C_safe(model_name), f"seed{seed}")
    res = H.train_one(model, model_name + "_linear", tr, va, te, cfg,
                      mcfg["optimizer"], mcfg.get("scheduler"),
                      nn.CrossEntropyLoss(label_smoothing=0.1), out,
                      epochs=epochs, seed=seed)
    res["head"] = "linear"
    C.atomic_write_json(res, out / "summary.json")
    return res


def dry_run():
    C.banner("E4 · dry-run：P2 全量微调命令清单（不训练）")
    py = C.py_cmd()
    lines = ["# E4 线性头对照 — GPU 全量命令（作者机）"]
    for m in REP_MODELS:
        for seed in (42, 123, 2024):
            lines.append(f"{py} -m experiments.e4_head_sensitivity --model \"{m}\" --epochs 80 --seed {seed}")
    out = C.ensure_out("e4")
    p = out / "commands_full.txt"
    p.write_text("\n".join(lines), encoding="utf-8")
    print(f"生成 {len(REP_MODELS)*3} 条命令 → {p}")


def main():
    ap = argparse.ArgumentParser(description="E4 线性头对照")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--model", default="EfficientNetV2-S")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sample-n", type=int, default=4000)
    args = ap.parse_args()
    if args.dry_run:
        dry_run()
    elif args.pilot:
        pilot(args.model, args.sample_n, min(args.epochs, 20), args.seed)
    else:
        full_finetune(args.model, args.epochs, args.seed)


if __name__ == "__main__":
    main()

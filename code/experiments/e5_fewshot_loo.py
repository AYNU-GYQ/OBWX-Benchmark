"""意见 1 · E5：跨完整类别空间的少样本/留一评测（完整实现，train_one 框架）。

三层协议（红线：不得用现有 seed42 checkpoint 直接评 L1 query —— 已见过 = 训练污染）：
  Step A  去掉 L1 query 后重训 backbone。
          L1 类在 raw 层排除 query、用剩余 support 重新增广成影子 train（15 张/类），
          其余类（Ceval/L2）沿用原 processed/train；调 H.train_one（与 E3/E4 同框架）。
  Step B  逐 episode 从 L1 support 现训原型/线性分类器，评留出 query。
  Step C  对 Ceval 类用相同 N-way K-shot 协议得 1-shot 对照。

为什么必须「重新增广」而不能「loader 过滤」：
  预处理把 L1 类 2–3 张原始图 augment_images_to_target 到 15 张并重编号
  （0000.jpg…0014.jpg），已无法从 processed/train 的文件名反推哪几张来自 query 那张
  原始图。因此只能在 raw 层排除 query 原始图后重新增广，才能保证 backbone 真没见过 query。

隔离：只读原数据；所有影子图、checkpoint、评测结果只写 experiments/output/e5/。
     本机 CPU 只跑 --smoke 管线探针；任何数字都不是论文表格数字，作者 GPU 机全量后解读。

用法：
  python -m experiments.e5_fewshot_loo --build-split                                   # 留一映射（已跑）
  python -m experiments.e5_fewshot_loo --dry-run                                       # 命令清单
  python -m experiments.e5_fewshot_loo --train-backbone --model EfficientNetV2-S --epochs 80 --seed 42
  python -m experiments.e5_fewshot_loo --eval-episodes --model EfficientNetV2-S --seed 42
  python -m experiments.e5_fewshot_loo --eval-episodes --model EfficientNetV2-S --smoke # CPU 管线探针
"""
from __future__ import annotations

import os
import argparse
import json
import random
import collections
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image

from experiments import common as C
from experiments import training_hooks as H

IMG_EXTS = (".jpg", ".jpeg", ".png")
# 与 dry_run 既有口径一致（4 个跨家族代表模型，seed42 ckpt 齐备）
REP_MODELS = ["EfficientNetV2-S", "MaxViT-T", "Swin Transformer", "MobileNetV3-Large"]

_NOTE = "E5 diagnostic output — not for main tables; author GPU full-run required before interpretation."


# ---------------------------------------------------------------- 分层（保持不变）
def tier_of(n: int) -> str:
    return "L2_single" if n == 1 else ("L1_few" if n in (2, 3) else "eval")


def build_split(seed: int):
    """只读扫描 obwx_raw 与 preprocess_stats，生成 L1 真留一映射表。"""
    C.banner("E5 · 构建 L1 真留一 split（只读原数据，只写输出映射表）")
    stats = C.load_preprocess_stats()["class_stats"]
    rng = random.Random(seed)
    query_map, support_list = {}, {}
    tier_counts = collections.Counter()

    for cls, info in stats.items():
        orig = int(info.get("original", 0))
        tier = tier_of(orig)
        tier_counts[tier] += 1
        if tier != "L1_few":
            continue
        cdir = C.RAW_ROOT / cls
        if not cdir.exists():
            continue
        imgs = sorted(f.name for f in cdir.iterdir()
                      if f.suffix.lower() in IMG_EXTS and f.stat().st_size > 0)
        if len(imgs) < 2:
            tier_counts["L1_degraded_to_L2"] += 1
            continue
        q = rng.choice(imgs)
        support = [x for x in imgs if x != q]
        query_map[cls] = {"query": str(cdir / q), "original": orig}
        support_list[cls] = [str(cdir / s) for s in support]

    out = C.ensure_out("e5", "split")
    C.atomic_write_json(query_map, out / "query_map.json")
    C.atomic_write_json(support_list, out / "support_list.json")
    manifest = {
        "seed": seed,
        "tier_counts": dict(tier_counts),
        "L1_classes_with_query": len(query_map),
        "note": ("L2 单张类无法留出真实 query，列为不可评估层；"
                 "L1 query 已用 seed42 固定；support 按 fidelity 规则增广由训练脚本处理。"),
        "pollution_warning": "禁止用现有 seed42 checkpoint 直接评 L1 query，必须去掉 query 后重训。",
    }
    C.atomic_write_json(manifest, out / "manifest.json")
    print(f"[E5-SPLIT-DONE] L1 留一类={len(query_map)}  层计数={dict(tier_counts)}")
    print(f"写出 → {out}")
    return manifest


# ---------------------------------------------------------------- 配置与路径
def _load_cfg(max_classes=None, epochs=None):
    from experiments.e4_head_sensitivity import load_cfg as _paper_cfg
    cfg = _paper_cfg()
    for sec in ("data", "output"):
        for k, v in list(cfg.get(sec, {}).items()):
            if isinstance(v, str) and not os.path.isabs(v):
                cfg[sec][k] = os.path.normpath(os.path.join(str(C.PROJECT_ROOT), v))
    if max_classes:
        cfg["data"]["max_classes"] = int(max_classes)
    if epochs:
        cfg["training"]["epochs"] = int(epochs)
    return cfg


def _backbone_out(model: str, seed: int) -> Path:
    return C.ensure_out("e5", "full", H.C_safe(model), f"seed{seed}")


def _ckpt_path(model: str, seed: int) -> Path:
    return _backbone_out(model, seed) / f"best_{H.C_safe(model + '_nq')}.pth"


def _ckpt_ready(ckpt: Path) -> bool:
    """0 字节 ckpt（训练中断/失败留下的空文件）不能当作已完成，必须重训。"""
    return ckpt.exists() and ckpt.stat().st_size > 0


# ---------------------------------------------------------------- Step A：影子 train
class _PathDataset(Dataset):
    """最小 Dataset：samples=[(path, label)]，transform=albumentations compose。"""
    def __init__(self, samples, transform=None):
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


def build_shadow_train_samples(query_map: dict, class_to_idx: dict, seed: int,
                               max_classes=None):
    """构造排除 L1 query 的影子 train samples。

    L1 类：raw 排除 query 原始图 → 用剩余 support 重新增广到 15 张 → 写影子目录。
    非 L1 类：直接指向原 processed/train 的图（不复制、不改动）。
    返回 (samples, meta)。
    """
    from data.dataset import OBWXDataset as _DS
    from data.preprocess import augment_images_to_target
    from PIL import Image as _Image

    random.seed(seed)
    np.random.seed(seed)
    shadow_root = C.ensure_out("e5", "shadow_train")
    image_size = 224
    target = 15

    # 原始 train 的全部 samples（L1 类将被替换）
    orig_ds = _DS(str(C.PROCESSED_ROOT), "train", class_to_idx, transform=None)
    by_cls = collections.defaultdict(list)
    for path, label in orig_ds.samples:
        by_cls[int(label)].append(path)

    idx_to_cls = {v: k for k, v in class_to_idx.items()}
    limit = int(max_classes) if max_classes else None
    rebuilt, skipped = [], []

    for cls, qinfo in sorted(query_map.items()):
        # smoke 时 class_to_idx 被裁到前 N 类，query_map 里越界的类直接跳过
        if cls not in class_to_idx:
            continue
        idx = class_to_idx[cls]
        if limit is not None and idx >= limit:
            continue
        raw_dir = C.RAW_ROOT / cls
        qfile = Path(qinfo["query"]).name
        support = [str(p) for p in sorted(raw_dir.iterdir())
                   if p.suffix.lower() in IMG_EXTS and p.name != qfile and p.stat().st_size > 0]
        if not support:
            skipped.append(cls)
            continue
        imgs, succ, fail = augment_images_to_target(support, target, image_size)
        if not imgs:
            skipped.append(cls)
            continue
        sdir = shadow_root / cls
        sdir.mkdir(parents=True, exist_ok=True)
        paths = []
        for i, arr in enumerate(imgs):
            fp = sdir / f"{i:04d}.jpg"
            _Image.fromarray(arr).save(fp, quality=90)
            paths.append(str(fp))
        by_cls[idx] = paths          # 整体替换：影子图来自 support，绝不含 query
        rebuilt.append({"class": cls, "idx": idx, "support_used": len(support),
                        "shadow_imgs": len(paths), "aug_fail": fail})

    # max_classes 时裁掉越界类
    if limit is not None:
        by_cls = {lbl: ps for lbl, ps in by_cls.items() if lbl < limit}

    samples = [(p, int(lbl)) for lbl, ps in by_cls.items() for p in ps]
    meta = {
        "seed": seed, "max_classes": limit, "target_per_class": target,
        "L1_rebuilt": len(rebuilt), "L1_skipped": skipped,
        "query_excluded": True, "note": _NOTE,
        "rebuild_detail": rebuilt,
    }
    C.atomic_write_json(meta, shadow_root / "manifest.json")
    return samples, meta


def train_backbone(model: str, seed: int, epochs: int, smoke=False):
    """Step A：去掉 L1 query 后重训 backbone（train_one 框架）。

    smoke 在 CPU 跑，重模型单 epoch >120s → 自动换轻量 ResNet18 验证管线（非论文数字）。
    """
    from data.dataset import get_dataloaders, get_transform
    from training.benchmark import MODELS_CONFIG

    if smoke:
        model = "ResNet18"
    C.require_cuda() if not smoke else None
    C.banner(f"E5 · Step A 去 query 重训 backbone 模型={model} ep={epochs} seed={seed}"
             + (" [SMOKE→ResNet18]" if smoke else ""))
    if model not in MODELS_CONFIG:
        raise SystemExit(f"[E5] 未知模型 {model}")

    max_classes = 60 if smoke else None
    cfg = _load_cfg(max_classes=max_classes, epochs=(1 if smoke else epochs))
    _, va, te, ncls = get_dataloaders(cfg)

    qmap = C.ensure_out("e5", "split") / "query_map.json"
    if not qmap.exists():
        raise SystemExit("[E5] 请先运行 --build-split 生成 query_map.json")
    query_map = json.loads(qmap.read_text(encoding="utf-8"))
    cmap = C.load_class_mapping()
    class_to_idx = cmap["class_to_idx"]
    if max_classes:
        class_to_idx = dict(sorted(class_to_idx.items(), key=lambda kv: kv[0])[:max_classes])

    samples, meta = build_shadow_train_samples(query_map, class_to_idx, seed, max_classes)
    train_ds = _PathDataset(samples, transform=get_transform(train=True, image_size=224))
    train_loader = DataLoader(train_ds, batch_size=cfg["training"]["batch_size"],
                              shuffle=True, num_workers=0)

    mcfg = MODELS_CONFIG[model]
    base_cfg = dict(mcfg.get("config", {}))
    base_cfg.update({"freeze_strategy": "full", "hidden_dims": [512, 256],
                     "dropout_rates": [0.2, 0.1], "activation": "gelu",
                     "lr_scale_backbone": 1.0, "lr_scale_head": 1.0})
    model_obj = mcfg["class"](ncls, config=base_cfg)
    out = _backbone_out(model, seed)
    res = H.train_one(model_obj, model + "_nq", train_loader, va, te, cfg,
                      mcfg["optimizer"], mcfg.get("scheduler"),
                      nn.CrossEntropyLoss(label_smoothing=0.1), out,
                      epochs=1 if smoke else epochs, seed=seed)
    res["shadow_manifest"] = meta
    res["note"] = _NOTE
    C.atomic_write_json(res, out / "summary.json")
    print(f"[E5-TRAIN-DONE] backbone={out}  shadow_rebuilt={meta['L1_rebuilt']}")
    return res


# ---------------------------------------------------------------- 特征抽取
def _load_backbone(model: str, seed: int, ncls: int, smoke=False):
    from training.benchmark import MODELS_CONFIG
    mcfg = MODELS_CONFIG[model]
    base_cfg = dict(mcfg.get("config", {}))
    base_cfg.update({"freeze_strategy": "full", "hidden_dims": [512, 256],
                     "dropout_rates": [0.2, 0.1], "activation": "gelu",
                     "lr_scale_backbone": 1.0, "lr_scale_head": 1.0})
    model_obj = mcfg["class"](ncls, config=base_cfg)
    ckpt = _ckpt_path(model, seed)
    if not _ckpt_ready(ckpt):
        raise SystemExit(f"[E5] 缺少 Step A backbone（或文件为 0 字节）：{ckpt}\n"
                         "     请先运行 --train-backbone（或 --eval-episodes 会自动触发）。")
    try:
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(ckpt, map_location="cpu")
    model_obj.load_state_dict(state)
    model_obj.eval()
    for p in model_obj.parameters():
        p.requires_grad = False

    head = None
    mb = getattr(model_obj, "backbone", None)
    if mb is not None and hasattr(mb, "fc"):
        head = mb.fc
    elif mb is not None and hasattr(mb, "classifier"):
        head = mb.classifier
    elif mb is not None and hasattr(mb, "head"):
        head = mb.head
    elif isinstance(getattr(model_obj, "head", None), nn.Module):
        head = model_obj.head
    elif isinstance(getattr(model_obj, "classifier", None), nn.Module):
        head = model_obj.classifier
    if head is None:
        raise SystemExit(f"[E5] 无法定位 {model} 分类头，不能抽特征。")
    return model_obj, head


def _extract_features(model_obj, head, paths, transform, batch_size=64):
    """hook 分类头输入作为特征（4D → 全局平均池化）。"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_obj = model_obj.to(device)
    handle = {}

    def grab(module, inp, out):
        x = inp[0]
        if x.dim() == 4:
            x = x.mean(dim=(-2, -1))
        handle["feat"] = x.detach()

    feats = []
    hook = head.register_forward_hook(grab)
    try:
        with torch.no_grad():
            for s in range(0, len(paths), batch_size):
                batch = []
                for p in paths[s:s + batch_size]:
                    arr = np.array(Image.open(p).convert("RGB"))
                    batch.append(transform(image=arr)["image"])
                x = torch.stack(batch).to(device)
                model_obj(x)
                feats.append(handle["feat"].cpu())
    finally:
        hook.remove()
    return torch.cat(feats, dim=0)


# ---------------------------------------------------------------- Step B/C：episode
def _proto_scores(support_feat, support_y, query_feat, n_way, metric="cos"):
    """原型分类器：每类 support 均值作原型，query 按相似度最近分类。返回 (n_query,) 预测。"""
    protos = []
    for c in range(n_way):
        protos.append(support_feat[support_y == c].mean(dim=0))
    protos = torch.stack(protos)                       # (n_way, d)
    if metric == "cos":
        q = torch.nn.functional.normalize(query_feat, dim=1)
        p = torch.nn.functional.normalize(protos, dim=1)
        sim = q @ p.T
    else:
        sim = -torch.cdist(query_feat, protos)
    return sim.argmax(dim=1)


def _linear_scores(support_feat, support_y, query_feat, n_way, device, steps=60):
    """现训线性分类器（小样本，few-shot 探针）。"""
    d = support_feat.shape[1]
    clf = nn.Linear(d, n_way).to(device)
    opt = torch.optim.AdamW(clf.parameters(), lr=1e-2, weight_decay=1e-3)
    crit = nn.CrossEntropyLoss()
    sf, sy = support_feat.to(device), support_y.to(device)
    for _ in range(steps):
        opt.zero_grad()
        loss = crit(clf(sf), sy)
        loss.backward()
        opt.step()
    with torch.no_grad():
        return clf(query_feat.to(device)).argmax(dim=1).cpu()


def _run_episodes(feat_fn, pool, n_way, k_shot, n_episodes, seed, device, label):
    """pool: {class_key: {'support':[path], 'query':[path]}}；返回 episode 准确率列表。"""
    rng = random.Random(seed)
    keys = [k for k, v in pool.items() if len(v["support"]) >= k_shot and len(v["query"]) >= 1]
    if len(keys) < n_way:
        raise SystemExit(f"[E5] {label} 可用类 {len(keys)} < n_way {n_way}，无法评测。")
    accs = []
    for ep in range(n_episodes):
        chosen = rng.sample(keys, n_way)
        sup_paths, qry_paths, sup_y = [], [], []
        for c, k in enumerate(chosen):
            pick = rng.sample(pool[k]["support"], k_shot)
            sup_paths.extend(pick)
            sup_y.extend([c] * k_shot)
            qry_paths.append(rng.choice(pool[k]["query"]))
        sf = feat_fn(sup_paths)
        qf = feat_fn(qry_paths)
        sy = torch.tensor(sup_y, dtype=torch.long)
        qy = torch.arange(n_way)
        pred_proto = _proto_scores(sf, sy, qf, n_way, metric="cos")
        pred_linear = _linear_scores(sf, sy, qf, n_way, device)
        accs.append({
            "proto": float((pred_proto == qy).float().mean()),
            "linear": float((pred_linear == qy).float().mean()),
        })
        if (ep + 1) % max(1, n_episodes // 5) == 0:
            ap = np.mean([a["proto"] for a in accs])
            al = np.mean([a["linear"] for a in accs])
            print(f"  [{label}] ep{ep+1}/{n_episodes} proto={ap*100:.2f}% linear={al*100:.2f}%",
                  flush=True)
    return accs


def _summarize(accs):
    p = np.array([a["proto"] for a in accs])
    l = np.array([a["linear"] for a in accs])
    return {
        "n_episodes": len(accs),
        "proto_acc_mean": float(p.mean()), "proto_acc_std": float(p.std()),
        "linear_acc_mean": float(l.mean()), "linear_acc_std": float(l.std()),
    }


def eval_episodes(model: str, seed: int, n_way=5, k_shot=1, n_episodes=100,
                  smoke=False, auto_train=True):
    """Step B（L1 留一）+ Step C（Ceval 1-shot 对照）。Step A ckpt 缺失时自动重训。"""
    from data.dataset import get_dataloaders, get_transform
    if smoke:
        model = "ResNet18"  # 与 train_backbone 的 smoke 口径一致
    C.require_cuda() if not smoke else None
    C.banner(f"E5 · Step B/C episode 评测 模型={model} {n_way}-way {k_shot}-shot "
             f"E={n_episodes} seed={seed}" + (" [SMOKE→ResNet18]" if smoke else ""))

    # Step A ckpt 守卫（截图里的那条命令只带 --eval-episodes，故自动补 Step A）
    if not _ckpt_ready(_ckpt_path(model, seed)):
        if not auto_train:
            raise SystemExit(f"[E5] 缺少 backbone（或 0 字节）：{_ckpt_path(model, seed)}，请先 --train-backbone。")
        print("[E5] 未找到有效 Step A backbone（缺失或 0 字节），先执行去 query 重训 …")
        train_backbone(model, seed, epochs=80, smoke=smoke)

    cfg = _load_cfg(max_classes=(60 if smoke else None))
    _, va, te, ncls = get_dataloaders(cfg)
    transform = get_transform(train=False, image_size=224)
    model_obj, head = _load_backbone(model, seed, ncls, smoke=smoke)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feat_fn = lambda paths: _extract_features(model_obj, head, paths, transform)

    out = C.ensure_out("e5", "eval", H.C_safe(model), f"seed{seed}")
    result = {"model": model, "seed": seed, "n_way": n_way, "k_shot": k_shot,
              "note": _NOTE}

    # ---- Step B: L1 真留一 ----
    qmap_path = C.ensure_out("e5", "split") / "query_map.json"
    smap_path = C.ensure_out("e5", "split") / "support_list.json"
    qmap = json.loads(qmap_path.read_text(encoding="utf-8"))
    smap = json.loads(smap_path.read_text(encoding="utf-8"))
    limit = 60 if smoke else None
    l1_pool = {}
    for cls, qinfo in qmap.items():
        idx = C.load_class_mapping()["class_to_idx"][cls]
        if limit is not None and idx >= limit:
            continue
        l1_pool[cls] = {"support": smap.get(cls, []), "query": [qinfo["query"]]}
    print(f"[E5-StepB] L1 留一池={len(l1_pool)} 类")
    result["step_B_L1_leave_one_out"] = _summarize(
        _run_episodes(feat_fn, l1_pool, n_way, k_shot, n_episodes, seed, device, "L1-LOO"))

    # ---- Step C: Ceval 1-shot 对照 ----
    # Ceval = test 集类（L1 类无 test 图），按 label 分组，每类留 1 张 query、其余 support
    ceval_by_cls = collections.defaultdict(list)
    for path, label in te.dataset.samples:
        ceval_by_cls[int(label)].append(path)
    ceval_pool = {}
    for label, paths in ceval_by_cls.items():
        if limit is not None and label >= limit:
            continue
        if len(paths) >= k_shot + 1:
            ceval_pool[str(label)] = {"support": paths[:-1], "query": paths[-1:]}
    print(f"[E5-StepC] Ceval 对照池={len(ceval_pool)} 类")
    result["step_C_Ceval_1shot"] = _summarize(
        _run_episodes(feat_fn, ceval_pool, n_way, k_shot, n_episodes, seed + 1, device, "Ceval-1shot"))

    result["comparison"] = {
        "L1_proto_minus_Ceval_proto_pp":
            100 * (result["step_B_L1_leave_one_out"]["proto_acc_mean"]
                   - result["step_C_Ceval_1shot"]["proto_acc_mean"]),
        "interpretation": ("若 L1 显著低于 Ceval → 支持「覆盖缺口使整体精度为乐观上界」；"
                           "若相当 → 只能说 L1 可外推，L2 单张类仍不可评估。"),
    }
    C.atomic_write_json(result, out / "episode_result.json")
    print(f"[E5-DONE] proto L1={result['step_B_L1_leave_one_out']['proto_acc_mean']*100:.2f}% "
          f"Ceval={result['step_C_Ceval_1shot']['proto_acc_mean']*100:.2f}% → {out}")
    return result


# ---------------------------------------------------------------- 命令清单
def dry_run():
    C.banner("E5 · dry-run：Step A/B/C 分阶段命令清单（不训练）")
    py = C.py_cmd()
    lines = [
        "# E5 少样本/留一 — 作者 GPU 机执行（Step A 先于 Step B/C）",
        "# Step 0: 留一映射（CPU，已跑；如需换 seed 重跑）",
        f"{py} -m experiments.e5_fewshot_loo --build-split --seed 42",
        "",
        "# Step A: 去掉 L1 query 后重训 backbone（每个模型一次，输出去 query ckpt）",
    ]
    for m in REP_MODELS:
        lines.append(f"{py} -m experiments.e5_fewshot_loo --train-backbone --model \"{m}\" --epochs 80 --seed 42")
    lines.append("")
    lines.append("# Step B+C: L1 留一 + Ceval 1-shot 对照（ckpt 存在则只评测；缺失会自动补 Step A）")
    for m in REP_MODELS:
        lines.append(f"{py} -m experiments.e5_fewshot_loo --eval-episodes --model \"{m}\" --seed 42 "
                     "--n-way 5 --k-shot 1 --episodes 100")
    lines.append("")
    lines.append("# 一键全流程（单模型，A+B+C；等价于上面两条该模型命令）")
    for m in REP_MODELS:
        lines.append(f"{py} -m experiments.e5_fewshot_loo --full-pipeline --model \"{m}\" --epochs 80 --seed 42")
    out = C.ensure_out("e5")
    p = out / "commands.txt"
    p.write_text("\n".join(lines), encoding="utf-8")
    print(f"生成 Step A/B/C + 一键命令 → {p}")
    print("注：本机 CPU 无 CUDA，可用 --smoke 走小样本管线探针（非论文数字）。")


# ---------------------------------------------------------------- 入口
def main():
    ap = argparse.ArgumentParser(description="E5 少样本/留一评测（Step A/B/C 完整实现）")
    ap.add_argument("--build-split", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--train-backbone", action="store_true", help="Step A：去 query 重训 backbone")
    ap.add_argument("--eval-episodes", action="store_true", help="Step B+C：episode 评测")
    ap.add_argument("--full-pipeline", action="store_true", help="Step A+B+C 一键")
    ap.add_argument("--model-full", action="store_true", help="兼容旧命令；现默认即为全量重训")
    ap.add_argument("--model", default="EfficientNetV2-S")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--n-way", type=int, default=5)
    ap.add_argument("--k-shot", type=int, default=1)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--smoke", action="store_true", help="CPU 小样本管线探针（非论文数字）")
    args = ap.parse_args()

    if args.build_split:
        build_split(args.seed)
    elif args.dry_run:
        dry_run()
    elif args.train_backbone:
        train_backbone(args.model, args.seed, args.epochs, smoke=args.smoke)
    elif args.full_pipeline:
        train_backbone(args.model, args.seed, args.epochs, smoke=args.smoke)
        eval_episodes(args.model, args.seed, args.n_way, args.k_shot, args.episodes, smoke=args.smoke)
    elif args.eval_episodes:
        eval_episodes(args.model, args.seed, args.n_way, args.k_shot,
                      (5 if args.smoke else args.episodes), smoke=args.smoke)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()

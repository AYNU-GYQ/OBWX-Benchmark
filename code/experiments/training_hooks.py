"""可插拔训练组件：CB loss / decoupled / 线性头 / 类别均匀 sampler / 独立训练驱动。

隔离原则：
  - 本文件不 import 后 monkeypatch 原 training.train 的任何函数；
  - criterion / head-config / sampler 都通过显式参数传给本文件自己的训练驱动；
  - 复用原项目的模型工厂（只读调用）、get_dataloaders（只读）、create_optimizer/scheduler
    （只读调用），但训练循环是本文件独立实现，故改 loss/头不影响原 train_model。
  - 所有 checkpoint / 结果写到 experiments/output/ 下。

线性头的关键实现：MLPHead(hidden_dims=[], dropout_rates=[]) 在本项目里天然退化为
单层 nn.Linear（见 cnn_models.py::MLPHead 的 layers 循环），因此线性头对照只需
改模型 config 的 hidden_dims/dropout_rates，无需重写任何头类。
"""
from __future__ import annotations

import os
import sys
import copy
import json
import math
import time
import collections
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast  # 与原 training/train.py 口径一致

try:
    from tqdm.auto import tqdm as _tqdm
except ImportError:  # 服务器无 tqdm 时优雅降级为无进度条，训练逻辑不变
    _tqdm = None

from experiments import common as C


def _iter_bar(iterable, desc: str):
    """有 tqdm 则显示进度条，否则原样返回 iterable（不引入新依赖）。"""
    if _tqdm is None:
        return iterable
    return _tqdm(iterable, desc=desc, leave=False, dynamic_ncols=True)


def _set_postfix(bar, **kw) -> None:
    if hasattr(bar, "set_postfix"):
        bar.set_postfix(**kw)

_PROJECT_ROOT = C.PROJECT_ROOT


# ---------------- CB loss ----------------
def make_cb_weights(class_counts: dict, num_classes: int, beta: float = 0.999,
                    mode: str = "effective_number") -> torch.Tensor:
    """类别平衡权重。mode=effective_number: w_c ∝ 1/n_c^beta（归一到均值 1）。
    class_counts: {class_idx(int): count}。"""
    counts = np.ones(num_classes, dtype=np.float64)
    for k, v in class_counts.items():
        counts[int(k)] = max(1, int(v))
    if mode == "effective_number":
        w = (1.0 - beta) / (1.0 - np.power(beta, counts))
    elif mode == "inverse":
        w = 1.0 / np.power(counts, beta)
    else:
        raise ValueError(f"unknown cb mode {mode}")
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


def build_criterion(config: dict, class_counts: dict, num_classes: int):
    """按 review_experiments.loss 构造 loss；label_smoothing 与主协议一致恒为 0.1。"""
    rx = config.get("review_experiments", {})
    loss = rx.get("loss", "ce")
    ls = 0.1
    if loss == "ce":
        return nn.CrossEntropyLoss(label_smoothing=ls)
    if loss == "cb":
        w = make_cb_weights(class_counts, num_classes, beta=float(rx.get("cb_beta", 0.999)),
                            mode=rx.get("cb_mode", "effective_number"))
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return nn.CrossEntropyLoss(weight=w.to(device), label_smoothing=ls)
    raise ValueError(f"unsupported loss {loss}")


def linear_head_config(base_cfg: dict) -> dict:
    """把模型 config 变成线性头：hidden_dims=[]、dropout_rates=[]。
    MLPHead 的 layers 循环因此只剩最后一层 nn.Linear。"""
    cfg = copy.deepcopy(base_cfg)
    cfg["hidden_dims"] = []
    cfg["dropout_rates"] = []
    return cfg


# ---------------- 类别均匀 sampler ----------------
class ClassUniformSampler(torch.utils.data.Sampler):
    """A0 无增强臂专用：每类抽等量样本，防止长尾塌缩。只读数据集标签，不改数据集。"""
    def __init__(self, dataset, seed=42):
        self.dataset = dataset
        self.seed = seed
        self.epoch = 0
        by_class = collections.defaultdict(list)
        for idx, (_, label) in enumerate(dataset.samples):
            by_class[int(label)].append(idx)
        self.by_class = {k: v for k, v in by_class.items() if v}
        self.cap = min(len(v) for v in self.by_class.values())

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        out = []
        for cls in sorted(self.by_class):
            idx = self.by_class[cls]
            out.extend(rng.choice(idx, size=self.cap, replace=len(idx) < self.cap).tolist())
        rng.shuffle(out)
        return iter(out)

    def __len__(self):
        return self.cap * len(self.by_class)

    def set_epoch(self, e):
        self.epoch = e


# ---------------- 分类头定位 / 冻结（A3 decoupled stage2 用） ----------------
def locate_head(model):
    """定位分类头。沿用 E4/E5 已验证的优先级，并补 model.fc 兜底。

    返回 (head_name, head_module)。候选全部来自模块自身属性，不改原模型文件。
    """
    candidates = []
    mb = getattr(model, "backbone", None)
    if mb is not None:
        for nm in ("fc", "classifier", "head"):
            m = getattr(mb, nm, None)
            if isinstance(m, nn.Module):
                candidates.append((f"backbone.{nm}", m))
    for nm in ("head", "classifier", "fc"):
        m = getattr(model, nm, None)
        if isinstance(m, nn.Module):
            candidates.append((nm, m))
    if not candidates:
        raise RuntimeError("[Hooks] 无法定位分类头，冻结式训练无法继续。")
    return candidates[0]


def freeze_backbone_except_head(model):
    """真正的 decoupled：冻结全部参数，只解冻分类头。

    与 E4 的 _freeze_backbone（全冻结做特征抽取）不同，这里保留 head 可训练，
    stage2 才能只重训分类器。返回 (head, info)，info 记录可核查的参数计数。
    """
    head_name, head = locate_head(model)
    total = sum(p.numel() for p in model.parameters())
    for p in model.parameters():
        p.requires_grad = False
    trainable = 0
    for p in head.parameters():
        p.requires_grad = True
        trainable += p.numel()
    if trainable == 0:
        raise RuntimeError(f"[Hooks] 分类头 {head_name} 无可训练参数，冻结训练无意义。")
    info = {
        "head_name": head_name,
        "trainable_head_params": int(trainable),
        "frozen_backbone_params": int(total - trainable),
        "total_params": int(total),
        "backbone_frozen": True,
    }
    return head, info


# ---------------- 独立训练驱动（复用原 optimizer/scheduler/模型工厂） ----------------
def train_one(model, model_name, train_loader, val_loader, test_loader, config,
              optimizer_config, scheduler_config, criterion, out_dir: Path,
              epochs=None, seed=42, tau=0.0, init_from=None, freeze_head_only=False):
    """独立训练循环：唯一与 training.train.train_model 的差别是 criterion 由参数注入。
    其余（分层 lr、GradScaler、best-val 选择、test）口径一致，保证可比。

    tau>0 时启用 logit adjustment（decoupled stage2）：logits - tau*log(prior)。
    **训练与 val/test 推理均应用**，否则模型会把训练时的偏移补偿掉，校正无效。

    freeze_head_only=True 时（A3 stage2）：
      - 必须先从 init_from（stage1 best checkpoint）重载权重，禁止同对象续训；
      - 冻结全部 backbone 参数，只训分类头（optimizer 只含 requires_grad=True）；
      - backbone 保持 eval 模式（BN running stats 不更新），只有 head 为 train。
    """
    from training.train import create_optimizer, create_scheduler, set_random_seed
    set_random_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    freeze_info = None
    head = None
    if freeze_head_only:
        if init_from is None:
            raise ValueError("[Hooks] freeze_head_only=True 必须提供 init_from（stage1 best checkpoint）。")
        init_from = Path(init_from)
        if not init_from.exists() or init_from.stat().st_size == 0:
            raise FileNotFoundError(f"[Hooks] stage1 checkpoint 缺失或 0 字节：{init_from}")
        try:
            state = torch.load(init_from, map_location="cpu", weights_only=True)
        except TypeError:  # torch < 2.0
            state = torch.load(init_from, map_location="cpu")
        model.load_state_dict(state)
        head, freeze_info = freeze_backbone_except_head(model)
        freeze_info["init_from"] = str(init_from)
        print(f"  [decoupled] 从 stage1 best 重载：{init_from.name}；"
              f"冻结 {freeze_info['frozen_backbone_params']} 参数，只训 "
              f"{freeze_info['head_name']} ({freeze_info['trainable_head_params']})", flush=True)

    use_layerwise = config.get("use_layerwise_lr", True)
    if freeze_head_only:
        # create_optimizer 的 layerwise get_param_groups 会把冻结参数也收进 group；
        # 这里显式只把 requires_grad=True 的 head 参数交给 optimizer，杜绝 backbone 被更新。
        trainable = [p for p in model.parameters() if p.requires_grad]
        opt_type = optimizer_config.get("type", "AdamW").lower()
        base_lr = optimizer_config.get("lr", 1e-4)
        wd = optimizer_config.get("weight_decay", 1e-5)
        betas = optimizer_config.get("betas", (0.9, 0.999))
        if opt_type == "sgd":
            optimizer = torch.optim.SGD(
                trainable, lr=base_lr, momentum=optimizer_config.get("momentum", 0.9),
                weight_decay=wd)
        else:
            optimizer = torch.optim.AdamW(trainable, lr=base_lr, betas=betas, weight_decay=wd)
    else:
        optimizer = create_optimizer(model, optimizer_config, use_layerwise)
    steps_per_epoch = len(train_loader)
    scheduler = create_scheduler(optimizer, scheduler_config, steps_per_epoch) if scheduler_config else None
    scaler = GradScaler("cuda") if torch.cuda.is_available() else None
    epochs = epochs or config["training"]["epochs"]
    gnorm = config.get("grad_clip_norm", 1.0)

    # logit adjustment 先验（decoupled stage2）：从 train 标签统计
    log_prior = None
    if tau > 0:
        cnt = collections.Counter(int(l) for _, l in train_loader.dataset.samples)
        ncls = max(cnt) + 1
        arr = np.array([cnt.get(i, 1) for i in range(ncls)], dtype=np.float64)
        prior = arr / arr.sum()
        log_prior = torch.tensor(np.log(prior), dtype=torch.float32, device=device)

    best_val = 0.0
    hist = {"train_acc": [], "val_acc": [], "loss": []}
    timing = {"epoch_seconds": [], "val_seconds": [], "test_seconds": None,
              "total_seconds": None}
    t_run_start = time.perf_counter()
    print(f"  [{model_name}] 训练开始：epochs={epochs} seed={seed} device={device} "
          f"batches/ep={steps_per_epoch} freeze_head_only={freeze_head_only} tau={tau}",
          flush=True)
    for ep in range(epochs):
        t_ep = time.perf_counter()
        if hasattr(train_loader.sampler, "set_epoch"):
            train_loader.sampler.set_epoch(ep)
        if freeze_head_only:
            # backbone（含 BN running stats）保持 eval，只有 head 训练；
            # 避免下一行 model.train() 把所有冻结模块重新激活。
            model.eval()
            head.train()
        else:
            model.train()
        tot, correct, loss_sum = 0, 0, 0.0
        n_batch = 0
        batch_bar = _iter_bar(train_loader, f"{model_name} ep{ep+1}/{epochs} train")
        for inputs, labels in batch_bar:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            if scaler:
                with autocast("cuda"):
                    out = model(inputs)
                    if log_prior is not None:
                        out = out - tau * log_prior
                    loss = criterion(out, labels)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), gnorm)
                scaler.step(optimizer)
                scaler.update()
            else:
                out = model(inputs)
                if log_prior is not None:
                    out = out - tau * log_prior
                loss = criterion(out, labels)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), gnorm)
                optimizer.step()
            if scheduler and getattr(scheduler, "per_batch", False):
                scheduler.step()
            pred = out.argmax(1)
            tot += labels.size(0)
            correct += pred.eq(labels).sum().item()
            loss_sum += loss.item()
            n_batch += 1
            if n_batch % 20 == 0 or n_batch == steps_per_epoch:
                _set_postfix(
                    batch_bar,
                    loss=f"{loss_sum / n_batch:.4f}",
                    acc=f"{100 * correct / max(1, tot):.2f}%",
                    lr=f"{optimizer.param_groups[0]['lr']:.2e}",
                )
        if scheduler and not getattr(scheduler, "per_batch", False):
            scheduler.step()
        tr_acc = 100 * correct / max(1, tot)
        ep_seconds = time.perf_counter() - t_ep
        timing["epoch_seconds"].append(float(ep_seconds))

        model.eval()
        t_val = time.perf_counter()
        vt, vc = 0, 0
        val_bar = _iter_bar(val_loader, f"{model_name} ep{ep+1}/{epochs} val")
        with torch.no_grad():
            for inputs, labels in val_bar:
                inputs, labels = inputs.to(device), labels.to(device)
                out = model(inputs)
                if log_prior is not None:
                    out = out - tau * log_prior  # 推理也要校正，否则训练偏移被补偿
                vt += labels.size(0)
                vc += out.argmax(1).eq(labels).sum().item()
        va = 100 * vc / max(1, vt)
        val_seconds = time.perf_counter() - t_val
        timing["val_seconds"].append(float(val_seconds))
        mean_loss = loss_sum / max(1, n_batch)
        hist["train_acc"].append(tr_acc)
        hist["val_acc"].append(va)
        hist["loss"].append(mean_loss)
        improved = va > best_val
        if improved:
            best_val = va
            torch.save(model.state_dict(), out_dir / f"best_{C_safe(model_name)}.pth")
        elapsed = time.perf_counter() - t_run_start
        avg_ep = sum(timing["epoch_seconds"]) / len(timing["epoch_seconds"])
        eta = avg_ep * (epochs - ep - 1)
        print(f"  [{model_name}] ep{ep+1}/{epochs} "
              f"train={tr_acc:.2f}% val={va:.2f}% best={best_val:.2f}% loss={mean_loss:.4f} "
              f"lr={optimizer.param_groups[0]['lr']:.2e} "
              f"ep={ep_seconds:.1f}s(val={val_seconds:.1f}s) "
              f"elapsed={elapsed:.0f}s eta={eta:.0f}s{' *' if improved else ''}", flush=True)

    # test（加载 best）
    ckpt = out_dir / f"best_{C_safe(model_name)}.pth"
    if ckpt.exists():
        model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()
    t_test = time.perf_counter()
    preds, trues = [], []
    test_bar = _iter_bar(test_loader, f"{model_name} test")
    with torch.no_grad():
        for inputs, labels in test_bar:
            inputs = inputs.to(device)
            out = model(inputs)
            if log_prior is not None:
                out = out - tau * log_prior  # 与训练一致的 logit adjustment
            preds.append(out.argmax(1).cpu().numpy())
            trues.append(labels.numpy())
    timing["test_seconds"] = float(time.perf_counter() - t_test)
    timing["total_seconds"] = float(time.perf_counter() - t_run_start)
    timing["epochs"] = int(epochs)
    preds = np.concatenate(preds)
    trues = np.concatenate(trues)
    res = {
        "model_name": model_name, "seed": seed, "epochs": epochs,
        "test_accuracy": float(100 * (preds == trues).mean()),
        "best_val_accuracy": float(best_val), "history": hist,
        "preds": preds.tolist(), "trues": trues.tolist(),
        "freeze_info": freeze_info,
        "logit_adjust": ({"tau": float(tau), "applied_to_train_val_test": True}
                         if log_prior is not None else None),
        "timing": timing,
    }
    C.atomic_write_json(res, out_dir / "result.json")
    print(f"  [{model_name}] 完成：test={res['test_accuracy']:.2f}% "
          f"best_val={best_val:.2f}% 总用时={timing['total_seconds']:.0f}s "
          f"(train={sum(timing['epoch_seconds']):.0f}s val={sum(timing['val_seconds']):.0f}s "
          f"test={timing['test_seconds']:.0f}s)", flush=True)
    return res


def C_safe(name: str) -> str:
    import re
    return re.sub(r"[^a-zA-Z0-9]", "_", name.lower())

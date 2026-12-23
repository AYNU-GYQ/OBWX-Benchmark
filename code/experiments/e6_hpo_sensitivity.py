"""意见 4 · E6：架构特异超参数敏感性（完整流程：Screening → Confirmation → Ranking）。

前置：固化论文配方 config_paper_table3.yaml（full / backbone&head lr_scale=1.0 /
      AdamW lr1e-4 wd1e-5 / ls0.1 / cosine warm restarts T0=10 Tmult=2 /
      hidden[512,256] GELU dropout .2/.1 / 80ep / bs64 / seed42）。
      根 config.yaml 漂移，禁止作为基准臂。

流程：
  Screening    : 5 代表模型 × lr{5e-5,1e-4,2e-4} × wd{1e-5,1e-4} × schedule{warm,cosine}
                 = 60 次短跑（40ep, 1seed）——只用于选配置，数字禁入论文
  Selection    : 每模型 screening top-2 + 主配方（若主配方已在 top-2 则补第 3 名）
                 → 45 次 confirmation 臂；另计算每族共享最优配置作为补充臂
  Confirmation : 45 次全跑（3 seeds × 80ep）+ 族共享补充臂（如需要）
  Ranking      : 主配方 / 逐架构最优 / 每族共享最优 三种排序的 Kendall τ-b、
                 top-3 集合重合度、每模型相对增益与 3-seed SD，输出 §4.4 判定。

不变项：split / 增广 / head / 评测集 / 硬件；只变优化设置。

族定义（沿用 E4/README §3.4 的跨家族分组）：
  CNN = {EfficientNetV2-S, MobileNetV3-Large, ResNeXt-50}
  Transformer = {Swin Transformer}
  Hybrid = {MaxViT-T}

判定：top-1/top-3 不变且 Kendall τ ≥ 0.8 → ranking 对优化设置稳健；
      否则结论限定为 shared-recipe conditional。
      五种子稳定性不能替代本实验（那是训练随机性，不是 HPO 敏感性）。

训练输出：所有 run-one 走共用 training_hooks.train_one，自带 tqdm 进度条、
          逐 epoch 指标行（train/val/best acc、loss、lr、耗时、ETA）与 timing 字段。
          banner 额外打印 schedule 请求的调度器映射与实际类名，防止死参数复发。

用法（CPU，可本机）：
  python -m experiments.e6_hpo_sensitivity --grid-report
  python -m experiments.e6_hpo_sensitivity --select-top2
  python -m experiments.e6_hpo_sensitivity --confirm
  python -m experiments.e6_hpo_sensitivity --summarize
Lite（简洁替代：15 次 80ep 扰动，基线复用主稿 seed42，不做全网格/3seed）：
  python -m experiments.e6_hpo_sensitivity --lite-grid          # 15 条命令 + lite_config.json
  python -m experiments.e6_hpo_sensitivity --lite-summarize     # 4 排序判定（从 preds 读基线）
  # 只有 5 份基线准确率时：--lite-summarize --baseline-json baseline.json
用法（GPU，作者机）：
  python -m experiments.e6_hpo_sensitivity --run-one --model "MaxViT-T" \
      --lr 0.0001 --wd 1e-5 --schedule CosineAnnealingLR --epochs 40 --seed 42
  python -m experiments.e6_hpo_sensitivity --run-confirm      # 逐条执行 45+ 补充臂
"""
from __future__ import annotations

import os
import argparse
import json
import math
import shlex
import itertools
import statistics
from pathlib import Path

import yaml

from experiments import common as C
from experiments import training_hooks as H

PAPER_CFG = Path(__file__).parent / "config_paper_table3.yaml"
REP_MODELS = ["EfficientNetV2-S", "MaxViT-T", "Swin Transformer",
              "MobileNetV3-Large", "ResNeXt-50"]

# 跨家族分组（与 e4_head_sensitivity.py / README §3.4 一致）
FAMILY_OF = {
    "EfficientNetV2-S": "CNN",
    "MobileNetV3-Large": "CNN",
    "ResNeXt-50": "CNN",
    "Swin Transformer": "Transformer",
    "MaxViT-T": "Hybrid",
}
FAMILIES = ["CNN", "Transformer", "Hybrid"]

# Table 3 主配方（不重新定义最优）
PRIMARY = {"lr": 1e-4, "wd": 1e-5, "schedule": "CosineWarmRestarts"}
SCREEN_EPOCHS, CONFIRM_EPOCHS = 40, 80
CONFIRM_SEEDS = [42, 123, 2024]

# ---- Lite 模式：单维度扰动，基线复用主稿 seed42，不做全网格/3seed ----
# 只变优化设置；wd 固定主配方值，降一个维度。
LITE_PERTURBATIONS = [
    {"name": "lr_x2",         "lr": 2e-4, "wd": 1e-5, "schedule": "CosineWarmRestarts"},
    {"name": "lr_div2",       "lr": 5e-5, "wd": 1e-5, "schedule": "CosineWarmRestarts"},
    {"name": "cosine_linear", "lr": 1e-4, "wd": 1e-5, "schedule": "CosineAnnealingLR"},
]
LITE_SEED = 42

# CLI 名称 → 实际调度器语义。原 training.train.create_scheduler 只认字面 "cosine"，
# 传 "CosineAnnealingLR" 会落进 else 变成 WarmRestarts（死参数），必须显式映射。
SCHEDULE_MAP = {
    "CosineWarmRestarts": "restart",
    "CosineAnnealingLR": "cosine",
    "warm": "restart",
    "cosine": "cosine",
}
EXPECTED_CLASS = {"restart": "CosineAnnealingWarmRestarts", "cosine": "CosineAnnealingLR"}


# ---------------------------------------------------------------- 基础设施
def load_cfg():
    with open(PAPER_CFG, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for sec in ("data", "output"):
        for k, v in list(cfg.get(sec, {}).items()):
            if isinstance(v, str) and not os.path.isabs(v):
                cfg[sec][k] = os.path.normpath(os.path.join(C.PROJECT_ROOT, v))
    return cfg


def _out_root(out_root=None) -> Path:
    p = Path(out_root) if out_root else C.ensure_out("e6")
    p.mkdir(parents=True, exist_ok=True)
    return p


def schedule_kind(schedule: str) -> str:
    kind = SCHEDULE_MAP.get(schedule)
    if kind is None:
        raise ValueError(f"未知 schedule={schedule!r}；可选 {sorted(SCHEDULE_MAP)}")
    return kind


def build_sched_cfg(schedule: str, epochs: int) -> dict:
    """按阶段构造调度器配置：cosine-linear 必须传 type='cosine' 且 T_max=epochs。"""
    kind = schedule_kind(schedule)
    base = {"eta_min": 1e-6, "per_batch": False}
    if kind == "cosine":
        return {**base, "type": "cosine", "T_max": int(epochs)}
    return {**base, "type": "CosineWarmRestarts", "T_0": 10, "T_mult": 2}


def assert_schedule_mapping(epochs: int = SCREEN_EPOCHS) -> dict:
    """实测两个 schedule 臂落到不同调度器类；失败即抛错，防死参数复发（CPU 可跑）。"""
    import torch
    from training.train import create_scheduler

    p = torch.nn.Parameter(torch.ones(1))
    opt = torch.optim.AdamW([p], lr=1e-4)
    observed = {}
    for name in ("CosineWarmRestarts", "CosineAnnealingLR"):
        s = create_scheduler(opt, build_sched_cfg(name, epochs), steps_per_epoch=10)
        observed[name] = type(s).__name__
    assert observed["CosineWarmRestarts"] == EXPECTED_CLASS["restart"], observed
    assert observed["CosineAnnealingLR"] == EXPECTED_CLASS["cosine"], observed
    assert observed["CosineWarmRestarts"] != observed["CosineAnnealingLR"], observed
    s = create_scheduler(opt, build_sched_cfg("CosineAnnealingLR", epochs), steps_per_epoch=10)
    assert getattr(s, "T_max", None) == epochs, f"T_max={getattr(s, 'T_max', None)} != {epochs}"
    return observed


def cfg_key(c: dict) -> tuple:
    return (round(float(c["lr"]), 12), round(float(c["wd"]), 12), schedule_kind(c["schedule"]))


def _grid():
    rx = load_cfg()["review_experiments"]
    return rx["lr_grid"], rx["wd_grid"], rx["schedule_grid"]


def _command(model: str, c: dict, epochs: int, seed: int) -> str:
    return (f"{C.py_cmd()} -m experiments.e6_hpo_sensitivity --run-one --model \"{model}\" "
            f"--lr {c['lr']} --wd {c['wd']} --schedule {c['schedule']} "
            f"--epochs {epochs} --seed {seed}")


# ---------------------------------------------------------------- 1) Screening
def grid_report(out_root=None):
    C.banner("E6 · HPO 网格报告（CPU，只生成配置与命令）")
    observed = assert_schedule_mapping(SCREEN_EPOCHS)  # 先断言，避免生成失真清单
    lrs, wds, schs = _grid()
    grid = list(itertools.product(lrs, wds, schs))
    out = _out_root(out_root)
    print(f"代表模型 {len(REP_MODELS)}  网格 {len(grid)}  = screening {len(REP_MODELS) * len(grid)} 短跑")
    print(f"  lr={lrs} wd={wds} schedule={schs}")
    print(f"  调度器映射实测：{observed}（两臂不同类，cosine T_max={SCREEN_EPOCHS}）")

    lines = ["# E6 架构特异 HPO — Screening（40ep/1seed，仅用于选配置，数字禁入论文）",
             "# 基准臂 = config_paper_table3.yaml 主配方（Table 3），不重新定义最优",
             "# schedule 映射：CosineWarmRestarts -> warm restarts；CosineAnnealingLR -> cosine-linear(T_max=40)"]
    for m in REP_MODELS:
        for lr, wd, sch in grid:
            lines.append(_command(m, {"lr": lr, "wd": wd, "schedule": sch}, SCREEN_EPOCHS, 42))
    (out / "commands_screening.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    C.atomic_write_json({
        "models": REP_MODELS,
        "family_of": FAMILY_OF,
        "lr_grid": lrs, "wd_grid": wds, "schedule_grid": schs,
        "schedule_map": SCHEDULE_MAP,
        "schedule_classes_verified": observed,
        "n_screening": len(REP_MODELS) * len(grid),
        "screening_epochs": SCREEN_EPOCHS,
        "primary": PRIMARY,
        "confirmation": "每模型 top-2 + 主配方，3 seeds × 80ep = 45 全跑（另生成族共享补充臂）",
    }, out / "grid.json")
    print(f"生成 {len(REP_MODELS) * len(grid)} 条 screening 命令 → {out / 'commands_screening.txt'}")
    print("注意：40ep 的 '最优' 只用于选配置，不能写进论文；最终数字来自 80ep 3-seed confirmation。")


def run_one(model_name, lr, wd, schedule, epochs, seed, out_root=None):
    """单网格点训练。所有训练输出（进度条/指标/耗时）由共用 train_one 产生。"""
    C.require_cuda()
    from training.benchmark import MODELS_CONFIG
    from data.dataset import get_dataloaders
    from training.train import create_scheduler
    import torch

    C.banner(f"E6 · 单网格点 模型={model_name} lr={lr} wd={wd} sch={schedule} "
             f"epochs={epochs} seed={seed}")
    cfg = load_cfg()
    tr, va, te, ncls = get_dataloaders(cfg)
    mcfg = MODELS_CONFIG[model_name]
    base_cfg = dict(mcfg.get("config", {}))
    base_cfg.update({"freeze_strategy": "full", "hidden_dims": [512, 256],
                     "dropout_rates": [0.2, 0.1], "activation": "gelu",
                     "lr_scale_backbone": 1.0, "lr_scale_head": 1.0})
    model = mcfg["class"](ncls, config=base_cfg)

    opt_cfg = dict(mcfg["optimizer"])
    opt_cfg.update({"lr": lr, "weight_decay": wd,
                    "lr_scale_backbone": 1.0, "lr_scale_head": 1.0})
    sched_cfg = build_sched_cfg(schedule, epochs)

    # 实际实例化一次以确认调度器类，防止 type 映射再次变成死参数
    probe = create_scheduler(
        torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))], lr=1e-4),
        sched_cfg, steps_per_epoch=len(tr))
    sched_class = type(probe).__name__
    expected = EXPECTED_CLASS[schedule_kind(schedule)]
    if sched_class != expected:
        raise RuntimeError(f"schedule 映射失效：{schedule} 期望 {expected}，实际 {sched_class}")
    print(f"  schedule 映射：{schedule} -> {sched_class} "
          f"(kind={schedule_kind(schedule)}, "
          f"T_max={sched_cfg.get('T_max', 'n/a')}, T_0={sched_cfg.get('T_0', 'n/a')})",
          flush=True)

    tag = f"lr{lr}_wd{wd}_{schedule}_e{epochs}_s{seed}"
    out = _out_root(out_root) / H.C_safe(model_name) / tag
    import torch.nn as nn
    res = H.train_one(model, f"{model_name}_e{epochs}s{seed}", tr, va, te, cfg,
                      opt_cfg, sched_cfg, nn.CrossEntropyLoss(label_smoothing=0.1),
                      out, epochs=epochs, seed=seed)
    res.update({"arm": "grid", "model": model_name, "family": FAMILY_OF.get(model_name),
                "lr": lr, "wd": wd, "schedule": schedule,
                "schedule_kind": schedule_kind(schedule),
                "scheduler_class": sched_class, "epochs": epochs, "seed": seed})
    C.atomic_write_json(res, out / "summary.json")
    return res


# ---------------------------------------------------------------- 2) Selection
def _scan_summaries(out: Path, epoch_filter: int | None = None):
    recs = []
    for mp in sorted(out.iterdir()) if out.exists() else []:
        if not mp.is_dir():
            continue
        model = mp.name
        for sp in sorted(mp.iterdir()):
            if not sp.is_dir():
                continue
            fp = sp / "summary.json"
            if not fp.exists() or fp.stat().st_size == 0:
                continue
            try:
                d = json.loads(fp.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                continue
            if epoch_filter is not None and int(d.get("epochs", -1)) != epoch_filter:
                continue
            if "test_accuracy" not in d or "lr" not in d or "wd" not in d or "schedule" not in d:
                continue
            d["_path"] = str(fp)
            d["_model"] = d.get("model") or model
            recs.append(d)
    return recs


def select_top2(out_root=None):
    """从 screening summary 选每模型 top-2，拼主配方（不足 3 臂则补第 3 名）。"""
    C.banner("E6 · Selection（40ep screening → top-2 + 主配方）")
    out = _out_root(out_root)
    recs = _scan_summaries(out, epoch_filter=SCREEN_EPOCHS)
    lrs, wds, schs = _grid()
    allowed = {(round(float(lr), 12), round(float(wd), 12), schedule_kind(s))
               for lr in lrs for wd in wds for s in schs}
    selected = {"primary": PRIMARY, "family_of": FAMILY_OF,
                "screening_epochs": SCREEN_EPOCHS, "models": {}, "family_shared": {}}
    for m in REP_MODELS:
        pool = [r for r in recs if r["_model"] == m and cfg_key(r) in allowed]
        pool.sort(key=lambda r: float(r["test_accuracy"]), reverse=True)
        if len(pool) < 2:
            raise RuntimeError(f"{m}: screening 结果 {len(pool)} 条（需 ≥2），先跑完 60 条 40ep")
        top2 = [{"lr": r["lr"], "wd": r["wd"], "schedule": r["schedule"],
                 "screening_acc": float(r["test_accuracy"]), "source": r["_path"]}
                for r in pool[:2]]
        arms = [dict(top2[0]), dict(top2[1])]
        for cand in [PRIMARY] + [{"lr": r["lr"], "wd": r["wd"], "schedule": r["schedule"]}
                                 for r in pool[2:]]:
            if all(cfg_key(cand) != cfg_key(a) for a in arms):
                arms.append(dict(cand))
            if len(arms) == 3:
                break
        if len(arms) != 3:
            raise RuntimeError(f"{m}: 无法凑出 3 个不同 confirmation 臂")
        selected["models"][m] = {"top2": top2, "arms": arms, "screening_n": len(pool)}

    # 每族共享最优：族内所有模型 screening 结果中选同一个最优配置
    for fam in FAMILIES:
        pool = [r for r in recs
                if FAMILY_OF.get(r["_model"]) == fam and cfg_key(r) in allowed]
        if not pool:
            continue
        best = max(pool, key=lambda r: float(r["test_accuracy"]))
        selected["family_shared"][fam] = {
            "lr": best["lr"], "wd": best["wd"], "schedule": best["schedule"],
            "screening_acc": float(best["test_accuracy"]),
            "source_model": best["_model"], "source": best["_path"]}

    C.atomic_write_json(selected, out / "selected_configs.json")
    print(f"筛选完成：{len(selected['models'])} 模型 × 3 臂 × 3 seeds = "
          f"{len(selected['models']) * 3 * len(CONFIRM_SEEDS)} 条 confirmation")
    for m, d in selected["models"].items():
        print(f"  {m}: " + " | ".join(f"lr={a['lr']} wd={a['wd']} {a['schedule']}" for a in d["arms"]))
    print("族共享最优：" + " | ".join(
        f"{f}={c['lr']}/{c['wd']}/{c['schedule']}" for f, c in selected["family_shared"].items()))
    return selected


# ---------------------------------------------------------------- 3) Confirmation
def confirm(out_root=None, execute=False):
    """生成 45 条 confirmation 命令（+族共享补充臂），可选逐条执行。"""
    C.banner("E6 · Confirmation（3 seeds × 80ep；40ep 数字禁入论文）")
    out = _out_root(out_root)
    fp = out / "selected_configs.json"
    if not fp.exists():
        raise RuntimeError("先运行 --select-top2 生成 selected_configs.json")
    sel = json.loads(fp.read_text(encoding="utf-8"))
    assert_schedule_mapping(CONFIRM_EPOCHS)

    lines = ["# E6 Confirmation — 3 seeds × 80ep，最终数字只来自这里",
             "# 每模型 top-2 + 主配方（若主配方已在 top-2 则补第 3 名）"]
    for m in REP_MODELS:
        for c in sel["models"][m]["arms"]:
            for s in CONFIRM_SEEDS:
                lines.append(_command(m, c, CONFIRM_EPOCHS, s))
    (out / "commands_confirmation.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    n_core = len(lines) - 2

    extra = ["# E6 族共享最优补充臂（仅当族共享配置不在该模型 3 臂中时需要）"]
    n_extra = 0
    for m in REP_MODELS:
        fam = FAMILY_OF[m]
        if fam not in sel["family_shared"]:
            continue
        fc = sel["family_shared"][fam]
        if any(cfg_key(fc) == cfg_key(a) for a in sel["models"][m]["arms"]):
            continue
        for s in CONFIRM_SEEDS:
            extra.append(_command(m, fc, CONFIRM_EPOCHS, s))
            n_extra += 1
    (out / "commands_family_shared.txt").write_text("\n".join(extra) + "\n", encoding="utf-8")
    print(f"生成 {n_core} 条 confirmation 命令 → {out / 'commands_confirmation.txt'}")
    print(f"生成 {n_extra} 条族共享补充命令 → {out / 'commands_family_shared.txt'}")

    if execute:
        cmds = [ln for ln in lines + extra if ln.startswith(C.py_cmd())]
        for i, ln in enumerate(cmds, 1):
            print(f"\n===== E6 confirmation {i}/{len(cmds)} =====", flush=True)
            argv = shlex.split(ln)  # 必须按 shell 引号解析，否则 "Swin Transformer" 被拆断
            # 直接调用 run_one，避免使用 shell 引号解析差异
            model = argv[argv.index("--model") + 1]
            lr = float(argv[argv.index("--lr") + 1])
            wd = float(argv[argv.index("--wd") + 1])
            sch = argv[argv.index("--schedule") + 1]
            ep = int(argv[argv.index("--epochs") + 1])
            sd = int(argv[argv.index("--seed") + 1])
            run_one(model, lr, wd, sch, ep, sd, out_root=out_root)
    return n_core, n_extra


# ---------------------------------------------------------------- 4) Ranking
def kendall_tau_b(a, b) -> float:
    """Kendall τ-b（带并列校正）。a/b 为等长的名次序列（1..n）。"""
    n = len(a)
    if n != len(b) or n < 2:
        return 1.0
    conc = disc = tie_a = tie_b = 0
    for i in range(n):
        for j in range(i + 1, n):
            da, db = a[i] - a[j], b[i] - b[j]
            if da == 0 and db == 0:
                continue
            if da == 0:
                tie_a += 1
                continue
            if db == 0:
                tie_b += 1
                continue
            if da * db > 0:
                conc += 1
            else:
                disc += 1
    den = math.sqrt((conc + disc + tie_a) * (conc + disc + tie_b))
    return (conc - disc) / den if den else 1.0


def ranks_from_scores(scores: dict) -> list:
    """按 acc 降序给模型排名；同分按模型名稳定排序。"""
    return sorted(scores, key=lambda m: (-scores[m], m))


def top3_overlap(r1: list, r2: list) -> dict:
    s1, s2 = set(r1[:3]), set(r2[:3])
    common = sorted(s1 & s2)
    return {"overlap": len(common) / 3.0, "n_common": len(common), "models": common}


def summarize(out_root=None):
    """汇总 confirmation 结果，计算三种排序的 τ / top-3 重合度 / 相对增益 / SD。"""
    C.banner("E6 · Ranking Summary（只吃 80ep 3-seed confirmation 结果）")
    out = _out_root(out_root)
    fp = out / "selected_configs.json"
    if not fp.exists():
        raise RuntimeError("先运行 --select-top2")
    sel = json.loads(fp.read_text(encoding="utf-8"))
    recs = _scan_summaries(out, epoch_filter=CONFIRM_EPOCHS)
    by_arm = {}
    for r in recs:
        m, k = r["_model"], cfg_key(r)
        by_arm.setdefault(m, {}).setdefault(k, []).append(float(r["test_accuracy"]))

    def stat(m, c):
        accs = by_arm.get(m, {}).get(cfg_key(c), [])
        if not accs:
            return None
        return {"mean": float(statistics.fmean(accs)),
                "sd": float(statistics.stdev(accs)) if len(accs) > 1 else 0.0,
                "n_seeds": len(accs), "seeds": sorted(accs)}

    primary_scores, best_scores, fam_scores = {}, {}, {}
    per_model, missing = {}, []
    for m in REP_MODELS:
        arms = sel["models"][m]["arms"]
        p_stat = stat(m, sel["primary"])
        arm_stats = {cfg_key(a): stat(m, a) for a in arms}
        valid = {k: v for k, v in arm_stats.items() if v}
        if not valid or not p_stat:
            missing.append(m)
            continue
        best_k = max(valid, key=lambda k: valid[k]["mean"])
        best = valid[best_k]
        per_model[m] = {
            "primary_mean": p_stat["mean"], "primary_sd": p_stat["sd"],
            "best_mean": best["mean"], "best_sd": best["sd"],
            "best_config": next(a for a in arms if cfg_key(a) == best_k),
            "gain_pp": float(best["mean"] - p_stat["mean"]),
            "gain_rel_pct": float(100 * (best["mean"] - p_stat["mean"]) / max(p_stat["mean"], 1e-9)),
            "n_seeds_primary": p_stat["n_seeds"], "n_seeds_best": best["n_seeds"],
        }
        primary_scores[m] = p_stat["mean"]
        best_scores[m] = best["mean"]
        fam = FAMILY_OF[m]
        if fam in sel["family_shared"]:
            fs = stat(m, sel["family_shared"][fam])
            if fs:
                fam_scores[m] = fs["mean"]

    r_primary = ranks_from_scores(primary_scores)
    r_best = ranks_from_scores(best_scores)
    r_family = ranks_from_scores(fam_scores)
    pos_primary = {m: i + 1 for i, m in enumerate(r_primary)}
    pos_best = {m: i + 1 for i, m in enumerate(r_best)}
    pos_family = {m: i + 1 for i, m in enumerate(r_family)}
    common_models = [m for m in r_primary if m in pos_best]
    tau_pb = kendall_tau_b([pos_primary[m] for m in common_models],
                           [pos_best[m] for m in common_models])
    fam_common = [m for m in r_primary if m in pos_family]
    tau_pf = (kendall_tau_b([pos_primary[m] for m in fam_common],
                            [pos_family[m] for m in fam_common])
              if len(fam_common) >= 2 else None)
    ov_pb = top3_overlap(r_primary, r_best)
    ov_pf = top3_overlap(r_primary, r_family) if len(fam_common) >= 3 else None

    top1_same = bool(r_primary and r_best and r_primary[0] == r_best[0])
    family_complete = len(fam_scores) == len(REP_MODELS)
    robust = (top1_same and ov_pb["overlap"] == 1.0 and tau_pb >= 0.8
              and (tau_pf is None or (tau_pf >= 0.8 and ov_pf["overlap"] == 1.0)))
    verdict = ("ranking robust to optimization settings" if robust and family_complete else
               "shared-recipe conditional" if not robust else
               "provisional: family-shared confirmation incomplete")
    report = {
        "stage": "confirmation_80ep_3seed_only",
        "n_models": len(REP_MODELS), "missing_models": missing,
        "rankings": {"primary": r_primary, "per_model_best": r_best,
                     "family_shared": r_family if family_complete else None,
                     "family_shared_partial": r_family if fam_scores else None},
        "kendall_tau_b": {"primary_vs_best": tau_pb, "primary_vs_family": tau_pf},
        "top3_overlap": {"primary_vs_best": ov_pb, "primary_vs_family": ov_pf},
        "top1_unchanged": top1_same,
        "per_model": per_model,
        "verdict": verdict,
        "decision_rule": "top-1 unchanged AND top-3 identical AND tau>=0.8 -> robust; else shared-recipe conditional",
        "redlines": [
            "40ep screening numbers are not reportable; they only select configurations.",
            "Five-seed training stability is NOT architecture-specific HPO sensitivity.",
            "E6 is a sensitivity analysis and does not enter the main table.",
        ],
    }
    C.atomic_write_json(report, out / "ranking_summary.json")

    md = ["# E6 · HPO Sensitivity Ranking Summary", "",
          f"**Stage**: {report['stage']}  ",
          f"**Verdict**: {verdict}", "",
          "## Rankings", "",
          f"- Primary (Table 3 recipe): {' > '.join(r_primary) if r_primary else 'n/a'}",
          f"- Per-architecture best: {' > '.join(r_best) if r_best else 'n/a'}",
          f"- Family-shared best: {' > '.join(r_family) if fam_scores else 'incomplete'}", "",
          "## Ranking agreement", "",
          "| Comparison | Kendall τ-b | Top-3 overlap | Top-1 unchanged |",
          "|---|---:|---:|---:|",
          f"| primary vs per-arch best | {tau_pb:.3f} | {ov_pb['n_common']}/3 | {top1_same} |",
          f"| primary vs family-shared | {tau_pf if tau_pf is not None else 'n/a'} | "
          f"{ov_pf['n_common'] if ov_pf else 'n/a'} | "
          f"{(r_primary[0] == r_family[0]) if fam_scores else 'n/a'} |", "",
          "## Per-model gain (mean over 3 seeds, 80ep)", "",
          "| Model | Primary mean | Best mean | Gain (pp) | 3-seed SD (best) |",
          "|---|---:|---:|---:|---:|"]
    for m, d in per_model.items():
        md.append(f"| {m} | {d['primary_mean']:.2f} | {d['best_mean']:.2f} | "
                  f"{d['gain_pp']:+.2f} | {d['best_sd']:.2f} |")
    md += ["", "## Redlines", ""] + [f"- {x}" for x in report["redlines"]]
    (out / "ranking_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"判定：{verdict}")
    print(f"  τ(primary,best)={tau_pb:.3f}  top-3={ov_pb['n_common']}/3  top1_same={top1_same}")
    print(f"  τ(primary,family)={tau_pf}  完整度={len(fam_scores)}/{len(REP_MODELS)}")
    print(f"报告 → {out / 'ranking_summary.json'} / {out / 'ranking_summary.md'}")
    return report


# ---------------------------------------------------------------- 4b) Lite 模式
def lite_baseline(preds_dir=None, baseline_json=None, out_root=None):
    """取主配方 seed42 基线准确率：优先 --baseline-json，否则从 14 份 preds 读
    （用 preds 文件自带的 reproduced_test_accuracy 字段，不本机重算）。"""
    out = _out_root(out_root)
    if baseline_json:
        d = json.loads(Path(baseline_json).read_text(encoding="utf-8"))
        scores = {m: float(d[m]) for m in REP_MODELS if m in d}
        src = str(baseline_json)
    else:
        preds = C.load_preds(preds_dir)
        scores = {m: float(preds[m]["reproduced_acc"]) for m in REP_MODELS if m in preds}
        src = "preds(reproduced_test_accuracy)"
    missing = [m for m in REP_MODELS if m not in scores]
    if missing:
        raise RuntimeError(f"lite 基线缺模型 {missing}；检查 --preds-dir 或 --baseline-json")
    C.atomic_write_json({"source": src, "scores": scores, "ranking": ranks_from_scores(scores)},
                        out / "lite_baseline.json")
    return scores


def lite_grid(out_root=None):
    """生成 15 条 80ep/seed42 扰动命令；主配方基线直接复用主稿，不重跑。"""
    C.banner("E6 · Lite（15 次 80ep 扰动；基线复用主稿 seed42）")
    assert_schedule_mapping(CONFIRM_EPOCHS)
    out = _out_root(out_root)
    lines = ["# E6-lite — 5 模型 × 3 单维扰动 × 80ep × seed42 = 15 次",
             "# 基线 = 主稿 seed42 结果（preds/reproduced_test_accuracy），不重跑",
             "# schedule 映射已修：cosine_linear 臂落到 CosineAnnealingLR(T_max=80)"]
    for m in REP_MODELS:
        for p in LITE_PERTURBATIONS:
            lines.append(_command(m, p, CONFIRM_EPOCHS, LITE_SEED))
    (out / "commands_lite.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    C.atomic_write_json({
        "n_runs": len(REP_MODELS) * len(LITE_PERTURBATIONS),
        "epochs": CONFIRM_EPOCHS, "seed": LITE_SEED,
        "baseline": "main-paper seed42 (no re-run)",
        "families": FAMILY_OF, "perturbations": LITE_PERTURBATIONS,
    }, out / "lite_config.json")
    print(f"生成 {len(REP_MODELS) * len(LITE_PERTURBATIONS)} 条 lite 命令 → {out / 'commands_lite.txt'}")
    for p in LITE_PERTURBATIONS:
        print(f"  {p['name']}: lr={p['lr']} wd={p['wd']} {p['schedule']}")
    return out


def lite_summarize(preds_dir=None, baseline_json=None, out_root=None):
    """基线 + 3 扰动的 4 个排序：top-1、Kendall τ-b、top-3 集合，输出判定。"""
    C.banner("E6 · Lite Summary（基线 + 3 扰动，80ep/seed42）")
    out = _out_root(out_root)
    base = lite_baseline(preds_dir, baseline_json, out_root)
    recs = [r for r in _scan_summaries(out, epoch_filter=CONFIRM_EPOCHS)
            if int(r.get("seed", -1)) == LITE_SEED]
    by_cfg = {}
    for r in recs:
        by_cfg[(r["_model"], cfg_key(r))] = float(r["test_accuracy"])

    r_base = ranks_from_scores(base)
    per_pert = {}
    for p in LITE_PERTURBATIONS:
        k = cfg_key(p)
        scores = {m: by_cfg[(m, k)] for m in REP_MODELS if (m, k) in by_cfg}
        missing = [m for m in REP_MODELS if m not in scores]
        if missing:
            per_pert[p["name"]] = {"status": "missing", "missing_models": missing, "config": p}
            continue
        r = ranks_from_scores(scores)
        idx_base = [r_base.index(m) + 1 for m in r_base if m in r]
        idx_pert = [r.index(m) + 1 for m in r_base if m in r]
        tau = kendall_tau_b(idx_base, idx_pert)
        ov = top3_overlap(r_base, r)
        per_pert[p["name"]] = {"status": "ok", "scores": scores, "ranking": r,
                               "kendall_tau_b": tau, "top3_overlap": ov,
                               "top1_same": r_base[0] == r[0], "config": p}

    ok = [v for v in per_pert.values() if v["status"] == "ok"]
    robust = (len(ok) == len(LITE_PERTURBATIONS)
              and all(v["top1_same"] and v["top3_overlap"]["overlap"] == 1.0
                      and v["kendall_tau_b"] >= 0.8 for v in ok))
    verdict = ("ranking robust under single-dimension optimization perturbations"
               if robust else "shared-recipe conditional")
    report = {
        "stage": "lite_80ep_seed42_single_dimension_perturbation",
        "baseline_ranking": r_base, "baseline_scores": base,
        "perturbations": per_pert, "verdict": verdict,
        "n_perturbations_complete": len(ok),
        "redlines": [
            "Single seed: this tests sensitivity to optimization settings, NOT cross-seed stability.",
            "40ep screening numbers are not reportable; lite uses 80ep only.",
            "E6 lite is a sensitivity analysis and does not enter the main table.",
        ],
    }
    if not robust:
        report["followup"] = "对 τ<0.8 或 top-1 变化的扰动补跑 seed123，排除训练随机性后重判。"
    C.atomic_write_json(report, out / "lite_ranking_summary.json")

    md = ["# E6-lite · Ranking Stability under Controlled Hyperparameter Perturbation", "",
          f"**Verdict**: {verdict}", "",
          f"Baseline (main-paper seed42): {' > '.join(r_base)}", "",
          "| Perturbation | Kendall τ-b | Top-3 overlap | Top-1 unchanged |",
          "|---|---:|---:|---:|"]
    for name, v in per_pert.items():
        if v["status"] == "ok":
            md.append(f"| {name} | {v['kendall_tau_b']:.3f} | "
                      f"{v['top3_overlap']['n_common']}/3 | {v['top1_same']} |")
        else:
            md.append(f"| {name} | n/a | n/a | missing: {v['missing_models']} |")
    md += ["", "## Redlines", ""] + [f"- {x}" for x in report["redlines"]]
    (out / "lite_ranking_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"判定：{verdict}")
    for name, v in per_pert.items():
        if v["status"] == "ok":
            print(f"  {name}: τ={v['kendall_tau_b']:.3f} top3={v['top3_overlap']['n_common']}/3 "
                  f"top1_same={v['top1_same']}")
        else:
            print(f"  {name}: 缺模型 {v['missing_models']}")
    print(f"报告 → {out / 'lite_ranking_summary.json'} / {out / 'lite_ranking_summary.md'}")
    return report


# ---------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description="E6 架构特异 HPO（完整流程）")
    ap.add_argument("--grid-report", action="store_true")
    ap.add_argument("--select-top2", action="store_true")
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--run-confirm", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--lite-grid", action="store_true")
    ap.add_argument("--lite-summarize", action="store_true")
    ap.add_argument("--preds-dir", default=None,
                    help="14 份 preds_*.json 目录（lite 基线；默认自动探测）")
    ap.add_argument("--baseline-json", default=None,
                    help="直接给 {model: acc} 的基线 JSON，跳过 preds 读取（验证/手工基线用）")
    ap.add_argument("--run-one", action="store_true")
    ap.add_argument("--model", default="EfficientNetV2-S")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=1e-5)
    ap.add_argument("--schedule", default="CosineWarmRestarts")
    ap.add_argument("--epochs", type=int, default=SCREEN_EPOCHS)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-root", default=None,
                    help="结果根目录（默认 experiments/output/e6；验证脚本可指向临时目录）")
    args = ap.parse_args()
    if args.grid_report:
        grid_report(args.out_root)
    elif args.select_top2:
        select_top2(args.out_root)
    elif args.confirm:
        confirm(args.out_root, execute=False)
    elif args.run_confirm:
        confirm(args.out_root, execute=True)
    elif args.summarize:
        summarize(args.out_root)
    elif args.lite_grid:
        lite_grid(args.out_root)
    elif args.lite_summarize:
        lite_summarize(args.preds_dir, args.baseline_json, args.out_root)
    elif args.run_one:
        run_one(args.model, args.lr, args.wd, args.schedule,
                args.epochs, args.seed, args.out_root)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()

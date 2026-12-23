# -*- coding: utf-8 -*-
"""
R1-7 补充测量：在**同一进程、同一批次**内测量最终 14 个骨干的单样本推理延迟，
其中 EfficientNet-B3 此前只有平台缩放估计值（表 6 的 26.7 dagger）。

为什么必须重测全部 14 个，而不是只补一个 B3
------------------------------------------------
原 13 个延迟来自 2026-09-27 的一次独立 session（torch 2.14.0+cpu）。已经结束的
进程无法回溯；单独测一个 B3 再塞进旧表，仍是跨 session / 跨硬件混用，恰恰违背
审稿人要求的 standardisation。本脚本在一次进程内按同一代码路径测完 14 个模型，
得到一组自洽、彼此可比的数值，并把旧参考值一起输出用于量化平台漂移。

与原脚本的关系
--------------
- **不修改、也不 import** `tools_unified_measure.py`：该脚本没有 `if __name__ ==
  "__main__"` 保护，顶层就会执行整轮测量；import 它会意外触发重测并覆盖旧结果。
- 复用其完全相同的协议：统一 6650 路 MLP 头、1x3x224x224 输入、eval + no_grad、
  预热 1 次、15 次 `time.perf_counter` 计时取中位数、round 到 3 位、不设线程数。
- 只写新结果文件；**不覆盖** `model_metrics_unified.json` / `latency_reference14.json`
  或任何 .docx。
- 测量与写稿解耦：结果属于本机测算，是否写入论文由作者按项目数据规则裁定。

用法见 `R1C7_延迟补测_运行说明.md`。
"""
import argparse
import json
import logging
import os
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.chdir(str(ROOT))
logging.disable(logging.WARNING)

import torch
import timm
import torchvision

# 与 tools_unified_measure.py 相同的离线构建开关：不下载、不加载任何预训练权重。
_orig_create = timm.create_model
timm.create_model = lambda arch, *a, **k: _orig_create(arch, *a, **{**k, "pretrained": False})

import models.cnn_models as cm
import models.modern_cnns as mc
import models.lightweight_models as lw
import models.timm_models as tm  # noqa: F401  (timm.create_model patch 已覆盖)
import models.transformer_models as trm

_noload = lambda mb, we, mn: mb(weights=None)
for _m in (cm, mc, lw, trm):
    _m.safe_load_weights = _noload

from models import (EfficientNetV2SClassifier, EfficientNetB3Classifier, MaxViTClassifier,
                    MobileNetV3LargeClassifier, ConvNeXtV2TinyClassifier,
                    EfficientFormerV2SClassifier, InceptionNeXtSmallClassifier,
                    MobileViTV2SClassifier, PVTv2B2Classifier, RepViTM11Classifier,
                    SwinTransformerClassifier, ViTClassifier)

NC = 6650
CFG = {"freeze_strategy": "full", "hidden_dims": [512, 256], "dropout_rates": [0.2, 0.1],
       "activation": "gelu", "lr_scale_backbone": 1.0, "lr_scale_head": 1.0, "batch_size": 64}

# 论文表 6 的最终名单（原统一重测名单含已淘汰的 CoAtNet-Tiny，不含 EfficientNet-B3）
FINAL_ROSTER = [
    "EfficientNetV2-S", "MaxViT-T", "Swin Transformer", "PVTv2-B2",
    "EfficientFormerV2-S", "EfficientNet-B3", "ViT-B/16", "InceptionNeXt-Small",
    "ConvNeXt-V2-Tiny", "MobileNetV3-Large", "MobileViT-V2-S", "RepViT-M1.1",
    "WideResNet-50", "ResNeXt-50",
]

REFERENCE = ROOT / "output" / "results" / "latency_reference14.json"
DEFAULT_OUT = ROOT / "output" / "results" / "latency_r1c7_same_session.json"
PAPER_TORCH = "2.14.0+cpu"

tv = __import__("torchvision.models", fromlist=["x"])


def tv_model(builder, head_attr):
    m = builder(weights=None)
    new_head, _ = cm.replace_last_linear_with_mlp(
        getattr(m, head_attr), NC, hidden_dims=[512, 256],
        dropout_rates=[0.2, 0.1], activation="gelu")
    setattr(m, head_attr, new_head)
    return m


def build(name):
    proj = {
        "EfficientNetV2-S": lambda: EfficientNetV2SClassifier(NC, config=CFG),
        "EfficientNet-B3": lambda: EfficientNetB3Classifier(NC, config=CFG),
        "MaxViT-T": lambda: MaxViTClassifier(NC, config=CFG),
        "MobileNetV3-Large": lambda: MobileNetV3LargeClassifier(NC, config=CFG),
        "ConvNeXt-V2-Tiny": lambda: ConvNeXtV2TinyClassifier(NC, config=CFG),
        "EfficientFormerV2-S": lambda: EfficientFormerV2SClassifier(NC, config=CFG),
        "InceptionNeXt-Small": lambda: InceptionNeXtSmallClassifier(NC, config=CFG),
        "MobileViT-V2-S": lambda: MobileViTV2SClassifier(NC, config=CFG),
        "PVTv2-B2": lambda: PVTv2B2Classifier(NC, config=CFG),
        "RepViT-M1.1": lambda: RepViTM11Classifier(NC, config=CFG),
        "Swin Transformer": lambda: SwinTransformerClassifier(NC, config=CFG),
        "ViT-B/16": lambda: ViTClassifier(NC, config=CFG),
    }
    tv_map = {
        "ResNeXt-50": lambda: tv_model(tv.resnext50_32x4d, "fc"),
        "WideResNet-50": lambda: tv_model(tv.wide_resnet50_2, "fc"),
    }
    return proj.get(name) or tv_map.get(name)


def measure_latency(m, x, n=15, warmup=1):
    """与 tools_unified_measure.py:102 完全相同的计时口径，额外返回原始样本。"""
    with torch.no_grad():
        for _ in range(warmup):
            m(x)
        ts = []
        for _ in range(n):
            t0 = time.perf_counter()
            m(x)
            ts.append((time.perf_counter() - t0) * 1000)
    ts.sort()
    return round(ts[len(ts) // 2], 3), [round(v, 3) for v in ts]


def environment(repeat, warmup, roster):
    return {
        "purpose": "R1-7 same-session latency re-measurement of the final 14 backbones",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "project_root": str(ROOT),
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "torch": torch.__version__,
        "timm": timm.__version__,
        "torchvision": torchvision.__version__,
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "logical_cpus": os.cpu_count(),
        "torch_num_threads": torch.get_num_threads(),
        "same_process_session": True,
        "roster": roster,
        "protocol": {
            "num_classes": NC,
            "head": "MLP([512, 256], dropout [0.2, 0.1], gelu)",
            "input": "1 x 3 x 224 x 224",
            "input_seed": 42,
            "mode": "model.eval() + torch.no_grad()",
            "warmup": warmup,
            "repeat": repeat,
            "statistic": "median of `repeat` time.perf_counter() samples, rounded to 3 dp",
            "batch_size": 1,
            "threads": "PyTorch default (unchanged)",
            "weights": "random initialisation, no pretrained weights loaded",
        },
        "paper_session_torch": PAPER_TORCH,
    }


def compare(latency):
    if not REFERENCE.exists():
        return {"reference_file": str(REFERENCE), "available": False}
    ref = json.loads(REFERENCE.read_text(encoding="utf-8"))
    ratios, measured = {}, {}
    for name, val in latency.items():
        if name in ref and ref[name]:
            ratio = round(val / ref[name], 4)
            ratios[name] = ratio
            # B3's reference value is an estimate, not a measurement: exclude from drift.
            if name != "EfficientNet-B3":
                measured[name] = ratio
    vals = sorted(measured.values())
    med = round(vals[len(vals) // 2], 4) if vals else None
    return {
        "reference_file": str(REFERENCE),
        "available": True,
        "reference_latency_ms": ref,
        "new_over_reference_ratio": ratios,
        "median_ratio_measured_13": med,
        "median_ratio_note": "median over the 13 directly measured reference entries only",
        "note": ("EfficientNet-B3 in the reference file is an estimate (26.7, dagger), not a "
                 "measurement; its ratio is diagnostic only. The other 13 are the paper's "
                 "directly measured values."),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only-b3", action="store_true",
                    help="measure only EfficientNet-B3 (NOT a same-session 14-model result)")
    ap.add_argument("--repeat", type=int, default=15, help="timed forward passes per model (default 15)")
    ap.add_argument("--warmup", type=int, default=1, help="untimed warm-up passes (default 1)")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="output JSON path")
    args = ap.parse_args()
    if args.repeat < 1:
        ap.error("--repeat must be >= 1")
    if args.warmup < 0:
        ap.error("--warmup must be >= 0")

    roster = ["EfficientNet-B3"] if args.only_b3 else list(FINAL_ROSTER)
    torch.manual_seed(42)                      # only fixes the dummy input tensor
    x = torch.randn(1, 3, 224, 224)

    meta = environment(args.repeat, args.warmup, roster)
    warnings = []
    if torch.__version__ != PAPER_TORCH:
        warnings.append("torch %s differs from the paper's unified session %s; "
                        "absolute values are NOT directly interchangeable with Table 6."
                        % (torch.__version__, PAPER_TORCH))
    if args.only_b3:
        warnings.append("--only-b3 was used: this is a single-model measurement and does NOT "
                        "constitute a same-session, cross-model comparable result.")
    warnings.append("These are locally measured values. Per project data rules they must NOT be "
                    "written into the manuscript without explicit author approval.")

    print("same-session latency measurement | torch %s | threads %d | %d models | "
          "warmup %d + repeat %d" % (torch.__version__, torch.get_num_threads(),
                                     len(roster), args.warmup, args.repeat))
    print("-" * 78)
    latency, detail = {}, {}
    for i, name in enumerate(roster, 1):
        factory = build(name)
        if factory is None:
            raise RuntimeError("no builder for %s" % name)
        m = factory().eval()
        median, samples = measure_latency(m, x, n=args.repeat, warmup=args.warmup)
        latency[name] = median
        detail[name] = {"median_ms": median, "min_ms": samples[0], "max_ms": samples[-1],
                        "timings_ms": samples,
                        "params_M": round(sum(p.numel() for p in m.parameters()) / 1e6, 2)}
        print("[%2d/%2d] %-24s %9.3f ms   (min %8.3f / max %8.3f)"
              % (i, len(roster), name, median, samples[0], samples[-1]))
        del m
    print("-" * 78)

    result = {
        "meta": meta,
        "latency_ms": latency,
        "detail": detail,
        "comparison_with_reference": compare(latency),
        "warnings": warnings,
    }
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")

    comp = result["comparison_with_reference"]
    if comp.get("available"):
        print("platform drift, median ratio new/Table-6 over the 13 measured entries: %s"
              % comp["median_ratio_measured_13"])
        print("EfficientNet-B3: new %.3f ms  vs  reference 26.7 ms (estimated)"
              % latency.get("EfficientNet-B3", float("nan")))
    print("saved ->", out)
    for w in warnings:
        print("WARNING:", w)


if __name__ == "__main__":
    main()

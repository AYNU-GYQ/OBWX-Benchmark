# OBWX 实验环境与运行指南 / OBWX Experimental Environment & Run Guide

> 配套论文：*Empirical Investigation of Vision Architectures for High-Cardinality Fine-Grained Ancient Chinese Ideograph Classification on OBWX*（高基数细粒度古文字分类的视觉架构实证）。
>
> 本文档说明 OBWX 古文字分类基准的**实验环境、项目结构、以及从数据预处理到模型训练与评测的完整执行步骤与命令**，供论文复现与第三方使用；并涵盖隔离式补充验证实验包 `experiments/`（E1–E6）。  
> This document describes the **experimental environment, project structure, and the complete execution steps and commands** for the OBWX ancient-ideograph classification benchmark — from data preprocessing through model training and evaluation — plus the isolated supplementary validation experiment package `experiments/` (E1–E6).

---

## 1. 实验环境 / Experimental Environment


### 1.1 硬件 / Hardware

| 项目 / Item | 建议配置 / Recommended                      | 说明 / Notes                                                                                                                                                                                                     |
| --------- | --------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GPU       | NVIDIA GPU，支持 CUDA 11.x/12.x，显存 ≥ 16 GB | 大模型（ViT‑B/16、Swin、MaxViT、ConvNeXt 系列等）建议 ≥ 16 GB 显存；显存不足时降低 `batch_size`。Code auto-falls back to CPU if no CUDA device is present, but full 14‑model training on CPU is impractical (single model takes days). |
| CPU       | ≥ 8 核（训练主机 64 线程）                      | 用于数据预处理与（Windows 下默认的）单进程 DataLoader。                                                                                                                                                                          |
| 内存 / RAM  | ≥ 32 GB（训练主机 256 GB）                     | 6,650 类、7 万+ 图像预处理阶段峰值占用较高。                                                                                                                                                                                    |
| 磁盘 / Disk | ≥ 50 GB 可用空间                            | 原始数据 `data/obwx_raw` + 预处理产物 `data/obwx_processed` + 模型权重。                                                                                                                                                     |

**论文 Table 5 实际训练主机**：Ubuntu 22.04 LTS，Intel Xeon Silver 4314 @ 2.40 GHz（64 线程），256 GB RAM，6 × NVIDIA RTX 4090，Python 3.x + PyTorch 2.0.0 / torchvision 0.15.0，CUDA 12.4（驱动 550.100）。延迟列另在单进程 CPU 会话中测得（Python 3.11.9、torch 2.4.1+cu121、torchvision 0.19.1+cu121、timm 1.0.26、64 逻辑核、线程数固定 32）；两套软件栈不可混用。

> ⚠️ 若运行环境无 GPU，`train.py` 会退化为 CPU 模式（见 `training/train.py` 中 `device` 选择逻辑）。论文结论基于 **GPU 训练**得出，请勿用 CPU 跑完整基准。  
> If no GPU is available, `train.py` falls back to CPU. The paper's results were obtained on GPU; do **not** run the full benchmark on CPU.

### 1.2 软件依赖 / Software Dependencies

Python ≥ 3.8（PyTorch 2.x 要求）。核心依赖见 `requirements.txt`：

```text
torch>=2.0.0
torchvision>=0.15.0
timm>=0.9.12            # ImageNet 预训练骨干；iFormer 需装 GitHub main 分支
albumentations>=1.3.0
opencv-python>=4.8.0
pillow>=10.0.0
numpy>=1.24.0
pandas>=2.0.0
scipy>=1.10.0           # 配对 t 检验；E1 聚类 bootstrap；E2 pHash DCT
scikit-learn>=1.3.0
matplotlib>=3.7.0
tqdm>=4.65.0
pyyaml>=6.0
fvcore>=0.1.5           # FLOPs / MACs 审计（tools_unified_measure.py）
python-docx>=1.1.0      # Word 正稿 / 指南生成
# 可选（tools_probe_flops.py 交叉校验）：ptflops
```

> **iFormer 注意**：iFormer 是 timm GitHub `main` 分支新增（所有 PyPI 版本均无，含 1.0.29）。训练 iFormer-S 基线需 `pip install git+https://github.com/huggingface/pytorch-image-models.git`，并用 `python -c "import timm; print(timm.list_models('*iformer*'))"` 核对模型名与 `models/iformer_models.py` 一致。

### 1.3 关键环境变量 / Key Environment Variables

| 变量 / Variable            | 作用 / Purpose                                             | 默认值 / Default                                                |
| ------------------------ | -------------------------------------------------------- | ------------------------------------------------------------ |
| `HF_ENDPOINT`            | 下载 timm 预训练权重镜像（国内可达）。`https://hf-mirror.com`            | 官方 `huggingface.co`（可能不可达）                                   |
| `OBWX_FORCE_NUM_WORKERS` | 显式设置 DataLoader `num_workers`（覆盖 Windows 强制 0 的行为），如 `8` | Windows 下默认 `0`；其他平台取 `config.yaml` 的 `training.num_workers` |
| `OBWX_ALLOW_RANDOM_INIT` | 设为 `1` 时允许权重下载失败后用随机初始化继续（否则 fail‑fast 报错）               | 未设置 → 权重缺失即报错退出                                              |
| `OBPREDS_DIR` / `OBWX_PREDS_DIR` | 指定 14 份 `preds_*.json` 所在目录（E1 聚类 bootstrap 用）           | 自动探测：含 `preds_*.json` 最多的目录（服务器为 `output/models/`）     |
| `OBWX_CKPT_DIR`          | 指定 `best_*.pth` 检查点目录（E4/E5/E6 用）                       | 自动探测：含 `best_*.pth` 最多的目录                                 |
| `OBWX_PY`                | 生成的命令清单里写入的解释器                                     | `python3`（Windows 可设 `python`）                                |
| `OBWX_EXTRA_SCAN_ROOT`   | E2 可选的项目外取证扫描根                                      | 仅项目根                                                        |

> 权重下载：所有骨干网络使用 **ImageNet 预训练权重**，由 `timm` 自动下载。若 `hf.co` 不可达，请先执行 `export HF_ENDPOINT=https://hf-mirror.com`（Linux/macOS）或 `set HF_ENDPOINT=https://hf-mirror.com`（Windows）。  
> All backbones use **ImageNet‑pretrained weights** fetched by `timm`. If `hf.co` is unreachable, set `HF_ENDPOINT=https://hf-mirror.com` first.

### 1.4 数据集 / Dataset

- **OBWX**：收录甲骨文、金文、战国文字、小篆四个历史时期的古文字字形图像，**原始 74,047 张 / 6,650 个类别**（论文口径；公开存档 DOI [10.5281/zenodo.20037584](https://doi.org/10.5281/zenodo.20037584)）。
- 原始数据放置于 `data/obwx_raw/`，每个子目录对应一个类别。
- 经 `data/preprocess.py` 处理后生成 `data/obwx_processed/`，含 `train/`、`val/`、`test/` 三个划分及 `class_mapping.json`、`preprocess_stats.json`。

**当前构建统计**（`data/obwx_processed/preprocess_stats.json`，以该文件为准）：

| 项 / Item | 数量 / Count | 说明 / Notes |
| --- | --- | --- |
| 类别数 / Classes | 6,650 | `total_classes` |
| 训练图像 / Train | 118,359 | 小样本离线增强至 ≥ 15 张/类 |
| 验证图像 / Val | 9,540 | `classes_with_val = 3,447` |
| 测试图像 / Test | 12,582 写入成功（+1 失败） | 论文评测口径为 **12,583** 张（§4） |
| 全进训练的类（≤3 张）/ All-train classes | 3,203 | `classes_all_train` |
| 有测试图像的类 / Classes with test | 3,447 | `classes_with_test` |


### 1.5 训练协议（论文 §3，统一基准） / Training Protocol (paper §3, unified benchmark)

| 配置 / Setting                | 取值 / Value                                                    |
| --------------------------- | ------------------------------------------------------------- |
| 输入尺寸 / Input size           | 224 × 224                                                     |
| 预训练 / Pretraining           | ImageNet                                                      |
| Batch size                  | 64                                                            |
| Epochs                      | 80                                                            |
| 随机种子 / Seed                 | 42（全局固定）                                                      |
| 优化器 / Optimizer             | AdamW，标签平滑 `label_smoothing=0.1`                              |
| 学习率策略 / LR schedule         | CosineWarmRestarts（`T_0=10, T_mult=2`）                        |
| 微调策略 / Fine‑tuning          | 14 个统一协议基线为 **全量微调**（`freeze_strategy="full"`）                |
| 分类头 / Head                  | `hidden_dims=[512, 256]`，`dropout_rates=[0.2, 0.1]`，激活 `gelu` |
| 骨干学习率缩放 / Backbone LR scale | `lr_scale_backbone=1.0`（统一协议基线）                               |

> 注：注册表中 5 个早期模型（ResNet18、EfficientNet‑B3、DenseNet121、ViT‑B/16、Swin Transformer）保留各自调好的 `lr_scale_backbone`（0.1–0.2）；论文报告的 **14 个基线**均遵循上述统一协议。  
> Note: 5 legacy models keep their own tuned `lr_scale_backbone`; the **14 baselines** reported in the paper follow the unified protocol above.

> ⚠️ **配置漂移 / Config drift**：仓库根 `config.yaml` 保留旧默认（`lr_scale_backbone=0.1`、`hidden_dims=[512]`、`freeze_strategy="frozen"`），**与论文 Table 3 不一致**。论文配方已固化在 `experiments/config_paper_table3.yaml`（`lr_scale_backbone=1.0`、`hidden_dims=[512,256]`、`dropout=[0.2,0.1]`、`gelu`、`full`、`CosineWarmRestarts`），由 `experiments/` 显式加载；原训练命令与根 config 不动。任何 HPO / 消融必须以此文件为准，否则测的不是论文配方。  
> The root config retains legacy defaults that do **not** match paper Table 3; the authoritative recipe is frozen in `experiments/config_paper_table3.yaml`.

---


## 2. 项目结构 / Project Structure

```text
OBWX/
├── config.yaml              # 全局配置：数据路径、训练超参、增强、模型专项配置、random_seed 等
├── requirements.txt         # Python 依赖
├── README.md                # 快速上手
├── data/
│   ├── obwx_raw/           # 原始数据集（每子目录一个类别）；OBWX.zip 为原始压缩包
│   ├── obwx_processed/     # 预处理产物：train/ val/ test/ + class_mapping.json + preprocess_stats.json
│   ├── dataset.py          # OBWXDataset + get_dataloaders()（统一增强、DDP 支持、数据根防呆校验）
│   └── preprocess.py       # 数据预处理与划分（白底黑字标准化、去重、长尾增强、70/15/15 划分）
├── models/
│   ├── __init__.py         # 模型注册表（24 个可训练分类器）
│   ├── cnn_models.py / modern_cnns.py / transformer_models.py /
│   │   hybrid_models.py / lightweight_models.py / timm_models.py / iformer_models.py
├── experiments/            # ★ 隔离式补充验证实验包（E1–E6，详见 experiments/README.md）
│   ├── common.py           # 只读资产访问 / 隔离输出 / 断言守卫
│   ├── config_paper_table3.yaml  # 论文 Table 3 固化配方（隔离，非根 config）
│   ├── training_hooks.py   # CB loss / 线性头 / decoupled / 类别均匀 sampler / 独立训练驱动
│   ├── e1_cluster_bootstrap.py   # E1 字头聚类 bootstrap（统计依赖核查）
│   ├── e2_leakage_audit.py       # E2 泄漏核查（pHash/dHash + source gate）
│   ├── e3_longtail_ablation.py   # E3 长尾四臂消融
│   ├── e4_head_sensitivity.py    # E4 线性头对照
│   ├── e5_fewshot_loo.py         # E5 少样本/留一
│   ├── e6_hpo_sensitivity.py     # E6 架构特异 HPO
│   ├── isolation_guard.py  # 隔离性守卫（快照对比，原资产零改动）
│   ├── cli.py              # 统一 CLI
│   └── output/             # 全部 E1–E6 产物（运行时生成）
├── training/
│   ├── benchmark.py        # 主入口：批量训练全部/指定模型，生成排名与曲线
│   ├── train.py            # 单模型训练循环（含 DDP/DP、优化器/调度器、测试评测）
│   ├── multi_seed.py       # 【旧】多种子重复训练 + 配对 t 检验（见 §4.7，现已由 tools_multiseed.py 取代）
│   ├── analyze_best.py     # 最优模型误差结构分析（频段/混淆对，论文 §4.4，依赖本地推理）
│   └── complexity.py       # 参数量 / MACs 统计
├── utils/
│   ├── config.py           # 配置加载 + validate_processed_root()（数据根防呆校验）
│   └── seed.py             # 全局随机种子固定（Python/NumPy/Torch/CUDA/cuDNN/worker）
├── output/
│   ├── models/             # 训练权重 best_<safe_name>.pth + 逐样本预测 preds_*.json
│   ├── results/            # benchmark_summary.csv / detailed_results.json / result_<model>.json / validation_curves.png
│   │                       #   error_structure_108.json（由 preds_*.json 推导，论文表 7/8、图 7/8 素材）
│   ├── multiseed/          # tools_multiseed.py 的隔离输出：seed<N>/{models,results,logs} + multiseed_summary.{json,csv}
│   └── logs/
├── tools_multiseed.py           # ★ 多种子实验运行器（隔离式，论文 §4.7 / 表 11 / 图 11）
├── tools_multiseed_derive_*.py  # ★ 多种子结果推导（读外部结果目录 → 表 11 / 图 11 素材）
├── tools_dump_predictions.py    # ★ 导出测试集逐样本预测 preds_*.json（在训练机器上跑）
├── tools_analyze_preds_108.py   # ★ 读 preds_*.json 推导误差结构（在本机跑，不推理）
├── training/complexity.py       # 逐模型参数量 / MACs / 推理延迟 / FPS（双口径交叉校验）
├── tools_unified_measure.py     # 表 6 统一重测：14 模型 params/MACs/延迟（同一条代码路径）
├── tools_bench_throughput.py    # 训练吞吐量外推（前 N 类基准 → 全量 6,650 类工期）
├── tools_noise_robustness.py    # 噪声鲁棒性评测（高斯/椒盐/笔画侵蚀）
├── tools_noise_derive_20261011.py  # 由 noise_robustness.json 派生论文 §4.5 数字
├── tools_training_dynamics.py   # 由曲线派生训练动态/泛化落差（→ training_dynamics.json）
├── tools_family_variance_20261017.py  # §4.2 方差分解 η² + 精确置换检验（读表 5/6）
├── tools_family_analysis.py     # 架构族汇总 + 配图数据
├── tools_newresults_derive.py   # 新构建结果派生（CI / 族差距 / 相关 / 误差数）
├── tools_infer_newbuild.py      # 新数据集测试集推理导出预测
└── tools_make_fig*.py           # 配图渲染：error(7/8) / noise(10) / multiseed(11) / dynamics / newbuild(2–6,9)
└── tools_apply_*.py             # 论文落稿/分析辅助脚本（误差结构/族因果/引用核查/格式改造等）
```

---

## 3. 详细执行步骤与命令 / Detailed Execution Steps & Commands

> 所有命令均**从项目根目录 `OBWX/` 运行**（项目中 `training/*` 会自动把根目录加入 `sys.path`，但从根目录运行是既定规范）。  
> Run all commands **from the project root `OBWX/`** (the scripts auto‑resolve the root, but running from root is the prescribed convention).

### 步骤 1 · 环境准备 / Step 1 · Environment Setup

```bash
# 创建并激活虚拟环境（推荐）/ create & activate a venv (recommended)
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 安装依赖 / install dependencies
pip install -r requirements.txt

# （可选）设置权重镜像，避免 hf.co 不可达 / optional: set weight mirror
export HF_ENDPOINT=https://hf-mirror.com     # Windows: set HF_ENDPOINT=https://hf-mirror.com
```

### 步骤 2 · 数据预处理 / Step 2 · Data Preprocessing

将原始数据放入 `data/obwx_raw/`（如仅有 `OBWX.zip`，先解压）。然后运行：

```bash
python data/preprocess.py
```

**该脚本会执行 / The script will**：

1. 将图像统一标准化为「白底黑字」（全局均值或四角均值偏暗则反转一次，仅一次）。
2. 对扩展名大小写与文件**内容（md5）两级去重**，杜绝 train/val/test 跨子集泄漏。
3. 按类别划分（见 §4 规则），小样本类别离线几何增强至 ≥ 15 张。
4. 输出 `data/obwx_processed/{train,val,test}/<class>/` 与 `class_mapping.json`、`preprocess_stats.json`。

### 步骤 3 · 基准训练 / Step 3 · Benchmark Training

```bash
# 训练注册表中全部 24 个模型（已训练过的会自动跳过）/ train all 24 registered models (skips trained)
CUDA_LAUNCH_BLOCKING=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=3 python training/benchmark.py

# 仅训练指定模型 / train specific models
CUDA_LAUNCH_BLOCKING=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=3 python training/benchmark.py --models "EfficientNetV2-S" "MaxViT-T" "ConvNeXt-Tiny"

# 强制重训全部 / force retrain all
python training/benchmark.py --retrain

# 列出所有可训练模型 / list all models
python training/benchmark.py --list
```

- 启动即执行 **数据根防呆校验**（`validate_processed_root`）：核对 `data/obwx_processed` 的类别数（6,650）、测试集类别数（3,447）、测试集样本下限（≥12,000）及训练集空文件抽查；不匹配直接报错，绝不静默训在错误构建上。
- 训练完成后在 `output/results/` 生成 `benchmark_summary.csv`、`detailed_results.json`、`result_<model>.json` 与 `validation_curves.png`。

### 步骤 4 · 多种子实验 / Step 4 · Multi‑seed Experiments

> **入口脚本：`tools_multiseed.py`（不是 `training/multi_seed.py`）**。  
> 论文 §4.7 / 表 11 / 图 11 的多种子证据链由 `tools_multiseed.py` 产出；`training/multi_seed.py` 是早期版本，仍保留在仓库中但**不再作为论文数据来源**，勿混用（详见 §4.7）。  
> Entry point: **`tools_multiseed.py`** (not `training/multi_seed.py`). The multi-seed evidence in paper §4.7 / Table 11 / Fig. 11 comes from `tools_multiseed.py`.

#### 4.1 它解决什么问题 / What it does

种子 42 的 14 模型基线是**已发表结果，直接复用、不重训**。本脚本只补跑**新种子**（默认 123、2024），用来回答：

- 架构间的准确率差距，是否大于同一架构跨种子的波动（排序稳定性）？
- 各模型的跨种子离散度 `spread = max − min`（pp）有多大？

种子 42 的基线从 `output/results/model_metrics_14.json` 读取（`load_baseline42()`）；若该文件缺失，汇总里 seed42 列为空，脚本会打印提示但不会报错。

#### 4.2 隔离保证（硬约束）/ Isolation guarantees

脚本设计为**完全隔离**，绝不污染既有模型与结果：

1. 只读既有文件，**不修改** `config.yaml`、`data/`、`models/`、`output/models/`、`output/results/`。
2. 所有新产物写入独立根目录 `output/multiseed/`（默认），绝不落回原目录。
3. **路径守卫** `assert_isolated()`：输出根目录若与受保护路径冲突，直接拒绝运行。
4. **前后 md5 快照比对**：启动前/结束后对受保护文件（含 `output/models/`、`output/results/` 下全部文件）做 md5 校验，任何变动立即 `SystemExit(1)` 并列出变动清单。
5. 不调用 `benchmark.generate_report()`（它会覆盖 `benchmark_summary.csv` / `detailed_results.json`）。

> 可用 `--no-isolation-check` 关闭校验，**不建议**。

#### 4.3 完整参数表 / Full argument reference

| 参数 / Flag | 默认 / Default | 说明 / Notes |
| --- | --- | --- |
| `--seeds N [N ...]` | `123 2024` | 要补跑的种子。**seed=42 会被自动跳过**（已发表基线，重训会覆盖其语义）。 |
| `--models "A" "B"` | 全部 `BASELINE14` | 只跑指定模型，名称必须是 `training/benchmark.py:MODELS_CONFIG` 中的正式名。 |
| `--epochs N` | `config.yaml` 的 80 | 覆盖训练轮数。正式运行**不要改**（协议固定 80）。 |
| `--max-classes N` | 无 | 只取前 N 类，**仅冒烟测试用**，正式运行禁止设置。 |
| `--out-root PATH` | `output/multiseed` | 隔离输出根目录，受路径守卫保护。 |
| `--data-root PATH` | `data/obwx_processed` | 数据集根目录。旧构建会被 `validate_processed_root` 的数据根守卫拦截。 |
| `--num-workers N` | 沿用 config | 覆盖 DataLoader 的 `num_workers`。 |
| `--reseed-per-model` / `--no-reseed-per-model` | **开启** | 每个 `(模型, 种子)` 前重置全部 RNG → 结果与执行顺序无关、可独立复现。关闭则退化为「整轮只播种一次」，与 `benchmark.py` 行为一致。 |
| `--skip-existing` | 关闭 | 已有 `result_<model>.json` 则跳过该组合（断点续跑必备）。 |
| `--keep-checkpoints` / `--delete-checkpoints` | 保留 | 后者在跑完后删除该 seed 的检查点以省磁盘（结果 json 保留）。 |
| `--aggregate-only` | 关闭 | **不训练**，只把已有各 seed 结果与 seed42 基线合并统计。 |
| `--list` | 关闭 | 列出 14 个基线模型中当前可训练/不可训练的，然后退出。 |
| `--no-isolation-check` | 关闭 | 关闭前后 md5 校验（不建议）。 |

#### 4.4 常用命令 / Common commands

```bash
# 0) 先确认哪些模型可训练 / check which models are trainable
python tools_multiseed.py --list

# 1) 冒烟测试：验证隔离性与流程通畅（CPU 可跑，约几分钟）
#    1 epoch + 30 类，不改动任何原文件 / smoke test (CPU-friendly, touches nothing)
python tools_multiseed.py --seeds 123 --models "MobileNetV3-Large" --epochs 1 --max-classes 30

# 2) 正式：全部基线模型 × 2 个新种子（需 GPU 机器）
#    full run: all baseline models × 2 new seeds (requires GPU)
CUDA_VISIBLE_DEVICES=0 python tools_multiseed.py --seeds 123 2024

# 3) 断点续跑：已完成的 (seed, model) 自动跳过 / resume safely
CUDA_VISIBLE_DEVICES=0 python tools_multiseed.py --seeds 123 2024 --skip-existing

# 4) 只跑论文 14 名单（推荐，见下方 ⚠️）/ run exactly the paper's 14 models
CUDA_VISIBLE_DEVICES=0 python tools_multiseed.py --seeds 123 2024 --skip-existing \
    --models "EfficientNetV2-S" "MaxViT-T" "Swin Transformer" "PVTv2-B2" \
             "EfficientFormerV2-S" "EfficientNet-B3" "ViT-B/16" "InceptionNeXt-Small" \
             "ConvNeXt-V2-Tiny" "MobileNetV3-Large" "MobileViT-V2-S" "RepViT-M1.1" \
             "WideResNet-50" "ResNeXt-50"

# 5) 省磁盘：跑完删除检查点，只留结果 json / free disk after each arm
CUDA_VISIBLE_DEVICES=0 python tools_multiseed.py --seeds 123 2024 --delete-checkpoints

# 6) 只汇总，不训练（例如从别的机器拷回结果后）/ aggregate only, no training
python tools_multiseed.py --seeds 123 2024 --aggregate-only
```

> ⚠️ **默认名单与论文名单有 1 处差异**：脚本内 `BASELINE14` 含 **CoAtNet‑Tiny**、**不含 EfficientNet‑B3**；而论文表 5 的 14 个基线是**含 EfficientNet‑B3、不含 CoAtNet‑Tiny**（后者无 ImageNet 预训练权重，已移出）。  
> 因此**正式跑论文口径时必须用 `--models` 显式列出 14 个**（即上面命令 4），否则会多训一个 CoAtNet‑Tiny、漏掉 EfficientNet‑B3。

#### 4.5 输出结构 / Output layout

```text
output/multiseed/
├── seed123/
│   ├── run_manifest.json          # 该 seed 的元信息：model_order / reseed_per_model / num_classes / 生效配置快照
│   ├── models/best_<safe_name>.pth
│   ├── results/result_<safe_name>.json
│   └── logs/
├── seed2024/                       # 同上
├── multiseed_summary.json          # 汇总：seeds + rows（每模型 seedN / mean / std / min / max / spread_pp / n_seeds / rank_seedN）
└── multiseed_summary.csv           # 同样的表格，便于直接看
```

`spread_pp = max − min`（跨种子极差，单位百分点），`rank_seedN` 为该模型在该种子内部的排名位次——两者是论文判定「排序稳定性」的直接依据。

#### 4.6 从外部结果目录推导表 11 / 图 11 / Deriving Table 11 & Fig. 11

若结果来自另一台机器（本项目历史做法：结果目录拷到桌面 `OBWX实验结果/`），用推导脚本汇总，**只读取、不修改任何结果文件**：

```bash
# 汇总三批结果 → output/multiseed/{multiseed_summary.json, table11_rows.json}
python tools_multiseed_derive_20261014.py

# 渲染图 11（多种子稳定性）
python tools_make_fig11_multiseed.py
```

`tools_multiseed_derive_20261014.py` 顶部 `SRC` 字典写死三个来源目录（seed 42 / 123 / 2024），换新批次时改这三行即可。控制台会直接打印表 11 数值、排名稳定性统计与异常模型清单。

### 步骤 5 · 逐样本预测导出与误差结构分析（`preds_*.json`） / Step 5 · Per‑sample Prediction Dump & Error‑structure Analysis

> 论文 §4.4 的表 7（频段准确率）、表 8（Top‑10 易混淆字头对）、图 7 / 图 8（长尾误差结构）**必须依赖逐样本预测**，而训练产出的 `result_*.json` / `detailed_results.json` 只有 9 个标量与曲线字段，**不含逐类/逐样本数据**。因此这一节拆成两步：**训练机器导出 → 本机推导**。  
> Tables 7–8 and Figs. 7–8 of paper §4.4 require **per‑sample predictions**, but the training result JSONs only carry scalar/curve fields. Hence: **dump on the training machine → derive locally**.

#### 5.1 `preds_*.json` 是什么 / What these files are

由 **`tools_dump_predictions.py`** 在训练机器上对**测试集**做一次前向推理导出，**每个模型一个文件**，文件名形如 `preds_<model>.json`。

**JSON 字段 / Fields**：

| 字段 / Field | 含义 / Meaning |
| --- | --- |
| `model_name` | `MODELS_CONFIG` 中的正式模型名 |
| `num_classes` | 类别总数（6,650） |
| `n_test` | 测试集样本数（12,583） |
| `reproduced_test_accuracy` | 脚本导出时**本地复现**的测试准确率（%），用于自校验 |
| `preds` | **逐样本预测类别索引**（int 数组，长度 = `n_test`） |
| `trues` | 对应的真实类别索引 |
| `ckpt` | 所用检查点路径（溯源用） |

> ⚠️ `preds` / `trues` 存的是**类别索引 int，不是类名**。因此**必须配套携带** `data/obwx_processed/class_mapping.json`（提供 `idx_to_class`），否则无法还原为字符、也就无法做字头分析。

**文件名映射（`tools_analyze_preds_108.py` 内的 `NAME2FILE`）**：

```text
EfficientNetV2-S      -> preds_efficientnetv2-s.json
MaxViT-T              -> preds_maxvit-t.json
Swin Transformer      -> preds_swin_transformer.json
PVTv2-B2              -> preds_pvtv2-b2.json
EfficientFormerV2-S   -> preds_efficientformerv2-s.json
EfficientNet-B3       -> preds_efficientnet-b3.json
ViT-B/16              -> preds_vit-b_16.json   （注意：斜杠写成下划线 _16）
InceptionNeXt-Small   -> preds_inceptionnext-small.json
ConvNeXt-V2-Tiny      -> preds_convnext-v2-tiny.json
MobileViT-V2-S        -> preds_mobilevit-v2-s.json
MobileNetV3-Large     -> preds_mobilenetv3-large.json
RepViT-M1.1           -> preds_repvit-m1.1.json
```

> ⚠️ 该映射表**只覆盖 12 个模型**，不含 WideResNet‑50 与 ResNeXt‑50。若需要这两者的误差结构，需先在 `NAME2FILE` 中补条目（文件名由 `tools_dump_predictions.py` 按 `model_name.lower().replace("/","_").replace(" ","_")` 生成，即 `preds_wideresnet-50.json`、`preds_resnext-50.json`）。缺文件不会报错，只打印 `[skip] 缺文件 xxx` 并跳过。

**检查点文件名 → 模型名映射（`CKPT2MODEL`）**：`best_efficientnetv2_s.pth → EfficientNetV2-S`、`best_vit_b_16.pth → ViT-B/16`、`best_repvit_m1_1.pth → RepViT-M1.1` 等；也支持最长前缀匹配，因此 `best_efficientnetv2_s_xxx.pth` 这类变体也能识别。无法映射的文件打印 `[dump] 跳过` 后跳过。

#### 5.2 在训练机器上导出 / Dump on the training machine

**前置条件**：已完成步骤 3 训练，`output/models/`（或结果目录）下有 `best_*.pth`；且**从项目根目录运行**（`config.yaml` 由 `utils/config.py` 自动查找）。

```bash
# 单模型导出 / single model
HF_ENDPOINT=https://hf-mirror.com python tools_dump_predictions.py \
    --model "EfficientNetV2-S" \
    --ckpt  "C:/Users/geyan/Desktop/OBWX实验结果/10.8结果/best_efficientnetv2_s.pth" \
    --out-dir "C:/Users/geyan/Desktop/OBWX_predictions"

# 批量：自动扫描目录里所有 *.pth / batch: scan a directory of checkpoints
HF_ENDPOINT=https://hf-mirror.com python tools_dump_predictions.py \
    --ckpt-dir "C:/Users/geyan/Desktop/OBWX实验结果/10.1结果/models" \
    --out-dir "C:/Users/geyan/Desktop/OBWX_predictions"

# 批量但只跑指定几个模型 / batch, restricted to named models
HF_ENDPOINT=https://hf-mirror.com python tools_dump_predictions.py \
    --ckpt-dir "<ckpt 目录>" --out-dir "<输出目录>" \
    --only "EfficientNetV2-S" "MaxViT-T" "Swin Transformer"
```

**可用参数 / Arguments**：

| 参数 / Flag | 默认 / Default | 说明 / Notes |
| --- | --- | --- |
| `--model` | — | 配合 `--ckpt` 使用；当文件名无法解析时**必须显式给出** |
| `--ckpt` | — | 单个检查点路径（与 `--ckpt-dir` 二选一，必填其一） |
| `--ckpt-dir` | — | 批量模式，扫描该目录下所有 `*.pth` |
| `--out-dir` | **必填** | 输出目录 |
| `--batch-size` | 64 | 推理批大小 |
| `--num-workers` | 8 | DataLoader 线程数（Linux 训练机上可加大） |
| `--only` | 无 | 批量模式下只跑这些模型名 |

**运行时的输出示例 / Sample output**：

```text
[dump] 划分指纹（用于核对两边测试集是否一致）
[dump] processed_root      : F:\project\OBWX\data\obwx_processed
[dump] test 目录文件数     : 12583
[dump] test 文件清单 md5   : 796c6f8de6455526f27a170be5a756c0
[dump] EfficientNetV2-S: N=12583  本地复现准确率=74.51%  用时 210s
[dump] 已写出 -> C:/Users/geyan/Desktop/OBWX_predictions/preds_efficientnetv2-s.json
[dump] 全部完成，共 14 个模型 -> C:/Users/geyan/Desktop/OBWX_predictions
```

除各模型 JSON 外，还会写出 **`SPLIT.txt`（划分指纹）**：`processed_root` 绝对路径、test 目录文件数、test 文件清单 md5、`class_mapping` 的键列表；若 `class_mapping.json` 中有 `total_train` / `total_val` / `total_test` 字段，也一并记入。

> ✅ **务必核对**：`SPLIT.txt` 里的 test 文件清单 md5 应与本机构建一致（历史值为 `796c6f8de6455526f27a170be5a756c0`，已写死在 `tools_analyze_preds_108.py` 的 `split_fingerprint` 字段中）。若不一致说明两边测试集不是同一份划分，推导结果不可用于论文。

#### 5.3 拷回本机并推导 / Copy back and derive

把整个输出目录（含 `preds_*.json` 与 `SPLIT.txt`）拷到本机的指定目录，例如：

```text
C:/Users/geyan/Desktop/OBWX实验结果/10.8分析结果/
├── preds_efficientnetv2-s.json
├── preds_maxvit-t.json
├── ... （共 12 个）
└── SPLIT.txt
```

然后在**本机、项目根目录**运行（无需 GPU，纯文本推导）：

```bash
python tools_analyze_preds_108.py
```

- 无命令行参数，输入目录写死在脚本顶部 `PRED_DIR`（按批次改名，如 `10.8分析结果`）。换新批次时改这一行即可。
- 数据源三处：① `preds_*.json`（preds / trues）；② `data/obwx_processed/class_mapping.json`（idx → 类名）；③ `data/obwx_processed/train/`（统计每类训练样本数，用于频段划分）。
- **不做任何本地推理**，因此本机 CPU 性能不影响结果；也**不得**把本机测算的任何性能数字写进论文。

**控制台依次输出 / Console output, in order**：

1. **类别与字头结构**：总类别数、唯一字头数、含多个类的字头数、每类训练样本数 min/中位/max。
2. **复现准确率自校验**：逐模型对比文件内 `reproduced_test_accuracy` 与重算值，并给出误差数——两者必须一致。
3. **频段阈值候选**：按每类训练样本数划分的候选阈值表。
4. **主方案（head ≥ 51 / mid 16–50 / tail ≤ 15）**：每段的类别数、测试样本数、样本份额、准确率、误差数、误差份额、误差密度 → **表 7 素材**。
5. **Top‑10 混淆对（字头级别）**：真值字头 → 预测字头、误差数、该字头测试样本数、字头内误差率 → **表 8 素材**。
6. **同字头误差数**及占比。
7. **跨模型误差结构**：12 个模型各自的准确率、误差数、三段准确率、同字头误差占比、Top‑10 份额。
8. **tail 段召回 < 50% 的类数**、无测试样本的类别数。

**产物 / Artifact**：`output/results/error_structure_108.json`（含 `meta` / `structure` / `bands` / `top_confusions` / `per_model` 等全部中间量）。

#### 5.4 与 `training/analyze_best.py` 的关系 / Relation to `analyze_best.py`

- `training/analyze_best.py` 是**早期实现**，需在**本机做推理**才能出误差结构，受本机硬件（GT 730，无法训练/推理缓慢）限制。
- `preds_*.json` 路线把推理放到训练机器，**本机只做纯文本推导**，既快又不引入本机测算偏差。
- **论文数据来源以 `preds_*.json` 路线为准**；`analyze_best.py` 保留供交叉核对：

```bash
python training/analyze_best.py                          # 默认 EfficientNetV2-S
python training/analyze_best.py --model "MaxViT-T" --no-figures
```

### 步骤 6 · 噪声鲁棒性分析（14 个骨干）/ Step 6 · Noise‑robustness Analysis (14 backbones)

```bash
# ── 在「训练机器」上运行（GPU，全量 14 模型；产物即论文 §4.6 数字来源）──
python tools_noise_robustness.py --device cuda            # 14 模型 × 10 条件全量评测
# 产物写入 output/results/noise_robustness.json（含 meta.models / families / family_groups）

# ── 本机快速校验（CPU，小样本；仅验证流程，数字不进论文）──
python tools_noise_robustness.py --limit 256 --device cpu

# 由 noise_robustness.json 派生论文 §4.6 全部数字（14 模型 + 5 族聚合）
#   → output/results/noise_structure_108.json
#   数据源优先级：output/results/noise_robustness.json（runner 产出）> 桌面旧 3 骨干结果
python tools_noise_derive_20261011.py

# 渲染图 10（14 模型：退化热力图 + 保留率柱状 + 族平均曲线，600 dpi）
python tools_make_fig10_noise.py
```

`tools_noise_robustness.py` 对**全部 14 个基线骨干**（`seed42` 目录下头层 `out_features==6650`
的检查点，按论文基准排名降序）施加**高斯 / 椒盐 / 笔画侵蚀**三类受控扰动
（`sigma∈{15,30,50}` / `p∈{0.03,0.07,0.12}` / `k∈{2,3,5}`），量化准确率退化；同一 `(noise, level)`
下所有模型共享同一随机种子以保证噪声图案可比。评测在 `data/obwx_processed/test` 上进行。
**测试样本列表只构建一次**（按 `--limit` 做一次分层抽样），因此全量运行不再重复遍历目录。

| 参数 / Flag | 默认 / Default | 说明 / Notes |
| --- | --- | --- |
| `--limit N` | 无（全量 12,583） | 只分层抽样前 N 张测试样本，用于快速校验 |
| `--device {cpu,cuda}` | `cpu` | 训练机器用 `cuda` 大幅加速；本机校验用 `cpu` |
| `--out PATH` | `output/results/noise_robustness.json` | 结果输出路径 |

**14 个模型（按主种子干净准确率降序）**：EfficientNetV2‑S、MaxViT‑T、Swin Transformer、
PVTv2‑B2、EfficientFormerV2‑S、EfficientNet‑B3、ViT‑B/16、InceptionNeXt‑Small、
ConvNeXt‑V2‑Tiny、MobileNetV3‑Large、MobileViT‑V2‑S、RepViT‑M1.1、WideResNet‑50、ResNeXt‑50。
五大架构族：Pure Transformer / Modern CNN / Hybrid CNN‑Transformer / Lightweight CNN / Classical CNN。

> 🔧 **检查点头键兼容**：WideResNet‑50 与 ResNeXt‑50 的检查点保存自旧版分类头
> （键为 `backbone.fc.mlp.*`），当前类定义已改为 `backbone.fc.mlp_head.mlp.*`。
> runner 已内置自动重映射（加载失败时按前缀替换后重载），训练机器上无需任何额外处理。

**产物 / Artifacts**：`output/results/noise_robustness.json`（原始逐条件准确率）→
`tools_noise_derive_20261011.py` 派生出 `output/results/noise_structure_108.json`
（每模型退化量/保留率、侵蚀崩溃点、5 族聚合、每条件最优/最差）→ `tools_make_fig10_noise.py`
渲染 `output/figures/noise108/Fig10_noise_degradation.png`（三面板）。

> ⚠️ **论文数据来源红线**：本机 CPU 测得的准确率**不得进论文**（见 §0 数据口径）。
> 14 模型的正式噪声数字必须由**训练机器** `--device cuda` 全量产出，拷贝到
> `output/results/noise_robustness.json` 后由 derive/figure 读取。本机 `--limit` 仅用于
> 验证流程与配图代码，其数值是抽样且 CPU 测得，仅供调试。
> （旧版桌面 `噪声分析10.8` 仅含 3 骨干，已不再是 §4.6 数据源。）

---

### 步骤 7 · 模型复杂度、参数量与推理延迟 / Step 7 · Complexity, Params & Latency

论文表 6（参数量 / MACs / 延迟）的数据来源分两类：**参数量与 MACs 来自统一重测脚本**（`tools_unified_measure.py`）；
**14 个延迟值全部由训练机在同一专属 CPU session 中直接实测**（`output/results/latency_r1c7_train_machine.json`，
`batch_size=1 / warmup=1 / repeat=15 / median of 15`、随机初始化权重、6,650 类头、无估计值），
协议与训练栈不同（Python 3.11.9 / torch 2.4.1+cu121 / timm 1.0.26 / 64 逻辑核 / 32 线程），两套数字不可混用。

```bash
# A) 统一重测：14 个模型走同一条代码路径（fvcore FlopCountAnalysis + 注意力补算），
#    不使用任何旧表数值 → output/results/model_metrics_unified.json
python tools_unified_measure.py

# B) 逐模型复杂度（参数量 / FLOPs(MACs) / 推理延迟 / FPS），双口径交叉校验
python training/complexity.py                              # 全部已注册模型
python training/complexity.py --models ResNet18 "Swin Transformer"
python training/complexity.py --iterations 200 --device cuda   # GPU 上重复 200 次取平均延迟

# C) 训练吞吐量外推（前 N 类基准 → 全量 6,650 类工期外推）
python tools_bench_throughput.py --loader-only             # 只测 DataLoader 吞吐
python tools_bench_throughput.py --classes 665             # 只用前 665 类（≈10%）做外推基准
python tools_bench_throughput.py                           # 模型步吞吐 + 全量工期外推
```

| 脚本 / Script | 关键参数 / Key args | 产出 / Output |
| --- | --- | --- |
| `tools_unified_measure.py` | 无（路径写死项目根） | `output/results/model_metrics_unified.json` |
| `training/complexity.py` | `--models`、`--device`、`--input-size`(224)、`--iterations`(100)、`--warmup`(20)、`--out-dir`、`--seed`(42) | `output/results/complexity/{complexity.csv, complexity.json, complexity.md}` |
| `tools_bench_throughput.py` | `--classes`(665)、`--batch-size`(64)、`--image-size`(224)、`--loader-batches`(20)、`--model-steps`(6)、`--loader-only`、`--model-only` | 控制台外推工期（单 epoch / 80 epoch 耗时） |

> ⚠️ **数据红线**：`training/complexity.py` 与 `tools_bench_throughput.py` 在本机测得的延迟 / 吞吐
> **不得写入论文**。`tools_unified_measure.py` 的参数量 / MACs 可作为论文表 6 的 params/MACs 来源（不受延迟红线限制）。
> 论文的 14 个延迟值以 `output/results/latency_r1c7_train_machine.json` 为准（训练机同 session 实测、无估计值），旧版 `26.7†` 估算口径已作废。

---

### 步骤 8 · 训练动态与泛化分析 / Step 8 · Training Dynamics & Generalisation

```bash
# 由 80 轮 train/val 曲线派生：最终训练/最佳验证准确率、泛化落差、收敛速度、落差-测试相关性
python tools_training_dynamics.py        # → output/results/training_dynamics.json

# 渲染 §4.3 替代图：泛化落差排序条 / 验证准确率收敛曲线
python tools_make_figs_dynamics.py       # → output/figures/dynamics/{Fig7_gen_gap.png, Fig8_learning_curves.png}
```

- `tools_training_dynamics.py` 读取 `桌面/OBWX实验结果/10.1结果/result_*.json`
  （EfficientNetV2‑S 用 `10.8结果` 覆盖），纯文件推导，无 CLI 参数。
- `tools_make_figs_dynamics.py` 读取 `training_dynamics.json` + 原始曲线 json，渲染 600 dpi 配图。
- 两者均为**二次分析**，不引入本机测算，可作为 §4.3「训练动态与泛化」的素材。

---

### 步骤 9 · 架构族解释力分析（方差分解 + 置换检验） / Step 9 · Family Explainability

> §4.1 的「设计世代决定结果」是相关性而非因果，本节用**事后二次分析**
> （仅基于已发表的表 5 测试准确率与表 6 参数量，不产生新实验数据）补足统计证据。

```bash
# A) 方差分解 η² + 精确枚举置换检验（C(10,4)×C(6,3)=4200 种分组）+ 单成员敏感性
python tools_family_variance_20261017.py     # 控制台打印 η² / F / p / 族均值 / 敏感性

# B) 按族汇总 14 模型结果，生成配图数据 JSON
python tools_family_analysis.py              # 控制台打印族均值/极差，产出族级数据

# C) 落稿文本一致性校验（旧表述残留应为 0、新表述到位、引用顺序）
python tools_verify_family_20261017.py

# D) 把 §4.2 的因果降级 / 方差分解 / 置换检验段落写入 EN/ZH 正稿
python tools_apply_family_causal_20261017.py
```

- `tools_family_variance_20261017.py` 的表 5 数字**硬编码**在脚本顶部 `T5`（与论文表 5 同步维护）；
  换结果时改该常量即可。
- `tools_apply_family_causal_20261017.py` 为 docx 落稿脚本（自动备份、支持 `--dry-run` 校验锚点）。

---

### 步骤 10 · 新构建结果派生与重评估 / Step 10 · New‑build Result Derivation

> 「新构建」指 10.1/10.8 那批结果的再派生（Wilson 95% CI、族间差距、Pearson 相关、误差数），
> 以及在新数据集测试集上重跑推理以重算误差结构。

```bash
# A) 由 10.1 结果派生论文统计量（去 CoAtNet-Tiny、加 EfficientNet-B3；N=12,583 反推校验）
python tools_newresults_derive.py           # → output/results/newbuild_seed42_derived.json

# B) 在新数据集测试集上跑指定模型推理，保存预测（供误差结构/频段/混淆对重算）
python tools_infer_newbuild.py --model EfficientNetV2-S \
    --ckpt "C:/Users/geyan/Desktop/OBWX实验结果/10.1结果/models/best_efficientnetv2_s.pth" \
    --out output/results/newbuild_preds_efficientnetv2_s.json
#    可选：--split test/val/train  --train-aug（用训练增强排查评测端差异）--limit N（快速核对）

# C) 重绘论文图 2/3/4/5/6/9（600 dpi，Okabe-Ito 配色）
python tools_make_figs_newbuild.py          # → output/figures/newbuild/Fig{2,3,4,5,6,9}*.png
```

| 脚本 / Script | 关键参数 / Key args | 数据源 / Source | 产物 / Output |
| --- | --- | --- | --- |
| `tools_newresults_derive.py` | 无（路径写死 `桌面/OBWX实验结果/10.1结果`，EffNetV2‑S 用 `10.8结果` 覆盖） | `result_*.json` × 14 | `output/results/newbuild_seed42_derived.json` |
| `tools_infer_newbuild.py` | `--model`、`--ckpt`、`--out`、`--batch-size`(64)、`--num-workers`(8)、`--split`(test)、`--train-aug`、`--limit`(0) | 检查点 + `obwx_processed` | `output/results/newbuild_preds_<model>.json` |
| `tools_make_figs_newbuild.py` | 无（路径写死） | `analysis_newbuild_seed42.json` + `10.1结果/result_*.json` | `output/figures/newbuild/*.png` |

---

### 步骤 11 · 误差结构配图与落稿 / Step 11 · Error‑structure Figures & Apply

```bash
# A) 由 error_structure_108.json 渲染图 7（频段分解）/ 图 8（Top-10 混淆对），600 dpi
python tools_make_figs_error.py            # → output/figures/error/{Fig7_band_decomposition.png, Fig8_top_confusions.png}

# B) 把误差结构数字（表 7/8、图 7/8 素材）写入 EN/ZH 正稿（自动备份）
python tools_apply_108.py --dry-run        # 只校验锚点命中数，不落盘
python tools_apply_108.py                  # 渲染 + 插入 EN/ZH 正稿 §4.4
```

- `tools_make_figs_error.py` 输入 `output/results/error_structure_108.json`
  （由步骤 5 的 `tools_analyze_preds_108.py` 产出）。
- `tools_apply_108.py` 参数：`--dry-run`、`--en <path>`、`--zh <path>`（默认正稿）。

---

### 步骤 12 · 配图脚本索引（全） / Step 12 · Figure‑script Index

| 图 / Fig | 渲染脚本 / Script | 数据源 / Source | 产物 / Output |
| --- | --- | --- | --- |
| 图 7 · 频段分解 | `tools_make_figs_error.py` | `error_structure_108.json` | `output/figures/error/Fig7_band_decomposition.png` |
| 图 8 · Top‑10 混淆 | `tools_make_figs_error.py` | `error_structure_108.json` | `output/figures/error/Fig8_top_confusions.png` |
| 图 10 · 噪声退化 | `tools_make_fig10_noise.py` | `noise_structure_108.json` | `output/figures/noise108/Fig10_noise_degradation.png` |
| 图 11 · 三种子复现 | `tools_make_fig11_multiseed.py` | `output/multiseed/multiseed_summary.json` | `output/figures/Fig11_multiseed.png` |
| 训练动态 | `tools_make_figs_dynamics.py` | `training_dynamics.json` + `result_*.json` | `output/figures/dynamics/*.png` |
| 新构建图 2–6/9 | `tools_make_figs_newbuild.py` | `analysis_newbuild_seed42.json` + `result_*.json` | `output/figures/newbuild/*.png` |

> 所有配图统一 **600 dpi、Okabe‑Ito 色盲安全配色**；`tools_make_fig11_multiseed.py` 额外支持
> `--check`（仅校验数据就绪）、`--fig`（仅渲染不写 docx）、`--en` / `--zh`（指定目标 docx）。

### 步骤 13 · 结果输出位置 / Step 13 · Output Locations

| 产物 / Artifact                | 路径 / Path                                                                     |
| ---------------------------- | ------------------------------------------------------------------------------- |
| 训练权重 / Weights               | `output/models/best_<safe_name>.pth`                                            |
| 汇总排名 / Summary               | `output/results/benchmark_summary.csv`                                          |
| 详细结果 / Detailed              | `output/results/detailed_results.json`、`output/results/result_<model>.json`     |
| 验证曲线 / Curves                | `output/results/validation_curves.png`                                          |
| 逐样本预测 / Per-sample preds    | 由 `tools_dump_predictions.py` 导出到 `--out-dir`（本机默认读 `桌面/OBWX实验结果/10.8分析结果/`） |
| 误差结构 / Error structure       | `output/results/error_structure_108.json`（表 7 / 表 8、图 7 / 图 8 素材）              |
| 多种子明细 / Multi-seed raw       | `output/multiseed/seed<N>/{models,results,logs}` + `seed<N>/run_manifest.json` |
| 多种子汇总 / Multi-seed summary   | `output/multiseed/multiseed_summary.{json,csv}`、`output/multiseed/table11_rows.json` |
| 噪声鲁棒性 / Noise robustness    | `tools_noise_robustness.py` 的输出目录（见脚本内配置）                                     |
| 数据映射 / Mapping               | `data/obwx_processed/class_mapping.json`                                        |
| 预处理统计 / Preprocess stats     | `data/obwx_processed/preprocess_stats.json`                                     |
| 补充验证实验 / Supplementary validation experiments | `experiments/output/{e1..e6}/`                                                  |

---

### 步骤 14 · 补充验证实验包（E1–E6）/ Step 14 · Supplementary Validation Experiment Package (E1–E6)

> `experiments/` 是六项补充验证实验的实现，**只写 `experiments/output/`、不碰原代码 / 原命令 / 原数据**。完整契约与命令见 `experiments/README.md`（本节为速查）。  
> Isolation contract: only `experiments/output/` is written; original code, commands, data and results are never modified.

**隔离契约 / Isolation contract**：

| 约束 / Constraint | 实现 / Implementation |
| --- | --- |
| 不改原代码 | CB loss / 线性头 / decoupled / logit adjustment 全部通过显式参数注入（`training_hooks.py`），训练循环为本包独立实现 |
| 不改原命令 | 原 `training/benchmark.py`、`tools_multiseed.py` 与根 `config.yaml` 完全不动；论文配方另存 `config_paper_table3.yaml` |
| 不改原数据 | preds / class_mapping / 图像 / checkpoint 全部只读 open；E5 只生成路径映射表 |
| 输出隔离 | 一切产物写入 `experiments/output/{e1..e6,_isolation}/` |
| 隔离可证 | `python -m experiments.isolation_guard --verify` 对比基线快照，列出任何新增/删除/改动 |

**前置：建立隔离基线（一次性）/ Prerequisite: isolation baseline (once)**

```bash
python -m experiments.isolation_guard --snapshot      # 写基线快照
python -m experiments.isolation_guard --verify        # 应输出 PASS 零改动
```

**验证目标 → 实验 → 命令对照 / Validation objective → experiment → command**

| 验证目标 | 实验 | 本机可跑 | GPU 作者机命令 |
| --- | --- | --- | --- |
| 统计依赖 | E1 字头聚类 bootstrap | ✅ 已跑 B=2000 | （无需 GPU）`python -m experiments.e1_cluster_bootstrap --B 2000 --seed 42` |
| 数据泄漏 | E2 pHash/dHash 核查 | ✅ 抽样+全量 | （无需 GPU）`python -m experiments.e2_leakage_audit` |
| 分类头 | E4 线性头对照 | ✅ pilot 已跑 | `python -m experiments.e4_head_sensitivity --model EfficientNetV2-S --epochs 80 --seed 42` |
| 稀有类 | E5 少样本/留一 | ✅ split 已构建 | `python -m experiments.e5_fewshot_loo --full-pipeline --model EfficientNetV2-S --epochs 80 --seed 42` |
| 长尾消融 | E3 四臂消融 | dry-run | `python -m experiments.e3_longtail_ablation --arm A2 --model EfficientNetV2-S --epochs 40` |
| 架构 HPO | E6 HPO 敏感性 | 全流程已实现 | `python -m experiments.e6_hpo_sensitivity --grid-report`（CPU）；GPU 顺序见下 |

**E6 分阶段执行 / E6 staged execution**

```bash
python -m experiments.e6_hpo_sensitivity --grid-report          # CPU：60 条 40ep screening 命令
bash experiments/output/e6/commands_screening.txt              # GPU：40ep 短跑（只用于选配置）
python -m experiments.e6_hpo_sensitivity --select-top2         # → selected_configs.json
python -m experiments.e6_hpo_sensitivity --confirm             # 生成 45 条 3seed×80ep confirmation
bash experiments/output/e6/commands_confirmation.txt          # GPU：全跑
python -m experiments.e6_hpo_sensitivity --summarize           # ranking_summary.json/.md
# E6-lite（建议先做，15 次单维扰动，复用主稿 seed42 preds）：
python -m experiments.e6_hpo_sensitivity --lite-grid
bash experiments/output/e6/commands_lite.txt
python -m experiments.e6_hpo_sensitivity --lite-summarize --preds-dir /path/to/preds
```

**路径自动探测 / Asset auto-detection**：代码不含盘符 / 反斜杠 / 桌面绝对路径，全部相对项目根。14 份 preds 与 checkpoint 按「目录里含目标文件数量」自动探测，通常都命中 `output/models/`。仅当资产不在标准位置时设 `OBPREDS_DIR`、`OBWX_CKPT_DIR`、`OBWX_PY`、`OBWX_EXTRA_SCAN_ROOT`（见 §1.3）。注意 `result_*.json` 在 `output/results/`，`preds_*.json` 在 `output/models/`，勿混用。

> ⚠️ **红线**：所有新数字必须来自作者训练机运行结果文件；本包 CPU 实测（E1 统计量、E2 命中数、E4 pilot、E5 split 计数）是方法学验证与资产盘点，**不得直接写进论文表格**。40ep 数字禁入论文；五种子稳定性不得替代 HPO 敏感性；E 实验数字进独立 sensitivity 表，不进主表。

---

## 4. 重要规则与注意事项 / Important Rules & Notes

### 4.1 随机种子与确定性 / Random Seed & Determinism

- 全局种子 `random_seed: 42`（`config.yaml`），由 `utils/seed.py:set_seed()` 统一固定 Python / NumPy / Torch / CUDA / cuDNN。
- `torch.backends.cudnn.deterministic=True`、`benchmark=False`，并启用 `use_deterministic_algorithms`（可行时）。
- DataLoader worker 由 `worker_init_fn` 按 `base_seed(42)+worker_id` 独立播种。
- 论文多种子实验通过 `set_seed(seed)` 在每轮前重置，确保可复现。

### 4.2 数据划分阈值（务必与论文一致） / Data‑split Threshold (must match the paper)

- **原始样本数 ≤ 3 张的类别：全部归入训练集**（代码 `preprocess.py` 中为 `original_count <= 3`，含 3 张）。
- 原始样本数 ≥ 4 张的类别：按 **70 / 15 / 15** 随机划分 train/val/test；小样本训练集离线增强至 ≥ 15 张；val/test 仅用原始图、不做增强。
- 论文表述为「at most three / 至多 3 张」，不可写为「不足 3 张 / fewer than three」。

### 4.3 数据增强 / Data Augmentation

- **在线增强（仅训练集）**：Resize 224×224 → 随机旋转 ±5°（`p=0.3`，白色填充避免黑边）→ 亮度/对比度抖动 ±10%（`p=0.3`）→ **无水平翻转**（古文字具方向性）→ ImageNet 归一化。
- **离线增强（preprocess 阶段，仅用于补齐小样本类别）**：`LongestMaxSize(256)→Pad(256, 白)→RandomCrop(224)` + `Affine(scale 0.98–1.02, translate 1%, rotate ±1°, shear ±0.5°, p=1.0)`，无翻转、无归一化。
- 验证/测试：**仅 Resize + ImageNet 归一化**，无任何增强。

### 4.4 Windows 与 num_workers / Windows & num_workers

- Windows 下 `num_workers` 强制为 `0`（规避多进程 spawn 兼容问题）；可用 `OBWX_FORCE_NUM_WORKERS=N` 显式覆盖以加速数据加载（GPU 机器上常是瓶颈）。
- 若未开启该变量，则增广随机采样在种子间真实变化，§4.7「增广的随机采样」表述成立。

### 4.5 防呆与失败快速退出 / Fail‑fast Guards

- `validate_processed_root()`：数据根类别数/测试集类别数/样本下限/空文件任一不符即抛错。
- 权重下载失败默认 fail‑fast；需随机初始化兜底时设 `OBWX_ALLOW_RANDOM_INIT=1`（前几 epoch 个位数准确率 = 随机初始化征兆）。
- 单图损坏时在 `OBWXDataset.__getitem__` 中自动跳到下一张，不中断训练。

### 4.6 模型注册表 / Model Registry

- `models/__init__.py` 注册 **24 个**可训练分类器；`training/benchmark.py:MODELS_CONFIG` 给出各自的 `freeze_strategy`、分类头、优化器与调度器。
- 论文主实验报告 **14 个基线**（EffNetV2‑S、MaxViT‑T、Swin、PVTv2‑B2、EffFormerV2‑S、EfficientNet‑B3、ViT‑B/16、InceptionNeXt、ConvNeXt‑V2、MobileNetV3‑L、MobileViT‑V2、RepViT、WideResNet‑50、ResNeXt‑50）。
- 注：CMT 从未被 timm 收录，已用 PVTv2‑B2 替代；iFormer 仅 timm `main` 分支提供；CoAtNet‑Tiny 无预训练权重已被移出 14 名单。

### 4.7 多种子用哪个脚本 / Which multi‑seed script to use

仓库里有两个都能跑多种子的脚本，**用途不同，别混用**：

| 脚本 / Script | 状态 / Status | 说明 / Notes |
| --- | --- | --- |
| **`tools_multiseed.py`** | ✅ **当前口径，论文数据来源** | 隔离式运行器：产物写入 `output/multiseed/`，前后 md5 校验保证不污染原模型与结果；默认 `--reseed-per-model`（每个模型独立播种，结果与执行顺序无关）；seed 42 复用不重训；支持 `--aggregate-only` 只汇总。 |
| `training/multi_seed.py` | ⚠️ 早期版本，保留但不再作为论文数据来源 | 直接写 `output/` 下的常规路径，无隔离守卫与 md5 校验；默认只跑 4 个核心模型 × {42,123,2024}；会重训 seed 42。 |

**准则**：复现论文 §4.7 / 表 11 / 图 11 一律用 `tools_multiseed.py`。`training/multi_seed.py` 仅在需要与历史结果做对照时才用，且用前先确认它不会覆盖 `output/models/` 下的既有检查点。

### 4.8 本机环境的两个坑 / Two local‑environment gotchas

1. **OpenMP 运行时冲突**：在 Anaconda 环境下运行任何 `import torch` 的脚本，可能出现
   `OMP: Error #15: Initializing libiomp5md.dll, but found libiomp5md.dll already initialized.` 并静默退出。
   绕法（仅本机调试用，**不要在训练机上设置**）：

   ```bash
   KMP_DUPLICATE_LIB_OK=TRUE python tools_dump_predictions.py --help
   ```

2. **托管 Python 缺依赖**：`C:\Users\geyan\.workbuddy\binaries\python\...\python.exe` 未装 `pandas` 等包，
   会在 `import training.benchmark` 处报 `ModuleNotFoundError`。跑训练/分析脚本请用项目实际使用的环境
   （本机为 Anaconda）：`D:/Program Files/anaconda3/python.exe`。

### 4.9 数据红线与口径 / Data red lines & conventions

- **所有进论文的数字必须来自作者训练机结果文件（或由其推导）**；本机 CPU 测得的准确率 / 延迟 / 吞吐量一律不得写入论文。论文表 6 的 14 个延迟值全部由训练机在同一专属 CPU session 实测（`output/results/latency_r1c7_train_machine.json`），无估计值；旧版 `26.7†` 估算口径已作废。
- ANOVA / Wilson 区间 / McNemar–Holm / 噪声 / 频段 / 复杂度–延迟分析全部基于 seed-42，不得随五种子重算。
- `noise_robustness.json` 的 E-B3 σ15/30/50 全为 0.02%（pipeline 异常），表格数字不改，但不得据此下架构结论。
- 数据集口径：论文 74,047 张 / 6,650 类；评测 test 12,583 张（§4）；预处理构建实际写入 12,582 张 + 1 失败，见 §1.4。
- 补充验证实验（E1–E6）以 `experiments/config_paper_table3.yaml` 为论文配方（见 §1.5 配置漂移），40ep 数字仅用于筛选，禁入论文。

---


## 5. 一键复现建议流程 / Suggested One‑shot Reproduction Flow

```bash
# 0) 环境 / environment
pip install -r requirements.txt
export HF_ENDPOINT=https://hf-mirror.com

# 1) 解压原始数据（如仅有 zip）/ unpack raw data if only zip present
#    unzip data/OBWX.zip -d data/obwx_raw   (确保 data/obwx_raw/<class>/ 结构)

# 2) 预处理 / preprocess
python data/preprocess.py

# 3) 基准训练（14 基线，可分批用 --models 指定）/ benchmark (14 baselines; use --models to batch)
python training/benchmark.py --models "EfficientNetV2-S" "MaxViT-T" "Swin Transformer" \
    "PVTv2-B2" "EfficientFormerV2-S" "EfficientNet-B3" "ViT-B/16" "InceptionNeXt-Small" \
    "ConvNeXt-V2-Tiny" "MobileNetV3-Large" "MobileViT-V2-S" "RepViT-M1.1" \
    "WideResNet-50" "ResNeXt-50"

# 4) 导出测试集逐样本预测（在训练机器上）/ dump per-sample test predictions (on the training machine)
HF_ENDPOINT=https://hf-mirror.com python tools_dump_predictions.py \
    --ckpt-dir "<检查点目录>" --out-dir "<输出目录>"
#    把 <输出目录> 整个拷回本机（含 SPLIT.txt），核对划分指纹 md5 后再做下一步

# 5) 多种子（GPU 机器）/ multi-seed (GPU machine)
python tools_multiseed.py --list                       # 先看哪些模型可训练
python tools_multiseed.py --seeds 123 2024 --skip-existing \
    --models "EfficientNetV2-S" "MaxViT-T" "Swin Transformer" "PVTv2-B2" \
             "EfficientFormerV2-S" "EfficientNet-B3" "ViT-B/16" "InceptionNeXt-Small" \
             "ConvNeXt-V2-Tiny" "MobileNetV3-Large" "MobileViT-V2-S" "RepViT-M1.1" \
             "WideResNet-50" "ResNeXt-50"

# 6) 分析（本机，无需 GPU）/ analysis (locally, no GPU needed)
python tools_analyze_preds_108.py          # 误差结构 → output/results/error_structure_108.json
python tools_noise_robustness.py           # 噪声鲁棒性（CPU 可跑）
python tools_make_fig11_multiseed.py       # 多种子稳定性图

# 7) 复杂度 / 参数量 / MACs / 延迟（表 6）/ complexity, params, MACs, latency (Table 6)
python tools_unified_measure.py            # 统一重测：14 模型 params/MACs/延迟
python training/complexity.py              # 逐模型复杂度（双口径交叉校验）

# 8) 训练动态与泛化 / training dynamics & generalisation
python tools_training_dynamics.py          # → output/results/training_dynamics.json
python tools_make_figs_dynamics.py         # 泛化落差 / 收敛曲线图

# 9) 架构族解释力（§4.2 方差分解 + 置换检验）/ family explainability
python tools_family_variance_20261017.py   # η² / F / p / 族均值 / 敏感性（控制台）
python tools_family_analysis.py            # 族汇总 + 配图数据
python tools_apply_family_causal_20261017.py  # 把 §4.2 段落写入 EN/ZH 正稿

# 10) 新构建结果派生与重评估 / new-build derivation & re-evaluation
python tools_newresults_derive.py          # → output/results/newbuild_seed42_derived.json
python tools_infer_newbuild.py --model EfficientNetV2-S \
    --ckpt "<ckpt 路径>" --out output/results/newbuild_preds_efficientnetv2_s.json
python tools_make_figs_newbuild.py         # 重绘图 2/3/4/5/6/9

# 11) 误差结构配图与噪声图 / error-structure & noise figures
python tools_make_figs_error.py            # 图 7 / 图 8
python tools_noise_derive_20261011.py      # 由 noise_robustness.json 派生 §4.5 数字
python tools_make_fig10_noise.py           # 图 10 噪声退化曲线

# 12) 把误差结构数字写入正稿（可选）/ apply error-structure numbers into the manuscript (optional)
python tools_apply_108.py --dry-run        # 先校验锚点命中
python tools_apply_108.py                  # 写入 EN/ZH 正稿 §4.4

# 13) 补充验证实验包（隔离，见步骤 14）/ supplementary validation experiments (isolated, see Step 14)
python -m experiments.isolation_guard --snapshot
python -m experiments.e1_cluster_bootstrap --B 2000 --seed 42
python -m experiments.e2_leakage_audit
python -m experiments.isolation_guard --verify   # PASS = 原资产零改动
```

> 上述流程覆盖论文 §3–§4 的全部主实验与分析（基准排名、复杂度/延迟、统计显著性、误差结构、
> 噪声鲁棒性、多种子稳定性、训练动态、架构族解释力、新构建重评估）以及六项补充验证实验的隔离执行
> （E1–E6，见步骤 14）。配图脚本统一输出 600 dpi、Okabe‑Ito 色盲安全配色至 `output/figures/`。  
> The above covers all main experiments and analyses in paper §3–§4 (benchmark ranking, complexity/latency,
> statistical significance, error structure, noise robustness, multi‑seed stability, training dynamics,
> family explainability, new‑build re‑evaluation) plus the isolated supplementary validation studies (E1–E6, Step 14).

> ⚠️ **两条铁律**：① 每类数字必须来自训练机器产出的结果文件（或由其推导），**本机 CPU 测算的准确率/延迟一律不得进论文**；② 步骤 4 的产物拷回本机前先核对 `SPLIT.txt` 的划分指纹 md5。

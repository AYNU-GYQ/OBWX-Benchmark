# OBWX 审稿意见验证实验包（独立隔离）

六条审稿意见的实验验证实现。**本包只读原资产、只写 `experiments/output/`，不修改任何原代码 / 原命令 / 原数据。**  
方案来源：`output/OBWX_六条意见实验设计方案_20261129.md`。

---

## 0. 隔离契约（先读）

| 约束    | 实现                                                                                                                |
| ----- | ----------------------------------------------------------------------------------------------------------------- |
| 不改原代码 | CB loss / 线性头 / decoupled / logit adjustment 全部通过显式参数注入（`training_hooks.py`）；训练循环是本包独立实现，不改 `training/train.py`   |
| 不改原命令 | 原 `python training/benchmark.py`、`multi_seed.py` 等入口与 `config.yaml` 完全不动；论文配方另存 `config_paper_table3.yaml`，只由本包读取 |
| 不改原数据 | preds / class_mapping / preprocess_stats / 图像 / checkpoint 全部只读 open；E5 只生成路径映射表，不复制/移动/删原图                       |
| 输出隔离  | 一切产物写入 `experiments/output/{e1..e6,_isolation}/`；原 `output/models`、`output/results` 清单受守卫监控                       |
| 隔离可证  | `python -m experiments.isolation_guard --verify` 对比基线快照，列出任何新增/删除/改动                                              |

**环境**：跨平台（Windows / Linux），命令清单统一用 `python3`；torch 需带 CUDA 才能跑 GPU 全量。  
→ 零训练模块（E1/E2/E5-split/E4-pilot/各 dry-run）CPU 可实跑；GPU 全量模块（E3/E4-P2/E5-eval/E6）生成命令清单，在作者 6×RTX4090 机执行。

### 0.1 路径配置（迁移到 Linux 服务器必读）

代码**不含任何盘符 / 反斜杠 / 桌面绝对路径**，全部相对项目根（`__file__` 推导）。项目根即 `OBWX/` 目录，服务器实测结构：

```
OBWX/
  data/obwx_processed, data/obwx_raw
  output/
    models/      ← best_*.pth 与 preds_*.json 同在此层（seed42 参考 run）
    results/     ← result_*.json、benchmark_summary.csv、detailed_results.json 等
    logs/  multiseed/seed7|123|2024|2026/
```

**服务器开箱即用**：preds 与 checkpoint 按"目录里含目标文件数量"自动探测，两者都会命中 `output/models/`，无需任何环境变量。少数资产仍可用环境变量精确指定：

| 资产 | 环境变量 | 命令行参数 | 自动探测（选含目标文件最多的候选） |
|---|---|---|---|
| 14 份逐样本 preds | `OBPREDS_DIR` 或 `OBWX_PREDS_DIR` | E1 用 `--preds-dir` | 找含 `preds_*.json` 的目录 → 服务器 `output/models/` |
| 参考 checkpoint | `OBWX_CKPT_DIR` | — | 找含 `best_*.pth` 的目录 → 服务器 `output/models/`、本机 `output/models/seed42/` |
| 命令清单解释器 | `OBWX_PY` | — | `python3`（Windows 可设 `python`） |
| E2 外部取证根（可选） | `OBWX_EXTRA_SCAN_ROOT` | — | 仅项目根 |

Linux 服务器通常**无需设置任何变量**，直接：

```bash
cd /path/to/OBWX
python3 -m experiments.e1_cluster_bootstrap --B 2000 --seed 42   # preds 自动命中 output/models/
python3 -m experiments.e4_head_sensitivity --pilot --model EfficientNetV2-S  # ckpt 自动命中
```

只有在资产不在标准位置时才需覆盖（本机 Windows 因 preds 在桌面历史位置，跑 E1 需指定）：

```bash
export OBPREDS_DIR=/path/to/OBWX/output/models   # 14 份 preds_*.json 所在目录
export OBWX_CKPT_DIR=/path/to/OBWX/output/models  # best_*.pth 所在目录
export OBWX_PY=python3                            # 或 conda 环境的 python
export OBWX_EXTRA_SCAN_ROOT=/path/to/results      # 可选：E2 扫描项目外历史结果树
```

> `./data/obwx_processed`、`./data/obwx_raw`、`./output/{models,results}` 由代码按项目根自动定位。  
> 若 preds 找不到，E1 会明确打印当前 PREDS_DIR 与设置方法，不会静默失败。  
> 注意 `result_*.json`（结果汇总）在 `output/results/`，`preds_*.json`（逐样本预测）在 `output/models/`——两者不同目录，勿混用。

---

## 1. 目录结构

```
experiments/
  __init__.py                 包入口 + sys.path 引导
  common.py                   只读资产访问 / 隔离输出 / 断言守卫
  config_paper_table3.yaml    论文 Table 3 固化配方（隔离，非根 config）
  training_hooks.py           CB loss / 线性头 / decoupled / 类别均匀 sampler / 独立训练驱动
  e1_cluster_bootstrap.py     意见3 E1 字头聚类 bootstrap
  e2_leakage_audit.py         意见5 E2 泄漏核查（pHash/dHash + source gate）
  e3_longtail_ablation.py     意见2 E3 长尾四臂消融
  e4_head_sensitivity.py      意见6 E4 线性头对照
  e5_fewshot_loo.py           意见1 E5 少样本/留一
  e6_hpo_sensitivity.py       意见4 E6 架构特异 HPO
  isolation_guard.py          隔离性守卫
  cli.py                      统一 CLI
  output/                     全部产出（运行时生成）
```

---

## 2. 意见 → 实验 → 命令 对照

| 意见       | 实验                | 本机可跑        | 作者 GPU 机命令                                                                                                                                    |
| -------- | ----------------- | ----------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| 3 统计依赖   | E1 字头聚类 bootstrap | ✅ 已跑 B=2000 | （无需 GPU）                                                                                                                                      |
| 5 数据泄漏   | E2 pHash/dHash 核查 | ✅ 已跑抽样+可全量  | （无需 GPU）                                                                                                                                      |
| 6 分类头    | E4 线性头对照          | ✅ pilot 已跑  | `python -m experiments.e4_head_sensitivity --model EfficientNetV2-S --epochs 80 --seed 42`                                                    |
| 1 稀有类    | E5 少样本/留一         | ✅ split 已构建 | `python -m experiments.e5_fewshot_loo --eval-episodes --model EfficientNetV2-S --model-full`                                                  |
| 2 长尾消融   | E3 四臂消融           | dry-run     | `python -m experiments.e3_longtail_ablation --arm A2 --model EfficientNetV2-S --epochs 40`                                                    |
| 4 架构 HPO | E6 HPO 敏感性        | grid-report | `python -m experiments.e6_hpo_sensitivity --run-one --model EfficientNetV2-S --lr 0.0001 --wd 1e-5 --schedule CosineWarmRestarts --epochs 40` |

---

## 3. 详细实验步骤与命令

> 所有命令在**项目根 `OBWX/`** 执行（Linux 例如 `cd /path/to/OBWX`）。下文 `python` 指当前环境的 Python 解释器（Linux 通常为 `python3`）；生成的命令清单统一写 `python3`，如需改名见 §0.1 的 `OBWX_PY`。

### 3.0 前置：建立隔离基线（一次性）

```bash
python -m experiments.isolation_guard --snapshot      # 写基线快照
python -m experiments.isolation_guard --verify        # 应输出 PASS 零改动
```

任何实验结束后再跑一次 `--verify`，确认原代码/数据未被触碰。

### 3.1 E1 · 字头聚类 bootstrap（意见3，最高优先级，CPU 零训练）

目的：检验 Wilson 区间/McNemar 独立性假设；同字头字形相关是否改变「冠军显著、5 相邻对不可区分」。

```bash
python -m experiments.e1_cluster_bootstrap --quick              # B=200 冒烟
python -m experiments.e1_cluster_bootstrap --B 2000 --seed 42   # 正式
python -m experiments.e1_cluster_bootstrap --B 5000 --seed 7    # 稳健性复核
```

- 输入：14 份 preds + class_mapping（只读）。
- 方法：字头→类→图分层嵌套重采样，m-out-of-n；percentile + BCa 区间；Holm(13 champion) 与 max-T(182) 分别报告；三敏感性列 head/category/iid。
- 产出：`experiments/output/e1/cluster_bootstrap_B*.json`。
- **本机已实测（B=2000）**：冠军对 Δ=2.21pp，head 聚类 95%CI=[1.36, 3.11]（仍显著），deff=2.486、n_eff=5062；13 个 champion 对 head_sig_frac 全为 1.000；5 个相邻不可区分对仍保持低显著性（0.79/0.86/0.92/0.936/0.979）。→ **主稿 P116 结论在该稳健口径下可保留，仅追加方法句。**

### 3.2 E2 · 泄漏核查（意见5，CPU 只读）

目的：核实 pHash 声明、跨集近重复、source-level 独立性是否成立。

```bash
python -m experiments.e2_leakage_audit --dry-run        # Gate 取证 + 目录盘点
python -m experiments.e2_leakage_audit --sample 300     # 抽样快验
python -m experiments.e2_leakage_audit                  # 全量 pHash/dHash 跨集筛查
```

- 输入：`data/obwx_processed/{train,val,test}` 图像（只读 open）。
- 方法：64-bit pHash(DCT) + dHash 交叉验证；跨集最小 Hamming 分布（numpy 原生 `bitwise_count`，118k×12k 全量秒级）；预注册阈值 ≤5（近重复）/≤3/≤8（敏感性）。
- 产出：`experiments/output/e2/leakage_*.json`；哈希缓存在 `experiments/output/e2/_hashcache/`（首次算 14 万张图 DCT，重跑只补新文件）。
- `--sample N` 抽样快验不写缓存；全量默认写缓存。
- **Gate A 实测取证**：项目内真实存在的是**字节级 MD5 精确重复检查**（`tools_check_leak.py` 已跑，`leak_check.txt` 结论 train∩test=0、train∩val=0、val∩test=0），**未发现任何 pHash/perceptual-hash 产物**。→ 主稿 P036 的「perceptual-hash detector」缺产物支撑，回复信须如实区分 MD5 精确重复与感知哈希，不得编汉明阈值；本模块补跑内容级近重复。
- Gate B 实测：`data/obwx_raw` 为类名目录、无 compilation/page/plate 元数据 → **不能构造 source-disjoint 划分**，只能报告内容级检查，不得声称 source-level disjoint。
- **本机全量实测（118,359/9,540/12,582 全图像，缓存后重跑仅 17s）**：跨集最小 Hamming 命中 —— pHash train↔test：≤3 有 46 对、≤5 有 **263 对**、≤8 有 1,992 对；dHash train↔test ≤5 有 2,966 对（dHash 误报率高，仅参考）。**这是重要发现**：MD5 精确重复为 0，但感知哈希存在跨集近重复候选（如简化字/异体字/同字头不同拓片的艺术相似）。这些是**候选命中，不等于真实泄漏**——train/test 按类划分无同类跨集，命中多为跨类字形相似；须人工核实或补 source_id 才能定性。结果：`experiments/output/e2/leakage_audit_full.json`。**回复信不得隐瞒此发现，应如实报告筛查方法与命中处置。**

### 3.3 E4 · 线性头对照（意见6）

目的：共享 MLP 头是否驱动排名；换线性头后 top-1/top-3 是否稳定。

- 注入：线性头 = `hidden_dims=[]; dropout_rates=[]`（MLPHead 天然退化为单层 nn.Linear），不改头类。
- 产出：`experiments/output/e4/pilot/`、`e4/full/`。
- 判定：H1 的 Kendall τ≥0.8 且 top-1 不变 → 共享头非排名驱动；否则限定「在 MLP readout 下」。
- **本机已实测 pilot（max_classes=60 小探针，仅验证管线）**：特征维 1280，MLP=86.79%、Linear=92.45%（此为 readout 敏感性探测，**不是论文数字**）。

### 3.4 E5 · 少样本/留一（意见1）

目的：3,203 个 ≤3 张类全进训练、零留出；真留一协议能否给出泛化证据。

```bash
python -m experiments.e5_fewshot_loo --build-split     # L1 真留一映射（CPU，已跑）
python -m experiments.e5_fewshot_loo --dry-run         # 重训+评测命令清单
python -m experiments.e5_fewshot_loo --eval-episodes --model EfficientNetV2-S --model-full   # GPU
```

- 分层：**L1=2,009 类（2–3 张）真留一**；**L2=1,194 类（单张）不可评估**；eval=3,447 类作 distractor 与 1-shot 对照。
- 红线：禁止用现有 seed42 checkpoint 直接评 L1 query（训练污染），必须去掉 query 后重训。
- 产出：`experiments/output/e5/split/{query_map,support_list,manifest}.json`。
- **本机已实测 build-split**：L1 留一 2,009 类；层计数 L1=2009/eval=3447/L2=1194，与方案一致。

### 3.5 E3 · 长尾四臂消融（意见2，需 GPU）

目的：排名是否依赖「补到 15 张」单一策略；换 CB loss / decoupled 是否保持。

```bash
python -m experiments.e3_longtail_ablation --dry-run                                   # 20 条 screening 命令
python -m experiments.e3_longtail_ablation --arm A2 --model EfficientNetV2-S --epochs 40 --seed 42   # 单臂
python -m experiments.e3_longtail_ablation --all --epochs 40                           # GPU 全量 screening
```

- 四臂：A0 无增强（类别均匀 sampler）/ A1 当前增强 / A2 CB loss(β=0.999) / A3 decoupled(logit adjustment τ=1)。
- 前置：`config_paper_table3.yaml` 已固化 Table 3 配方（消除根 config 漂移）。
- 判定：top-1 不变且 Kendall τ≥0.8 → 排名对长尾策略稳健；否则限定「在 A1 单一策略下」。
- 产出：`experiments/output/e3/{A0..A3}/`。

### 3.6 E6 · 架构特异 HPO（意见4，需 GPU）

目的：逐架构调参后排名是否保持。

```bash
python -m experiments.e6_hpo_sensitivity --grid-report                                 # 60 条 screening 命令（已跑）
python -m experiments.e6_hpo_sensitivity --run-one --model EfficientNetV2-S --lr 0.0001 --wd 1e-5 --schedule CosineWarmRestarts --epochs 40 --seed 42   # 单网格点
```

- 网格：lr{5e-5,1e-4,2e-4} × wd{1e-5,1e-4} × schedule{warm,cosine}，5 模型 = 60 短跑；confirmation 每模型 top-2+主配方 × 3 seeds × 80ep = 45 全跑。
- 判定：top-1/top-3 不变且 τ≥0.8 → ranking 稳健；否则限定 shared-recipe conditional。五种子稳定性不得替代本实验。
- 产出：`experiments/output/e6/`。

---

## 4. 执行路线（按依赖，不按意见顺序）

| 阶段        | 任务                                                                      | 资源       | 本机状态    |
| --------- | ----------------------------------------------------------------------- | -------- | ------- |
| P0 零/低训练  | E1 聚类统计、E2 Gate+内容级筛查、E5 split、E4 pilot、配置固化、隔离基线                       | CPU      | ✅ 全部完成  |
| P1 GPU 筛选 | E3 40ep 筛选、E6 40ep screening、E5 F0 单模型重训                                | GPU（作者机） | 命令清单已生成 |
| P2 GPU 全量 | E3 四臂确认、E6 confirmation、E5 F1/F2、E4-P2、E2 source-disjoint（若给 source_id） | GPU      | 待作者机    |
| P3 汇总     | 用 E1 口径统一重算区间、落稿 + 回复信、逐字/数字/结构校验                                       | CPU      | 待结果文件   |

---

## 5. 红线与已知边界

- **所有新数字必须来自作者运行结果文件**；本包 CPU 实测（E1 统计量、E2 命中数、E4 pilot、E5 split 计数）是方法学验证与资产盘点，**不得直接写进论文表格**。
- E1 的 BCa 在二分类 accuracy 上加速项极小，保守退回 percentile 并在结果里标注 `note`，不伪造 BCa。
- E2 只做内容级近重复；无 source_id → source-level 独立性**未建立**，如实降级。
- E4 pilot 用 max_classes=60 小探针，仅验管线；H0/H1 比较的金标准是 P2 GPU 全量。
- E5 L2（1,194 单张类）不可评估，除非作者补外部真实拓片。
- 六条回复仍逐条自包含；新结果先做 sensitivity 表，不擅自替换主表、不改摘要数字；落稿另走改稿流程。

"""OBWX 审稿意见验证实验包（独立隔离）。

设计契约（不可破）：
  1. 本包只 READ 原项目资产（preds / class_mapping / preprocess_stats / checkpoints / 图像）；
  2. 本包只 WRITE 到 experiments/output/ 下；
  3. 不 import 后修改任何 data/models/training/utils 源文件，不改根 config.yaml；
  4. 不注册任何全局命令、不替换任何原有函数——所有改造通过显式参数注入完成。

运行方式（从项目根）：
    python -m experiments.cli --help
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(_HERE)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

__all__ = ["PROJECT_ROOT"]

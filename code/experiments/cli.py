"""六实验统一命令行入口。

    python -m experiments.cli --help              查看全部子命令
    python -m experiments.cli status              查看已产出文件
    python -m experiments.cli isolation --verify  验证原代码/数据零改动

各实验也可单独运行：python -m experiments.e1_cluster_bootstrap --B 2000
"""
from __future__ import annotations

import os
import sys
import argparse
import subprocess
from pathlib import Path

from experiments import common as C


def cmd_status():
    C.banner("实验产出状态")
    out = C.OUT_ROOT
    if not out.exists():
        print("尚无产出。")
        return
    for p in sorted(out.rglob("*")):
        if p.is_file():
            rel = p.relative_to(out).as_posix()
            print(f"  {p.stat().st_size:>10,} B  {rel}")


def cmd_isolation(flags):
    cmd = [sys.executable, "-m", "experiments.isolation_guard"] + flags
    raise SystemExit(subprocess.call(cmd, cwd=C.PROJECT_ROOT))


def main():
    ap = argparse.ArgumentParser(prog="python -m experiments.cli",
                                 description="OBWX 审稿意见验证实验包")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("status", help="列出已产出文件")
    iso = sub.add_parser("isolation", help="隔离性守卫（默认 verify）")
    iso.add_argument("--snapshot", action="store_true", help="重建 baseline")
    iso.add_argument("--deep", action="store_true")

    # 六个实验的转发
    names = {
        "e1": "e1_cluster_bootstrap", "e2": "e2_leakage_audit",
        "e3": "e3_longtail_ablation", "e4": "e4_head_sensitivity",
        "e5": "e5_fewshot_loo", "e6": "e6_hpo_sensitivity",
    }
    for key, mod in names.items():
        p = sub.add_parser(key, help=f"运行 {mod}（透传其后所有参数）")
        p.add_argument("rest", nargs=argparse.REMAINDER)

    args = ap.parse_args()
    if args.cmd == "status":
        cmd_status()
    elif args.cmd == "isolation":
        flags = ["--snapshot"] if args.snapshot else ["--verify"]
        if args.deep:
            flags.append("--deep")
        cmd_isolation(flags)
    elif args.cmd in names:
        mod = names[args.cmd]
        cmd = [sys.executable, "-m", f"experiments.{mod}"] + args.rest
        print("[CLI] " + " ".join(cmd))
        raise SystemExit(subprocess.call(cmd, cwd=C.PROJECT_ROOT))
    else:
        ap.print_help()


if __name__ == "__main__":
    main()

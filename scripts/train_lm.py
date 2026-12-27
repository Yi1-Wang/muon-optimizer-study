"""用 Tiny Shakespeare 训练字符预测模型，比较四种更新方法。"""

import argparse
import json
import sys
from pathlib import Path

from _bootstrap import LM_RUNS, single_thread_blas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase",
        choices=["smoke", "tune", "paired", "all"],
        help="依次为试运行、选择学习率、配对训练、先选择学习率再做配对训练",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=LM_RUNS,
        help="训练记录和学习率选择结果的目录，默认 results/rerun/lm",
    )
    parser.add_argument("--workers", type=int, default=1, help="并行训练进程数，默认 1")
    parser.add_argument("--threads", type=int, default=2, help="每个进程的计算线程数，默认 2")
    parser.add_argument("--resume", action="store_true", help="配置相同时沿用已完成的训练记录")
    args = parser.parse_args()
    if args.phase == "paired" and not (args.out / "selected.json").is_file():
        parser.error(
            f'缺少 selected.json，请先运行 python scripts/train_lm.py tune --out "{args.out}"'
        )

    single_thread_blas()
    import torch

    from muon_study.lm.experiment import fetch, run

    fetch()
    print(
        f"python {sys.version.split()[0]}, torch {torch.__version__}, workers={args.workers}",
        flush=True,
    )
    if args.phase == "all":
        best = run("tune", args)
        run("paired", args, best)
    elif args.phase == "paired":
        run("paired", args, json.loads((args.out / "selected.json").read_text(encoding="utf-8")))
    else:
        run(args.phase, args)


if __name__ == "__main__":
    main()

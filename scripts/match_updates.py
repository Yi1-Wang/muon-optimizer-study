"""逐步匹配隐藏矩阵的更新长度，比较不同更新方向的验证结果。"""

import argparse
from pathlib import Path

from _bootstrap import LM_RUNS, single_thread_blas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=LM_RUNS,
        help="读取训练记录并保存方向对照结果的目录，默认 results/rerun/lm",
    )
    parser.add_argument("--threads", type=int, default=2, help="每个进程的计算线程数，默认 2")
    parser.add_argument("--workers", type=int, default=1, help="并行训练进程数，默认 1")
    args = parser.parse_args()
    required = ("selected.json", "paired.csv")
    missing = [name for name in required if not (args.out / name).is_file()]
    if missing:
        parser.error(
            f'缺少 {"、".join(missing)}，请先运行 python scripts/train_lm.py all --out "{args.out}"'
        )

    single_thread_blas()
    from muon_study.lm.matched import run

    run(args.out, args.threads, args.workers)


if __name__ == "__main__":
    main()

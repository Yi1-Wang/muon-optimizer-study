"""按原顺序逐批重放训练，统计单步用时和隐藏矩阵的奇异值。"""

import argparse
from pathlib import Path

from _bootstrap import LM_RUNS, single_thread_blas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=LM_RUNS,
        help="读取训练记录并保存计时结果的目录，默认 results/rerun/lm",
    )
    parser.add_argument("--threads", type=int, default=2, help="每个进程的计算线程数，默认 2")
    args = parser.parse_args()
    required = ("selected.json", "curves.csv")
    missing = [name for name in required if not (args.out / name).is_file()]
    if missing:
        parser.error(
            f'缺少 {"、".join(missing)}，请先运行 python scripts/train_lm.py all --out "{args.out}"'
        )

    single_thread_blas()
    from muon_study.lm.profile_steps import run

    run(args.out, args.threads)


if __name__ == "__main__":
    main()

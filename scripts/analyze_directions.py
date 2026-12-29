"""比较四种方法在首步主奇异方向上的更新能量占比。"""

import argparse
from pathlib import Path

from _bootstrap import LM_RUNS, single_thread_blas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=LM_RUNS,
        help="读取配对记录并写入首步分析结果。没有本地训练记录时使用仓库原始数据",
    )
    args = parser.parse_args()

    single_thread_blas()
    from muon_study.lm.initial_direction import run

    try:
        run(args.out)
    except FileNotFoundError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

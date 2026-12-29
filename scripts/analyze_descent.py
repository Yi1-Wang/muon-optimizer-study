"""分解二次函数的下降量，计算含噪实验的投影界。"""

import argparse
from pathlib import Path

from _bootstrap import MATRIX_RUNS, single_thread_blas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=MATRIX_RUNS,
        help=(
            "分析结果目录（默认 results/rerun/matrix）。"
            "该目录没有矩阵实验输入时读取仓库原始记录，有输入时须同时提供确定性及含噪实验记录。"
        ),
    )
    args = parser.parse_args()

    single_thread_blas()
    from muon_study.matrix.descent import analyze

    try:
        analyze(args.out)
    except FileNotFoundError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

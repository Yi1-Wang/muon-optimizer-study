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
        help="优先读取此目录中的实验记录并写入分析结果（默认 results/rerun/matrix）",
    )
    args = parser.parse_args()

    single_thread_blas()
    from muon_study.matrix.descent import analyze

    analyze(args.out)


if __name__ == "__main__":
    main()

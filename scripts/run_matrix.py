"""运行确定性矩阵二次优化实验，比较五步近似与精确极因子。"""

import argparse
from pathlib import Path

from _bootstrap import MATRIX_RESULTS, MATRIX_RUNS, single_thread_blas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        help="默认写入 results/rerun/matrix，使用 --check 时默认读取 results/matrix",
    )
    parser.add_argument("--check", action="store_true", help="从已有的梯度轨迹复算统计量")
    args = parser.parse_args()

    single_thread_blas()
    from muon_study.matrix.deterministic import check_saved, experiment

    if args.check:
        check_saved(args.out or MATRIX_RESULTS)
    else:
        experiment(args.out or MATRIX_RUNS)


if __name__ == "__main__":
    main()

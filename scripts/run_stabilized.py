"""运行带分母稳定项的一维二次优化实验。"""

import argparse
from pathlib import Path

from _bootstrap import MATRIX_RUNS, single_thread_blas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=MATRIX_RUNS, help="实验输出目录（默认 results/rerun/matrix）"
    )
    args = parser.parse_args()

    single_thread_blas()
    from muon_study.matrix.stabilized import experiment

    experiment(args.out)


if __name__ == "__main__":
    main()

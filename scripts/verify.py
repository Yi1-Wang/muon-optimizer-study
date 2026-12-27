"""复算矩阵实验和字符预测实验的统计量，仅需 Python 标准库。"""

import argparse
from pathlib import Path

from _bootstrap import LM_RESULTS, MATRIX_RESULTS

from muon_study.analysis import metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, default=MATRIX_RESULTS, help="矩阵实验数据目录")
    parser.add_argument("--lm", type=Path, default=LM_RESULTS, help="字符预测实验数据目录")
    parser.add_argument("--skip-timing", action="store_true", help="跳过计时与奇异值记录")
    args = parser.parse_args()

    metrics.matrix(args.matrix)
    metrics.stabilized(args.matrix)
    metrics.language(args.lm, not args.skip_timing)


if __name__ == "__main__":
    main()

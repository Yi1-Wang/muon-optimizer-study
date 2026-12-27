"""复算二次函数下降量、方向对照和训练用时差。"""

import argparse
from pathlib import Path

from _bootstrap import LM_RESULTS, MATRIX_RESULTS

from muon_study.analysis import controls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, default=MATRIX_RESULTS, help="矩阵实验数据目录")
    parser.add_argument("--lm", type=Path, default=LM_RESULTS, help="字符预测实验数据目录")
    args = parser.parse_args()

    controls.verify(args.matrix, args.lm)


if __name__ == "__main__":
    main()

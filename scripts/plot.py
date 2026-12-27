"""根据已有实验记录绘制报告插图，默认输出矢量 PDF。"""

import argparse
from pathlib import Path

from _bootstrap import FIGURES, LM_RESULTS, MATRIX_RESULTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, default=MATRIX_RESULTS, help="矩阵实验数据目录")
    parser.add_argument("--lm", type=Path, default=LM_RESULTS, help="字符预测实验数据目录")
    parser.add_argument("--out", type=Path, default=FIGURES, help="图片目录，默认 results/figures")
    parser.add_argument("--font", type=Path, help="中文字体文件路径")
    parser.add_argument("--png", action="store_true", help="同时输出 PNG")
    parser.add_argument("--matrix-only", action="store_true", help="只绘制矩阵实验的图")
    args = parser.parse_args()

    from muon_study.analysis import figures

    args.out.mkdir(parents=True, exist_ok=True)
    figures.theme(args.font)
    figures.spectral(args.out, png=args.png)
    figures.deterministic(args.matrix, args.out, png=args.png)
    figures.stochastic(args.matrix, args.out, png=args.png)
    figures.stabilized(args.matrix, args.out, png=args.png)
    if not args.matrix_only:
        figures.language(args.lm, args.out, png=args.png)


if __name__ == "__main__":
    main()

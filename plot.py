"""Rebuild the vector graphics from the experiment CSV files."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import numpy as np
from matplotlib import font_manager
from matplotlib import pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator

ROOT = Path(__file__).resolve().parent
A, L = ROOT / "matrix" / "results", ROOT / "lm" / "results"
BLUE, RED, GREEN, PURPLE = "#15527d", "#bb5223", "#00796e", "#785693"
INK, RULE, GRAY = "#000000", "#d8d8d8", "#555555"
METHOD = {
    "muon": ("Muon", BLUE, "o", "-"),
    "adamw": ("AdamW", RED, "s", "--"),
    "fro": ("Fro", GREEN, "^", "-."),
    "nag": ("NAG", PURPLE, "D", ":"),
}


def theme(custom_font):
    if custom_font:
        font_manager.fontManager.addfont(custom_font)
        name = font_manager.FontProperties(fname=custom_font).get_name()
    else:
        seen = {f.name for f in font_manager.fontManager.ttflist}
        name = next(
            (
                x
                for x in [
                    "Microsoft YaHei",
                    "Noto Sans CJK SC",
                    "Noto Sans SC",
                    "Source Han Sans SC",
                    "PingFang SC",
                    "SimHei",
                    "WenQuanYi Micro Hei",
                    "FandolHei",
                ]
                if x in seen
            ),
            None,
        )
        if not name:
            raise RuntimeError("Use --font with a CJK font, e.g. NotoSansSC-Regular.ttf.")
    mpl.rcParams.update(
        {
            "font.family": [name, "DejaVu Sans"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "mathtext.fontset": "stix",
            "font.size": 9,
            "axes.labelsize": 9.2,
            "xtick.labelsize": 8.4,
            "ytick.labelsize": 8.4,
            "axes.titleweight": "normal",
            "axes.edgecolor": "#555555",
            "axes.linewidth": 0.65,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "xtick.major.size": 2.7,
            "ytick.major.size": 2.7,
            "axes.axisbelow": True,
            "grid.color": RULE,
            "grid.linewidth": 0.5,
            "lines.linewidth": 1.65,
            "lines.markersize": 4.1,
            "lines.markeredgewidth": 0.9,
            "legend.fontsize": 8.4,
            "legend.handlelength": 2.45,
            "legend.handletextpad": 0.55,
            "legend.borderaxespad": 0,
            "legend.columnspacing": 1.65,
            "axes.unicode_minus": False,
            "savefig.transparent": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def values(rows, key):
    return np.array([float(r[key]) for r in rows])


def done(fig, out, name):
    if len(fig.axes) == 2:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        y = min(ax.xaxis.label.get_window_extent(renderer).y0 for ax in fig.axes)
        y = (y / fig.dpi - 0.035) / fig.get_figheight()
        for ax, tag in zip(fig.axes, ("(a)", "(b)"), strict=True):
            box = ax.get_position()
            fig.text(
                (box.x0 + box.x1) / 2,
                y,
                tag,
                ha="center",
                va="top",
                color=INK,
                fontfamily="STIXGeneral",
                fontsize=9,
            )
    fig.savefig(
        out / (name + ".pdf"),
        bbox_inches="tight",
        pad_inches=0.035,
        metadata={"Creator": "Matplotlib", "CreationDate": None, "ModDate": None},
    )
    if args.png:
        fig.savefig(out / (name + ".png"), dpi=185, bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)


def panels(height=2.40, pad=0.42):
    fig, ax = plt.subplots(1, 2, figsize=(6.55, height))
    fig.subplots_adjust(left=0.088, right=0.986, bottom=0.22, top=0.82, wspace=pad)
    for a in ax:
        a.grid(axis="y")
    return fig, ax


def budgets(ax, ts):
    ax.set_xscale("log", base=2)
    ax.set_xticks(ts[::2], [str(int(t)) for t in ts[::2]])
    ax.xaxis.set_minor_locator(FixedLocator(ts[1::2]))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(ts[0] / 1.16, ts[-1] * 1.15)
    ax.set_xlabel("总步数 " + r"$T$")


def top_legend(ax, ncol=2):
    ax.legend(
        loc="lower center",
        ncol=ncol,
        bbox_to_anchor=(0.5, 1.006),
        columnspacing=1.35,
        borderpad=0.15,
    )


def spectral(out):
    x = np.geomspace(1e-5, 1.0, 8501)
    y = x.copy()
    fig, ax = plt.subplots(figsize=(6.45, 2.47))
    fig.subplots_adjust(left=0.093, right=0.98, bottom=0.212, top=0.84)
    ax.grid(axis="y")
    ax.axhline(1, color=GRAY, linestyle=":", lw=1.35, label="精确极因子")
    for i in range(1, 6):
        y = 3.4445 * y - 4.775 * y**3 + 2.0315 * y**5
        if i == 1:
            ax.plot(x, y, color=RED, ls="--", lw=1.4, label=r"一步 $p(s)$")
        if i == 5:
            ax.plot(x, y, color=BLUE, lw=1.55, label=r"五步 $h(s)$")
    ax.set(xscale="log", xlim=(1e-5, 1), ylim=(0, 1.30))
    ax.set_yticks([0, 0.25, 0.50, 0.75, 1, 1.25], ["0", "0.25", "0.50", "0.75", "1.00", "1.25"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel(r"归一化奇异值 $s=\sigma_i/\Vert H\Vert_{\mathrm{F}}$")
    ax.set_ylabel("输出奇异值")
    top_legend(ax, 3)
    done(fig, out, "spectrum")


def deterministic(out):
    rows = read(A / "matrix_summary.csv")
    fig, (ax, bx) = panels(2.60, 0.42)
    for method, lab, col, marker, ls in [
        ("ns5", "五步 NS", BLUE, "o", "-"),
        ("svd", "精确极因子", RED, "s", "--"),
    ]:
        group = [r for r in rows if r["schedule"] == "budget" and r["method"] == method]
        t = values(group, "T")
        ax.plot(
            t, values(group, "sqrtT_mean"), color=col, ls=ls, marker=marker, mfc="white", label=lab
        )
    ax.set_ylim(0.39, 0.495)
    ax.set_yticks([0.40, 0.42, 0.44, 0.46, 0.48])
    ax.set_ylabel(r"缩放后的均值 $\sqrt{T}\,\bar g_T$")
    budgets(ax, t)
    top_legend(ax)
    tr = np.genfromtxt(A / "matrix_trace.csv", delimiter=",", names=True)
    for key, lab, col, ls in [("fixed", "固定步长", RED, "--"), ("decay", "递减步长", BLUE, "-")]:
        raw = tr[f"ns5_{key}_grad"][:-1]
        curve = raw.reshape(-1, 128).mean(axis=1)
        bx.semilogy(np.arange(1, len(curve) + 1) * 128, curve, color=col, ls=ls, lw=1.4, label=lab)
    bx.set_xlim(0, 16384)
    bx.set_ylim(0.0004, 0.105)
    bx.set_xticks([0, 4096, 8192, 12288, 16384], ["0", "4096", "8192", "12288", "16384"])
    bx.yaxis.set_minor_locator(NullLocator())
    bx.set_xlabel("已完成的更新次数")
    bx.set_ylabel("梯度范数的分段均值")
    top_legend(bx)
    done(fig, out, "deterministic")


def stochastic(out):
    rows = read(A / "stochastic_summary.csv")
    fig, (ax, bx) = panels(2.50, 0.42)
    for mode, lab, col, marker, ls in [
        ("scheduled", r"$\beta=1-T^{-1/2}$", BLUE, "o", "-"),
        ("fixed", r"$\beta=0.9$", RED, "s", "--"),
    ]:
        group = [r for r in rows if r["mode"] == mode]
        t = values(group, "T")
        for a, key in [(ax, "filtered_noise_rms"), (bx, "drift_rms")]:
            a.plot(
                t,
                values(group, key) * 1000,
                color=col,
                ls=ls,
                marker=marker,
                mfc="white",
                label=lab,
            )
    for a, lab in [
        (ax, r"噪声项均方根（$\times10^{-3}$）"),
        (bx, r"滞后项均方根（$\times10^{-3}$）"),
    ]:
        a.set_ylim(0, 36)
        a.set_yticks([0, 8, 16, 24, 32])
        a.set_ylabel(lab)
        budgets(a, t)
        top_legend(a)
    done(fig, out, "stochastic")


def stabilized(out):
    rows = read(A / "stabilized_trace.csv")
    fig, axes = panels(2.68, 0.39)
    for ax, beta in zip(axes, [0.0, 0.9]):
        part = [r for r in rows if float(r["beta"]) == beta and int(r["t"]) <= 96]
        levels = sorted({float(r["omega"]) for r in part})
        for level, color, ls in zip(
            levels, [BLUE, GREEN, PURPLE, RED], ["-", "-.", ":", "--"], strict=True
        ):
            subset = [r for r in part if float(r["omega"]) == level]
            label = "95/7" if level == 95 / 7 else f"{level:g}"
            ax.semilogy(
                values(subset, "t"),
                values(subset, "abs_w_over_eps"),
                color=color,
                lw=1.45,
                ls=ls,
                label=rf"$\omega={label}$",
            )
        ax.set(xlim=(0, 96), ylim=(1e-14, 2.2e-2))
        ax.set_xticks([0, 16, 32, 48, 64, 80, 96])
        ax.set_yticks([1e-14, 1e-11, 1e-8, 1e-5, 1e-2])
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_xlabel(r"已完成的更新次数 $t$" + rf"  （$\beta={beta:g}$）")
        ax.set_ylabel(r"相对梯度幅值 $|w_t|/\varepsilon$")
        ax.legend(
            loc="lower center",
            ncol=2,
            bbox_to_anchor=(0.5, 1.014),
            columnspacing=0.87,
            handlelength=1.9,
            handletextpad=0.4,
            borderpad=0.1,
        )
    done(fig, out, "stabilized")


def language(out):
    rows = read(L / "curves.csv")
    test = read(L / "paired.csv")
    fig, (ax, bx) = panels(2.75, 0.38)
    for key, (label, col, mark, ls) in METHOD.items():
        subset = [r for r in rows if r["method"] == key]
        seeds = sorted({int(r["seed"]) for r in subset})
        byseed = [[r for r in subset if int(r["seed"]) == seed] for seed in seeds]
        steps = values(byseed[0], "step")
        ce = np.stack([values(r, "val_ce") for r in byseed])
        mean, sd = ce.mean(0), ce.std(0, ddof=1)
        ax.fill_between(steps, mean - sd, mean + sd, fc=col, alpha=0.15, linewidth=0)
        ax.plot(
            steps,
            mean,
            color=col,
            ls=ls,
            lw=1.45,
            marker=mark,
            markevery=(4, 5),
            ms=3.4,
            mfc="white",
            label=label,
        )
    ax.set_xlabel("已完成的更新次数")
    ax.set_ylabel("验证交叉熵（nat/字符）")
    ax.set(xlim=(-14, 1219), ylim=(1.5, 4.35))
    ax.set_xticks([0, 300, 600, 900, 1200])
    ax.set_yticks([1.5, 2, 2.5, 3, 3.5, 4])
    ax.legend(loc="upper right", bbox_to_anchor=(1, 0.99), ncol=2, columnspacing=1.0, borderpad=0.2)
    seeds = sorted({int(r["seed"]) for r in test})
    for key in ("muon", "adamw"):
        lab, col, mark, ls = METHOD[key]
        y = [
            float(next(r for r in test if r["method"] == key and int(r["seed"]) == s)["test_ce"])
            for s in seeds
        ]
        if key == "muon":
            before = y
        else:
            bx.vlines(range(1, len(y) + 1), before, y, color="#888888", lw=1, zorder=1)
        bx.scatter(range(1, len(y) + 1), y, label=lab, color=col, marker=mark, s=18, zorder=2)
    bx.set_xticks(np.arange(1, len(seeds) + 1), [str(s) for s in seeds], fontsize=7.7)
    bx.set_xlim(0.5, len(seeds) + 0.5)
    bx.set_xlabel(r"配对实验编号 $j$")
    bx.set_ylabel("测试交叉熵（nat/字符）")
    bx.set_ylim(1.73, 1.96)
    bx.set_yticks([1.75, 1.80, 1.85, 1.90, 1.95])
    bx.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
        handlelength=1.0,
        columnspacing=1.45,
        borderpad=0.18,
        facecolor="white",
        frameon=True,
        framealpha=1.0,
        edgecolor="none",
    )
    done(fig, out, "language")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "figures")
    parser.add_argument("--matrix", type=Path, default=A, help="directory of matrix CSV files")
    parser.add_argument("--lm", type=Path, default=L, help="directory of language-model CSV files")
    parser.add_argument("--font", type=Path)
    parser.add_argument("--png", action="store_true")
    parser.add_argument("--matrix-only", action="store_true")
    args = parser.parse_args()
    A, L = args.matrix, args.lm
    args.out.mkdir(parents=True, exist_ok=True)
    theme(args.font)
    spectral(args.out)
    deterministic(args.out)
    stochastic(args.out)
    stabilized(args.out)
    if not args.matrix_only:
        language(args.out)

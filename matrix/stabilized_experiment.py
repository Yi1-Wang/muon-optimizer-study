"""带正分母稳定项的一维二次优化。以双精度直接迭代，不用线性化替代更新。"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

# isort: off
from matrix_experiment import P, Q, R
import numpy as np
# isort: on

EPS = 1e-7
K = P**5
STEPS = 512
CASES = [(0.0, (0.1, 1.8, 2.0, 2.1)), (0.9, (0.1, 13.0, 95 / 7, 14.0))]


def direction(h: float) -> float:
    x = h / (abs(h) + EPS)
    for _ in range(5):
        s = x * x
        x = P * x + (Q * s + R * s * s) * x
    return x


def simulate(beta: float, omega: float):
    eta = EPS * omega / K
    jacobian = np.array([[1 - omega * (1 - beta**2), -omega * beta**2], [1 - beta, beta]])
    rho = float(max(abs(np.linalg.eigvals(jacobian))))
    cutoff = 2 * (1 + beta) / ((1 - beta) * (1 + 2 * beta))
    # 临界点存在浮点舍入误差，单独判断谱半径与 1 的差值是否在容差内。
    if abs(omega - cutoff) < 1e-12:
        assert abs(rho - 1) < 1e-12
    else:
        assert (rho < 1) == (omega < cutoff)
    w, previous = 1e-4 * EPS, 0.0
    for t in range(STEPS + 1):
        yield beta, omega, EPS, eta, rho, t, w, previous, abs(w) / EPS
        if t == STEPS:
            break
        m = beta * previous + (1 - beta) * w
        h = (1 - beta) * w + beta * m
        d = direction(h)
        w, previous = w - eta * d, m


def main(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    with (out / "stabilized_trace.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            ["beta", "omega", "eps", "eta", "rho", "t", "w", "m_prev", "abs_w_over_eps"]
        )
        for beta, scales in CASES:
            for omega in scales:
                rows = list(simulate(beta, omega))
                writer.writerows(rows)
                print(
                    f"beta={beta:g}  omega={omega:g}  eta={rows[0][3]:.9g}  rho={rows[0][4]:.8f}",
                    *(f"t={t}: {rows[t][-1]:.8e}" for t in (32, 128, STEPS)),
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
    main(parser.parse_args().out)

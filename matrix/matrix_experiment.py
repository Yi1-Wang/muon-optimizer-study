"""确定性矩阵二次优化。只依赖 NumPy，所有矩阵均用 float64。"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

ROWS, COLS, SEED = 16, 32, 20261226
BETA, SCALE = 0.9, 0.25
BUDGETS = [2**k for k in range(8, 17)]
TRACE_T = 2**14
TAIL = 1024
P, Q, R = 3.4445, -4.7750, 2.0315
NORM = np.linalg.norm


def problem():
    """A 的特征基为离散余弦基，λ 按等比数列递减。"""
    j = np.arange(ROWS, dtype=np.float64)
    basis = np.sqrt(2 / ROWS) * np.cos(np.pi * (j[:, None] + 0.5) * j / ROWS)
    basis[:, 0] /= np.sqrt(2)
    lam = 10.0 ** (-2 * j / (ROWS - 1))
    A = (basis * lam) @ basis.T
    A = 0.5 * (A + A.T)
    rng = np.random.Generator(np.random.PCG64(SEED))
    target = rng.standard_normal((ROWS, COLS))
    target /= NORM(target)
    np.testing.assert_allclose(np.linalg.eigvalsh(A), lam[::-1], rtol=1e-12, atol=1e-15)
    return A, target


def ns5(H):
    """宽矩阵用左 Gram 矩阵，竖长矩阵先转置。"""
    if H.shape[0] > H.shape[1]:
        return ns5(H.T).T
    norm = NORM(H)
    if norm == 0:
        return np.zeros_like(H)
    X = H / norm
    for _ in range(5):
        S = X @ X.T
        X = P * X + (Q * S + R * (S @ S)) @ X
    return X


def polar(H):
    """数值秩内的极因子。秩亏时将零奇异值对应分量置零。"""
    U, s, Vt = np.linalg.svd(H, full_matrices=False)
    keep = s > s[0] * max(H.shape) * np.finfo(H.dtype).eps
    return U[:, keep] @ Vt[keep]


def check_operators(A, target):
    """独立用奇异值代入多项式，检验递推式、零输入、秩亏和梯度。"""
    G = -(A @ target)
    for H in (G, G.T, np.zeros_like(G), np.outer(np.arange(1.0, 5.0), np.ones(9))):
        U, s, Vt = np.linalg.svd(H, full_matrices=False)
        y = s / NORM(H) if NORM(H) > 0 else s.copy()
        for _ in range(5):
            y = P * y + Q * y**3 + R * y**5
        np.testing.assert_allclose(ns5(H), (U * y) @ Vt, atol=1e-12, rtol=1e-11)
        np.testing.assert_allclose(np.vdot(H, polar(H)), s.sum(), atol=1e-12)
    d = np.sin(np.arange(G.size, dtype=np.float64)).reshape(G.shape)
    d /= NORM(d)

    def value(W):
        E = W - target
        return 0.5 * np.vdot(E, A @ E)

    eps = 1e-4
    numerical = (value(eps * d) - value(-eps * d)) / (2 * eps)
    np.testing.assert_allclose(numerical, np.vdot(G, d), atol=1e-11, rtol=1e-10)


def stepsizes(T, schedule):
    if schedule == "budget":
        return np.full(T, SCALE / np.sqrt(T))
    if schedule == "fixed":
        return np.full(T, 1 / 64)
    if schedule == "decay":
        return (1 / 64) * (1 + np.arange(T) / 256.0) ** (-0.75)
    raise ValueError(schedule)


def run(A, target, method, schedule, T):
    direction, a, b = {"ns5": (ns5, 0.68, 1.21), "svd": (polar, 1.0, 1.0)}[method]
    B = b * np.sqrt(min(target.shape))
    eta = stepsizes(T, schedule)
    W, M = np.zeros_like(target), np.zeros_like(target)
    f, grad = np.empty(T + 1), np.empty(T + 1)
    op, fro, align = np.empty(T), np.empty(T), np.empty(T)
    bias, dot, quad = np.empty(T), np.empty(T), np.empty(T)
    for t in range(T + 1):
        E = W - target
        G = A @ E
        f[t] = 0.5 * np.vdot(E, G)
        grad[t] = NORM(G)
        if t == T:
            break
        M = BETA * M + (1 - BETA) * G
        H = (1 - BETA) * G + BETA * M
        D = direction(H)
        # 在 W_t 处检验归一化动量误差和方向不等式。
        bias[t] = NORM(H / (1 - BETA ** (t + 2)) - G)
        fro[t] = NORM(D)
        op[t] = np.linalg.svd(D, compute_uv=False)[0]
        hn = NORM(H)
        align[t] = np.vdot(H, D) / hn if hn > 0 else np.inf
        dot[t] = np.vdot(G, D)
        quad[t] = np.vdot(D, A @ D)
        W -= eta[t] * D

    # W_T 单独报告，预算内的统计量仅用 t=0,…,T−1。
    steps = grad[:-1]
    tail = steps[-TAIL:]
    exact_error = np.diff(f) + eta * dot - 0.5 * eta**2 * quad
    smooth_gap = np.diff(f) + eta * dot - 0.5 * eta**2 * fro**2
    align_gap = a * steps - (a + B) * bias - dot
    tol = 2e-12
    checks = [
        np.max(op) - b,
        np.max(fro) - B,
        a - np.min(align),
        np.max(np.abs(exact_error)),
        np.max(smooth_gap),
        np.max(align_gap),
    ]
    # 所有步长都检验带权滞后和与下降界。L=1，最优值为零。
    lag_factor = BETA**2 / (1 - BETA)
    eta_sq = np.vdot(eta, eta)
    coef = B**2 / 2 + (a + B) * B * lag_factor
    lag_rhs = B * lag_factor * eta_sq
    descent_rhs = f[0] - f[-1] + coef * eta_sq
    if np.vdot(eta, bias) > lag_rhs + tol * (1 + lag_rhs) or a * np.vdot(
        eta, steps
    ) > descent_rhs + tol * (1 + abs(descent_rhs)):
        raise ArithmeticError(f"超过加权误差界或累积下降界 {method}, {schedule}, T={T}")
    # 恒步长的点态偏差界不直接套用到变步长。
    mean_bound = ""
    bias_bound = ""
    if schedule != "decay":
        bias_bound = B * eta[0] * BETA**2 / (1 - BETA)
        mean_bound = f[0] / (a * eta[0] * T) + ((a + B) * bias_bound + eta[0] * B**2 / 2) / a
        checks.extend([bias.max() - bias_bound, steps.mean() - mean_bound])
    if not np.all(np.isfinite(checks)) or np.max(checks) > tol:
        raise ArithmeticError(f"不等式未在指定容差内成立 {method}, {schedule}, T={T}, {checks}")

    summary = {
        "method": method,
        "schedule": schedule,
        "T": T,
        "eta_first": eta[0],
        "eta_last": eta[-1],
        "f_init": f[0],
        "grad_init": grad[0],
        "grad_mean": steps.mean(),
        "grad_min": steps.min(),
        "grad_end": grad[-1],
        "f_end": f[-1],
        "error_end": NORM(W - target),
        "sqrtT_mean": np.sqrt(T) * steps.mean(),
        "tail_n": tail.size,
        "tail_mean": tail.mean(),
        "tail_min": tail.min(),
        "tail_max": tail.max(),
        "f_tail_mean": f[:-1][-TAIL:].mean(),
        "f_up_steps": int(np.sum(np.diff(f) > 0)),
        "max_op": op.max(),
        "max_fro": fro.max(),
        "min_h_align": align.min(),
        "max_bias": bias.max(),
        "bias_bound": bias_bound,
        "mean_bound": mean_bound,
        "max_alignment_gap": align_gap.max(),
        "max_smooth_gap": smooth_gap.max(),
        "max_abs_identity_error": np.abs(exact_error).max(),
    }
    return summary, f, grad


def experiment(out):
    A, target = problem()
    check_operators(A, target)
    out.mkdir(parents=True, exist_ok=True)
    np.savetxt(out / "matrix_A.csv", A, fmt="%.17g", delimiter=",")
    np.savetxt(out / "matrix_target.csv", target, fmt="%.17g", delimiter=",")
    rows = []
    traces = {"t": np.arange(TRACE_T + 1)}
    runs = [(method, "budget", T) for method in ("ns5", "svd") for T in BUDGETS]
    runs += [("ns5", key, TRACE_T) for key in ("fixed", "decay")]
    for method, schedule, T in runs:
        row, f, grad = run(A, target, method, schedule, T)
        rows.append(row)
        if T == TRACE_T:
            traces[f"{method}_{schedule}_f"] = f
            traces[f"{method}_{schedule}_grad"] = grad
        print(
            f"{method:3} {schedule:6} T={T:5d}  mean={row['grad_mean']:.8e}  "
            f"end={row['grad_end']:.8e}  f_end={row['f_end']:.8e}",
            flush=True,
        )
    with (out / "matrix_summary.csv").open("w", encoding="utf-8", newline="") as h:
        writer = csv.DictWriter(h, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    with (out / "matrix_trace.csv").open("w", encoding="utf-8", newline="") as h:
        writer = csv.writer(h)
        writer.writerow(traces)
        writer.writerows(zip(*traces.values()))
    check_saved(out)


def check_saved(out):
    """独立从 CSV 重算拟合斜率与代表性轨迹的统计量。"""
    with (out / "matrix_summary.csv").open("r", encoding="utf-8", newline="") as h:
        rows = list(csv.DictReader(h))
    tr = np.genfromtxt(out / "matrix_trace.csv", delimiter=",", names=True)
    np.testing.assert_array_equal(tr["t"], np.arange(TRACE_T + 1))
    for method in ("ns5", "svd"):
        group = [r for r in rows if r["method"] == method and r["schedule"] == "budget"]
        T = np.array([int(r["T"]) for r in group])
        np.testing.assert_array_equal(T, BUDGETS)
        y = np.array([float(r["grad_mean"]) for r in group])
        slope, _ = np.polyfit(np.log(T), np.log(y), 1)
        print(f"{method}: log-log slope = {slope:.8f}")
    for row in rows:
        if int(row["T"]) != TRACE_T:
            continue
        key = row["method"] + "_" + row["schedule"]
        y, f = tr[key + "_grad"], tr[key + "_f"]
        values = {
            "grad_mean": y[:-1].mean(),
            "grad_end": y[-1],
            "grad_min": y[:-1].min(),
            "tail_mean": y[:-1][-TAIL:].mean(),
            "f_end": f[-1],
            "f_up_steps": np.count_nonzero(np.diff(f) > 0),
        }
        for col, value in values.items():
            np.testing.assert_allclose(float(row[col]), value, rtol=1e-13, atol=1e-15)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--check", action="store_true", help="仅读取已有 CSV 并复算统计量")
    args = parser.parse_args()
    if args.check:
        check_saved(args.out)
    else:
        experiment(args.out)

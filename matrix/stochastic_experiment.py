"""加入高斯梯度噪声的矩阵实验。每个预算从同一起点重启，两种动量使用配对噪声。"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

# matrix_experiment 在首次导入 NumPy 前将 BLAS 线程数设为 1。
# isort: off
from matrix_experiment import P, Q, R, ns5, problem
import numpy as np
# isort: on

BUDGETS = [2**k for k in range(8, 15)]
SEEDS = list(range(10001, 10017))
MODES = ("scheduled", "fixed")
SIGMA = 0.1
METRICS = (
    "grad_mean",
    "tail_mean",
    "tail1024_mean",
    "grad_end",
    "f_end",
    "noise_rms",
    "filtered_noise_rms",
    "drift_rms",
)


def fro(X):
    return np.sqrt(np.einsum("...ij,...ij->...", X, X))


def ns5_batch(H):
    """各实验分别归一化。最后两维是 16×32 矩阵。"""
    hn = fro(H)[..., None, None]
    X = np.divide(H, hn, out=np.zeros_like(H), where=hn != 0)
    for _ in range(5):
        S = X @ X.swapaxes(-1, -2)
        X = P * X + (Q * S + R * (S @ S)) @ X
    return X


def parameters(T):
    return np.array([1 - T ** (-0.5), 0.9]), 0.25 * T ** (-0.75)


def noise_stream(T, shape):
    """数组的四个维度依次为时间、轨迹编号、行和列。两个动量方案共享同一份输入噪声。"""
    rngs = [np.random.Generator(np.random.PCG64(seed)) for seed in SEEDS]
    scale = SIGMA / np.sqrt(np.prod(shape))
    for start in range(0, T, 128):
        size = (min(128, T - start), *shape)
        block = np.stack([gen.standard_normal(size) for gen in rngs], axis=1)
        yield from block * scale


def noise_prediction(T, beta):
    """返回各时点 E||Σw_{tj}ξ_{t-j}||² 的均值的平方根。"""
    t = np.arange(T)
    sum_sq = (1 - beta**2) ** 2 + (1 - beta) ** 2 * beta**4 * (1 - beta ** (2 * t)) / (1 - beta**2)
    return SIGMA * np.sqrt(np.mean(sum_sq / (1 - beta ** (t + 2)) ** 2))


def verify_prefix(A, target, T, prefix):
    """在第一条噪声序列上逐矩阵执行 NS5，独立复算前四步。"""
    betas, eta = parameters(T)
    for i, beta in enumerate(betas):
        rng = np.random.Generator(np.random.PCG64(SEEDS[0]))
        W, M = np.zeros_like(target), np.zeros_like(target)
        for t, saved in enumerate(prefix):
            noise = rng.standard_normal(target.shape) * (SIGMA / np.sqrt(target.size))
            G = A @ (W - target) + noise
            M = beta * M + (1 - beta) * G
            H = (1 - beta) * G + beta * M
            W -= eta * ns5(H)
            np.testing.assert_allclose(
                saved[i], W, rtol=1e-10, atol=1e-13, err_msg=f"T={T}, t={t}, beta={beta}"
            )


def simulate(T, A, target):
    betas, eta = parameters(T)
    beta = betas[:, None, None, None]
    shape = (len(MODES), len(SEEDS))
    W = np.zeros((*shape, *target.shape))
    M, M_noise = np.zeros_like(W), np.zeros_like(W)
    grad = np.empty((T, *shape))
    noise_sq = np.zeros(len(SEEDS))
    filtered_sq, drift_sq = np.zeros(shape), np.zeros(shape)
    max_fro, min_align = np.zeros(shape), np.full(shape, np.inf)
    prefix = []
    for t, xi in enumerate(noise_stream(T, target.shape)):
        g = A @ (W - target)
        grad[t] = fro(g)
        G = g + xi
        M = beta * M + (1 - beta) * G
        H = (1 - beta) * G + beta * M
        D = ns5_batch(H)
        # 只作误差分解，M_noise 不参与参数更新。
        M_noise = beta * M_noise + (1 - beta) * xi
        c = 1 - beta ** (t + 2)
        Z = ((1 - beta) * xi + beta * M_noise) / c
        noise_sq += fro(xi) ** 2
        filtered_sq += fro(Z) ** 2
        drift_sq += fro(H / c - Z - g) ** 2
        max_fro = np.maximum(max_fro, fro(D))
        h = fro(H)
        product = np.einsum("...ij,...ij->...", H, D)
        ratio = np.divide(product, h, out=np.full_like(h, np.inf), where=h != 0)
        min_align = np.minimum(min_align, ratio)
        W -= eta * D
        if t < 4:
            prefix.append(W[:, 0].copy())

    verify_prefix(A, target, T, prefix)
    E = W - target
    g_end = A @ E
    metrics = {
        "grad_mean": grad.mean(axis=0),
        "tail_mean": grad[3 * T // 4 :].mean(axis=0),
        "tail1024_mean": grad[-1024:].mean(axis=0),
        "grad_end": fro(g_end),
        "f_end": 0.5 * np.einsum("...ij,...ij->...", E, g_end),
        "noise_rms": np.broadcast_to(np.sqrt(noise_sq / T), shape),
        "filtered_noise_rms": np.sqrt(filtered_sq / T),
        "drift_rms": np.sqrt(drift_sq / T),
        "max_fro": max_fro,
        "min_h_align": min_align,
    }
    rows = []
    for i, name in enumerate(MODES):
        for j, seed in enumerate(SEEDS):
            values = {k: val[i, j] for k, val in metrics.items()}
            rows.append(
                dict(
                    mode=name,
                    T=T,
                    beta=betas[i],
                    eta=eta,
                    sigma=SIGMA,
                    seed=seed,
                    tail_n=T // 4,
                    **values,
                )
            )
    return rows


def summarize(rows):
    """先按每次运行统计，再对 16 条轨迹取均值及样本标准差。"""
    summary = []
    if len(rows) != len(BUDGETS) * len(SEEDS) * len(MODES):
        raise ValueError("实验组数有误")
    for T in BUDGETS:
        betas, eta = parameters(T)
        noise_ref = None
        for i, mode in enumerate(MODES):
            group = [r for r in rows if int(r["T"]) == T and r["mode"] == mode]
            group.sort(key=lambda row: int(row["seed"]))
            np.testing.assert_array_equal([int(r["seed"]) for r in group], SEEDS)

            def values(k, sample=group):
                return np.array([float(r[k]) for r in sample])

            for k, expected in {
                "beta": betas[i],
                "eta": eta,
                "sigma": SIGMA,
                "tail_n": T // 4,
            }.items():
                np.testing.assert_allclose(values(k), expected, rtol=1e-14)
            if noise_ref is None:
                noise_ref = values("noise_rms")
            np.testing.assert_array_equal(noise_ref, values("noise_rms"))
            np.testing.assert_allclose(noise_ref, SIGMA, rtol=0.025)
            prediction = noise_prediction(T, betas[i])
            pooled = np.sqrt(np.mean(values("filtered_noise_rms") ** 2))
            np.testing.assert_allclose(pooled, prediction, rtol=0.04)
            if not (
                values("min_h_align").min() >= 0.68 - 1e-12
                and values("max_fro").max() <= 4.84 + 1e-12
            ):
                raise ArithmeticError("方向不满足理论界")
            row = {
                "mode": mode,
                "T": T,
                "beta": betas[i],
                "eta": eta,
                "sigma": SIGMA,
                "n_seeds": len(group),
                "tail_n": T // 4,
            }
            for k in METRICS:
                x = values(k)
                if not np.isfinite(x).all() or np.min(x) < 0:
                    raise ValueError(k)
                row[k] = x.mean()
                row[k + "_sd"] = x.std(ddof=1)
            row["noise_predicted_rms"] = prediction
            row["noise_filtered_pooled_rms"] = pooled
            summary.append(row)
    return summary


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def check_saved(out):
    with (out / "stochastic_seeds.csv").open("r", encoding="utf-8", newline="") as f:
        summary = summarize(list(csv.DictReader(f)))
    with (out / "stochastic_summary.csv").open("r", encoding="utf-8", newline="") as f:
        saved = list(csv.DictReader(f))
    for ref, got in zip(summary, saved, strict=True):
        if got["mode"] != ref["mode"]:
            raise ValueError("动量方案顺序有误")
        for k, v in ref.items():
            if k != "mode":
                np.testing.assert_allclose(float(got[k]), v, rtol=1e-12, atol=1e-15)
    for mode in MODES:
        group = [r for r in summary if r["mode"] == mode]
        x = np.log([r["T"] for r in group])
        y = np.log([r["grad_mean"] for r in group])
        print(f"{mode}: empirical log-log slope = {np.polyfit(x, y, 1)[0]:.8f}")


def experiment(out):
    A, target = problem()
    np.testing.assert_array_equal(ns5_batch(np.zeros_like(target)), np.zeros_like(target))
    rows = []
    for T in BUDGETS:
        group = simulate(T, A, target)
        rows.extend(group)
        for mode in MODES:
            y = np.array([r["grad_mean"] for r in group if r["mode"] == mode])
            print(f"T={T:5d} {mode:9s} mean={y.mean():.9f} sd={y.std(ddof=1):.9f}", flush=True)
    summary = summarize(rows)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "stochastic_seeds.csv", rows)
    write_csv(out / "stochastic_summary.csv", summary)
    check_saved(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--check", action="store_true", help="从各条轨迹的 CSV 记录复算统计量")
    args = parser.parse_args()
    if args.check:
        check_saved(args.out)
    else:
        experiment(args.out)

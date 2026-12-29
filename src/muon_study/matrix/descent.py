"""分解矩阵二次函数的下降量，复算 16384 步的实验记录。"""

import csv
from pathlib import Path

import numpy as np

from ..paths import MATRIX_RESULTS
from . import deterministic as mx
from . import stochastic
from .optimizers import NORM, ns5, polar

T = mx.TRACE_T
INPUT_FILES = (
    "matrix_A.csv",
    "matrix_target.csv",
    "matrix_summary.csv",
    "matrix_trace.csv",
    "stochastic_summary.csv",
    "stochastic_seeds.csv",
)


def input_directory(out: Path) -> Path:
    """Never combine a partial rerun with the published measurements."""
    local = any((out / name).exists() for name in INPUT_FILES)
    source = out if local else MATRIX_RESULTS
    missing = [name for name in INPUT_FILES if not (source / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"{source} 缺少 {', '.join(missing)}。"
            "请在同一目录完成 run_matrix.py 和 run_stochastic.py 两组实验。"
        )
    return source


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if int(r["T"]) == T]


def save(path, records):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


def replay(A, target, ref, trace):
    method = ref["method"]
    direction = {"ns5": ns5, "svd": polar}[method]
    beta, eta = mx.BETA, mx.stepsizes(T, "budget")[0]
    W, M = np.zeros_like(target), np.zeros_like(target)
    f, grad = np.empty(T + 1), np.empty(T + 1)
    dot, q = np.empty(T), np.empty(T)
    for t in range(T + 1):
        E = W - target
        g = A @ E
        f[t], grad[t] = 0.5 * np.vdot(E, g), NORM(g)
        if t == T:
            break
        M = beta * M + (1 - beta) * g
        H = (1 - beta) * g + beta * M
        D = direction(H)
        dot[t], q[t] = np.vdot(g, D), np.vdot(D, A @ D)
        W -= eta * D

    # The last point enters the decrease but not the mean gradient norm.
    for key, x in [("grad", grad), ("f", f)]:
        np.testing.assert_allclose(x, trace[f"{method}_budget_{key}"], rtol=1e-11, atol=1e-15)
    mean = grad[:-1].mean()
    keys = ["eta_first", "eta_last", "f_init", "f_end", "grad_mean"]
    np.testing.assert_allclose(
        [eta, eta, f[0], f[-1], mean], [float(ref[k]) for k in keys], rtol=1e-12, atol=1e-15
    )
    linear, quadratic = eta * dot, 0.5 * eta**2 * q
    np.testing.assert_allclose(-np.diff(f), linear - quadratic, atol=2e-15, rtol=1e-11)
    if method == "svd":
        np.testing.assert_allclose(q, np.trace(A), rtol=1e-12)

    # P is the gradient-norm-weighted projection of D onto the unit gradient.
    P = dot.sum() / grad[:-1].sum()
    drop_term = (f[0] - f[-1]) / (T * eta * P)
    curvature_term = eta * q.mean() / (2 * P)
    np.testing.assert_allclose(drop_term + curvature_term, mean, rtol=1e-12)
    return {
        "method": method,
        "T": T,
        "eta": eta,
        "projection": P,
        "mean_q": q.mean(),
        "mean_linear_drop": linear.mean(),
        "mean_quadratic_cost": quadratic.mean(),
        "grad_drop_term": drop_term,
        "grad_curvature_term": curvature_term,
        "grad_mean": mean,
    }


def noise_bounds(source, f0):
    # Recompute the summary from all paired trajectories before using it.
    stochastic.check_saved(source)
    summary = rows(source / "stochastic_summary.csv")
    if sorted(r["mode"] for r in summary) != ["fixed", "scheduled"]:
        raise ValueError("Expected both momentum settings at T = 16384.")
    B = 1.21 * np.sqrt(min(mx.ROWS, mx.COLS))
    records = []
    for r in summary:
        eta, mean, end = (float(r[k]) for k in ("eta", "grad_mean", "f_end"))
        z, lag = (float(r[k]) for k in ("filtered_noise_rms", "drift_rms"))
        # Sum over all steps and runs. For this A, 0 <= <D, A D> <= B^2.
        lower = (f0 - end) / (T * eta * mean)
        upper = lower + eta * B**2 / (2 * mean)
        # Each RMS is computed over time, then averaged over the paired runs.
        records.append(
            {
                "mode": r["mode"],
                "T": T,
                "beta": r["beta"],
                "eta": eta,
                "projection_lower": lower,
                "projection_upper": upper,
                "error_rms_lower": abs(z - lag),
                "error_rms_upper": z + lag,
            }
        )
    return records


def analyze(out: Path):
    source = input_directory(out)
    print(f"从 {source.resolve()} 读取矩阵实验记录")
    A = np.loadtxt(source / "matrix_A.csv", delimiter=",")
    target = np.loadtxt(source / "matrix_target.csv", delimiter=",")
    for actual, expected in zip((A, target), mx.problem(), strict=True):
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-15)
    mx.check_saved(source)
    refs = [r for r in rows(source / "matrix_summary.csv") if r["schedule"] == "budget"]
    if sorted(r["method"] for r in refs) != ["ns5", "svd"]:
        raise ValueError("Expected both deterministic methods at T = 16384.")
    trace = np.genfromtxt(source / "matrix_trace.csv", delimiter=",", names=True)
    np.testing.assert_array_equal(trace["t"], np.arange(T + 1))
    bounds = noise_bounds(source, float(refs[0]["f_init"]))
    terms = [replay(A, target, r, trace) for r in refs]
    out.mkdir(parents=True, exist_ok=True)
    save(out / "descent_terms.csv", terms)
    save(out / "descent_bounds.csv", bounds)

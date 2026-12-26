"""Decompose the quadratic decrease at T = 16384 and check the saved runs."""

import argparse
import csv
from pathlib import Path

# Import the experiment first to set its BLAS thread count.
# isort: off
import matrix_experiment as mx
import numpy as np
# isort: on

T = mx.TRACE_T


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
    direction = {"ns5": mx.ns5, "svd": mx.polar}[method]
    beta, eta = mx.BETA, mx.stepsizes(T, "budget")[0]
    W, M = np.zeros_like(target), np.zeros_like(target)
    f, grad = np.empty(T + 1), np.empty(T + 1)
    dot, q = np.empty(T), np.empty(T)
    for t in range(T + 1):
        E = W - target
        g = A @ E
        f[t], grad[t] = 0.5 * np.vdot(E, g), mx.NORM(g)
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
    return dict(
        method=method,
        T=T,
        eta=eta,
        projection=P,
        mean_q=q.mean(),
        mean_linear_drop=linear.mean(),
        mean_quadratic_cost=quadratic.mean(),
        grad_drop_term=drop_term,
        grad_curvature_term=curvature_term,
        grad_mean=mean,
    )


def noise_bounds(source, f0):
    summary = rows(source / "stochastic_summary.csv")
    if sorted(r["mode"] for r in summary) != ["fixed", "scheduled"]:
        raise ValueError("Expected both momentum settings at T = 16384.")
    raw = source / "stochastic_seeds.csv"
    seeds = rows(raw) if raw.exists() else None
    B = 1.21 * np.sqrt(min(mx.ROWS, mx.COLS))
    records = []
    for r in summary:
        if seeds is not None:
            group = [s for s in seeds if s["mode"] == r["mode"]]
            if len(group) != int(r["n_seeds"]):
                raise ValueError("Unexpected number of stochastic runs.")
            for k in ("grad_mean", "f_end", "filtered_noise_rms", "drift_rms"):
                np.testing.assert_allclose(
                    np.mean([float(s[k]) for s in group]), float(r[k]), rtol=1e-12
                )
        eta, mean, end = (float(r[k]) for k in ("eta", "grad_mean", "f_end"))
        z, lag = (float(r[k]) for k in ("filtered_noise_rms", "drift_rms"))
        # Sum over all steps and runs. For this A, 0 <= <D, A D> <= B^2.
        lower = (f0 - end) / (T * eta * mean)
        upper = lower + eta * B**2 / (2 * mean)
        # Each RMS is computed over time, then averaged over the paired runs.
        records.append(
            dict(
                mode=r["mode"],
                T=T,
                beta=r["beta"],
                eta=eta,
                projection_lower=lower,
                projection_upper=upper,
                error_rms_lower=abs(z - lag),
                error_rms_upper=z + lag,
            )
        )
    return records


def main(out):
    # Prefer a local rerun in --out. Otherwise check the bundled reference data.
    source = out if (out / "matrix_summary.csv").exists() else Path(mx.__file__).parent / "results"
    refs = [r for r in rows(source / "matrix_summary.csv") if r["schedule"] == "budget"]
    if sorted(r["method"] for r in refs) != ["ns5", "svd"]:
        raise ValueError("Expected both deterministic methods at T = 16384.")
    trace = np.genfromtxt(source / "matrix_trace.csv", delimiter=",", names=True)
    np.testing.assert_array_equal(trace["t"], np.arange(T + 1))
    A, target = mx.problem()
    terms = [replay(A, target, r, trace) for r in refs]
    out.mkdir(parents=True, exist_ok=True)
    save(out / "descent_terms.csv", terms)
    if (source / "stochastic_summary.csv").exists():
        save(out / "descent_bounds.csv", noise_bounds(source, float(refs[0]["f_init"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
    main(parser.parse_args().out)

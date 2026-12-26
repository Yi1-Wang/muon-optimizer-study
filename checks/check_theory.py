"""Independent arithmetic checks for the single-block Muon analysis.

Run with Python 3 and NumPy. Only the polynomial enclosure uses exact rational
arithmetic. The floating-point tests check indexing and constants on examples.
"""

import math
from fractions import Fraction as Q

import numpy as np

A, B, C = Q("3.4445"), Q("-4.775"), Q("2.0315")
LO, HI = Q("0.68"), Q("1.21")


def p(x):
    return A * x + B * x**3 + C * x**5


def dp(x):
    return A + 3 * B * x * x + 5 * C * x**4


def scalar_check():
    for left, right, low, high, direction in [
        ("0.554528", "0.554529", "1.20236", "1.20238", -1),
        ("1.050136", "1.050137", "0.68181", "0.68185", 1),
    ]:
        l, u = Q(left), Q(right)
        assert direction * dp(l) < 0 < direction * dp(u)
        minimum = A * l + B * u**3 + C * l**5
        maximum = A * u + B * l**3 + C * u**5
        assert LO < Q(low) < minimum < maximum < Q(high) < HI
        print(f"p' root in ({l!s}, {u!s}), p in ({float(minimum):.10f}, {float(maximum):.10f})")
    # p' is a quadratic in x**2. The two intervals exhaust its positive roots.
    assert LO < p(LO) < HI and LO < p(HI) < HI
    assert A + B * LO**2 > 1 and B + C * HI**2 < 0
    x = 1.0
    for _ in range(5):
        x = float(p(x))
    print(f"p^5(1) = {x:.12f}; Frobenius cap {float(A**5):.12f}")


def weights_check():
    for beta in (0.0, 0.3, 0.9, 0.95, 0.999, 0.99999):
        for t in (0, 1, 2, 9, 31, 127, 2047):
            lags = np.arange(t + 1)
            coeff = (1 - beta) * beta ** (lags + 1)
            coeff[0] += 1 - beta
            c = 1 - beta ** (t + 2)
            w = coeff / c
            assert abs(w.sum() - 1.0) < 6e-12
            assert np.allclose(
                w[1:][::-1].cumsum()[::-1],
                (beta ** (lags[1:] + 1) - beta ** (t + 2)) / c,
                rtol=1.0e-9,
                atol=2.0e-11,
            )
            assert w @ lags <= beta**2 / (1 - beta) + 1.0e-12
            assert w @ w <= w[0] + 1.0e-11
            assert w[0] <= 1 - beta**2 + 2 / (t + 2) + 1.0e-11


def ns(mat, eps):
    n = np.linalg.norm(mat)
    if not n:
        return np.zeros_like(mat)
    x = mat / (n + eps)
    for _ in range(5):
        k = x @ x.T
        x = 3.4445 * x + (-4.775 * k + 2.0315 * k @ k) @ x
    return x


def phi(s, delta):
    return s * s / (s + delta) if s else 0.0


def path_check(seed, shape, beta, eps):
    """f(W)=sum(1-cos(W))+0.05||W||_F^2, L=1.1, f_inf=0."""
    rng = np.random.default_rng(seed)
    W = 2 * rng.normal(size=shape)
    m = np.zeros_like(W)
    L, a = 1.1, float(LO)
    bound = float(HI) * np.sqrt(min(shape))
    cost = bound**2 / 2 + (a + bound) * bound * beta**2 / (1 - beta)
    delta = eps / (1 - beta**2)
    f = lambda x: np.sum(1 - np.cos(x) + 0.05 * x * x)
    f0 = f(W)
    eta_sq, weighted, lag, tracking = 0.0, 0.0, 0.0, 0.0
    for t in range(160):
        eta = rng.uniform(0.5, 2.0) / (t + 1) ** 0.72
        g = np.sin(W) + 0.1 * W
        m = beta * m + (1 - beta) * g
        h = (1 - beta) * g + beta * m
        v = h / (1 - beta ** (t + 2))
        D = ns(h, eps)
        err = np.linalg.norm(v - g)
        assert np.linalg.norm(D) <= bound + 1.0e-11
        assert np.sum(v * D) >= a * phi(np.linalg.norm(v), delta) - 1.0e-11
        assert np.sum(g * D) >= a * phi(np.linalg.norm(g), delta) - (a + bound) * err - 1.0e-11
        assert err <= L * bound * lag + 1.0e-10
        lag = beta * lag + beta**2 * eta
        weighted += eta * phi(np.linalg.norm(g), delta)
        eta_sq += eta**2
        tracking += eta * err
        assert tracking <= L * bound * beta**2 / (1 - beta) * eta_sq + 1.0e-10
        W = W - eta * D
        assert a * weighted <= f0 - f(W) + L * cost * eta_sq + 1.0e-10
    assert math.isfinite(weighted)


if __name__ == "__main__":
    scalar_check()
    weights_check()
    count = 0
    for shape in ((1, 1), (3, 7), (7, 3), (10, 10)):
        for beta in (0.0, 0.1, 0.9, 0.95, 0.99999):
            for eps in (0.0, 1.0e-7, 0.1):
                path_check(4000 + count, shape, beta, eps)
                count += 1
    print(
        f"Passed exact scalar checks, weight checks, and {count} nonconvex paths ({count * 160} updates)."
    )

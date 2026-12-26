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


def spectral_examples():
    """The actual five-step direction can leave the spectral unit ball."""
    identity = np.eye(2)
    coeff = np.linalg.norm(ns(identity, 0.0), 2)
    assert 1.10805 < coeff < 1.10815
    diag = ns(np.diag([10.0, 1.0]), 0.0)
    np.testing.assert_allclose(np.diag(diag), [0.7020, 0.7087], rtol=0, atol=5e-5)
    print(f"Spectral norm at I_2: {coeff:.10f}")


def stabilized_bound(shape, beta, eps, fraction):
    """Verify the squared and cubic bounds, including the upper step endpoint.

    f(W)=||W||_F^2/2, so that g=W, L=1 and f_inf=0. The iteration
    uses H, not V, to normalize the matrix when eps is positive.
    """
    rng = np.random.default_rng(4751)
    w = eps * 1e-3 * rng.normal(size=shape)
    m = np.zeros_like(w)
    K, a = float(A**5), float(LO)
    b = beta**2 / (1 - beta)
    eta = fraction * eps / (K * (0.5 + b))
    initial = np.vdot(w, w) / 2
    tolerance = 1e-11 * initial
    squared = cubic = lag_sum = lag = 0.0
    for t in range(128):
        # Stop at the edge of the normal float64 range. Subnormal states
        # no longer retain the precision needed for relative error checks.
        if max(np.abs(w).max(), beta * np.abs(m).max()) < np.finfo(w.dtype).tiny:
            break
        m = beta * m + (1 - beta) * w
        h = (1 - beta) * w + beta * m
        v = h / (1 - beta ** (t + 2))
        d = ns(h, eps)
        # For beta=0 and a half-bound step the error can fall below
        # 1e-160 in a few steps. Scale both vectors before squaring.
        scale = float(np.abs(v).max())
        if scale == 0:
            assert not d.any()
            q = 0.0
        else:
            vs, ds = v / scale, d / scale
            qs, vsnorm = np.linalg.norm(ds), np.linalg.norm(vs)
            q, vnorm = scale * qs, scale * vsnorm
            assert a * vsnorm / (vnorm + eps / (1 - beta**2)) <= qs * (1 + 1e-12)
            assert qs <= K * vsnorm / eps * (1 + 1e-12)
            assert (eps / K) * qs**2 * (1 + q / K) <= np.vdot(ds, vs) * (1 + 1e-12)
        err = math.hypot(*(v - w).flat)
        assert err <= eta * lag + 1e-12 * eps
        lag = beta * lag + beta**2 * q
        lag_sum += eta * err * q
        squared += q**2
        cubic += q**3
        assert lag_sum <= eta**2 * b * squared + tolerance
        w = w - eta * d
        bound = eta * (eps / K - eta * (0.5 + b)) * squared + eta * eps / K**2 * cubic
        assert bound <= initial - np.vdot(w, w) / 2 + tolerance


def two_cycle_check(beta):
    """Exact scalar parameter alternation with zero stabilizer, and local recursion."""
    eta = 0.025
    magnitude = eta * ns(np.ones((1, 1)), 0)[0, 0] * 0.5
    weight, momentum = magnitude, 0.0
    for t in range(64):
        assert abs(weight - (-1) ** t * magnitude) < 1e-14
        momentum = beta * momentum + (1 - beta) * weight
        h = (1 - beta) * weight + beta * momentum
        weight -= eta * ns(np.array([[h]]), 0)[0, 0]

    # Recover the same scalar H recursion at the critical step with eps>0.
    eps, K = 1e-7, float(A**5)
    eta = 2 * (1 + beta) * eps / (K * (1 - beta) * (1 + 2 * beta))

    def direction(h):
        return ns(np.array([[h]]), eps)[0, 0]

    def F(h):
        return h - eta * (1 - beta) * direction(h)

    weight, momentum = eps * 1e-4, eps * 3e-5
    corrected = []
    for _ in range(128):
        momentum = (1 - beta) * weight + beta * momentum
        h = (1 - beta) * weight + beta * momentum
        corrected.append(h)
        if len(corrected) > 1:
            assert abs((1 - beta) * weight - h + beta * F(corrected[-2])) <= eps * 1e-12
        if len(corrected) > 2:
            predicted = (1 + beta) * F(corrected[-2]) - beta * F(corrected[-3])
            assert abs(predicted - h) <= eps * 1e-12
        if h:
            assert -1 / (1 + 2 * beta) < F(h) / h < 0
        weight -= eta * direction(h)
    radii = np.maximum(np.abs(corrected[1:]), np.abs(corrected[:-1]))
    assert np.all(radii[2:] < radii[:-2])


def ns(mat, eps):
    n = math.hypot(*mat.flat)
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
    spectral_examples()
    for beta in [0.0, 0.3, 0.9, 0.95, 0.99]:
        two_cycle_check(beta)
        for shape in [(1, 1), (3, 5), (9, 2)]:
            for eps in [1e-7, 0.1]:
                for fraction in [0.5, 1.0]:
                    stabilized_bound(shape, beta, eps, fraction)
    print("Passed 60 positive-stabilizer paths, zero-stabilizer cycles and critical recursions.")
    count = 0
    for shape in ((1, 1), (3, 7), (7, 3), (10, 10)):
        for beta in (0.0, 0.1, 0.9, 0.95, 0.99999):
            for eps in (0.0, 1.0e-7, 0.1):
                path_check(4000 + count, shape, beta, eps)
                count += 1
    print(
        f"Passed exact scalar checks, weight checks, and {count} nonconvex paths ({count * 160} updates)."
    )

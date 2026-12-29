"""矩阵实验中的五步 Newton–Schulz 迭代和精确极因子。"""

import numpy as np

P, Q, R = 3.4445, -4.7750, 2.0315
NORM = np.linalg.norm


def _needs_scaling(norm):
    # 若平方和落入次正规数区间，非零范数也可能已经损失精度。
    return ~np.isfinite(norm) | (norm < np.sqrt(np.finfo(norm.dtype).tiny))


def _scaled_unit(H):
    """先将每个非零矩阵的最大元素绝对值缩至 1，再按 Frobenius 范数归一化。"""
    scale = np.max(np.abs(H), axis=(-2, -1), keepdims=True, initial=0)
    if not np.all(np.isfinite(scale)):
        raise ValueError("动量矩阵含有非有限元素")
    X = np.divide(H, scale, out=np.zeros_like(H), where=scale != 0)
    return np.divide(X, fro(X)[..., None, None], out=X, where=scale != 0)


def ns5(H):
    """宽矩阵用左 Gram 矩阵，竖长矩阵先转置。"""
    if H.shape[0] > H.shape[1]:
        return ns5(H.T).T
    if H.dtype.kind in "iub":
        H = H.astype(float)
    with np.errstate(over="ignore", under="ignore"):
        norm = NORM(H)
        X = _scaled_unit(H) if _needs_scaling(norm) else H / norm
    for _ in range(5):
        S = X @ X.T
        X = P * X + (Q * S + R * (S @ S)) @ X
    return X


def polar(H):
    """数值秩内的极因子。秩亏时将零奇异值对应分量置零。"""
    if not np.isfinite(H).all():
        raise ValueError("动量矩阵含有非有限元素")
    with np.errstate(over="ignore", under="ignore"):
        U, s, Vt = np.linalg.svd(H, full_matrices=False)
        # 即使每个元素有限，最大奇异值仍可能超出浮点数范围。
        if s[0] != 0 and _needs_scaling(s[0]):
            U, s, Vt = np.linalg.svd(_scaled_unit(H), full_matrices=False)
    keep = s > s[0] * (max(H.shape) * np.finfo(s.dtype).eps)
    return U[:, keep] @ Vt[keep]


def fro(X):
    return np.sqrt(np.einsum("...ij,...ij->...", X, X))


def ns5_batch(H):
    """各实验分别归一化。最后两维是 16×32 矩阵。"""
    if H.dtype.kind in "iub":
        H = H.astype(float)
    with np.errstate(over="ignore", under="ignore"):
        hn = fro(H)
        mask = _needs_scaling(hn)
        X = np.divide(H, hn[..., None, None], out=np.zeros_like(H), where=~mask[..., None, None])
        if np.any(mask):
            X[mask] = _scaled_unit(H[mask])
    for _ in range(5):
        S = X @ X.swapaxes(-1, -2)
        X = P * X + (Q * S + R * (S @ S)) @ X
    return X

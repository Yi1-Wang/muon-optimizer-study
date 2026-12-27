"""矩阵实验中的五步 Newton–Schulz 迭代和精确极因子。"""

import numpy as np

P, Q, R = 3.4445, -4.7750, 2.0315
NORM = np.linalg.norm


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

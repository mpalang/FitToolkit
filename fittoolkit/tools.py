"""
Created on Sun Jul 26 11:11:23 2026

@author: moritzpalang
"""
from dataclasses import dataclass

import numpy as np

# from collections.abc import Callable
# from dataclasses import dataclass


# =============================================================================
# Convolute Functions with irf
# =============================================================================
# def convolve(y, irf):
#     """
#     Takes two np.arrays and convolves them and outputs an np.array of length len(y)
#     """
#     irf = np.asarray(irf, dtype=float)
#     irf = irf / np.sum(irf) #normalize convolution function
#     y_conv = np.convolve(y, irf, mode="full")
#     # center kernel
#     k = len(irf) // 2
#     return y_conv[k:k + len(y)]


def convolve(x, y, irf, edge="edge"):
    """
    Convolve y(x) with irf on an arbitrary, possibly non-uniform grid x.

    irf  : callable, irf(d) -> weight at offset d = x_i - x_j
           e.g. lambda d: np.exp(-(d - x0)**2 / (2*s**2))
    edge : 'edge' renormalises each row, compensating kernel truncation at the
           boundaries; 'zero' does not (and then irf must have unit area).
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if x.ndim != 1 or y.shape != x.shape:
        raise ValueError("x and y must be 1-D and the same length")
    if np.any(np.diff(x) <= 0):
        raise ValueError("x must be strictly increasing")

    w = np.empty_like(x)  # trapezoid weights, non-uniform ok
    w[1:-1] = (x[2:] - x[:-2]) / 2
    w[0] = (x[1] - x[0]) / 2
    w[-1] = (x[-1] - x[-2]) / 2

    K = irf(x[:, None] - x[None, :]) * w
    if edge == "edge":
        s = K.sum(axis=1, keepdims=True)
        if np.any(s == 0):
            rows = np.where(s.ravel() == 0)[0]
            d = np.linspace(-100, 100, 4001)
            raise ValueError(
                f"irf has no support on this grid: {len(rows)} rows, "
                f"e.g. x={x[rows[:3]]}, irf(0)={irf(0.0)}.\n"
                f"peak at d = {d[np.argmax(irf(d))]}"
            )
        K = K / s
    elif edge != "zero":
        raise ValueError("edge must be 'edge' or 'zero'")
    return K @ y


@dataclass(frozen=True)
class SVDResult:
    U: np.ndarray # (nx, k) e.g. kinetics
    S: np.ndarray # (k, ) singular values
    Vt: np.ndarray # (ny, k) e.g. spectra (transposed)

    @classmethod
    def from_matrix(cls, Z, k=None):
        U, S, Vt = np.linalg.svd(Z, full_matrices=False)
        return cls(U[:, :k], S[:k], Vt[:k, :])

    def reconstruct(self, k=None):
        if k is not None and k > len(self.S):
            k = len(self.S)
        return self.U[:, :k] @ np.diag(self.S[:k]) @ self.Vt[:k, :]
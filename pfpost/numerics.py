"""Numerical tools of the framework: transforms, quantile grids and the CRPS.

A dependence model returns quantile grids Q of y = logit(Vsh) at the fixed probabilities TAU, shape (M, n, T): M
members, n rows, T = 1004 levels. The predictive distribution is the mixture of the M members with equal weights (M =
1 for a single model). Distribution function, quantiles and CRPS are computed from Q in the same way for every model.
"""
import numpy as np

VSH_CLIP = (0.005, 0.995)  # limits of shale volume in the logit transform
PCLIP = (1e-5, 1 - 1e-5)  # limits of all probabilities

# levels of the quantile grids: the midpoints of 1000 equal intervals, and two further levels in each tail
TAU = np.r_[1e-5, 1e-4, (np.arange(1000) + 0.5) / 1000.0, 1 - 1e-4, 1 - 1e-5]
MIDPOINTS = slice(2, 1002)


def logit(v):
    v = np.clip(np.asarray(v, float), *VSH_CLIP)
    return np.log(v / (1 - v))


def sigmoid(y):
    return 1.0 / (1.0 + np.exp(-np.asarray(y, float)))


def midrank_cdf(sorted_values, q):
    """empirical distribution function with mid-ranks: (r + 1) / (n + 1) for the value of rank r = 0, ..., n - 1."""
    low = np.searchsorted(sorted_values, q, side='left')
    high = np.searchsorted(sorted_values, q, side='right')
    r = low + 0.5 * (high - low)
    return np.clip((r + 0.5) / (len(sorted_values) + 1), *PCLIP)


def _member_cdf(Q, y):
    """distribution function of one member, Q (n, T), at y (n,): linear between the levels."""
    T, r = Q.shape[1], np.arange(len(y))
    below = (Q < y[:, None]).sum(1)
    lo, hi = np.clip(below - 1, 0, T - 1), np.clip(below, 0, T - 1)
    qlo, qhi = Q[r, lo], Q[r, hi]
    w = np.where(qhi > qlo, (y - qlo) / np.where(qhi > qlo, qhi - qlo, 1.0), 0.5)
    p = TAU[lo] + np.clip(w, 0, 1) * (TAU[hi] - TAU[lo])
    return np.where(below == 0, TAU[0], np.where(below == T, TAU[-1], p))


def cdf(Q, y, chunk=4000):
    """distribution function of the mixture at y (n,)."""
    out = np.empty(Q.shape[1])
    for a in range(0, Q.shape[1], chunk):
        k = slice(a, a + chunk)
        out[k] = np.mean([_member_cdf(Q[m, k], y[k]) for m in range(Q.shape[0])], 0)
    return np.clip(out, *PCLIP)


def quantile(Q, p, iterations=60):
    """quantiles of the mixture at the probabilities p (n,): interpolation for one member, bisection for several."""
    p = np.clip(np.asarray(p, float), TAU[0], TAU[-1])
    if Q.shape[0] == 1:
        j = np.clip(np.searchsorted(TAU, p, side='right'), 1, len(TAU) - 1)
        w, r = (p - TAU[j - 1]) / (TAU[j] - TAU[j - 1]), np.arange(len(p))
        return Q[0, r, j - 1] + np.clip(w, 0, 1) * (Q[0, r, j] - Q[0, r, j - 1])
    lo, hi = Q.min((0, 2)).astype(float), Q.max((0, 2)).astype(float)
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        F = cdf(Q, mid)
        lo, hi = np.where(F < p, mid, lo), np.where(F < p, hi, mid)
    return 0.5 * (lo + hi)


def crps(Q, v):
    """CRPS of the mixture in units of Vsh, from the M x 1000 quantiles at the interval midpoints."""
    X = sigmoid(Q[:, :, MIDPOINTS]).transpose(1, 0, 2).reshape(Q.shape[1], -1)
    X = np.sort(X, 1)
    N = X.shape[1]
    error = np.abs(X - np.asarray(v, float)[:, None]).mean(1)
    weights = (2 * np.arange(1, N + 1) - N - 1) / (N * N)
    return error - (X * weights[None]).sum(1)  # second term: 0.5 E|X - X'|


def check_grid(Q):
    if not np.isfinite(Q).all():
        raise FloatingPointError('non-finite quantiles')
    step = np.diff(Q, axis=2).min()
    if step < -1e-9:
        raise FloatingPointError(f'decreasing quantiles (smallest step {step:.3g})')

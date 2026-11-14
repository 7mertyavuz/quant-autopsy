"""Pure-NumPy cross-sectional normalization, risk parity, and QLIKE covariance tools.

Designed without heavy CVXPY dependencies:
  - ``cross_sectional_zscore`` preserves inactive/masked entries as NaN so they
    cannot silently bias cross-sectional centering or ranking.
  - ``inverse_vol_weights`` includes explicit ``min_vol_floor`` to avoid assigning
    explosive weights to near-flat or low-vol books (the Inverse-Vol Flat-Book Trap).
  - ``spinu_erc_weights`` solves Spinu's (2013) convex Equal Risk Contribution
    formulation via damped Newton iterations in pure NumPy.
  - ``qlike_eigen_shrink_cov`` applies QLIKE-stable shrinkage toward scaled identity
    to ensure well-conditioned risk matrices on limited histories.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PortfolioReport:
    """Summary risk-concentration and turnover metrics for a weight matrix (T, N)."""

    avg_traded_per_bar: float
    max_single_weight: float
    avg_effective_n: float
    risk_contribution_spread: float


def cross_sectional_zscore(
    matrix: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    clip: float = 3.0,
) -> np.ndarray:
    """Row-wise cross-sectional z-score that preserves masked/non-finite entries as NaN.

    Never converts missing/delisted assets to 0 before centering, because zeroing
    phantom assets pulls cross-sectional mean toward 0 and compresses spread.
    """
    arr = np.asarray(matrix, dtype=float)
    squeeze = arr.ndim == 1
    if squeeze:
        arr = arr[None, :]
        mask_2d = None if mask is None else np.asarray(mask, dtype=bool)[None, :]
    else:
        mask_2d = None if mask is None else np.asarray(mask, dtype=bool)

    valid = np.isfinite(arr)
    if mask_2d is not None:
        valid = valid & mask_2d

    out = np.full_like(arr, np.nan, dtype=float)
    for t in range(arr.shape[0]):
        row_mask = valid[t]
        vals = arr[t, row_mask]
        if len(vals) < 2:
            continue
        mu = float(np.mean(vals))
        sd = float(np.std(vals))
        if sd < 1e-12:
            out[t, row_mask] = 0.0
        else:
            z = (vals - mu) / sd
            if clip > 0:
                z = np.clip(z, -clip, clip)
            out[t, row_mask] = z

    return out[0] if squeeze else out


def inverse_vol_weights(
    vols: np.ndarray,
    *,
    min_vol_floor: float = 0.005,
    max_weight: float = 1.0,
) -> np.ndarray:
    """Normalize inverse volatility with an explicit floor against flat-book blowups.

    Without ``min_vol_floor``, a book with near-zero realized volatility (e.g. a
    mostly flat carry leg) receives almost 100% of capital and whipsaws turnover
    as noisy short-window volatility jitters near zero.
    """
    v = np.asarray(vols, dtype=float)
    valid = np.isfinite(v) & (v > 0.0)
    if not np.any(valid):
        return np.zeros_like(v, dtype=float)

    floored = np.where(valid, np.maximum(v, min_vol_floor), np.inf)
    inv = np.where(valid, 1.0 / floored, 0.0)
    total = float(np.sum(inv))
    if total <= 1e-12:
        return np.zeros_like(v, dtype=float)

    w = inv / total
    if 0.0 < max_weight < 1.0 and float(np.sum(valid)) * max_weight >= 1.0 - 1e-12:
        # Iterative capped-simplex water-filling so no weight exceeds max_weight after renormalization
        active = valid.copy()
        budget = 1.0
        capped_w = np.zeros_like(w, dtype=float)
        for _ in range(len(w)):
            sub = w * active
            sub_sum = float(np.sum(sub))
            if sub_sum <= 1e-12 or budget <= 1e-12:
                break
            scaled = (sub / sub_sum) * budget
            over = active & (scaled > max_weight + 1e-12)
            if not np.any(over):
                capped_w = np.where(active, scaled, capped_w)
                budget = 0.0
                break
            capped_w = np.where(over, max_weight, capped_w)
            active = active & (~over)
            budget = max(0.0, 1.0 - float(np.sum(capped_w)))
        w = capped_w
    return w


def qlike_eigen_shrink_cov(
    returns_window: np.ndarray,
    *,
    shrinkage: float = 0.25,
    min_eig: float = 1e-6,
) -> np.ndarray:
    """Compute a positive-definite shrinkage covariance stabilized under QLIKE loss.

    Combines sample covariance with a scaled isotropic target ``mu * I``, plus
    eigenvalue floor clipping so downstream inverse/ERC solves remain well-posed.
    """
    r = np.asarray(returns_window, dtype=float)
    if r.ndim != 2 or r.shape[0] < 2:
        n = r.shape[1] if r.ndim == 2 else 1
        return np.eye(n, dtype=float) * min_eig

    # Replace any isolated missing return entries strictly with row/col-neutral 0 for cov
    clean = np.where(np.isfinite(r), r, 0.0)
    sample = np.cov(clean, rowvar=False, bias=False)
    sample = np.atleast_2d(sample)
    n = sample.shape[0]
    avg_var = max(float(np.trace(sample)) / max(1, n), min_eig)
    target = np.eye(n, dtype=float) * avg_var
    shrunk = (1.0 - shrinkage) * sample + shrinkage * target
    shrunk = 0.5 * (shrunk + shrunk.T)

    vals, vecs = np.linalg.eigh(shrunk)
    vals = np.maximum(vals, min_eig)
    return (vecs * vals) @ vecs.T


def spinu_erc_weights(
    cov: np.ndarray,
    *,
    max_iter: int = 80,
    tol: float = 1e-10,
) -> np.ndarray:
    """Solve Equal Risk Contribution (ERC) via Spinu (2013) convex Newton method.

    Minimizes ``0.5 * x^T Sigma x - sum(log x_i)`` over ``x > 0``, then normalizes
    ``w = x / sum(x)``. At optimum, every asset ``i`` contributes identical variance:
    ``w_i * (Sigma w)_i == const``.
    """
    s = np.asarray(cov, dtype=float)
    s = 0.5 * (s + s.T)
    n = s.shape[0]
    if n == 0:
        return np.zeros(0, dtype=float)
    if n == 1:
        return np.ones(1, dtype=float)

    # Ensure strict positive definiteness
    diag_scale = max(float(np.mean(np.diag(s))), 1e-8)
    s_reg = s + np.eye(n, dtype=float) * (1e-8 * diag_scale)

    x = np.full(n, 1.0 / math.sqrt(max(diag_scale, 1e-12)), dtype=float)

    def _obj(vec: np.ndarray) -> float:
        return float(0.5 * vec @ s_reg @ vec - np.sum(np.log(vec)))

    cur_val = _obj(x)
    for _ in range(max_iter):
        grad = s_reg @ x - 1.0 / x
        if np.linalg.norm(grad, ord=np.inf) < tol:
            break
        hess = s_reg + np.diag(1.0 / (x * x))
        step = -np.linalg.solve(hess, grad)

        # Backtracking line search enforcing x > 0 and strict decrease
        alpha = 1.0
        while np.any(x + alpha * step <= 0.0):
            alpha *= 0.5
            if alpha < 1e-12:
                break
        while alpha >= 1e-12:
            cand = x + alpha * step
            if np.all(cand > 0.0) and _obj(cand) <= cur_val:
                x = cand
                cur_val = _obj(x)
                break
            alpha *= 0.5

    w = np.maximum(x, 0.0)
    total = float(np.sum(w))
    return (w / total) if total > 0 else np.full(n, 1.0 / n, dtype=float)


def apply_no_trade_band(
    target_weights: np.ndarray,
    *,
    band: float = 0.02,
) -> np.ndarray:
    """Apply element-wise no-trade hysteresis band across time ``(T, N)``.

    Only updates ``w[t, i]`` when ``|target[t, i] - prev[i]| > band``.
    Warning: helpful for slow books, harmful if ``band`` delays fast-decaying alpha.
    """
    tgt = np.asarray(target_weights, dtype=float)
    out = tgt.copy()
    for t in range(1, tgt.shape[0]):
        delta = tgt[t] - out[t - 1]
        out[t] = np.where(np.abs(delta) > band, tgt[t], out[t - 1])
    return out


def portfolio_turnover(weights: np.ndarray) -> float:
    """Mean per-bar two-sided traded notional ``sum(|w[t] - w[t-1]|)``."""
    w = np.asarray(weights, dtype=float)
    if w.shape[0] < 2:
        return 0.0
    return float(np.mean(np.sum(np.abs(w[1:] - w[:-1]), axis=1)))

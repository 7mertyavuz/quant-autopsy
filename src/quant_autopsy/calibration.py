"""Probability calibration, stylized-facts, and sizing safety diagnostics.

Implements battle-tested reliability principles drawn from probabilistic forecast
and multi-agent market simulation engineering:
  - Charting != approving capital: uncalibrated distributions deploy zero capital.
  - Proper scoring via empirical CRPS + empirical interval coverage gates.
  - Stylized-facts audit on synthetic/simulated markets (fat tails, vol clustering, leverage).
  - Jump-stripped diffusive variance estimation (avoids variance double-counting).
  - Optimizer feasibility guard (catches silent ``-inf`` no-op fallback to 1/N).
  - Calibrated fractional Kelly sizing (prevents over-confident ruin).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class StylizedFactsReport:
    """Whether a simulated or historical return series matches market stylized facts."""

    n_returns: int
    excess_kurtosis: float
    vol_clustering_lag1: float
    leverage_corr: float
    has_fat_tails: bool
    has_vol_clustering: bool
    has_leverage_effect: bool

    @property
    def score(self) -> int:
        return int(self.has_fat_tails) + int(self.has_vol_clustering) + int(self.has_leverage_effect)


@dataclass(frozen=True)
class CalibrationAudit:
    """Empirical probability calibration & proper scoring summary."""

    nominal_level: float
    empirical_coverage: float
    coverage_error: float
    mean_crps: float
    is_calibrated: bool
    capital_multiplier: float


def crps_empirical(samples: np.ndarray, y_true: float) -> float:
    """Compute Continuous Ranked Probability Score (CRPS) for an empirical ensemble.

    Proper scoring rule: the uniquely optimal strategy is reporting the honest
    predictive distribution ``samples`` (~N draws). Lower is better.
    """
    x = np.sort(np.asarray(samples, dtype=float))
    m = len(x)
    if m == 0:
        raise ValueError("Ensemble samples must be non-empty.")
    term1 = float(np.mean(np.abs(x - y_true)))
    # Fast O(M log M) computation of 0.5 * E|X - X'| using sorted order statistics
    weights = 2.0 * np.arange(m, dtype=float) - m + 1.0
    term2 = float(np.dot(weights, x) / (m * m))
    return term1 - term2


def empirical_interval_coverage(
    ensemble_paths: np.ndarray,
    realized: np.ndarray,
    *,
    nominal_level: float = 0.50,
    max_abs_error: float = 0.10,
) -> CalibrationAudit:
    """Audit empirical central interval coverage and mean CRPS across T predictions.

    Enforces the calibration gate: even if CRPS looks competitive, an uncalibrated
    fan (``|coverage - nominal| > max_abs_error``) earns ``capital_multiplier = 0.0``.
    """
    ens = np.asarray(ensemble_paths, dtype=float)  # shape (T, M)
    y = np.asarray(realized, dtype=float)          # shape (T,)
    if ens.ndim != 2 or len(ens) != len(y):
        raise ValueError("ensemble_paths must have shape (T, M) matching realized (T,).")

    alpha = 0.5 * (1.0 - nominal_level)
    lo = np.quantile(ens, alpha, axis=1)
    hi = np.quantile(ens, 1.0 - alpha, axis=1)
    covered = (y >= lo) & (y <= hi)
    cov = float(np.mean(covered))
    err = abs(cov - nominal_level)
    mean_crps = float(np.mean([crps_empirical(ens[t], float(y[t])) for t in range(len(y))]))
    calibrated = err <= max_abs_error
    return CalibrationAudit(
        nominal_level=nominal_level,
        empirical_coverage=cov,
        coverage_error=err,
        mean_crps=mean_crps,
        is_calibrated=calibrated,
        capital_multiplier=1.0 if calibrated else 0.0,
    )


def stylized_facts_audit(
    prices: np.ndarray,
    *,
    fat_tail_min_kurt: float = 1.0,
    vol_cluster_min_corr: float = 0.05,
    leverage_max_corr: float = -0.03,
) -> StylizedFactsReport:
    """Check whether a price series exhibits fat tails, vol clustering, and leverage effect.

    Synthetic markets failing stylized facts produce misleading emergence & edge tests.
    """
    p = np.asarray(prices, dtype=float)
    r = np.diff(p) / np.maximum(p[:-1], 1e-12)
    r = r[np.isfinite(r)]
    if len(r) < 20:
        return StylizedFactsReport(len(r), 0.0, 0.0, 0.0, False, False, False)

    centered = r - np.mean(r)
    std = float(np.std(centered))
    ex_kurt = float(np.mean(centered**4) / (std**4) - 3.0) if std > 1e-12 else 0.0

    r2 = r**2
    vol_clust = float(np.corrcoef(r2[:-1], r2[1:])[0, 1]) if np.std(r2) > 1e-12 else 0.0

    lev = float(np.corrcoef(r[:-1], np.abs(r[1:]))[0, 1]) if np.std(np.abs(r[1:])) > 1e-12 else 0.0
    return StylizedFactsReport(
        n_returns=len(r),
        excess_kurtosis=ex_kurt,
        vol_clustering_lag1=vol_clust,
        leverage_corr=lev,
        has_fat_tails=ex_kurt >= fat_tail_min_kurt,
        has_vol_clustering=vol_clust >= vol_cluster_min_corr,
        has_leverage_effect=lev <= leverage_max_corr,
    )


def bates_jump_stripped_variance(
    returns: np.ndarray,
    *,
    window: int = 21,
    z_threshold: float = 3.5,
) -> tuple[float, float, int]:
    """Estimate diffusive variance separately from jump outliers to prevent double-counting.

    Naive compound calibration computes ``theta_naive = mean(r^2)`` and then adds
    explicit jump intensity ``lambda * E[J^2]`` on top — injecting jump variance TWICE.
    Here, jump bars detected via local bipower-scale outlier screen are replaced
    with local median magnitude before estimating continuous diffusive variance.

    Returns ``(naive_total_var, jump_stripped_diffusive_var, n_jumps_detected)``.
    """
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    naive_var = float(np.mean(r**2))
    if len(r) < window + 2:
        return naive_var, naive_var, 0

    # Local bipower scale estimate (robust to sparse jumps)
    abs_r = np.abs(r)
    cleaned = r.copy()
    n_jumps = 0
    for t in range(window, len(r)):
        local = abs_r[t - window : t]
        # Bipower constant sqrt(pi / 2) scales E|Z| to std for normal core
        bv_sigma = float(np.sqrt(np.pi / 2.0) * np.mean(local)) + 1e-12
        if abs_r[t] > z_threshold * bv_sigma:
            n_jumps += 1
            cleaned[t] = float(np.sign(r[t]) * np.median(local))

    diffusive_var = float(np.mean(cleaned**2))
    return naive_var, diffusive_var, n_jumps


def projected_ascent_with_feasibility(
    grad_fn,
    obj_fn,
    n_assets: int,
    *,
    max_gross_capacity: float = 1.0,
    steps: int = 30,
) -> tuple[np.ndarray, bool, str]:
    """Safe projected gradient optimizer that detects infeasible initial starts.

    Demonstrates & fixes the silent-fallback bug: if starting point ``w0 = 1/N``
    violates a cliff constraint where ``obj_fn(w) == -inf``, standard ``new_obj > cur_obj``
    never accepts any step and silently returns ``w0`` pretending to be optimal.
    Here, if ``obj_fn(w0) == -inf``, we explicitly binary-search downward on gross
    exposure until feasible or fail loudly with ``(zeros, False, 'infeasible')``.
    """
    w = np.full(n_assets, min(1.0, max_gross_capacity) / n_assets, dtype=float)
    cur = float(obj_fn(w))
    if not np.isfinite(cur):
        # Backtrack gross scale via binary search before optimizing
        lo, hi = 0.0, float(np.sum(np.abs(w)))
        feasible_w = None
        for _ in range(25):
            mid = 0.5 * (lo + hi)
            cand = (w / max(np.sum(np.abs(w)), 1e-12)) * mid
            if np.isfinite(obj_fn(cand)):
                feasible_w = cand
                lo = mid
            else:
                hi = mid
        if feasible_w is None or np.sum(np.abs(feasible_w)) < 1e-9:
            return np.zeros(n_assets, dtype=float), False, "infeasible_at_all_scales"
        w = feasible_w
        cur = float(obj_fn(w))

    moved = False
    for _ in range(steps):
        g = np.asarray(grad_fn(w), dtype=float)
        step_size = 0.1
        accepted = False
        for _ in range(15):
            cand = np.maximum(0.0, w + step_size * g)
            gross = float(np.sum(cand))
            if gross > max_gross_capacity and gross > 0:
                cand *= max_gross_capacity / gross
            val = float(obj_fn(cand))
            if np.isfinite(val) and val > cur + 1e-9:
                w = cand
                cur = val
                moved = True
                accepted = True
                break
            step_size *= 0.5
        if not accepted:
            break

    status = "converged" if moved else "stalled_at_start"
    return w, moved, status


def uncalibrated_kelly_fraction(
    win_prob: float,
    win_loss_ratio: float,
    *,
    fractional_scale: float = 0.25,
    max_leverage: float = 1.5,
    calibrated: bool = True,
) -> float:
    """Compute Kelly position size with explicit calibration gate.

    If ``calibrated=False``, edge confidence is refused (returns 0.0) instead
    of levering estimation error via uncalibrated ``p`` or ``conf^2`` heuristics.
    """
    if not calibrated or win_loss_ratio <= 0.0 or not (0.0 < win_prob < 1.0):
        return 0.0
    full_kelly = (win_prob * (win_loss_ratio + 1.0) - 1.0) / win_loss_ratio
    if full_kelly <= 0.0:
        return 0.0
    return float(min(max_leverage, fractional_scale * full_kelly))

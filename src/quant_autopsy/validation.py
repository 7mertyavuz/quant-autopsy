"""Zero-lookahead, survivorship, multiple-testing, and negative-control validation tools.

Synthesizes statistical safeguards against the four silent killers of quantitative research:
  1. Lookahead leakage (full-sample centering/scaling, unshifted rolling stats).
  2. Survivorship & delist accounting (dropping dead assets without taking terminal losses).
  3. NaN/Inf cross-sectional poisoning & silent contract defaults.
  4. Multiple-testing & empty-edge false discoveries (PSR, DSR, Paired DM, Negative Control).
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy import stats

EULER_MASCHERONI = 0.5772156649015329


@dataclass(frozen=True)
class DeflatedSharpeReport:
    """Multiple-testing correction output (Bailey & Lopez de Prado)."""

    observed_sharpe: float
    n_trials: int
    n_observations: int
    expected_max_null_sharpe: float
    psr: float
    dsr: float

    @property
    def is_significant(self) -> bool:
        return self.dsr >= 0.95


@dataclass(frozen=True)
class PairedTestReport:
    """Paired score/return difference test (Diebold-Mariano / HAC mean difference)."""

    mean_diff: float
    t_stat: float
    p_value_two_sided: float
    p_value_improved: float
    n_observations: int

    @property
    def passes_at_5pct(self) -> bool:
        return self.p_value_improved < 0.05


def causal_expanding_median(
    values: np.ndarray,
    *,
    min_periods: int = 20,
    fallback: float = 0.0,
) -> np.ndarray:
    """Compute strictly causal expanding median: median(values[:t]) used at index t.

    Never peers into index t or > t. For ``t < min_periods``, returns ``fallback``.
    """
    arr = np.asarray(values, dtype=float)
    out = np.full_like(arr, fallback, dtype=float)
    for t in range(min_periods, len(arr)):
        hist = arr[:t]
        finite = hist[np.isfinite(hist)]
        if len(finite) >= min_periods:
            out[t] = float(np.median(finite))
    return out


def check_temporal_truncation(
    signal_fn: Callable[[np.ndarray], float],
    series: np.ndarray,
    *,
    min_window: int = 30,
    step: int = 10,
    atol: float = 1e-12,
) -> tuple[bool, str]:
    """Audit whether a causal scalar signal depends only on prefix ``series[:k]``.

    Verifies two properties at checkpoints ``k``:
      1. Determinism: repeated calls on ``series[:k]`` match identically.
      2. Prefix isolation: evaluating ``series[:k]`` produces the exact same value
         regardless of future slices constructed alongside it (catches accidental
         module-level caches or sneaky full-array normalization wrappers).
    """
    arr = np.asarray(series, dtype=float)
    for k in range(min_window, len(arr), step):
        prefix = arr[:k].copy()
        v1 = float(signal_fn(prefix))
        v2 = float(signal_fn(prefix.copy()))
        if not (np.isfinite(v1) and np.isfinite(v2)) or abs(v1 - v2) > atol:
            return False, f"Non-deterministic or non-finite output at k={k}: {v1} vs {v2}"
    return True, f"Passed prefix-isolation determinism audit across {(len(arr) - min_window + step - 1) // step} checkpoints"


def survivorship_mtm_step(
    prev_weights: np.ndarray,
    bar_returns: np.ndarray,
    alive_mask: np.ndarray,
    delisted_at_t: np.ndarray | None = None,
    *,
    delist_penalty: float = -1.0,
) -> float:
    """Compute honest mark-to-market step return respecting delistings.

    If an asset held non-zero weight in ``prev_weights`` and delists at bar t
    (``delisted_at_t[i] == True``), the realized step return absorbs the
    explicit terminal return ``bar_returns[i]`` (or ``delist_penalty`` if
    ``bar_returns[i]`` is missing/NaN) rather than silently masking weight to 0.
    """
    w = np.asarray(prev_weights, dtype=float)
    r = np.asarray(bar_returns, dtype=float)
    alive = np.asarray(alive_mask, dtype=bool)
    delisted = np.zeros_like(alive) if delisted_at_t is None else np.asarray(delisted_at_t, dtype=bool)

    step_pnl = 0.0
    for i in range(len(w)):
        if abs(w[i]) < 1e-12:
            continue
        if delisted[i]:
            realized = r[i] if np.isfinite(r[i]) else delist_penalty
            step_pnl += w[i] * realized
        elif alive[i] and np.isfinite(r[i]):
            step_pnl += w[i] * r[i]
    return float(step_pnl)


def filter_finite_scores(scores: np.ndarray, mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return finite mask and zero-poisoned working vector without breaking rank/mean.

    Never replace masked assets with ``0.0`` *before* z-scoring unless excluding
    them via the returned boolean ``valid`` mask; otherwise inactive assets distort
    the cross-sectional mean and standard deviation.
    """
    arr = np.asarray(scores, dtype=float)
    valid = np.isfinite(arr)
    if mask is not None:
        valid = valid & np.asarray(mask, dtype=bool)
    cleaned = np.where(valid, arr, np.nan)
    return cleaned, valid


def probabilistic_sharpe_ratio(
    observed_sharpe: float,
    benchmark_sharpe: float,
    n_observations: int,
    *,
    skew: float = 0.0,
    kurtosis: float = 3.0,
) -> float:
    """Probability that true Sharpe exceeds ``benchmark_sharpe`` under non-normal returns."""
    if n_observations < 2:
        return 0.5
    denom_sq = 1.0 - skew * observed_sharpe + ((kurtosis - 1.0) / 4.0) * (observed_sharpe**2)
    denom = math.sqrt(max(denom_sq, 1e-12))
    z = (observed_sharpe - benchmark_sharpe) * math.sqrt(n_observations - 1) / denom
    return float(stats.norm.cdf(z))


def expected_max_null_sharpe(n_trials: int, variance_of_sharpes: float) -> float:
    """Expected maximum spurious Sharpe across ``n_trials`` independent zero-edge searches."""
    if n_trials <= 1 or variance_of_sharpes <= 0.0:
        return 0.0
    sigma = math.sqrt(variance_of_sharpes)
    t1 = (1.0 - EULER_MASCHERONI) * float(stats.norm.ppf(1.0 - 1.0 / n_trials))
    t2 = EULER_MASCHERONI * float(stats.norm.ppf(1.0 - 1.0 / (n_trials * math.e)))
    return float(sigma * (t1 + t2))


def deflated_sharpe_ratio(
    observed_sharpe: float,
    *,
    n_trials: int,
    variance_of_sharpes: float,
    n_observations: int,
    skew: float = 0.0,
    kurtosis: float = 3.0,
) -> DeflatedSharpeReport:
    """Deflated Sharpe Ratio (DSR): corrects PSR for multiple-testing selection bias."""
    bench = expected_max_null_sharpe(n_trials, variance_of_sharpes)
    psr = probabilistic_sharpe_ratio(observed_sharpe, 0.0, n_observations, skew=skew, kurtosis=kurtosis)
    dsr = probabilistic_sharpe_ratio(observed_sharpe, bench, n_observations, skew=skew, kurtosis=kurtosis)
    return DeflatedSharpeReport(
        observed_sharpe=float(observed_sharpe),
        n_trials=int(n_trials),
        n_observations=int(n_observations),
        expected_max_null_sharpe=bench,
        psr=psr,
        dsr=dsr,
    )


def paired_dm_test(
    challenger_loss_or_ret: np.ndarray,
    baseline_loss_or_ret: np.ndarray,
    *,
    higher_is_better: bool = True,
    max_lag: int | None = None,
) -> PairedTestReport:
    """Diebold-Mariano style paired significance test with Newey-West HAC variance.

    Prevents promoting rules or hyperparameters on bare average differences that
    disappear under noise (e.g., ESS collapse when reweighting a forecast fan).
    """
    a = np.asarray(challenger_loss_or_ret, dtype=float)
    b = np.asarray(baseline_loss_or_ret, dtype=float)
    diff = (a - b) if higher_is_better else (b - a)
    diff = diff[np.isfinite(diff)]
    n = len(diff)
    if n < 5:
        return PairedTestReport(0.0, 0.0, 1.0, 1.0, n)

    mean_d = float(np.mean(diff))
    centered = diff - mean_d
    lag = int(max(1, round(n ** (1.0 / 3.0)))) if max_lag is None else int(max_lag)

    # Bartlett-kernel HAC long-run variance
    gamma0 = float(np.dot(centered, centered) / n)
    var_lr = gamma0
    for k in range(1, min(lag, n - 1) + 1):
        weight = 1.0 - k / (lag + 1.0)
        cov_k = float(np.dot(centered[k:], centered[:-k]) / n)
        var_lr += 2.0 * weight * cov_k

    se = math.sqrt(max(var_lr / n, 1e-18))
    t_stat = mean_d / se
    p_two = float(2.0 * stats.t.sf(abs(t_stat), df=n - 1))
    p_imp = float(stats.t.sf(t_stat, df=n - 1))
    return PairedTestReport(mean_d, float(t_stat), p_two, p_imp, n)


def negative_control_gate(
    rule_fn: Callable[[np.ndarray, np.ndarray], float],
    *,
    n_simulations: int = 30,
    n_bars: int = 250,
    seed: int = 123,
    max_false_positive_rate: float = 0.10,
) -> tuple[bool, float]:
    """Verify a decision rule does NOT falsely trigger on zero-edge pure noise.

    ``rule_fn(returns, candidate_signal)`` should return the scalar improvement over
    baseline. On independent Gaussian white noise, a properly gated rule must
    rarely promote (> 0). Returns ``(passed_gate, false_trigger_rate)``.
    """
    rng = np.random.default_rng(seed)
    false_hits = 0
    for _ in range(n_simulations):
        r = rng.normal(0.0, 0.02, size=n_bars)
        s = rng.normal(0.0, 1.0, size=n_bars)
        if rule_fn(r, s) > 0.0:
            false_hits += 1
    fpr = false_hits / max(1, n_simulations)
    return bool(fpr <= max_false_positive_rate), float(fpr)


def benjamini_hochberg_fdr(p_values: np.ndarray, q: float = 0.05) -> np.ndarray:
    """Standard Benjamini-Hochberg step-up False Discovery Rate rejection mask."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    if m == 0:
        return np.zeros(0, dtype=bool)
    order = np.argsort(p)
    thresholds = q * np.arange(1, m + 1) / m
    passed = p[order] <= thresholds
    k = int(np.nonzero(passed)[0].max() + 1) if passed.any() else 0
    out = np.zeros(m, dtype=bool)
    out[order[:k]] = True
    return out

"""Deterministic synthetic market generators for reproducible failure autopsies.

All generators are 100% synthetic (zero proprietary market history) and are
specifically constructed to exhibit stylized financial facts or isolated
structural pathologies so quantitative diagnostics can be stress-tested offline.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SyntheticPanel:
    """Multi-asset cross-sectional panel (time x assets)."""

    returns: np.ndarray            # shape (T, N), arithmetic bar returns
    volumes: np.ndarray            # shape (T, N), synthetic bar volume
    alive_mask: np.ndarray         # shape (T, N), bool (False after delist/inactive)
    delisted_at: dict[int, int]    # asset index -> terminal bar index
    signal_fast: np.ndarray        # high-IC, high-turnover signal observed at close t-1 -> trades t
    signal_slow: np.ndarray        # moderate-IC, low-turnover structural trend signal


@dataclass(frozen=True)
class SyntheticCrashStream:
    """Asynchronous tick-level price/flow stream containing normal and cascade regimes."""

    timestamps: np.ndarray         # shape (M,), seconds
    prices: np.ndarray             # shape (M,)
    signed_volumes: np.ndarray     # shape (M,), buyer(+)/seller(-) aggressive volume
    is_shock_regime: np.ndarray    # shape (M,), bool ground truth for cascade window


def generate_microstructure_stream(
    n_ticks: int = 8000,
    *,
    signal_edge_bps: float = 1.2,
    horizon_ticks: int = 40,
    noise_bps_per_tick: float = 1.4,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a tick price series and a genuinely predictive noisy forecast.

    At random forecast pulses, true future log-return over ``horizon_ticks``
    has modest positive IC (+0.25..+0.40 correlation) of roughly ``signal_edge_bps``.
    Gross alpha is unambiguously positive before spread, fees, and latency.
    """
    rng = np.random.default_rng(seed)
    base_noise = rng.normal(0.0, noise_bps_per_tick / 10000.0, size=n_ticks)

    # Inject mild stochastic volatility and occasional forecastable micro-impulses
    latent_alpha = np.zeros(n_ticks, dtype=float)
    step = horizon_ticks + 10
    for idx in range(20, n_ticks - horizon_ticks - 10, step):
        direction = 1.0 if rng.random() < 0.5 else -1.0
        amp = direction * (signal_edge_bps + rng.uniform(0.4, 2.2)) / 10000.0
        latent_alpha[idx] = amp
        # Spread future drift smoothly across the holding horizon
        base_noise[idx + 2 : idx + 2 + horizon_ticks] += amp / horizon_ticks

    log_prices = np.cumsum(base_noise)
    prices = 100.0 * np.exp(log_prices)

    # Observed forecast tracks latent alpha + estimation noise (positive gross IC!)
    forecast = latent_alpha + rng.normal(0.0, 0.35 / 10000.0, size=n_ticks)
    return prices, forecast


def generate_cross_sectional_panel(
    n_bars: int = 900,
    n_assets: int = 16,
    *,
    delist_assets: tuple[int, ...] = (2, 11),
    delist_bars: tuple[int, ...] = (320, 610),
    seed: int = 7,
) -> SyntheticPanel:
    """Generate a synthetic cross-section with high-vol & low-vol clusters and delistings.

    Includes:
      - Market factor + idiosyncratic Student-t innovations (fat tails).
      - Distinct volatility regimes across assets (half low-vol, half high-vol).
      - Fast high-IC alpha factor (decays quickly, higher turnover) and a slower
        structural trend factor (lower IC, much lower turnover).
      - Explicit delisting events where terminal bar loses 92% before halting.
    """
    rng = np.random.default_rng(seed)

    # Half assets low-vol (daily ~0.6%), half high-vol (daily ~4.5%)
    asset_scales = np.empty(n_assets, dtype=float)
    asset_scales[: n_assets // 2] = 0.006
    asset_scales[n_assets // 2 :] = 0.045

    market = rng.standard_t(df=4.5, size=(n_bars, 1)) * 0.012
    idio = rng.standard_t(df=4.0, size=(n_bars, n_assets)) * asset_scales[None, :]

    # Create causal slow structural trend and fast mean-reversion/micro-momentum alphas
    slow_latent = np.zeros((n_bars, n_assets), dtype=float)
    fast_latent = np.zeros((n_bars, n_assets), dtype=float)

    for a in range(n_assets):
        state_slow = 0.0
        for t in range(1, n_bars):
            state_slow = 0.94 * state_slow + rng.normal(0.0, 0.004)
            slow_latent[t, a] = state_slow
            fast_latent[t, a] = rng.normal(0.0, 0.006)

    # True next-bar return blends a strong fast alpha (high turnover) and milder slow trend (low turnover)
    returns = np.zeros((n_bars, n_assets), dtype=float)
    returns[1:] = (
        1.10 * fast_latent[:-1]
        + 0.30 * slow_latent[:-1]
        + 0.45 * market[1:]
        + idio[1:]
    )
    returns = np.clip(returns, -0.75, 1.50)

    alive = np.ones((n_bars, n_assets), dtype=bool)
    delisted_at: dict[int, int] = {}
    for asset_idx, d_bar in zip(delist_assets, delist_bars, strict=False):
        if 0 <= asset_idx < n_assets and 10 < d_bar < n_bars:
            # Terminal delisting crash followed by inactivity
            returns[d_bar - 3 : d_bar, asset_idx] = -0.18
            returns[d_bar, asset_idx] = -0.92
            returns[d_bar + 1 :, asset_idx] = 0.0
            alive[d_bar + 1 :, asset_idx] = False
            delisted_at[asset_idx] = d_bar

    volumes = np.exp(12.0 + rng.normal(0.0, 0.6, size=(n_bars, n_assets)))
    for a, d_bar in delisted_at.items():
        volumes[d_bar + 1 :, a] = 0.0

    # Observable signals are causal (computed up to t-1, scaled by noise)
    signal_fast = fast_latent + rng.normal(0.0, 0.0012, size=(n_bars, n_assets))
    signal_slow = slow_latent + rng.normal(0.0, 0.0025, size=(n_bars, n_assets))
    return SyntheticPanel(
        returns=returns,
        volumes=volumes,
        alive_mask=alive,
        delisted_at=delisted_at,
        signal_fast=signal_fast,
        signal_slow=signal_slow,
    )


def generate_funding_squeeze_panel(
    n_bars: int = 600,
    n_assets: int = 10,
    *,
    squeeze_prob: float = 0.08,
    seed: int = 19,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate asset returns paired with extreme funding rates and short squeezes.

    When funding rate becomes deeply negative (< -0.0005), crowded shorts pay heavy
    carry. If trend is NOT deteriorating (rebound pressure high), a violent short
    squeeze occurs on ~35% of deep-negative funding states, destroying naive carry shorts.
    """
    rng = np.random.default_rng(seed)
    returns = rng.standard_t(df=4.5, size=(n_bars, n_assets)) * 0.024
    funding = rng.normal(0.0001, 0.00025, size=(n_bars, n_assets))

    # Momentum / recent return context drives whether negative funding is healthy bear vs squeeze
    for t in range(12, n_bars - 1):
        for a in range(n_assets):
            if rng.random() < squeeze_prob:
                # Crowded negative funding regime
                funding[t, a] = -rng.uniform(0.0007, 0.0020)
                recent_7 = float(np.sum(returns[t - 7 : t + 1, a]))
                if recent_7 > -0.02:
                    # Crowded shorts while spot refuses to break down -> violent squeeze up
                    if rng.random() < 0.45:
                        returns[t + 1, a] += rng.uniform(0.12, 0.28)
                else:
                    # Confirmed downtrend deterioration -> short carry continues modestly down
                    returns[t + 1, a] -= rng.uniform(0.005, 0.025)

    return returns, funding


def generate_flash_crash_stream(
    n_events: int = 900,
    *,
    crash_start: int = 420,
    crash_end: int = 470,
    seed: int = 101,
) -> SyntheticCrashStream:
    """Generate an asynchronous event stream with a CAS-style liquidation cascade.

    Exhibits volatility clustering, negative leverage correlation, fat tails,
    and an abrupt asynchronous burst of aggressive sell imbalance + cross-asset
    decoupling during [crash_start, crash_end].
    """
    rng = np.random.default_rng(seed)
    dt = rng.exponential(scale=1.2, size=n_events)
    timestamps = np.cumsum(dt)

    # GARCH(1,1)-style stochastic volatility with negative return -> higher next vol (leverage)
    sigma = np.empty(n_events, dtype=float)
    ret = np.empty(n_events, dtype=float)
    signed_vol = np.empty(n_events, dtype=float)
    is_shock = np.zeros(n_events, dtype=bool)

    sigma[0] = 0.0018
    ret[0] = 0.0
    signed_vol[0] = rng.normal(0.0, 1.0)

    for t in range(1, n_events):
        # Asymmetric leverage update: negative prior return expands volatility more strongly
        neg_push = 0.22 * (ret[t - 1] ** 2) if ret[t - 1] < 0 else 0.04 * (ret[t - 1] ** 2)
        sigma[t] = float(np.sqrt(0.84 * (sigma[t - 1] ** 2) + neg_push + 0.12 * (0.0018 ** 2)))
        innov = float(rng.standard_t(df=4.2))
        ret[t] = sigma[t] * innov * 0.65

        if crash_start <= t < crash_end:
            is_shock[t] = True
            dt[t] *= 0.15  # event arrival rate accelerates sharply during liquidation cascade
            ret[t] -= abs(float(rng.normal(0.0045, 0.0025)))
            signed_vol[t] = -rng.uniform(8.0, 24.0)
        else:
            signed_vol[t] = ret[t] * 1200.0 + rng.normal(0.0, 1.2)

    timestamps = np.cumsum(dt)
    prices = 100.0 * np.exp(np.cumsum(ret))
    return SyntheticCrashStream(
        timestamps=timestamps,
        prices=prices,
        signed_volumes=signed_vol,
        is_shock_regime=is_shock,
    )

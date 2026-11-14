"""Autopsy 03: Why a High-IC Short-Horizon Signal Loses Net Sharpe Above Breakeven Friction.

Compares three causal signals on synthetic 6h crypto bars:
  - Fast high-IC signal (higher causal IC, but decays rapidly -> high turnover)
  - Fast signal + naive no-trade turnover buffer (skips updates, misses fast alpha)
  - Slow structural trend signal (lower causal IC, much lower turnover)
swept across 0..20 bps one-way execution friction.
"""
from __future__ import annotations

import numpy as np

from quant_autopsy.allocation import cross_sectional_zscore
from quant_autopsy.court import friction_breakeven_sweep


def _make_intraday_panel(
    n_bars: int = 1200,
    n_assets: int = 16,
    seed: int = 23,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    fast_latent = rng.normal(0.0, 0.0014, size=(n_bars, n_assets))
    slow_latent = np.zeros((n_bars, n_assets), dtype=float)
    for t in range(1, n_bars):
        slow_latent[t] = 0.92 * slow_latent[t - 1] + rng.normal(0.0, 0.00055, size=n_assets)

    market = rng.standard_t(df=4.5, size=(n_bars, 1)) * 0.0055
    idio = rng.standard_t(df=4.5, size=(n_bars, n_assets)) * 0.0085
    returns = np.zeros((n_bars, n_assets), dtype=float)
    returns[1:] = 0.85 * fast_latent[:-1] + 0.65 * slow_latent[:-1] + 0.45 * market[1:] + idio[1:]

    signal_fast = fast_latent + rng.normal(0.0, 0.0005, size=(n_bars, n_assets))
    signal_slow = slow_latent + rng.normal(0.0, 0.0008, size=(n_bars, n_assets))
    return returns, signal_fast, signal_slow


def _top_bottom_weights(signal: np.ndarray, k: int = 3, hold_buffer: int = 0) -> np.ndarray:
    t_len, n_assets = signal.shape
    z = cross_sectional_zscore(signal)
    w = np.zeros((t_len, n_assets), dtype=float)
    longs: set[int] = set()
    shorts: set[int] = set()
    for t in range(1, t_len):
        scores = z[t - 1]
        if not np.any(np.isfinite(scores)):
            continue
        order = np.argsort(scores)
        ranks_desc = np.empty(n_assets, dtype=int)
        ranks_desc[order[::-1]] = np.arange(n_assets)
        ranks_asc = np.empty(n_assets, dtype=int)
        ranks_asc[order] = np.arange(n_assets)

        if hold_buffer <= 0:
            longs = set(map(int, order[-k:]))
            shorts = set(map(int, order[:k]))
        else:
            # Hysteresis buffer: keep incumbents while inside top/bottom (k + hold_buffer)
            longs = {idx for idx in longs if ranks_desc[idx] < k + hold_buffer}
            shorts = {idx for idx in shorts if ranks_asc[idx] < k + hold_buffer}
            for idx in order[::-1]:
                if len(longs) >= k:
                    break
                if int(idx) not in shorts:
                    longs.add(int(idx))
            for idx in order:
                if len(shorts) >= k:
                    break
                if int(idx) not in longs:
                    shorts.add(int(idx))

        for idx in longs:
            w[t, idx] = 0.5 / max(1, len(longs))
        for idx in shorts:
            w[t, idx] = -0.5 / max(1, len(shorts))
    return w


def run() -> dict:
    returns, sig_fast, sig_slow = _make_intraday_panel(n_bars=1200, n_assets=16, seed=23)
    w_fast = _top_bottom_weights(sig_fast, k=3, hold_buffer=0)
    # Naive hysteresis buffer slows rebalance updates, causing fast signal decay to go stale
    w_fast_buffered = _top_bottom_weights(sig_fast, k=3, hold_buffer=4)
    w_slow = _top_bottom_weights(sig_slow, k=3, hold_buffer=0)

    fast_ic = float(np.corrcoef(sig_fast[:-1].ravel(), returns[1:].ravel())[0, 1])
    slow_ic = float(np.corrcoef(sig_slow[:-1].ravel(), returns[1:].ravel())[0, 1])

    fees = (0.0, 4.0, 8.0, 12.0, 16.0, 20.0)
    bpy = 365.0 * 4.0
    sweep_fast = friction_breakeven_sweep(w_fast, returns, fee_grid_bps=fees, bars_per_year=bpy)
    sweep_buf = friction_breakeven_sweep(w_fast_buffered, returns, fee_grid_bps=fees, bars_per_year=bpy)
    sweep_slow = friction_breakeven_sweep(w_slow, returns, fee_grid_bps=fees, bars_per_year=bpy)

    return {
        "fast_ic": round(fast_ic, 4),
        "slow_ic": round(slow_ic, 4),
        "fast": sweep_fast,
        "fast_buffered": sweep_buf,
        "slow": sweep_slow,
    }


if __name__ == "__main__":
    res = run()
    print("=== AUTOPSY 03: HIGH-IC VS LOW-TURNOVER FRICTION BREAKEVEN ===")
    print(f"Causal IC -> Fast Signal: {res['fast_ic']:+.4f} | Slow Structural Signal: {res['slow_ic']:+.4f}\n")
    print(
        f"{'Fee(bps)':>8} | {'Fast Sh':>8} {'Turn':>6} | {'Buf-Fast Sh':>11} {'Turn':>6} | {'Slow Sh':>8} {'Turn':>6}"
    )
    print("-" * 74)
    for f, b, s in zip(res["fast"], res["fast_buffered"], res["slow"], strict=True):
        print(
            f"{f['one_way_fee_bps']:>8.1f} | {f['sharpe']:>+8.2f} {f['avg_traded_per_bar']:>6.2f} | "
            f"{b['sharpe']:>+11.2f} {b['avg_traded_per_bar']:>6.2f} | {s['sharpe']:>+8.2f} {s['avg_traded_per_bar']:>6.2f}"
        )

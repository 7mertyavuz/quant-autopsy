"""Autopsy 04: The Double Volatility-Normalization & Flat-Book Inverse-Vol Trap.

Demonstrates two related allocation pitfalls:
  1. When individual signal legs are ALREADY volatility-scaled or belong to
     vastly different return dispersion tiers (e.g., quiet flat carry vs
     active trend leg), applying unfloored Inverse-Vol or Cov-ERC concentrates
     excess capital into the quiet leg and inflates rebalancing turnover.
  2. Comparing Equal 1/K weights vs Unfloored InvVol vs Spinu Cov-ERC on both
     net Sharpe and max single-book concentration.
"""
from __future__ import annotations

import math

import numpy as np

from quant_autopsy.allocation import (
    inverse_vol_weights,
    portfolio_turnover,
    qlike_eigen_shrink_cov,
    spinu_erc_weights,
)


def _generate_already_vol_normalized_books(n_bars: int = 900, seed: int = 31) -> np.ndarray:
    """Create 4 uncorrelated books where Leg 0 is mostly flat + occasional jumps.

    Leg 0 simulates a near-flat carry/basis book (low daily std ~0.0025 but noisy
    rolling window estimates); Legs 1..3 are already vol-scaled momentum books
    with modest positive Sharpe and healthy diversification.
    """
    rng = np.random.default_rng(seed)
    legs = np.zeros((n_bars, 4), dtype=float)

    # Flat/quiet carry leg: near-zero daily vol most days, occasional small jumps
    legs[:, 0] = rng.normal(0.00008, 0.0018, size=n_bars)
    jump_idx = rng.choice(n_bars, size=25, replace=False)
    legs[jump_idx, 0] -= rng.uniform(0.015, 0.035, size=25)

    # Three diversified alpha books with identical positive expected Sharpe (~1.1)
    for k in range(1, 4):
        legs[:, k] = rng.normal(0.00075, 0.011, size=n_bars)
    return legs


def run() -> dict:
    legs = _generate_already_vol_normalized_books(n_bars=900, seed=31)
    t_len, n_books = legs.shape
    lookback = 30
    fee_bps = 10.0

    w_eq = np.full((t_len - lookback, n_books), 1.0 / n_books, dtype=float)
    w_inv_raw = np.zeros_like(w_eq)
    w_inv_floor = np.zeros_like(w_eq)
    w_erc = np.zeros_like(w_eq)

    for idx, t in enumerate(range(lookback, t_len)):
        hist = legs[t - lookback : t]
        vols = np.std(hist, axis=0)
        w_inv_raw[idx] = inverse_vol_weights(vols, min_vol_floor=1e-6)
        w_inv_floor[idx] = inverse_vol_weights(vols, min_vol_floor=0.008, max_weight=0.45)
        cov = qlike_eigen_shrink_cov(hist, shrinkage=0.25)
        w_erc[idx] = spinu_erc_weights(cov)

    oos_legs = legs[lookback:]
    out = {}
    for label, w in [
        ("equal_1_over_K", w_eq),
        ("unfloored_inv_vol", w_inv_raw),
        ("floored_inv_vol", w_inv_floor),
        ("spinu_cov_erc", w_erc),
    ]:
        turn = portfolio_turnover(w)
        traded = np.zeros(len(w), dtype=float)
        traded[0] = float(np.sum(np.abs(w[0])))
        traded[1:] = np.sum(np.abs(w[1:] - w[:-1]), axis=1)
        net = np.sum(w * oos_legs, axis=1) - traded * (fee_bps / 10000.0)
        sharpe = float((np.mean(net) / max(float(np.std(net)), 1e-12)) * math.sqrt(365.0))
        out[label] = {
            "avg_max_weight": round(float(np.mean(np.max(w, axis=1))), 3),
            "leg0_avg_weight": round(float(np.mean(w[:, 0])), 3),
            "avg_turnover": round(turn, 4),
            "net_sharpe": round(sharpe, 3),
        }
    return out


if __name__ == "__main__":
    res = run()
    print("=== AUTOPSY 04: DOUBLE VOL-NORMALIZATION & FLAT-BOOK INVERSE-VOL TRAP ===")
    print(f"{'Allocator':<20} {'AvgMaxW':>8} {'FlatLegW':>9} {'Turnover':>10} {'NetSharpe':>10}")
    print("-" * 62)
    for name, row in res.items():
        print(
            f"{name:<20} {row['avg_max_weight']:>8.3f} {row['leg0_avg_weight']:>9.3f} "
            f"{row['avg_turnover']:>10.4f} {row['net_sharpe']:>+10.3f}"
        )

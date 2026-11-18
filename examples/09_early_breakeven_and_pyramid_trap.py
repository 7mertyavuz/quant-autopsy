"""Autopsy 09: Early Breakeven Choke & Convex Pyramiding Into Mean-Reversion Tails.

Demonstrates two seductive position-management errors on skewed trend trades:
  1. Early Breakeven Free-Roll ("protect profit by moving SL to +0.5% after +4%")
     and Tight TP Capping truncate genuine right-tail winners during normal
     mid-trade retracements without lowering portfolio Max Drawdown.
  2. Convex Pyramiding (doubling size once a trade hits +5%) concentrates peak
     notional right before mean-reversion peaks, blowing up tail drawdowns.
"""
from __future__ import annotations

import math

import numpy as np


def _simulate_skewed_trade_paths(
    n_trades: int = 800,
    n_steps: int = 48,
    seed: int = 109,
) -> np.ndarray:
    """Return cumulative mark-to-market return matrix [n_trades, n_steps] for valid entries."""
    rng = np.random.default_rng(seed)
    paths = np.zeros((n_trades, n_steps), dtype=float)

    for i in range(n_trades):
        u = rng.random()
        step_r = rng.normal(0.0, 0.011, size=n_steps)
        if u < 0.34:
            # Right-tail winner: strong start -> deep volatile shakeout back near +0.2% -> second leg +14%
            step_r[:10] += 0.0055
            step_r[10:20] -= 0.0054  # Shakeout triggers +0.5% breakeven stop on volatile winners!
            step_r[20:] += 0.0052
        elif u < 0.58:
            # Overextended pop that hits +5.5% pyramid add then reverses sharply into stop territory
            step_r[:11] += 0.0056
            step_r[11:25] -= 0.0072
            step_r[25:] -= 0.0010
        else:
            # Scratch / gradual loser that rarely triggers +4% breakeven
            step_r[:15] -= 0.0025
            step_r[15:] -= 0.0010
        paths[i] = np.cumsum(step_r)
    return paths


def _evaluate_policy(
    paths: np.ndarray,
    sl: float = -0.06,
    tp: float = 0.14,
    be_trigger: float | None = None,
    be_level: float = 0.005,
    pyramid_trigger: float | None = None,
    roundtrip_fee: float = 0.0010,
) -> dict:
    n_trades, n_steps = paths.shape
    pnls = np.zeros(n_trades, dtype=float)

    for i in range(n_trades):
        cur_sl = sl
        size = 1.0
        add_entry_px = 0.0
        added = False
        exit_pnl = None

        for t in range(n_steps):
            r = float(paths[i, t])
            if be_trigger is not None and r >= be_trigger:
                cur_sl = max(cur_sl, be_level)
            if pyramid_trigger is not None and not added and r >= pyramid_trigger:
                added = True
                add_entry_px = r
                size = 2.0

            if r <= cur_sl:
                pnl = r + (r - add_entry_px if added else 0.0) - roundtrip_fee * size
                exit_pnl = pnl
                break
            if r >= tp:
                pnl = tp + (tp - add_entry_px if added else 0.0) - roundtrip_fee * size
                exit_pnl = pnl
                break

        if exit_pnl is None:
            r_end = float(paths[i, -1])
            exit_pnl = r_end + (r_end - add_entry_px if added else 0.0) - roundtrip_fee * size
        pnls[i] = exit_pnl

    equity = np.cumprod(1.0 + np.clip(pnls * 0.25, -0.5, 0.8))
    peak = np.maximum.accumulate(equity)
    max_dd_pct = float(np.min((equity - peak) / peak) * 100.0)
    sharpe = float(np.mean(pnls) / max(float(np.std(pnls)), 1e-12) * math.sqrt(120.0))
    return {
        "win_rate_pct": round(float(np.mean(pnls > 0.0) * 100.0), 1),
        "avg_trade_pct": round(float(np.mean(pnls) * 100.0), 3),
        "cum_pct": round(float((equity[-1] - 1.0) * 100.0), 2),
        "max_dd_pct": round(max_dd_pct, 2),
        "sharpe": round(sharpe, 3),
    }


def run() -> dict:
    paths = _simulate_skewed_trade_paths()
    return {
        "wide_tail_baseline": _evaluate_policy(paths, sl=-0.06, tp=0.14),
        "early_breakeven_choke": _evaluate_policy(paths, sl=-0.06, tp=0.14, be_trigger=0.04, be_level=0.005),
        "tight_tp_tail_cap": _evaluate_policy(paths, sl=-0.06, tp=0.065),
        "convex_pyramiding_2x": _evaluate_policy(paths, sl=-0.06, tp=0.14, pyramid_trigger=0.055),
    }


if __name__ == "__main__":
    res = run()
    print("=== AUTOPSY 09: EARLY BREAKEVEN CHOKE & CONVEX PYRAMIDING ===")
    for name, row in res.items():
        print(
            f"  {name:<24}: WR={row['win_rate_pct']:>5.1f}%, Avg={row['avg_trade_pct']:>+6.3f}%, "
            f"Cum={row['cum_pct']:>+7.2f}%, MaxDD={row['max_dd_pct']:>+6.2f}%, Sharpe={row['sharpe']:+.3f}"
        )

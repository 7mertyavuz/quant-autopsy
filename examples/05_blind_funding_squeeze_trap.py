"""Autopsy 05: Why Blindly Shorting Deep Negative Funding Walks Into Short Squeezes.

Compares:
  - Naive rule: short any asset whose perpetual funding drops below -0.05%.
  - Trend-confirmed rule: only short deep negative funding when spot trend
    (trailing 8-bar return) confirms real deterioration (< -2%).

Audits both strategies using Paired Diebold-Mariano significance testing and
Deflated Sharpe Ratio (DSR).
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats

from quant_autopsy.simulator import generate_funding_squeeze_panel
from quant_autopsy.validation import deflated_sharpe_ratio, paired_dm_test


def run() -> dict:
    returns, funding = generate_funding_squeeze_panel(n_bars=700, n_assets=12, squeeze_prob=0.10, seed=19)
    t_len, n_assets = returns.shape

    naive_pnl = []
    confirmed_pnl = []
    naive_trades = 0
    confirmed_trades = 0

    for t in range(12, t_len - 1):
        naive_w = np.zeros(n_assets, dtype=float)
        conf_w = np.zeros(n_assets, dtype=float)

        for a in range(n_assets):
            if funding[t, a] < -0.0005:
                naive_w[a] = -1.0
                recent_ret = float(np.sum(returns[t - 7 : t + 1, a]))
                if recent_ret < -0.02:
                    conf_w[a] = -1.0

        if np.sum(np.abs(naive_w)) > 0:
            naive_w /= np.sum(np.abs(naive_w))
            naive_trades += int(np.sum(naive_w != 0))
        if np.sum(np.abs(conf_w)) > 0:
            conf_w /= np.sum(np.abs(conf_w))
            confirmed_trades += int(np.sum(conf_w != 0))

        naive_pnl.append(float(np.dot(naive_w, returns[t + 1])))
        confirmed_pnl.append(float(np.dot(conf_w, returns[t + 1])))

    n_arr = np.array(naive_pnl, dtype=float)
    c_arr = np.array(confirmed_pnl, dtype=float)

    def _stats(arr: np.ndarray) -> dict:
        sr_step = float(np.mean(arr) / max(float(np.std(arr)), 1e-12))
        sr_ann = sr_step * math.sqrt(365.0)
        sk = float(stats.skew(arr))
        ku = float(stats.kurtosis(arr, fisher=False))
        dsr = deflated_sharpe_ratio(
            sr_step,
            n_trials=20,
            variance_of_sharpes=0.004,
            n_observations=len(arr),
            skew=sk,
            kurtosis=ku,
        )
        return {
            "cum_pct": round(float((np.prod(1.0 + np.clip(arr, -0.95, 2.0)) - 1.0) * 100.0), 2),
            "worst_bar_pct": round(float(np.min(arr) * 100.0), 2),
            "ann_sharpe": round(sr_ann, 3),
            "dsr": round(dsr.dsr, 4),
        }

    dm = paired_dm_test(c_arr, n_arr, higher_is_better=True)
    return {
        "naive_trades": naive_trades,
        "confirmed_trades": confirmed_trades,
        "naive": _stats(n_arr),
        "confirmed": _stats(c_arr),
        "dm_t_stat": round(dm.t_stat, 3),
        "dm_p_value": round(dm.p_value_improved, 5),
    }


if __name__ == "__main__":
    res = run()
    print("=== AUTOPSY 05: BLIND NEGATIVE-FUNDING SHORT VS TREND-CONFIRMED CARRY ===")
    print(f"Naive Shorts      : trades={res['naive_trades']}, stats={res['naive']}")
    print(f"Trend-Confirmed   : trades={res['confirmed_trades']}, stats={res['confirmed']}")
    print(f"Paired DM Test (Confirmed > Naive): t={res['dm_t_stat']}, p={res['dm_p_value']}")

"""Autopsy 08: The Monolithic Multi-Horizon "Soup" & Flow-Pullback Cancellation.

Demonstrates why additively blending signals with incompatible half-lives inside
a single linear score causes destructive interference:
  - A slower structural pullback strategy looks for mild healthy dips inside
    established trends (during the dip, instantaneous short-term flow is NEGATIVE).
  - A fast order-flow impulse strategy triggers on rare strong positive volume/flow
    surges that follow through over short horizons.
  - Blending both in one additive score (`z_slow + w * z_fast`) or blocking slow
    pullbacks when fast flow is negative cancels valid dip entries and adds churn.
  - Separating timescales into orthogonal non-interfering sleeves preserves both edges.
"""
from __future__ import annotations

import math

import numpy as np

from quant_autopsy.validation import paired_dm_test


def _simulate_two_scale_panel(
    n_bars: int = 1200,
    n_assets: int = 24,
    seed: int = 108,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (returns, slow_pullback_sig, fast_flow_sig)."""
    rng = np.random.default_rng(seed)
    returns = np.zeros((n_bars, n_assets), dtype=float)
    slow_sig = np.zeros((n_bars, n_assets), dtype=float)
    fast_sig = np.zeros((n_bars, n_assets), dtype=float)

    for t in range(1, n_bars - 1):
        # Broader persistent cross-sectional drift + transient short dip (negative fast flow!)
        macro_trend = rng.normal(0.0, 1.0, size=n_assets)
        healthy_dip = rng.normal(0.0, 1.0, size=n_assets)
        # Rare extreme fast breakout impulse (~4% asset-bars); sub-threshold flow is anti-pullback noise!
        impulse_mask = rng.random(n_assets) < 0.04
        fast_impulse = impulse_mask * rng.choice([-1.0, 1.0], size=n_assets) * rng.uniform(2.5, 3.6, size=n_assets)

        # True slow signal knows trend minus short dip -> during healthy dip, fast flow is negative!
        slow_sig[t] = 0.7 * macro_trend - 0.8 * healthy_dip
        fast_sig[t] = fast_impulse + 0.70 * healthy_dip + rng.normal(0.0, 0.55, size=n_assets)

        # Next-bar return (t + 1) receives modest slow pullback rebound + rare extreme impulse continuation
        next_edge = 0.00050 * slow_sig[t] + 0.0014 * fast_impulse
        returns[t + 1] = next_edge + rng.normal(0.0, 0.015, size=n_assets)

    return returns, slow_sig, fast_sig


def run() -> dict:
    returns, slow_sig, fast_sig = _simulate_two_scale_panel()
    n_bars, n_assets = returns.shape
    fee_rate = 5.0 * 1e-4

    def _eval_weights(weight_fn) -> np.ndarray:
        pnls = []
        prev_w = np.zeros(n_assets)
        for t in range(10, n_bars - 1):
            w = weight_fn(t)
            to = float(np.sum(np.abs(w - prev_w)))
            pnls.append(float(np.dot(w, returns[t + 1])) - to * fee_rate)
            prev_w = w
        return np.array(pnls, dtype=float)

    def _top_bottom_weights(score: np.ndarray, k: int = 3) -> np.ndarray:
        w = np.zeros(n_assets)
        ord_idx = np.argsort(score)
        w[ord_idx[-k:]] = 1.0 / (2.0 * k)
        w[ord_idx[:k]] = -1.0 / (2.0 * k)
        return w

    def _slow_only(t: int) -> np.ndarray:
        return _top_bottom_weights(slow_sig[t])

    def _additive_soup(t: int) -> np.ndarray:
        # Standard textbook blend mixes fast negative dip flow directly against slow pullback
        return _top_bottom_weights(slow_sig[t] + 1.4 * fast_sig[t])

    def _flow_vetoed_pullback(t: int) -> np.ndarray:
        # Cancels long candidate if fast flow < 0 (exact pullback contradiction!)
        s = slow_sig[t].copy()
        s[(s > 0) & (fast_sig[t] < 0)] *= 0.15
        s[(s < 0) & (fast_sig[t] > 0)] *= 0.15
        return _top_bottom_weights(s)

    def _orthogonal_sleeves(t: int) -> np.ndarray:
        # 75% slow structural spine untouched + 25% dedicated sleeve strictly for |fast_sig| > 2.0
        w_slow = _top_bottom_weights(slow_sig[t]) * 0.75
        imp = np.where(np.abs(fast_sig[t]) > 2.0, np.sign(fast_sig[t]), 0.0)
        w_fast = np.zeros(n_assets)
        if np.sum(np.abs(imp)) > 0:
            w_fast = (imp / np.sum(np.abs(imp))) * 0.25
        return w_slow + w_fast

    r_slow = _eval_weights(_slow_only)
    r_soup = _eval_weights(_additive_soup)
    r_veto = _eval_weights(_flow_vetoed_pullback)
    r_orth = _eval_weights(_orthogonal_sleeves)

    dm_orth_vs_soup = paired_dm_test(r_orth, r_soup, higher_is_better=True)

    def _stats(a: np.ndarray) -> dict:
        sr = float(np.mean(a) / max(float(np.std(a)), 1e-12) * math.sqrt(365.0 * 6.0))
        cum = float((np.prod(1.0 + np.clip(a, -0.5, 0.5)) - 1.0) * 100.0)
        return {"ann_sharpe": round(sr, 3), "cum_pct": round(cum, 2)}

    return {
        "corr_slow_vs_fast": round(float(np.corrcoef(slow_sig.ravel(), fast_sig.ravel())[0, 1]), 4),
        "slow_only": _stats(r_slow),
        "monolithic_additive_soup": _stats(r_soup),
        "flow_vetoed_pullback": _stats(r_veto),
        "orthogonal_sleeves": _stats(r_orth),
        "dm_t_orth_vs_soup": round(dm_orth_vs_soup.t_stat, 3),
        "dm_p_orth_vs_soup": round(dm_orth_vs_soup.p_value_improved, 6),
    }


if __name__ == "__main__":
    res = run()
    print("=== AUTOPSY 08: MONOLITHIC HORIZON SOUP VS ORTHOGONAL SLEEVES ===")
    print(f"Instantaneous Corr(slow_pullback, fast_flow) = {res['corr_slow_vs_fast']:+.4f}")
    for key in ("slow_only", "monolithic_additive_soup", "flow_vetoed_pullback", "orthogonal_sleeves"):
        row = res[key]
        print(f"  {key:<28}: Sharpe={row['ann_sharpe']:+.3f}, Cum={row['cum_pct']:+.2f}%")
    print(f"DM test (Orthogonal > Monolithic Soup): t={res['dm_t_orth_vs_soup']:+.3f}, p={res['dm_p_orth_vs_soup']}")

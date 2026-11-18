"""Autopsy 07: Ephemeral Lead-Lag Noise & The "Correlation Compass" Fallacy.

Demonstrates two common correlation-related failures on deterministic synthetic panels:
  1. Injecting transient cross-asset lead-lag pairs (small in-sample |r| with
     near-zero out-of-sample persistence) into a cross-sectional ranker poisons
     out-of-sample Information Coefficient (IC) and Sharpe via excess turnover.
  2. Applying a "Correlation Compass" filter (skipping correlated sector leaders
     or biasing the short leg toward high correlation with longs) sacrifices genuine
     sector-rotation alpha for cosmetic correlation diversification.
"""
from __future__ import annotations

import math

import numpy as np

from quant_autopsy.validation import paired_dm_test


def _simulate_ephemeral_leadlag_panel(
    n_bars: int = 1200,
    n_assets: int = 20,
    seed: int = 107,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (returns, true_signal, spurious_leadlag_features)."""
    rng = np.random.default_rng(seed)
    returns = np.zeros((n_bars, n_assets), dtype=float)
    true_sig = np.zeros((n_bars, n_assets), dtype=float)
    spurious_feat = np.zeros((n_bars, n_assets), dtype=float)

    # Persistent underlying cross-sectional factor
    factor = rng.normal(0.0, 0.012, size=n_bars)
    betas = rng.uniform(0.6, 1.4, size=n_assets)

    # Transient lead-lag pairs that flip sign between first half (IS) and second half (OOS)
    leader_idx = (np.arange(n_assets) + 3) % n_assets
    is_end = n_bars // 2

    for t in range(1, n_bars - 1):
        idio = rng.normal(0.0, 0.015, size=n_assets)
        sig_t = rng.normal(0.0, 1.0, size=n_assets)
        true_sig[t] = sig_t
        # Genuine weak-but-persistent edge predicts NEXT bar t+1 (~0.0009 per 1 std),
        # while transient lead-lag from t-1 -> t flips sign cleanly between IS (t < is_end) and OOS
        lead_effect = 0.0016 * np.tanh(returns[t - 1, leader_idx] / 0.015) * (1.0 if t < is_end else -1.1)
        returns[t + 1] = betas * factor[t + 1] + 0.0009 * sig_t + lead_effect + idio
        spurious_feat[t] = returns[t - 1, leader_idx]

    return returns, true_sig, spurious_feat


def _run_leadlag_poisoning(fee_bps: float = 5.0) -> dict:
    returns, true_sig, spurious_feat = _simulate_ephemeral_leadlag_panel()
    n_bars, n_assets = returns.shape
    split = n_bars // 2

    # Estimate in-sample weights on first half: clean uses only true_sig, poisoned adds spurious lead-lag
    clean_ic_is = float(np.corrcoef(true_sig[2:split].ravel(), returns[3 : split + 1].ravel())[0, 1])
    spur_ic_is = float(np.corrcoef(spurious_feat[2:split].ravel(), returns[3 : split + 1].ravel())[0, 1])
    spur_ic_oos = float(np.corrcoef(spurious_feat[split : n_bars - 1].ravel(), returns[split + 1 : n_bars].ravel())[0, 1])

    # Naive IS-fitted linear weights normalize spurious lead-lag into strong weight in OOS
    clean_score = true_sig
    poisoned_score = true_sig + 2.8 * np.sign(spur_ic_is) * (
        spurious_feat / max(float(np.std(spurious_feat[:split])), 1e-8)
    )

    clean_ics, pois_ics = [], []
    clean_pnl, pois_pnl = [], []
    prev_cw = np.zeros(n_assets)
    prev_pw = np.zeros(n_assets)
    fee_rate = fee_bps * 1e-4

    for t in range(split, n_bars - 1):
        cs = clean_score[t]
        ps = poisoned_score[t]
        fwd = returns[t + 1]

        clean_ics.append(float(np.corrcoef(cs, fwd)[0, 1]))
        pois_ics.append(float(np.corrcoef(ps, fwd)[0, 1]))

        cw = np.zeros(n_assets)
        cw[np.argsort(cs)[-3:]] = 1.0 / 6.0
        cw[np.argsort(cs)[:3]] = -1.0 / 6.0

        pw = np.zeros(n_assets)
        pw[np.argsort(ps)[-3:]] = 1.0 / 6.0
        pw[np.argsort(ps)[:3]] = -1.0 / 6.0

        c_to = float(np.sum(np.abs(cw - prev_cw)))
        p_to = float(np.sum(np.abs(pw - prev_pw)))

        clean_pnl.append(float(np.dot(cw, fwd)) - c_to * fee_rate)
        pois_pnl.append(float(np.dot(pw, fwd)) - p_to * fee_rate)
        prev_cw, prev_pw = cw, pw

    c_arr = np.array(clean_pnl, dtype=float)
    p_arr = np.array(pois_pnl, dtype=float)
    dm = paired_dm_test(c_arr, p_arr, higher_is_better=True)

    def _sr(a: np.ndarray) -> float:
        return round(float(np.mean(a) / max(float(np.std(a)), 1e-12) * math.sqrt(365.0 * 6.0)), 3)

    return {
        "spurious_ic_is": round(spur_ic_is, 4),
        "spurious_ic_oos": round(spur_ic_oos, 4),
        "clean_oos_ic": round(float(np.mean(clean_ics)), 4),
        "poisoned_oos_ic": round(float(np.mean(pois_ics)), 4),
        "clean_oos_sharpe": _sr(c_arr),
        "poisoned_oos_sharpe": _sr(p_arr),
        "dm_t_clean_vs_poisoned": round(dm.t_stat, 3),
    }


def _run_correlation_compass_fallacy(
    n_bars: int = 900,
    n_sectors: int = 3,
    per_sector: int = 6,
    seed: int = 207,
) -> dict:
    """Compare pure momentum ranking vs correlation-exclusion / correlation-shorting."""
    rng = np.random.default_rng(seed)
    n_assets = n_sectors * per_sector
    returns = np.zeros((n_bars, n_assets), dtype=float)
    # Slow regime-switching sector drifts: sector 0/1/2 rotate smoothly between bull/bear regimes
    sector_drift = np.zeros((n_bars, n_sectors), dtype=float)
    base_drift = np.array([0.0022, 0.0002, -0.0022], dtype=float)

    for t in range(1, n_bars):
        if t % 150 == 0:
            base_drift = np.roll(base_drift, 1)
        sector_factor = rng.normal(0.0, 0.016, size=n_sectors)
        sector_drift[t] = base_drift + sector_factor
        for s in range(n_sectors):
            sl = slice(s * per_sector, (s + 1) * per_sector)
            # Individual asset alpha gradient inside each sector + correlated sector shock
            asset_edge = np.linspace(0.0008, -0.0004, per_sector)
            returns[t, sl] = sector_drift[t, s] + asset_edge + rng.normal(0.0, 0.010, size=per_sector)

    lookback = 36
    fee_rate = 5.0 * 1e-4
    unconstrained_ret, dedup_ret, hedged_short_ret = [], [], []
    prev_u = np.zeros(n_assets)
    prev_d = np.zeros(n_assets)
    prev_h = np.zeros(n_assets)

    for t in range(lookback + 12, n_bars - 1):
        # 12-bar cross-sectional momentum score captures slow persistent sector rotation
        mom = np.sum(returns[t - 11 : t + 1], axis=0)
        corr = np.corrcoef(returns[t - lookback : t + 1].T)
        corr = np.nan_to_num(corr, nan=0.0)
        order_desc = np.argsort(-mom)
        order_asc = np.argsort(mom)

        # 1. Pure top-3 long / bottom-3 short
        uw = np.zeros(n_assets)
        uw[order_desc[:3]] = 1.0 / 6.0
        uw[order_asc[:3]] = -1.0 / 6.0

        # 2. Correlation dedup: reject any long candidate correlated >= 0.50 with already picked long
        picked_l: list[int] = []
        for idx in order_desc:
            if all(corr[idx, p] < 0.50 for p in picked_l):
                picked_l.append(int(idx))
            if len(picked_l) == 3:
                break
        if len(picked_l) < 3:
            for idx in order_desc:
                if int(idx) not in picked_l:
                    picked_l.append(int(idx))
                if len(picked_l) == 3:
                    break
        dw = np.zeros(n_assets)
        dw[picked_l] = 1.0 / 6.0
        dw[order_asc[:3]] = -1.0 / 6.0

        # 3. Cross-leg correlation hedging: bias shorts toward high correlation with longs
        top_longs = order_desc[:3]
        avg_corr_to_long = np.mean(corr[:, top_longs], axis=1)
        hedged_short_score = -mom / max(float(np.std(mom)), 1e-8) + 3.0 * avg_corr_to_long
        hedged_short_score[top_longs] = -1e9
        shorts_h = np.argsort(-hedged_short_score)[:3]
        hw = np.zeros(n_assets)
        hw[top_longs] = 1.0 / 6.0
        hw[shorts_h] = -1.0 / 6.0

        fwd = returns[t + 1]
        unconstrained_ret.append(float(np.dot(uw, fwd)) - float(np.sum(np.abs(uw - prev_u))) * fee_rate)
        dedup_ret.append(float(np.dot(dw, fwd)) - float(np.sum(np.abs(dw - prev_d))) * fee_rate)
        hedged_short_ret.append(float(np.dot(hw, fwd)) - float(np.sum(np.abs(hw - prev_h))) * fee_rate)
        prev_u, prev_d, prev_h = uw, dw, hw

    def _metrics(r: list[float]) -> dict:
        a = np.array(r, dtype=float)
        sr = float(np.mean(a) / max(float(np.std(a)), 1e-12) * math.sqrt(365.0 * 6.0))
        cum = float((np.prod(1.0 + np.clip(a, -0.5, 0.5)) - 1.0) * 100.0)
        return {"ann_sharpe": round(sr, 3), "cum_pct": round(cum, 2)}

    return {
        "unconstrained_top_k": _metrics(unconstrained_ret),
        "corr_dedup_leaders": _metrics(dedup_ret),
        "corr_hedged_short": _metrics(hedged_short_ret),
    }


def run() -> dict:
    return {
        "leadlag_poisoning": _run_leadlag_poisoning(),
        "correlation_compass_fallacy": _run_correlation_compass_fallacy(),
    }


if __name__ == "__main__":
    res = run()
    print("=== AUTOPSY 07: EPHEMERAL CORRELATION NOISE & CORRELATION COMPASS ===")
    ll = res["leadlag_poisoning"]
    print(
        f"Ephemeral Lead-Lag IC : IS={ll['spurious_ic_is']:+.4f} -> OOS={ll['spurious_ic_oos']:+.4f} | "
        f"Ranker OOS IC: clean={ll['clean_oos_ic']:+.4f} vs poisoned={ll['poisoned_oos_ic']:+.4f} "
        f"(Sharpe {ll['clean_oos_sharpe']:+.3f} vs {ll['poisoned_oos_sharpe']:+.3f}, DM t={ll['dm_t_clean_vs_poisoned']:+.3f})"
    )
    cc = res["correlation_compass_fallacy"]
    for k, v in cc.items():
        print(f"Selector [{k:<20}]: Sharpe={v['ann_sharpe']:+.3f}, Cum={v['cum_pct']:+.2f}%")

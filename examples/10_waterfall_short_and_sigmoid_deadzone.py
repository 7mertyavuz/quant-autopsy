"""Autopsy 10: Chasing Waterfall Cascades & The Uncalibrated Sigmoid Dead-Zone.

Demonstrates two separate quantitative failure modes:
  A. Blindly shorting extreme multi-bar selloff waterfalls walks directly into
     violent short-covering V-rebounds and suffers negative net expectancy.
  B. An online multiplicative sizing gate m = m_min + (m_max - m_min) * sigmoid(w^T f)
     fails silently when:
       (i) raw unnormalized small dot products freeze sigmoid inside [0.46, 0.54], and
       (ii) subtracting raw mean(r) from right-skewed returns makes >60% of updates
            negative, driving average leverage below neutral 1.0x.
"""
from __future__ import annotations

import math

import numpy as np


def _run_waterfall_cascade_trap(n_bars: int = 1200, n_assets: int = 16, seed: int = 110) -> dict:
    rng = np.random.default_rng(seed)
    returns = rng.normal(0.0, 0.012, size=(n_bars, n_assets))

    # Inject clean 3-bar waterfall selloffs (~3% chance every 6 bars)
    # 66% snap back with a violent short squeeze (+6%..+12%), 34% drift slightly lower
    t = 5
    while t < n_bars - 4:
        mask = rng.random(n_assets) < 0.035
        if np.any(mask):
            for a in np.where(mask)[0]:
                returns[t - 2, a] = rng.uniform(-0.025, -0.018)
                returns[t - 1, a] = rng.uniform(-0.028, -0.020)
                returns[t, a] = rng.uniform(-0.035, -0.026)  # cum3 crosses -0.07 ONLY at bar t
                if rng.random() < 0.66:
                    returns[t + 1, a] = rng.uniform(0.055, 0.115)
                else:
                    returns[t + 1, a] = rng.uniform(-0.040, -0.015)
        t += 6

    fee_roundtrip = 0.0010
    trade_pnls = []
    cooldown = np.zeros(n_assets, dtype=int)
    for t in range(3, n_bars - 1):
        cum3 = np.sum(returns[t - 2 : t + 1], axis=0)
        for a in range(n_assets):
            if t < cooldown[a]:
                continue
            if cum3[a] < -0.07:
                # Short the waterfall breakdown into t+1
                trade_pnls.append(float(-returns[t + 1, a] - fee_roundtrip))
                cooldown[a] = t + 4

    arr = np.array(trade_pnls, dtype=float)
    return {
        "n_trades": len(arr),
        "win_rate_pct": round(float(np.mean(arr > 0.0) * 100.0), 1),
        "mean_trade_pct": round(float(np.mean(arr) * 100.0), 3),
        "worst_squeeze_pct": round(float(np.min(arr) * 100.0), 2),
        "net_cum_pct": round(float((np.prod(1.0 + np.clip(arr * 0.25, -0.5, 0.5)) - 1.0) * 100.0), 2),
    }


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-12.0, min(12.0, x))))


def _run_sigmoid_deadzone_audit(n_steps: int = 800, seed: int = 210) -> dict:
    rng = np.random.default_rng(seed)
    # Positively skewed realistic strategy return stream modulated by true latent quality q
    q = rng.normal(0.0, 1.0, size=n_steps)
    feats = np.column_stack([q + rng.normal(0.0, 0.35, n_steps), rng.normal(0.0, 1.0, n_steps)])
    # Skewed returns: wins are larger than frequent small scratches; quality q > 0 raises right-tail odds
    base = np.where(
        rng.random(n_steps) < (0.34 + 0.14 * np.tanh(q)),
        rng.uniform(0.015, 0.065, size=n_steps),
        rng.uniform(-0.014, -0.002, size=n_steps),
    )

    def _sim_gate(use_zscore: bool, use_zero_center_reward: bool) -> dict:
        w = np.array([0.04, 0.0], dtype=float)  # realistic small bounded online weights
        bias = 0.0  # adaptive gate threshold / bias
        logits_hist: list[float] = []
        r_hist: list[float] = []
        sig_vals: list[float] = []
        mults: list[float] = []
        gated_ret: list[float] = []

        for t in range(n_steps):
            raw_logit = float(np.dot(w, feats[t])) + bias
            logits_hist.append(raw_logit)

            if use_zscore and len(logits_hist) >= 30:
                win = np.array(logits_hist[-100:-1] if len(logits_hist) > 100 else logits_hist[:-1], dtype=float)
                mu = float(np.mean(win))
                sd = max(float(np.std(win)), 1e-6)
                z = (raw_logit - mu) / sd
            else:
                z = raw_logit

            p = _sigmoid(z)
            # Symmetric around 1.0x when p=0.50: [0.5x .. 1.5x]
            m = 0.5 + 1.0 * p
            sig_vals.append(p)
            mults.append(m)

            r_t = float(base[t])
            gated_ret.append(m * r_t)
            r_hist.append(r_t)

            # Online weight update: naive mean(r) under right-skew vs bounded zero-centered reward
            if use_zero_center_reward:
                adv = math.tanh(r_t / 0.018)
                w = np.clip(w + 0.020 * adv * feats[t], -0.15, 0.15)
                bias = float(np.clip(bias + 0.005 * adv, -0.05, 0.05))
            else:
                mean_r = float(np.mean(r_hist[-100:]))
                adv = math.tanh((r_t - mean_r) / 0.018)
                w = np.clip(w + 0.003 * adv * feats[t], -0.05, 0.05)
                # Under right-skewed returns, r_t < mean(r) ~65% of the time -> pulls bias negative!
                bias = float(np.clip(bias + 0.012 * adv, -0.35, 0.35))

        g_arr = np.array(gated_ret, dtype=float)
        s_arr = np.array(sig_vals, dtype=float)
        return {
            "sigmoid_range": [round(float(np.min(s_arr)), 3), round(float(np.max(s_arr)), 3)],
            "avg_multiplier": round(float(np.mean(mults)), 3),
            "frac_below_1x_pct": round(float(np.mean(np.array(mults) < 1.0) * 100.0), 1),
            "sharpe": round(float(np.mean(g_arr) / max(float(np.std(g_arr)), 1e-12) * math.sqrt(252.0)), 3),
        }

    return {
        "raw_deadzone_mean_centered": _sim_gate(use_zscore=False, use_zero_center_reward=False),
        "causal_zscore_zero_centered": _sim_gate(use_zscore=True, use_zero_center_reward=True),
    }


def run() -> dict:
    return {
        "waterfall_cascade_short": _run_waterfall_cascade_trap(),
        "sigmoid_deadzone": _run_sigmoid_deadzone_audit(),
    }


if __name__ == "__main__":
    res = run()
    print("=== AUTOPSY 10: WATERFALL SHORT TRAP & SIGMOID DEAD-ZONE ===")
    wf = res["waterfall_cascade_short"]
    print(
        f"Waterfall Cascade Short: trades={wf['n_trades']}, WR={wf['win_rate_pct']}%, "
        f"mean={wf['mean_trade_pct']:+.3f}%, worst={wf['worst_squeeze_pct']:+.2f}%, cum={wf['net_cum_pct']:+.2f}%"
    )
    sd = res["sigmoid_deadzone"]
    for name, row in sd.items():
        print(
            f"  Gate [{name:<28}]: sig_rng={row['sigmoid_range']}, avg_m={row['avg_multiplier']:.3f}x, "
            f"<1x={row['frac_below_1x_pct']}%, Sharpe={row['sharpe']:+.3f}"
        )

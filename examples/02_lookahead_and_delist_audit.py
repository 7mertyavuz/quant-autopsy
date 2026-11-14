"""Autopsy 02: Quantifying Lookahead Leakage, Delist Survivorship, Variance Double-Counting, and No-Op Fallbacks.

Illustrates four classic silent research bugs and their exact measurable fixes:
  1. Full-sample feature median scaling vs strictly causal expanding median.
  2. Survivorship masking of delisted losers vs honest terminal mark-to-market loss.
  3. Variance double-counting in jump-diffusion calibration (naive total var vs jump-stripped).
  4. Infeasible optimizer cliff starting at -inf returning silent 1/N instead of flagging.
"""
from __future__ import annotations

import numpy as np

from quant_autopsy.calibration import (
    bates_jump_stripped_variance,
    projected_ascent_with_feasibility,
)
from quant_autopsy.simulator import generate_cross_sectional_panel
from quant_autopsy.validation import (
    causal_expanding_median,
    negative_control_gate,
    survivorship_mtm_step,
)


def run() -> dict:
    panel = generate_cross_sectional_panel(n_bars=800, n_assets=14, seed=7)
    r = panel.returns
    alive = panel.alive_mask

    # 1. Lookahead demo: full-sample median vs causal expanding median on noisy spread proxy
    spread_proxy = r[:, 0].copy()
    spread_proxy[-120:] += 0.08  # late regime shift
    full_sample_med = float(np.median(spread_proxy))
    causal_med = causal_expanding_median(spread_proxy, min_periods=30)
    early_bias = abs(full_sample_med - float(np.mean(causal_med[30:200])))

    # 2. Delist survivorship audit: dip-buying / equal-weight basket hitting a -92% delist bar
    # Naive engine masks dead coins at delist bar before realizing terminal crash;
    # Honest survivorship_mtm_step books the full realized terminal loss.
    t_steps, n_assets = r.shape
    naive_eq = [1.0]
    honest_eq = [1.0]

    prev_w = np.zeros(n_assets, dtype=float)
    delist_map = {a: d for a, d in panel.delisted_at.items()}
    for t in range(30, t_steps):
        alive_t = alive[t].copy()
        delisted_now = np.array([delist_map.get(a, -1) == t for a in range(n_assets)], dtype=bool)
        naive_step = float(np.sum(np.where(delisted_now, 0.0, prev_w) * r[t]))
        honest_step = survivorship_mtm_step(prev_w, r[t], alive_t, delisted_at_t=delisted_now)

        naive_eq.append(naive_eq[-1] * (1.0 + naive_step))
        honest_eq.append(honest_eq[-1] * (1.0 + honest_step))

        # Mean-reversion / bottom-4 contrarian dip-buyer (classic delist trap!)
        prior_r = r[t]
        valid = np.isfinite(prior_r) & alive[t]
        w_next = np.zeros(n_assets, dtype=float)
        if np.sum(valid) >= 4:
            losers = np.argsort(np.where(valid, prior_r, np.inf))[:4]
            w_next[losers] = 1.0 / len(losers)
        prev_w = w_next

    # 3. Bates jump variance double-counting check on asset #2 (contains terminal crash jumps)
    naive_var, diff_var, n_jumps = bates_jump_stripped_variance(r[:350, 2], window=20, z_threshold=3.2)

    # 4. Infeasible optimizer cliff detection (-inf returns honest fail instead of 1/N)
    def cliff_obj(w: np.ndarray) -> float:
        return -np.inf if float(np.sum(w)) > 0.35 else float(np.sum(w * 0.05) - 0.5 * np.sum(w**2))

    w_safe, moved, opt_status = projected_ascent_with_feasibility(
        lambda w: np.full_like(w, 0.05) - w,
        cliff_obj,
        n_assets=4,
        max_gross_capacity=0.30,
    )

    # 5. Negative control gate: bare mean improvement on white noise falsely triggers without significance test
    def bare_mean_selector(noise_ret: np.ndarray, noise_sig: np.ndarray) -> float:
        return float(np.mean(np.sign(noise_sig[:-1]) * noise_ret[1:]))

    passed_neg, fpr = negative_control_gate(bare_mean_selector, n_simulations=40, seed=12)

    return {
        "lookahead_early_median_shift": round(early_bias, 5),
        "survivorship_naive_terminal_wealth": round(naive_eq[-1], 4),
        "survivorship_honest_terminal_wealth": round(honest_eq[-1], 4),
        "bates_naive_var": round(naive_var, 6),
        "bates_jump_stripped_var": round(diff_var, 6),
        "bates_jumps_detected": n_jumps,
        "optimizer_safe_gross": round(float(np.sum(w_safe)), 4),
        "optimizer_moved": moved,
        "optimizer_status": opt_status,
        "bare_selector_false_positive_rate": round(fpr, 3),
        "bare_selector_passed_neg_control": passed_neg,
    }


if __name__ == "__main__":
    out = run()
    print("=== AUTOPSY 02: LOOKAHEAD, SURVIVORSHIP, VARIANCE DOUBLE-COUNTING & NO-OP CLIFFS ===")
    for k, v in out.items():
        print(f"  {k:<42}: {v}")

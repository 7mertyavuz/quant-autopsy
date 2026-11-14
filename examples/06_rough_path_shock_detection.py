"""Autopsy 06: 2nd-Order Rough-Path Levy Area + Stiefel Shock Detection on CAS Flash Crashes.

Runs three integrated checks:
  1. Stylized-facts audit on the synthetic flash-crash stream (verifies fat tails,
     volatility clustering, and negative leverage correlation).
  2. Causal RoughShockDetector (exponential 2nd-order Levy area + Stiefel residual)
     recall & false-alarm rate on the asynchronous liquidation cascade.
  3. Probabilistic interval calibration gate (CRPS + empirical coverage enforcement).
"""
from __future__ import annotations

import numpy as np

from quant_autopsy.calibration import empirical_interval_coverage, stylized_facts_audit
from quant_autopsy.shock_detector import RoughShockConfig, RoughShockDetector
from quant_autopsy.simulator import generate_flash_crash_stream


def run() -> dict:
    stream = generate_flash_crash_stream(n_events=900, crash_start=420, crash_end=475, seed=101)
    facts = stylized_facts_audit(stream.prices)

    # Channel 0: cumulative signed log-return; Channel 1: scaled orderflow imbalance
    log_p = np.log(stream.prices / stream.prices[0])
    cum_flow = np.cumsum(stream.signed_volumes) / 250.0
    features = np.column_stack([log_p, cum_flow])

    detector = RoughShockDetector(
        n_channels=2,
        config=RoughShockConfig(gamma=0.25, levy_weight=1.5, baseline_window=150, z_threshold=2.8, warm_min=60),
    )
    sig = detector.detect_stream(features, stream.timestamps)

    crash_mask = stream.is_shock_regime
    calm_mask = (~crash_mask) & (np.arange(len(crash_mask)) >= 60)
    crash_recall = float(np.mean(sig.is_shock[crash_mask]))
    calm_fpr = float(np.mean(sig.is_shock[calm_mask]))
    peak_z_crash = float(np.max(sig.shock_zscore[crash_mask]))
    median_z_calm = float(np.median(sig.shock_zscore[calm_mask]))

    # Compare an overconfident forecast fan vs honest well-calibrated fan (same mean!)
    rng = np.random.default_rng(5)
    t_eval = 200
    true_y = rng.normal(0.0, 1.0, size=t_eval)
    overconf_fan = rng.normal(0.0, 0.25, size=(t_eval, 80))   # tight middle, terrible tail coverage
    calibrated_fan = rng.normal(0.0, 1.0, size=(t_eval, 80))

    audit_bad = empirical_interval_coverage(overconf_fan, true_y, nominal_level=0.50)
    audit_good = empirical_interval_coverage(calibrated_fan, true_y, nominal_level=0.50)

    return {
        "stylized_facts_score": f"{facts.score}/3",
        "excess_kurtosis": round(facts.excess_kurtosis, 2),
        "vol_clustering_lag1": round(facts.vol_clustering_lag1, 3),
        "leverage_corr": round(facts.leverage_corr, 3),
        "crash_recall_pct": round(crash_recall * 100.0, 1),
        "calm_false_positive_pct": round(calm_fpr * 100.0, 2),
        "crash_peak_z": round(peak_z_crash, 2),
        "calm_median_z": round(median_z_calm, 2),
        "overconfident_fan_cov": round(audit_bad.empirical_coverage, 3),
        "overconfident_capital_mult": audit_bad.capital_multiplier,
        "calibrated_fan_cov": round(audit_good.empirical_coverage, 3),
        "calibrated_capital_mult": audit_good.capital_multiplier,
    }


if __name__ == "__main__":
    res = run()
    print("=== AUTOPSY 06: ROUGH-PATH LEVY SHOCK DETECTOR + STYLIZED FACTS & CALIBRATION GATE ===")
    for k, v in res.items():
        print(f"  {k:<32}: {v}")

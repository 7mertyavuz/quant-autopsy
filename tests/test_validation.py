from __future__ import annotations

import numpy as np

from quant_autopsy.validation import (
    benjamini_hochberg_fdr,
    causal_expanding_median,
    check_temporal_truncation,
    deflated_sharpe_ratio,
    filter_finite_scores,
    negative_control_gate,
    paired_dm_test,
    probabilistic_sharpe_ratio,
    survivorship_mtm_step,
)


def test_causal_expanding_median_has_zero_future_leakage() -> None:
    base = np.arange(100, dtype=float)
    shocked = base.copy()
    shocked[80:] += 10000.0  # massive future shock after t=80

    med_base = causal_expanding_median(base, min_periods=10)
    med_shocked = causal_expanding_median(shocked, min_periods=10)
    assert np.allclose(med_base[:80], med_shocked[:80])


def test_temporal_truncation_audit_passes_deterministic_signal() -> None:
    arr = np.sin(np.linspace(0, 6, 80))
    ok, msg = check_temporal_truncation(lambda s: float(np.mean(s[-10:])), arr, min_window=20, step=10)
    assert ok
    assert "Passed" in msg


def test_survivorship_mtm_step_charges_terminal_delist_loss() -> None:
    prev_w = np.array([0.5, 0.5])
    bar_ret = np.array([-0.90, 0.02])
    alive = np.array([False, True])
    delisted_now = np.array([True, False])

    pnl = survivorship_mtm_step(prev_w, bar_ret, alive, delisted_at_t=delisted_now)
    assert np.isclose(pnl, 0.5 * (-0.90) + 0.5 * 0.02)

    # Missing return at delist defaults to full delist_penalty (-1.0)
    pnl_nan = survivorship_mtm_step(prev_w, np.array([np.nan, 0.02]), alive, delisted_at_t=delisted_now)
    assert np.isclose(pnl_nan, 0.5 * (-1.0) + 0.5 * 0.02)


def test_filter_finite_scores_preserves_masked_nans() -> None:
    scores = np.array([1.2, np.nan, -0.5, np.inf])
    mask = np.array([True, True, False, True])
    cleaned, valid = filter_finite_scores(scores, mask=mask)
    assert valid.tolist() == [True, False, False, False]
    assert np.isnan(cleaned[1]) and np.isnan(cleaned[2]) and np.isnan(cleaned[3])


def test_psr_dsr_and_paired_dm() -> None:
    psr = probabilistic_sharpe_ratio(0.15, 0.0, n_observations=300)
    assert 0.99 < psr <= 1.0

    dsr = deflated_sharpe_ratio(0.05, n_trials=200, variance_of_sharpes=0.01, n_observations=200)
    assert not dsr.is_significant

    rng = np.random.default_rng(7)
    base = rng.normal(0.0, 0.01, size=200)
    better = base + 0.004
    rep = paired_dm_test(better, base, higher_is_better=True)
    assert rep.passes_at_5pct
    assert rep.t_stat > 3.0


def test_negative_control_gate_rejects_noisy_bare_mean() -> None:
    passed, fpr = negative_control_gate(
        lambda r, s: float(np.mean(s * r)),
        n_simulations=30,
        seed=1,
        max_false_positive_rate=0.10,
    )
    assert not passed
    assert fpr > 0.25


def test_benjamini_hochberg_fdr_controls_rejections() -> None:
    p = np.array([0.001, 0.008, 0.039, 0.41, 0.88])
    rej = benjamini_hochberg_fdr(p, q=0.05)
    assert rej.tolist() == [True, True, False, False, False]

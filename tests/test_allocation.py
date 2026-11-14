from __future__ import annotations

import numpy as np

from quant_autopsy.allocation import (
    apply_no_trade_band,
    cross_sectional_zscore,
    inverse_vol_weights,
    portfolio_turnover,
    qlike_eigen_shrink_cov,
    spinu_erc_weights,
)


def test_cross_sectional_zscore_preserves_masked_nans() -> None:
    mat = np.array([[1.0, 2.0, 3.0, 999.0]])
    mask = np.array([[True, True, True, False]])
    z = cross_sectional_zscore(mat, mask=mask)
    assert np.isnan(z[0, 3])
    assert np.isclose(np.nanmean(z[0]), 0.0)


def test_inverse_vol_weights_respects_floor_and_cap() -> None:
    vols = np.array([1e-5, 0.05, 0.05])
    raw = inverse_vol_weights(vols, min_vol_floor=1e-7)
    floored = inverse_vol_weights(vols, min_vol_floor=0.02, max_weight=0.45)
    assert raw[0] > 0.99
    assert floored[0] <= 0.451


def test_spinu_erc_equalizes_risk_contributions() -> None:
    rng = np.random.default_rng(14)
    rets = rng.normal(0.0, 1.0, size=(300, 4)) * np.array([0.005, 0.015, 0.025, 0.040])
    cov = qlike_eigen_shrink_cov(rets, shrinkage=0.20)
    w = spinu_erc_weights(cov)

    assert np.isclose(np.sum(w), 1.0)
    assert np.all(w > 0.0)
    rc = w * (cov @ w)
    assert np.max(rc) / np.min(rc) < 1.01


def test_no_trade_band_reduces_turnover() -> None:
    w = np.array([[0.5, -0.5], [0.49, -0.49], [0.51, -0.51], [0.48, -0.48]], dtype=float)
    buf = apply_no_trade_band(w, band=0.05)
    assert portfolio_turnover(buf) < portfolio_turnover(w)

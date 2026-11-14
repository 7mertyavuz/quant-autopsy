from __future__ import annotations

import numpy as np

from quant_autopsy.calibration import (
    bates_jump_stripped_variance,
    crps_empirical,
    empirical_interval_coverage,
    projected_ascent_with_feasibility,
    stylized_facts_audit,
    uncalibrated_kelly_fraction,
)
from quant_autopsy.simulator import generate_flash_crash_stream


def test_crps_rewards_truthful_spread_over_overconfident_point() -> None:
    rng = np.random.default_rng(42)
    y = rng.normal(0.0, 1.0, size=150)
    truthful = rng.normal(0.0, 1.0, size=(150, 100))
    overconf = rng.normal(0.0, 0.08, size=(150, 100))

    mean_true = float(np.mean([crps_empirical(truthful[i], y[i]) for i in range(150)]))
    mean_over = float(np.mean([crps_empirical(overconf[i], y[i]) for i in range(150)]))
    assert mean_true < mean_over


def test_empirical_coverage_gate_blocks_overconfident_capital() -> None:
    rng = np.random.default_rng(3)
    y = rng.normal(0.0, 1.0, size=120)
    bad = rng.normal(0.0, 0.15, size=(120, 60))
    good = rng.normal(0.0, 1.0, size=(120, 60))

    bad_audit = empirical_interval_coverage(bad, y, nominal_level=0.50)
    good_audit = empirical_interval_coverage(good, y, nominal_level=0.50)
    assert not bad_audit.is_calibrated and bad_audit.capital_multiplier == 0.0
    assert good_audit.is_calibrated and good_audit.capital_multiplier == 1.0


def test_stylized_facts_passes_synthetic_crash_stream() -> None:
    stream = generate_flash_crash_stream(seed=101)
    rep = stylized_facts_audit(stream.prices)
    assert rep.score == 3


def test_bates_jump_stripped_variance_reduces_inflated_theta() -> None:
    rng = np.random.default_rng(8)
    r = rng.normal(0.0, 0.01, size=200)
    r[60] = -0.35
    r[130] = 0.28
    naive_v, clean_v, n_jumps = bates_jump_stripped_variance(r, window=20, z_threshold=3.5)
    assert n_jumps >= 2
    assert clean_v < naive_v * 0.25


def test_projected_ascent_detects_infeasible_cliff() -> None:
    def always_infeasible(w: np.ndarray) -> float:
        return -np.inf if float(np.sum(np.abs(w))) > 1e-6 else -1.0

    w, moved, status = projected_ascent_with_feasibility(
        lambda w: np.ones_like(w),
        always_infeasible,
        n_assets=3,
    )
    assert not moved
    assert status in {"infeasible_at_all_scales", "stalled_at_start"}
    assert float(np.sum(w)) <= 1e-6


def test_uncalibrated_kelly_refuses_capital_and_caps_leverage() -> None:
    assert uncalibrated_kelly_fraction(0.65, 1.5, calibrated=False) == 0.0
    f = uncalibrated_kelly_fraction(0.60, 2.0, fractional_scale=0.25, max_leverage=1.0, calibrated=True)
    assert 0.0 < f <= 1.0

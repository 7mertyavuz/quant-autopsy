from __future__ import annotations

import importlib
import sys
from pathlib import Path

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"


def test_all_autopsy_examples_execute_cleanly() -> None:
    if str(EXAMPLES_DIR) not in sys.path:
        sys.path.insert(0, str(EXAMPLES_DIR))

    for name in [
        "01_hft_taker_trap",
        "02_lookahead_and_delist_audit",
        "03_high_ic_turnover_breakeven",
        "04_double_vol_norm_paradox",
        "05_blind_funding_squeeze_trap",
        "06_rough_path_shock_detection",
        "07_ephemeral_correlation_noise",
        "08_destructive_horizon_soup",
        "09_early_breakeven_and_pyramid_trap",
        "10_waterfall_short_and_sigmoid_deadzone",
    ]:
        mod = importlib.import_module(name)
        res = mod.run()
        assert isinstance(res, dict) and len(res) > 0


def test_autopsy_07_correlation_failures() -> None:
    if str(EXAMPLES_DIR) not in sys.path:
        sys.path.insert(0, str(EXAMPLES_DIR))
    res = importlib.import_module("07_ephemeral_correlation_noise").run()
    ll = res["leadlag_poisoning"]
    cc = res["correlation_compass_fallacy"]
    assert ll["clean_oos_sharpe"] > ll["poisoned_oos_sharpe"]
    assert cc["unconstrained_top_k"]["ann_sharpe"] > cc["corr_dedup_leaders"]["ann_sharpe"]
    assert cc["unconstrained_top_k"]["ann_sharpe"] > cc["corr_hedged_short"]["ann_sharpe"]


def test_autopsy_08_horizon_soup_vs_orthogonal() -> None:
    if str(EXAMPLES_DIR) not in sys.path:
        sys.path.insert(0, str(EXAMPLES_DIR))
    res = importlib.import_module("08_destructive_horizon_soup").run()
    assert res["orthogonal_sleeves"]["ann_sharpe"] > res["slow_only"]["ann_sharpe"]
    assert res["slow_only"]["ann_sharpe"] > res["monolithic_additive_soup"]["ann_sharpe"]
    assert res["dm_p_orth_vs_soup"] < 0.01


def test_autopsy_09_exit_choke_and_pyramiding() -> None:
    if str(EXAMPLES_DIR) not in sys.path:
        sys.path.insert(0, str(EXAMPLES_DIR))
    res = importlib.import_module("09_early_breakeven_and_pyramid_trap").run()
    assert res["wide_tail_baseline"]["sharpe"] > res["early_breakeven_choke"]["sharpe"]
    assert res["wide_tail_baseline"]["cum_pct"] > res["tight_tp_tail_cap"]["cum_pct"]
    assert res["convex_pyramiding_2x"]["max_dd_pct"] < res["wide_tail_baseline"]["max_dd_pct"]


def test_autopsy_10_waterfall_and_deadzone() -> None:
    if str(EXAMPLES_DIR) not in sys.path:
        sys.path.insert(0, str(EXAMPLES_DIR))
    res = importlib.import_module("10_waterfall_short_and_sigmoid_deadzone").run()
    assert res["waterfall_cascade_short"]["net_cum_pct"] < 0.0
    raw = res["sigmoid_deadzone"]["raw_deadzone_mean_centered"]
    zsc = res["sigmoid_deadzone"]["causal_zscore_zero_centered"]
    assert raw["sigmoid_range"][1] - raw["sigmoid_range"][0] < 0.25
    assert zsc["sigmoid_range"][1] - zsc["sigmoid_range"][0] > 0.70
    assert raw["avg_multiplier"] < 0.98

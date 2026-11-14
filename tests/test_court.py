from __future__ import annotations

import numpy as np

from quant_autopsy.court import ExecutionConfig, ExecutionCourt, friction_breakeven_sweep
from quant_autopsy.simulator import generate_microstructure_stream


def test_taker_court_taxes_microstructure_edge() -> None:
    prices, forecasts = generate_microstructure_stream(n_ticks=5000, signal_edge_bps=1.5, seed=11)
    paper = ExecutionCourt("BTCUSDT", ExecutionConfig.optimistic_paper()).simulate(
        prices, forecasts, horizon_ticks=40, threshold_bps=1.2
    )
    taker = ExecutionCourt(
        "BTCUSDT",
        ExecutionConfig(taker_fee_bps=5.0, spread_bps=2.0, slippage_bps=1.0, latency_ticks=2),
    ).simulate(prices, forecasts, horizon_ticks=40, threshold_bps=1.2)

    assert paper.n_trades > 20
    assert taker.net_pnl_bps < paper.net_pnl_bps
    assert taker.total_cost_bps > 0.0


def test_symmetric_exit_shield_is_stricter_than_asymmetric_maker() -> None:
    prices, forecasts = generate_microstructure_stream(n_ticks=5000, signal_edge_bps=2.0, seed=11)
    asym = ExecutionCourt(
        "ETHUSDT",
        ExecutionConfig(mode="maker", maker_fee_bps=2.0, taker_fee_bps=5.0, spread_bps=2.0, symmetric_exit_shield=False),
    ).simulate(prices, forecasts, horizon_ticks=40, threshold_bps=1.2)
    sym = ExecutionCourt(
        "ETHUSDT",
        ExecutionConfig(mode="maker", maker_fee_bps=2.0, taker_fee_bps=5.0, spread_bps=2.0, symmetric_exit_shield=True),
    ).simulate(prices, forecasts, horizon_ticks=40, threshold_bps=1.2)

    assert sym.total_cost_bps >= asym.total_cost_bps
    assert sym.net_pnl_bps <= asym.net_pnl_bps


def test_friction_breakeven_sweep_is_monotone_in_fee() -> None:
    w = np.array([[0.5, -0.5], [-0.5, 0.5], [0.5, -0.5], [-0.5, 0.5]], dtype=float)
    r = np.array([[0.002, 0.0], [0.0, 0.002], [0.002, 0.0], [0.0, 0.002]], dtype=float)
    rows = friction_breakeven_sweep(w, r, fee_grid_bps=(0.0, 5.0, 10.0))
    assert rows[0]["total_return"] > rows[1]["total_return"] > rows[2]["total_return"]

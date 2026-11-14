"""Autopsy 01: Why positive tick IC dies under VIP0 Taker fees, spread, and latency.

Demonstrates how a genuinely predictive microstructure signal (positive gross IC
before costs) produces attractive fake Sharpe in a zero-cost simulator yet loses
money consistently under realistic venue friction and conservative Maker fill rules.
"""
from __future__ import annotations

import numpy as np

from quant_autopsy.court import ExecutionConfig, ExecutionCourt
from quant_autopsy.simulator import generate_microstructure_stream


def run() -> dict:
    prices, forecasts = generate_microstructure_stream(
        n_ticks=9000,
        signal_edge_bps=2.2,
        horizon_ticks=35,
        noise_bps_per_tick=1.3,
        seed=42,
    )

    # Check raw gross Information Coefficient (forecast vs realized 35-tick log-return)
    fwd_ret = np.log(prices[35:] / prices[:-35])
    gross_ic = float(np.corrcoef(forecasts[:-35], fwd_ret)[0, 1])

    regimes = {
        "optimistic_paper": ExecutionConfig.optimistic_paper(spread_bps=0.0),
        "naive_asymmetric_maker": ExecutionConfig(
            taker_fee_bps=5.0,
            maker_fee_bps=2.0,
            spread_bps=2.0,
            slippage_bps=1.0,
            latency_ticks=2,
            mode="maker",
            symmetric_exit_shield=False,
            stop_loss_bps=6.0,
            take_profit_bps=8.0,
        ),
        "symmetric_maker": ExecutionConfig(
            taker_fee_bps=5.0,
            maker_fee_bps=2.0,
            spread_bps=2.0,
            slippage_bps=1.0,
            latency_ticks=2,
            mode="maker",
            symmetric_exit_shield=True,
            stop_loss_bps=6.0,
            take_profit_bps=8.0,
        ),
        "realistic_vip0_taker": ExecutionConfig(
            taker_fee_bps=5.0,
            maker_fee_bps=2.0,
            spread_bps=2.0,
            slippage_bps=1.0,
            latency_ticks=2,
            mode="taker",
            symmetric_exit_shield=True,
        ),
    }

    summary = {"gross_ic": round(gross_ic, 4), "regimes": {}}
    for name, cfg in regimes.items():
        report = ExecutionCourt("BTCUSDT", cfg).simulate(
            prices,
            forecasts,
            horizon_ticks=35,
            threshold_bps=1.5,
        )
        summary["regimes"][name] = {
            "trades": report.n_trades,
            "gross_bps": round(report.gross_pnl_bps, 2),
            "net_bps": round(report.net_pnl_bps, 2),
            "net_per_trade_bps": round(report.net_per_trade_bps, 3),
            "win_rate_pct": round(report.win_rate * 100.0, 2),
        }
    return summary


if __name__ == "__main__":
    res = run()
    print("=== AUTOPSY 01: HFT MICROSTRUCTURE VS EXECUTION COURT ===")
    print(f"Realized Gross IC (35 ticks): {res['gross_ic']:+.4f}")
    print(f"{'Execution Regime':<26} {'Trades':>7} {'Gross(bps)':>12} {'Net(bps)':>12} {'Net/Trd':>10} {'Win%':>8}")
    for name, row in res["regimes"].items():
        print(
            f"{name:<26} {row['trades']:>7} {row['gross_bps']:>+12.2f} "
            f"{row['net_bps']:>+12.2f} {row['net_per_trade_bps']:>+10.3f} {row['win_rate_pct']:>7.1f}%"
        )

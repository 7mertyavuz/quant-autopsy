"""Microstructure Execution Court and Cross-Sectional Friction Breakeven Sweep.

Translates overly optimistic gross forecasts into realistic net execution outcomes
by modeling:
  - Binance VIP0 taker vs maker fee asymmetry
  - Half-spread crossing + latency slippage
  - Realistic passive limit-order fill condition (price must actually touch quote)
  - Symmetric vs optimistic asymmetric exit friction (no free stop-loss Maker fills)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

DEFAULT_SPREAD_BPS: dict[str, float] = {
    "BTCUSDT": 0.5,
    "ETHUSDT": 0.8,
    "SOLUSDT": 1.8,
    "XRPUSDT": 2.5,
    "DOGEUSDT": 3.0,
    "ALT_DEFAULT": 4.0,
}


@dataclass(frozen=True)
class ExecutionConfig:
    """Realistic venue friction parameters in basis points (1 bps = 0.01%)."""

    taker_fee_bps: float = 5.0
    maker_fee_bps: float = 2.0
    spread_bps: float = 2.0
    slippage_bps: float = 1.0
    latency_ticks: int = 2
    mode: str = "taker"                  # "taker" | "maker"
    symmetric_exit_shield: bool = True   # True => horizon & SL exits pay full Taker+half-spread+slippage
    stop_loss_bps: float = 0.0
    take_profit_bps: float = 0.0

    @classmethod
    def optimistic_paper(cls, spread_bps: float = 0.0) -> ExecutionConfig:
        """Zero-fee, zero-latency baseline (common source of backtest illusions)."""
        return cls(
            taker_fee_bps=0.0,
            maker_fee_bps=0.0,
            spread_bps=spread_bps,
            slippage_bps=0.0,
            latency_ticks=0,
            mode="taker",
            symmetric_exit_shield=False,
        )


@dataclass(frozen=True)
class TradeRecord:
    entry_idx: int
    exit_idx: int
    side: int                # +1 long, -1 short
    entry_price: float
    exit_price: float
    gross_bps: float
    net_bps: float
    cost_bps: float
    exit_reason: str         # "horizon" | "stop_loss" | "take_profit"


@dataclass
class CourtReport:
    symbol: str
    threshold_bps: float
    n_trades: int
    n_long: int
    n_short: int
    win_rate: float
    gross_pnl_bps: float
    net_pnl_bps: float
    total_cost_bps: float
    net_per_trade_bps: float
    profit_factor: float
    sharpe_per_trade_scaled: float
    max_drawdown_bps: float
    trades: list[TradeRecord]


class ExecutionCourt:
    """Tick-level execution simulator separating gross IC from realizable net PnL."""

    def __init__(self, symbol: str = "BTCUSDT", config: ExecutionConfig | None = None):
        self.symbol = symbol
        if config is None:
            self.config = ExecutionConfig(spread_bps=DEFAULT_SPREAD_BPS.get(symbol, 2.0))
        else:
            self.config = config

    def simulate(
        self,
        prices: np.ndarray,
        forecasts: np.ndarray,
        *,
        horizon_ticks: int = 40,
        threshold_bps: float = 2.0,
        max_hold_ticks: int | None = None,
    ) -> CourtReport:
        p = np.asarray(prices, dtype=float)
        f = np.asarray(forecasts, dtype=float)
        n = min(len(p), len(f))
        if n < horizon_ticks + self.config.latency_ticks + 5:
            raise ValueError(f"Insufficient stream length {n} for horizon {horizon_ticks}.")

        hold_cap = horizon_ticks if max_hold_ticks is None else max_hold_ticks
        thresh_log = threshold_bps / 10000.0
        latency = max(0, int(self.config.latency_ticks))
        is_maker = self.config.mode.lower() == "maker"
        half_sp_frac = (0.5 * self.config.spread_bps) / 10000.0

        trades: list[TradeRecord] = []
        i = 0
        while i < n - horizon_ticks - latency:
            pred = f[i]
            if not np.isfinite(pred) or abs(pred) < thresh_log:
                i += 1
                continue

            side = 1 if pred > 0 else -1
            order_idx = i + latency
            ref_price = p[order_idx]

            if is_maker:
                # Passive quote sits half-spread inside reference; requires price touch
                quote_price = ref_price * (1.0 - side * half_sp_frac)
                wait_bars = min(15, max(5, horizon_ticks // 2))
                fill_idx = -1
                for k in range(order_idx + 1, min(order_idx + 1 + wait_bars, n - horizon_ticks)):
                    if (side == 1 and p[k] <= quote_price) or (side == -1 and p[k] >= quote_price):
                        fill_idx = k
                        break
                if fill_idx == -1:
                    i = order_idx + wait_bars
                    continue
                entry_idx = fill_idx
                entry_price = quote_price
            else:
                entry_idx = order_idx
                entry_price = ref_price

            exit_idx = min(entry_idx + horizon_ticks, n - 1)
            exit_reason = "horizon"
            if self.config.stop_loss_bps > 0 or self.config.take_profit_bps > 0:
                end_scan = min(entry_idx + hold_cap, n)
                for step_idx in range(entry_idx + 1, end_scan):
                    live_bps = side * ((p[step_idx] - entry_price) / entry_price) * 10000.0
                    if self.config.stop_loss_bps > 0 and live_bps <= -self.config.stop_loss_bps:
                        exit_idx = step_idx
                        exit_reason = "stop_loss"
                        break
                    if self.config.take_profit_bps > 0 and live_bps >= self.config.take_profit_bps:
                        exit_idx = step_idx
                        exit_reason = "take_profit"
                        break

            exit_price = p[exit_idx]
            gross_bps = side * ((exit_price - entry_price) / entry_price) * 10000.0

            taker_one_way = (
                self.config.taker_fee_bps
                + 0.5 * self.config.spread_bps
                + self.config.slippage_bps
            )
            if is_maker:
                entry_cost = self.config.maker_fee_bps
                if exit_reason == "take_profit" or not self.config.symmetric_exit_shield:
                    exit_cost = self.config.maker_fee_bps
                else:
                    exit_cost = taker_one_way
                cost_bps = entry_cost + exit_cost
            else:
                cost_bps = 2.0 * taker_one_way

            net_bps = gross_bps - cost_bps
            trades.append(
                TradeRecord(
                    entry_idx=entry_idx,
                    exit_idx=exit_idx,
                    side=side,
                    entry_price=float(entry_price),
                    exit_price=float(exit_price),
                    gross_bps=float(gross_bps),
                    net_bps=float(net_bps),
                    cost_bps=float(cost_bps),
                    exit_reason=exit_reason,
                )
            )
            i = exit_idx + 1

        if not trades:
            return CourtReport(
                symbol=self.symbol,
                threshold_bps=threshold_bps,
                n_trades=0,
                n_long=0,
                n_short=0,
                win_rate=0.0,
                gross_pnl_bps=0.0,
                net_pnl_bps=0.0,
                total_cost_bps=0.0,
                net_per_trade_bps=0.0,
                profit_factor=0.0,
                sharpe_per_trade_scaled=0.0,
                max_drawdown_bps=0.0,
                trades=[],
            )

        nets = np.array([t.net_bps for t in trades], dtype=float)
        grosses = np.array([t.gross_bps for t in trades], dtype=float)
        costs = np.array([t.cost_bps for t in trades], dtype=float)
        wins = float(np.sum(nets > 0))
        loss_abs = float(abs(np.sum(nets[nets < 0])))
        win_sum = float(np.sum(nets[nets > 0]))
        pf = (win_sum / loss_abs) if loss_abs > 1e-12 else 999.0

        std = float(np.std(nets))
        sharpe = float((np.mean(nets) / std) * math.sqrt(len(nets))) if std > 1e-12 else 0.0

        eq = np.cumsum(nets)
        peaks = np.maximum.accumulate(eq)
        mdd = float(np.max(peaks - eq)) if len(eq) > 0 else 0.0

        return CourtReport(
            symbol=self.symbol,
            threshold_bps=threshold_bps,
            n_trades=len(trades),
            n_long=sum(1 for t in trades if t.side == 1),
            n_short=sum(1 for t in trades if t.side == -1),
            win_rate=wins / len(trades),
            gross_pnl_bps=float(np.sum(grosses)),
            net_pnl_bps=float(np.sum(nets)),
            total_cost_bps=float(np.sum(costs)),
            net_per_trade_bps=float(np.mean(nets)),
            profit_factor=float(pf),
            sharpe_per_trade_scaled=sharpe,
            max_drawdown_bps=mdd,
            trades=trades,
        )


def friction_breakeven_sweep(
    weights: np.ndarray,
    returns: np.ndarray,
    *,
    fee_grid_bps: tuple[float, ...] = (0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 14.0, 18.0),
    bars_per_year: float = 365.0 * 3.0,
) -> list[dict[str, float]]:
    """Sweep one-way friction (bps) over a rebalancing weight trajectory (T, N).

    ``weights[t]`` is chosen at end of bar ``t-1`` and earns ``returns[t]``.
    Turnover at step ``t`` is ``0.5 * sum(|w[t] - w[t-1]|)`` (one-way trade volume);
    actually cost is applied on full ``sum(|w[t] - w[t-1]|) * fee_bps / 10000``
    because ``sum(|dw|)`` measures total notional traded across both buys and sells.
    """
    w = np.asarray(weights, dtype=float)
    r = np.asarray(returns, dtype=float)
    if w.shape != r.shape:
        raise ValueError("weights and returns must have identical shape (T, N).")

    gross_step = np.sum(w * r, axis=1)
    traded_notional = np.zeros(len(w), dtype=float)
    traded_notional[0] = np.sum(np.abs(w[0]))
    traded_notional[1:] = np.sum(np.abs(w[1:] - w[:-1]), axis=1)

    rows: list[dict[str, float]] = []
    mean_turnover = float(np.mean(traded_notional))
    for fee in fee_grid_bps:
        net_step = gross_step - traded_notional * (fee / 10000.0)
        std = float(np.std(net_step))
        sharpe = float((np.mean(net_step) / std) * math.sqrt(bars_per_year)) if std > 1e-12 else 0.0
        total_ret = float(np.prod(1.0 + np.clip(net_step, -0.99, 5.0)) - 1.0)
        rows.append(
            {
                "one_way_fee_bps": float(fee),
                "avg_traded_per_bar": mean_turnover,
                "sharpe": sharpe,
                "total_return": total_ret,
            }
        )
    return rows

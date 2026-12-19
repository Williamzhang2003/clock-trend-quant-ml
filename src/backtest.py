"""
Backtesting engine and performance metrics for daily-close rebalancing on SPY.
- Signal at Close[t] sets target position pos[t] in {-1.0, -0.5, 0.0, +0.5, +1.0}.
- Transaction cost = cost_bps * |pos[t] - pos[t-1]| charged at Close[t].
- Position pos[t] earns SPY return from Close[t] to Close[t+1].
"""
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd


ALLOWED_TIERS = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])


def run_backtest(
    dates: pd.Series,
    close: pd.Series,
    target_pos: pd.Series,
    cost_rate: float = 0.0003,
    rf_annual_pct: Optional[pd.Series] = None,
    cash_earns_rf: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Execute causal daily close-to-close backtest.
    At day t close:
      - We hold `prev_pos = pos[t-1]` coming into day t close, earning `prev_pos * ret[t]`.
      - When `cash_earns_rf=True`, uninvested cash weight `max(0, 1 - |prev_pos|)` earns `rf_daily`.
      - At day t close, we rebalance from `prev_pos` to `pos[t]`, paying `cost_rate * |pos[t] - prev_pos|`.
      - `rf_annual_pct` (e.g., 13-week US T-Bill rate3m_lag1 in %) is stored as `rf_daily` for
        excess-return Sharpe/Sortino reporting (default `cash_earns_rf=False` keeps idle cash at 0%).
    """
    rf_daily = (
        (rf_annual_pct.astype(float).fillna(0.0).values / 100.0) / 252.0
        if rf_annual_pct is not None
        else np.zeros(len(dates), dtype=float)
    )
    df = pd.DataFrame(
        {
            "Date": dates.values,
            "Close": close.astype(float).values,
            "pos": target_pos.astype(float).values,
            "rf_daily": rf_daily,
        }
    )
    df["spy_ret"] = df["Close"].pct_change().fillna(0.0)
    df["held_pos"] = df["pos"].shift(1).fillna(0.0)
    df["trade_delta"] = df["pos"] - df["held_pos"]
    # Charge rebalance cost when entering/changing position at Close[t]
    df["turnover"] = df["trade_delta"].abs()
    df["cost"] = df["turnover"] * cost_rate
    idle_cash_w = (
        np.maximum(0.0, 1.0 - np.abs(df["held_pos"].values))
        if cash_earns_rf
        else np.zeros(len(df), dtype=float)
    )
    df["cash_ret"] = idle_cash_w * df["rf_daily"]
    df["gross_ret"] = df["held_pos"] * df["spy_ret"] + df["cash_ret"]
    df["net_ret"] = df["gross_ret"] - df["cost"]

    df["equity"] = (1.0 + df["net_ret"]).cumprod()
    df["spy_equity"] = (1.0 + df["spy_ret"]).cumprod()
    df["running_max"] = df["equity"].cummax()
    df["drawdown"] = df["equity"] / df["running_max"] - 1.0

    # Extract discrete rebalance events (trades table)
    trades_mask = df["turnover"] > 1e-9
    trades = df.loc[
        trades_mask,
        ["Date", "Close", "held_pos", "pos", "trade_delta", "cost", "equity"],
    ].copy()
    trades = trades.rename(
        columns={
            "Close": "Exec_Close_Price",
            "held_pos": "Prev_Position",
            "pos": "New_Position",
            "trade_delta": "Trade_Size",
            "cost": "Transaction_Cost_Pct",
            "equity": "Strategy_NAV",
        }
    ).reset_index(drop=True)

    return df, trades


def compute_metrics(bt: pd.DataFrame, trades: pd.DataFrame) -> Dict[str, float]:
    """Compute comprehensive economic performance metrics."""
    r = bt["net_ret"].values
    spy_r = bt["spy_ret"].values
    rf_d = bt["rf_daily"].values if "rf_daily" in bt.columns else np.zeros(len(r), dtype=float)
    n_days = len(r)
    if n_days < 5:
        return {}

    years = n_days / 252.0
    total_return = float(bt["equity"].iloc[-1] - 1.0)
    cagr = float(bt["equity"].iloc[-1] ** (1.0 / years) - 1.0) if bt["equity"].iloc[-1] > 0 else -1.0

    excess_r = r - rf_d
    spy_excess_r = spy_r - rf_d

    mean_d = float(np.mean(r))
    std_d = float(np.std(r, ddof=1))
    raw_sharpe_rf0 = float((mean_d / std_d) * np.sqrt(252.0)) if std_d > 1e-12 else 0.0

    mean_ex = float(np.mean(excess_r))
    std_ex = float(np.std(excess_r, ddof=1))
    sharpe = float((mean_ex / std_ex) * np.sqrt(252.0)) if std_ex > 1e-12 else 0.0

    down_std_ex = float(np.sqrt(np.mean(np.minimum(excess_r, 0.0) ** 2)) * np.sqrt(252.0))
    sortino = float((mean_ex * 252.0) / down_std_ex) if down_std_ex > 1e-12 else 0.0

    ann_vol = float(std_d * np.sqrt(252.0))
    max_dd = float(bt["drawdown"].min())
    calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 1e-12 else 0.0

    # Beta & Alpha vs SPY (excess over 13-week T-Bill)
    cov = np.cov(excess_r, spy_excess_r)
    beta = float(cov[0, 1] / cov[1, 1]) if cov[1, 1] > 1e-12 else 0.0
    spy_ex_mean_ann = float(np.mean(spy_excess_r) * 252.0)
    alpha_ann = float(mean_ex * 252.0 - beta * spy_ex_mean_ann)

    # Exposure breakdown
    pos = bt["held_pos"].values
    pct_long = float(np.mean(pos > 0.0))
    pct_short = float(np.mean(pos < 0.0))
    pct_flat = float(np.mean(pos == 0.0))
    avg_net_exp = float(np.mean(pos))
    avg_gross_exp = float(np.mean(np.abs(pos)))

    # Active daily hit rate & win/loss ratio on days with non-zero position
    active_r = r[np.abs(pos) > 1e-9]
    if len(active_r) > 0:
        daily_win_rate = float(np.mean(active_r > 0))
        avg_win = float(np.mean(active_r[active_r > 0])) if np.any(active_r > 0) else 0.0
        avg_loss = float(abs(np.mean(active_r[active_r < 0]))) if np.any(active_r < 0) else 1e-9
        payoff_ratio = float(avg_win / avg_loss) if avg_loss > 1e-12 else 0.0
    else:
        daily_win_rate, payoff_ratio = 0.0, 0.0

    # Regime-specific performance: Bear/Stress years vs Bull years
    # Rolling 126d SPY drawdown < -10% defines market stress/bear days
    spy_dd = bt["spy_equity"] / bt["spy_equity"].cummax() - 1.0
    stress_mask = (spy_dd < -0.10).values
    if np.sum(stress_mask) > 20:
        r_stress = r[stress_mask]
        stress_ann_ret = float(np.mean(r_stress) * 252.0)
    else:
        stress_ann_ret = 0.0

    ann_turnover = float(bt["turnover"].sum() / years)
    total_cost_drag = float(bt["cost"].sum())

    return {
        "n_days": int(n_days),
        "years": round(years, 2),
        "total_return": total_return,
        "cagr": cagr,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "raw_sharpe_rf0": raw_sharpe_rf0,
        "sortino": sortino,
        "rf_ann_mean": float(np.mean(rf_d) * 252.0),
        "max_dd": max_dd,
        "calmar": calmar,
        "beta": beta,
        "alpha_ann": alpha_ann,
        "pct_long": pct_long,
        "pct_flat": pct_flat,
        "pct_short": pct_short,
        "avg_net_exposure": avg_net_exp,
        "avg_gross_exposure": avg_gross_exp,
        "daily_win_rate": daily_win_rate,
        "daily_payoff_ratio": payoff_ratio,
        "n_rebalances": int(len(trades)),
        "rebalances_per_year": round(len(trades) / years, 1),
        "ann_turnover": ann_turnover,
        "total_cost_sum": total_cost_drag,
        "stress_regime_ann_ret": stress_ann_ret,
    }

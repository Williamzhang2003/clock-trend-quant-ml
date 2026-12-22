"""
Part 2 Phase 1 (60-Point Baseline): Pure Math Multi-Asset Trend-Following Engine
(`src/multi_asset_engine.py`) — ZERO Machine Learning, ZERO Look-Ahead Bias.

Asset Pool (9 Risk Assets + 1 Cash Base = 9 + 1):
  - Equities (3)   : SPY, N225 (strict t-1), HSI (strict t-1)
  - Bonds (2)      : UST10Y, UST20Y (reconstructed from official US Treasury par yield curves)
  - Commodities (4): GC1 (Gold), CO1 (Brent), HG1 (Copper), S1 (Soybeans) [Bloomberg ER]
  - Cash Base (1)  : rate3m_lag1 (13-week US T-Bill)

Excess-Return Accounting:
  - Funded USD / HKD-pegged assets (SPY, HSI, UST10Y, UST20Y): r_excess = total_ret - rf_daily
  - FX-hedged JPY equity (N225, ZIRP rf_JP ~= 0%):             r_excess = local_ret
  - Unfunded Bloomberg Futures ER (GC1, CO1, HG1, S1):         r_excess = er_ret
  - Portfolio net return = rf_daily + sum(w_{i,t-1} * r_excess_{i,t}) - turnover_t * cost_rate
"""
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

from features import compute_features
from strategies import human_rule_strategy


ASSETS = ["SPY", "N225", "HSI", "UST10Y", "UST20Y", "GC1", "CO1", "HG1", "S1"]
GOLDEN10_ASSETS = ["SPY", "HSI", "UST10Y", "USDJPY", "GC1", "CO1", "HG1", "S1", "LC1", "SB1"]
GLOBAL28_ASSETS = [
    # Equities (4)
    "SPY", "HSI", "N225", "GDAXI",
    # Bonds (2)
    "UST2Y", "UST10Y",
    # G10 FX (5)
    "USDJPY", "GBPUSD", "AUDUSD", "CADUSD", "CHFUSD",
    # Commodities (17 — all 6 sub-sectors)
    "CO1", "NG1",
    "GC1", "SI1",
    "HG1", "LAL", "LNI", "LZN",
    "C1", "S1", "W1",
    "KC1", "CT1", "SB1", "CC1",
    "LC1", "LH1",
]

ASSET_CLASS = {
    "SPY": "Equity",
    "N225": "Equity",
    "HSI": "Equity",
    "GDAXI": "Equity",
    "UST2Y": "Bond",
    "UST10Y": "Bond",
    "UST20Y": "Bond",
    "USDJPY": "FX",
    "GBPUSD": "FX",
    "AUDUSD": "FX",
    "CADUSD": "FX",
    "CHFUSD": "FX",
    "CO1": "Commodity",
    "NG1": "Commodity",
    "GC1": "Commodity",
    "SI1": "Commodity",
    "HG1": "Commodity",
    "LAL": "Commodity",
    "LNI": "Commodity",
    "LZN": "Commodity",
    "C1": "Commodity",
    "S1": "Commodity",
    "W1": "Commodity",
    "KC1": "Commodity",
    "CT1": "Commodity",
    "SB1": "Commodity",
    "CC1": "Commodity",
    "LC1": "Commodity",
    "LH1": "Commodity",
}

ASSET_LABELS = {
    "SPY": "US SPY",
    "N225": "JP N225",
    "HSI": "HK HSI",
    "GDAXI": "DE DAX",
    "UST2Y": "US 2Y Tsy",
    "UST10Y": "US 10Y Tsy",
    "UST20Y": "US 20Y Tsy",
    "USDJPY": "FX USD/JPY",
    "GBPUSD": "FX GBP/USD",
    "AUDUSD": "FX AUD/USD",
    "CADUSD": "FX CAD/USD",
    "CHFUSD": "FX CHF/USD",
    "CO1": "Brent (CO1)",
    "NG1": "NatGas (NG1)",
    "GC1": "Gold (GC1)",
    "SI1": "Silver (SI1)",
    "HG1": "Copper (HG1)",
    "LAL": "Alum (LAL)",
    "LNI": "Nickel (LNI)",
    "LZN": "Zinc (LZN)",
    "C1": "Corn (C1)",
    "S1": "Soybean (S1)",
    "W1": "Wheat (W1)",
    "KC1": "Coffee (KC1)",
    "CT1": "Cotton (CT1)",
    "SB1": "Sugar (SB1)",
    "CC1": "Cocoa (CC1)",
    "LC1": "Cattle (LC1)",
    "LH1": "Hogs (LH1)",
}

FUNDED_USD_ASSETS = {"SPY", "HSI", "GDAXI", "UST2Y", "UST10Y", "UST20Y"}
FX_HEDGED_ZIRP_ASSETS = {"N225"}
FX_LONG_USD_ZIRP_ASSETS = {"USDJPY"}
FUTURES_ER_ASSETS = {
    "CO1", "NG1", "GC1", "SI1", "HG1", "LAL", "LNI", "LZN",
    "C1", "S1", "W1", "KC1", "CT1", "SB1", "CC1", "LC1", "LH1",
    "GBPUSD", "AUDUSD", "CADUSD", "CHFUSD",
}


def _resolve_assets(assets: Optional[List[str]]) -> List[str]:
    return ASSETS if assets is None else list(assets)


def compute_asset_excess_returns(
    panel: pd.DataFrame, assets: Optional[List[str]] = None
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """
    Returns:
      excess_ret_df : DataFrame (T x N) of daily excess returns
      rf_daily      : Series (T,) of daily 13-week US T-Bill rate
      raw_ret_df    : DataFrame (T x N) of daily total/local/ER returns

    Excess-Return Accounting:
      - Funded USD / HKD-pegged (SPY, HSI, UST10Y, UST20Y): r - rf_daily
      - Long USD / short JPY ZIRP carry (USDJPY):           r + rf_daily
      - FX-hedged JPY ZIRP (N225) & Bloomberg ER futures:   r
    """
    active = _resolve_assets(assets)
    rf_daily = (panel["rate3m_lag1"].astype(float).fillna(0.0) / 100.0) / 252.0
    raw_rets = {}
    ex_rets = {}
    for a in active:
        c = panel[f"{a}_Close"].astype(float)
        r = c.pct_change().fillna(0.0)
        raw_rets[a] = r
        if a in FUNDED_USD_ASSETS:
            ex_rets[a] = r - rf_daily
        elif a in FX_LONG_USD_ZIRP_ASSETS:
            ex_rets[a] = r + rf_daily
        else:
            # N225 FX-hedged ZIRP local excess, and Bloomberg ER futures are already excess returns
            ex_rets[a] = r
    return (
        pd.DataFrame(ex_rets, index=panel.index, columns=active),
        rf_daily,
        pd.DataFrame(raw_rets, index=panel.index, columns=active),
    )


def compute_all_asset_rule_signals_and_vols(
    panel: pd.DataFrame, assets: Optional[List[str]] = None
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run frozen zero-training `human_rule_strategy` uniformly across ALL active assets,
    and compute strictly causal blended annualized volatility `0.5*RV20 + 0.5*RV60`.
    """
    active = _resolve_assets(assets)
    sig_dict = {}
    vol_dict = {}
    for a in active:
        c = panel[f"{a}_Close"].astype(float)
        if f"{a}_Open" in panel.columns:
            adf = pd.DataFrame(
                {
                    "Date": panel["Date"].values,
                    "Open": panel[f"{a}_Open"].astype(float).values,
                    "High": panel[f"{a}_High"].astype(float).values,
                    "Low": panel[f"{a}_Low"].astype(float).values,
                    "Close": c.values,
                    "Volume": panel[f"{a}_Volume"].astype(float).values if f"{a}_Volume" in panel.columns else 0.0,
                }
            )
        else:
            # Close-only bond / futures indices
            adf = pd.DataFrame(
                {
                    "Date": panel["Date"].values,
                    "Open": c.values,
                    "High": c.values,
                    "Low": c.values,
                    "Close": c.values,
                    "Volume": 0.0,
                }
            )
        feat_df, _ = compute_features(adf)
        sig = human_rule_strategy(feat_df).values.astype(float)
        sig_dict[a] = sig

        log_r = np.log(c).diff(1)
        rv20 = log_r.rolling(20, min_periods=20).std() * np.sqrt(252.0)
        rv60 = log_r.rolling(60, min_periods=60).std() * np.sqrt(252.0)
        sigma = (0.50 * rv20 + 0.50 * rv60).clip(lower=0.04, upper=0.90)
        vol_dict[a] = sigma.values

    return (
        pd.DataFrame(sig_dict, index=panel.index, columns=active),
        pd.DataFrame(vol_dict, index=panel.index, columns=active),
    )


def build_vol_parity_weights(
    signals_df: pd.DataFrame,
    vols_df: pd.DataFrame,
    target_vol: float = 0.10,
    single_asset_cap: float = 0.35,
    gross_lev_cap: float = 1.0,
    deadband: float = 0.02,
    assets: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Strictly causal pure-math Volatility-Parity joint position sizer:
      1. Raw weight: w_raw[t, i] = S[t, i] * (target_vol / sqrt(N)) / sigma[t, i]
      2. Clip each asset to [-single_asset_cap, +single_asset_cap]
      3. Enforce gross leverage cap sum(|w|) <= gross_lev_cap
      4. Apply No-Trade Deadband `|dw| < deadband` (NEVER blocks hard exits to 0.0 or sign flips!)
      5. Re-enforce gross leverage cap if deadband pushed sum slightly above cap
    """
    active = _resolve_assets(assets)
    S = signals_df[active].values.astype(float)
    V = vols_df[active].values.astype(float)
    T, N = S.shape
    risk_budget_per_asset = target_vol / np.sqrt(float(N))

    W = np.zeros((T, N), dtype=float)
    w_prev = np.zeros(N, dtype=float)

    for t in range(T):
        w_tgt = np.zeros(N, dtype=float)
        for i in range(N):
            sig = S[t, i]
            vol = V[t, i]
            if np.isnan(sig) or np.isnan(vol) or vol <= 1e-8 or sig == 0.0:
                w_tgt[i] = 0.0
            else:
                w_tgt[i] = np.clip(sig * risk_budget_per_asset / vol, -single_asset_cap, single_asset_cap)

        gross = float(np.sum(np.abs(w_tgt)))
        if gross > gross_lev_cap and gross > 1e-12:
            w_tgt = w_tgt * (gross_lev_cap / gross)

        w_new = np.empty(N, dtype=float)
        for i in range(N):
            tgt = w_tgt[i]
            prv = w_prev[i]
            # Always execute hard exits to 0.0 and directional sign flips immediately!
            if tgt == 0.0 or prv == 0.0 or (np.sign(tgt) != np.sign(prv)):
                w_new[i] = tgt
            elif abs(tgt - prv) < deadband:
                w_new[i] = prv
            else:
                w_new[i] = tgt

        gross_new = float(np.sum(np.abs(w_new)))
        if gross_new > gross_lev_cap and gross_new > 1e-12:
            w_new = w_new * (gross_lev_cap / gross_new)

        W[t] = w_new
        w_prev = w_new

    return pd.DataFrame(W, index=signals_df.index, columns=active)


def build_monthly_60_40_weights(
    dates: pd.Series, raw_ret_df: pd.DataFrame, assets: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    Monthly-rebalanced 60% SPY + 40% UST10Y benchmark with realistic weight drift between months.
    """
    active = _resolve_assets(assets)
    n = len(dates)
    W = np.zeros((n, len(active)), dtype=float)
    i_spy = active.index("SPY")
    i_bnd = active.index("UST10Y")

    months = pd.to_datetime(dates).dt.to_period("M").values
    r_spy = raw_ret_df["SPY"].values
    r_bnd = raw_ret_df["UST10Y"].values

    w_spy, w_bnd = 0.60, 0.40
    for t in range(n):
        if t == 0 or months[t] != months[t - 1]:
            w_spy, w_bnd = 0.60, 0.40
        else:
            val_spy = w_spy * (1.0 + r_spy[t])
            val_bnd = w_bnd * (1.0 + r_bnd[t])
            tot = val_spy + val_bnd
            if tot > 1e-12:
                w_spy = val_spy / tot
                w_bnd = val_bnd / tot
        W[t, i_spy] = w_spy
        W[t, i_bnd] = w_bnd

    return pd.DataFrame(W, index=dates.index, columns=active)


def run_multi_asset_backtest(
    dates: pd.Series,
    excess_ret_df: pd.DataFrame,
    rf_daily: pd.Series,
    weights_df: pd.DataFrame,
    cost_rate: float = 0.0003,
    assets: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Strictly causal daily close-to-close multi-asset portfolio backtester:
      - `held_w[t] = weights_df[t-1]`
      - `port_excess_ret[t] = sum_i(held_w[t,i] * excess_ret[t,i]) - turnover[t] * cost_rate`
      - `port_net_ret[t] = rf_daily[t] + port_excess_ret[t]`
    """
    active = _resolve_assets(assets)
    held_w = weights_df[active].shift(1).fillna(0.0)
    turnover = (weights_df[active] - held_w).abs().sum(axis=1)
    cost = turnover * cost_rate
    gross_excess = (held_w * excess_ret_df[active]).sum(axis=1)
    net_excess = gross_excess - cost
    net_ret = rf_daily + net_excess
    eq = (1.0 + net_ret).cumprod()
    dd = eq / eq.cummax() - 1.0

    bt = pd.DataFrame(
        {
            "Date": dates.values,
            "rf_daily": rf_daily.values,
            "gross_excess": gross_excess.values,
            "net_excess": net_excess.values,
            "net_ret": net_ret.values,
            "equity": eq.values,
            "drawdown": dd.values,
            "turnover": turnover.values,
            "cost": cost.values,
            "gross_lev": held_w.abs().sum(axis=1).values,
            "net_exp": held_w.sum(axis=1).values,
        },
        index=dates.index,
    )
    return bt


def compute_portfolio_metrics(bt: pd.DataFrame, cost_rate_bps: float = 3.0) -> dict:
    r = bt["net_ret"].values
    ex = bt["net_excess"].values
    n = len(r)
    years = n / 252.0
    eq = bt["equity"].values

    cagr = float(eq[-1] ** (1.0 / years) - 1.0) if eq[-1] > 0 else -1.0
    ann_vol = float(np.std(r, ddof=1) * np.sqrt(252.0))
    raw_sh = float((np.mean(r) / np.std(r, ddof=1)) * np.sqrt(252.0)) if np.std(r, ddof=1) > 1e-12 else 0.0
    ex_sh = float((np.mean(ex) / np.std(ex, ddof=1)) * np.sqrt(252.0)) if np.std(ex, ddof=1) > 1e-12 else 0.0
    down_sd_ex = float(np.sqrt(np.mean(np.minimum(ex, 0.0) ** 2)) * np.sqrt(252.0))
    sortino = float((np.mean(ex) * 252.0) / down_sd_ex) if down_sd_ex > 1e-12 else 0.0
    max_dd = float(bt["drawdown"].min())
    calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 1e-12 else 0.0

    # Crisis / stress subperiod cumulative returns (strictly within <= 2018-12-31 dev vault)
    yrs = pd.to_datetime(bt["Date"]).dt.year.values
    episodes = {
        "2008_GFC": (2008, 2008),
        "2011_EuroDebt": (2011, 2011),
        "2014_2016_CommBear": (2014, 2016),
        "2018_RateHike": (2018, 2018),
    }
    ep_rets = {}
    for name, (sy, ey) in episodes.items():
        m = (yrs >= sy) & (yrs <= ey)
        if np.sum(m) > 5:
            ep_rets[name] = round(float((np.prod(1.0 + r[m]) - 1.0) * 100.0), 2)

    ann_turnover = float(bt["turnover"].sum() / years)
    ann_cost_pct = float((bt["cost"].sum() / years) * 100.0)

    return {
        "n_days": int(n),
        "years": round(years, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "ann_vol_pct": round(ann_vol * 100.0, 2),
        "excess_sharpe": round(ex_sh, 4),
        "raw_sharpe_rf0": round(raw_sh, 4),
        "sortino": round(sortino, 4),
        "max_dd_pct": round(max_dd * 100.0, 2),
        "calmar": round(calmar, 4),
        "avg_gross_lev": round(float(bt["gross_lev"].mean()), 3),
        "avg_net_exp": round(float(bt["net_exp"].mean()), 3),
        "ann_turnover": round(ann_turnover, 2),
        "ann_cost_drag_pct": round(ann_cost_pct, 3),
        "cost_bps": cost_rate_bps,
        "episodes_cum_ret_pct": ep_rets,
    }


def compute_asset_attribution(
    weights_oos: pd.DataFrame,
    excess_ret_oos: pd.DataFrame,
    raw_ret_oos: pd.DataFrame,
    signals_oos: pd.DataFrame,
    rf_daily_oos: pd.Series,
    cost_rate: float = 0.0003,
    assets: Optional[List[str]] = None,
) -> Tuple[List[dict], Dict[str, float]]:
    """
    Compute per-asset:
      - Standalone Buy&Hold vs Signal-M1 (with 13W T-Bill cash) Excess Sharpe / MaxDD / Turnover
      - Portfolio Gross & Net PnL contribution (annualized excess % and net cost % drag)
      - Portfolio realized risk contribution share (Euler decomposition on daily contrib matrix)
    """
    active = _resolve_assets(assets)
    held_w = weights_oos[active].shift(1).fillna(0.0)
    dw = (weights_oos[active] - held_w).abs()
    gross_contrib_df = held_w * excess_ret_oos[active]
    contrib_df = gross_contrib_df - dw * cost_rate
    years = len(contrib_df) / 252.0

    # Realized Euler risk contribution: Cov(contrib_i, sum_j contrib_j) / Var(sum_j contrib_j)
    port_ex = contrib_df.sum(axis=1).values
    port_var = float(np.var(port_ex, ddof=1))

    rows = []
    class_pnl: Dict[str, float] = {}
    for a in active:
        cls = ASSET_CLASS[a]
        class_pnl.setdefault(cls, 0.0)

        g_i = gross_contrib_df[a].values
        c_i = contrib_df[a].values
        ann_gross_pnl_pct = float((np.sum(g_i) / years) * 100.0)
        ann_ex_pnl_pct = float((np.sum(c_i) / years) * 100.0)
        ann_cost_pct = float((dw[a].sum() * cost_rate / years) * 100.0)
        cov_i = float(np.cov(c_i, port_ex)[0, 1]) if port_var > 1e-12 else 0.0
        risk_share_pct = (cov_i / port_var) * 100.0 if port_var > 1e-12 else 0.0
        class_pnl[cls] += ann_ex_pnl_pct

        # Standalone B&H excess Sharpe
        ex_a = excess_ret_oos[a].values
        bh_sh = float((np.mean(ex_a) / np.std(ex_a, ddof=1)) * np.sqrt(252.0)) if np.std(ex_a, ddof=1) > 1e-12 else 0.0
        bh_vol = float(np.std(raw_ret_oos[a].values, ddof=1) * np.sqrt(252.0) * 100.0)
        bh_eq = np.cumprod(1.0 + raw_ret_oos[a].values)
        bh_dd = float(np.min(bh_eq / np.maximum.accumulate(bh_eq) - 1.0) * 100.0)

        # Standalone Signal-M1 (on excess return, so idle cash earns rf_daily automatically)
        s_a = signals_oos[a].shift(1).fillna(0.0).values
        ds_a = (signals_oos[a].fillna(0.0) - signals_oos[a].shift(1).fillna(0.0)).abs().values
        m1_ann_turn = float(np.sum(ds_a) / years)
        m1_ex = s_a * ex_a - ds_a * cost_rate
        m1_sh = float((np.mean(m1_ex) / np.std(m1_ex, ddof=1)) * np.sqrt(252.0)) if np.std(m1_ex, ddof=1) > 1e-12 else 0.0
        m1_tot = rf_daily_oos.values + m1_ex
        m1_eq = np.cumprod(1.0 + m1_tot)
        m1_dd = float(np.min(m1_eq / np.maximum.accumulate(m1_eq) - 1.0) * 100.0)

        rows.append(
            {
                "asset": a,
                "label": ASSET_LABELS[a],
                "asset_class": cls,
                "bh_ann_vol_pct": round(bh_vol, 2),
                "bh_excess_sharpe": round(bh_sh, 3),
                "bh_max_dd_pct": round(bh_dd, 2),
                "m1_excess_sharpe": round(m1_sh, 3),
                "m1_max_dd_pct": round(m1_dd, 2),
                "m1_ann_turnover": round(m1_ann_turn, 2),
                "m1_pct_long": round(float(np.mean(s_a > 0) * 100.0), 1),
                "m1_pct_flat": round(float(np.mean(s_a == 0) * 100.0), 1),
                "m1_pct_short": round(float(np.mean(s_a < 0) * 100.0), 1),
                "port_avg_abs_w_pct": round(float(held_w[a].abs().mean() * 100.0), 2),
                "port_ann_gross_pnl_pct": round(ann_gross_pnl_pct, 3),
                "port_ann_excess_pnl_pct": round(ann_ex_pnl_pct, 3),
                "port_ann_cost_pct": round(ann_cost_pct, 3),
                "port_risk_share_pct": round(risk_share_pct, 1),
            }
        )

    class_pnl = {k: round(v, 3) for k, v in class_pnl.items()}
    return rows, class_pnl


# =============================================================================
# Part 2 Stage 2 (65 -> 75 pts): Pure-Math Portfolio Construction & Risk Layer
#   1. Asymmetric Fast/Slow Volatility: max(RV20, RV120)
#   2. Timezone-Corrected Causal Shrunk Covariance (5-day compounded returns)
#   3. Exact Risk Budgeting (ERC / 4-Class Hierarchical / Eff-Bets) & HRP
#   4. Bounded Ex-Ante Portfolio Vol Targeting
#   5. Garleanu-Pedersen Cost-Aware L1 Convex Rebalancer (Exact ADMM)
# =============================================================================


def compute_asymmetric_vols(
    panel: pd.DataFrame,
    assets: Optional[List[str]] = None,
    fast_win: int = 20,
    slow_win: int = 120,
    min_vol: float = 0.04,
    max_vol: float = 0.90,
) -> pd.DataFrame:
    """
    Strictly causal asymmetric fast/slow annualized volatility:
      sigma_{i,t} = clip(max(RV_{fast}, RV_{slow}), min_vol, max_vol)
    Cuts exposure immediately on crisis spikes and recovers cautiously after storms.
    """
    active = _resolve_assets(assets)
    vol_dict: Dict[str, np.ndarray] = {}
    for a in active:
        c = panel[f"{a}_Close"].astype(float)
        log_r = np.log(c).diff(1)
        rv_fast = log_r.rolling(fast_win, min_periods=fast_win).std() * np.sqrt(252.0)
        rv_slow = log_r.rolling(slow_win, min_periods=max(20, slow_win // 2)).std() * np.sqrt(252.0)
        sigma = np.maximum(rv_fast, rv_slow).clip(lower=min_vol, upper=max_vol)
        vol_dict[a] = sigma.values
    return pd.DataFrame(vol_dict, index=panel.index, columns=active)


def _shrink_and_floor_corr(
    raw_cov: np.ndarray,
    shrink_delta: float = 0.25,
    min_eig: float = 0.05,
) -> np.ndarray:
    """Normalize covariance to correlation, shrink toward constant-correlation target, and floor eigenvalues."""
    n = raw_cov.shape[0]
    std = np.sqrt(np.maximum(np.diag(raw_cov), 1e-12))
    r_raw = raw_cov / np.outer(std, std)
    r_raw = 0.5 * (r_raw + r_raw.T)
    r_raw = np.clip(r_raw, -1.0, 1.0)
    np.fill_diagonal(r_raw, 1.0)

    if n > 1:
        off_mask = ~np.eye(n, dtype=bool)
        rho_bar = float(np.clip(np.mean(r_raw[off_mask]), -0.20, 0.80))
    else:
        rho_bar = 0.0

    target = np.full((n, n), rho_bar, dtype=float)
    np.fill_diagonal(target, 1.0)

    r_shrunk = (1.0 - shrink_delta) * r_raw + shrink_delta * target
    r_shrunk = 0.5 * (r_shrunk + r_shrunk.T)

    # Spectral eigenvalue floor to guarantee strict positive definiteness
    eigvals, eigvecs = np.linalg.eigh(r_shrunk)
    eigvals = np.maximum(eigvals, min_eig)
    r_psd = (eigvecs * eigvals) @ eigvecs.T
    r_psd = 0.5 * (r_psd + r_psd.T)

    d = np.sqrt(np.maximum(np.diag(r_psd), 1e-12))
    r_psd = r_psd / np.outer(d, d)
    r_psd = 0.5 * (r_psd + r_psd.T)
    np.fill_diagonal(r_psd, 1.0)
    return r_psd


def compute_timezone_corrected_covariance(
    excess_ret_df: pd.DataFrame,
    vols_df: pd.DataFrame,
    assets: Optional[List[str]] = None,
    overlap_days: int = 5,
    half_life: float = 180.0,
    shrink_delta: float = 0.25,
    min_eig: float = 0.05,
    warmup_obs: int = 60,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Strictly causal timezone-corrected shrunk covariance estimator:
      1. Compound overlapping `overlap_days`-day excess returns so t-1 lagged async
         markets (HSI, USDJPY) align cleanly with US SPY.
      2. Exact recursive causal EWMA mean & covariance (`lam = 0.5**(1/half_life)`).
      3. Constant-correlation shrinkage + spectral eigenvalue floor -> R_shrunk[t].
      4. Combine with annualized vol vector D_t = diag(vols_df[t]):
            Sigma[t] = D_t @ R_shrunk[t] @ D_t
    Returns: (cov_array (T, N, N), corr_array (T, N, N))
    """
    active = _resolve_assets(assets)
    ex_vals = excess_ret_df[active].values.astype(float)
    vol_vals = vols_df[active].values.astype(float)
    T, N = ex_vals.shape

    # Causal compounded overlap_days excess returns
    r_comp = np.full((T, N), np.nan, dtype=float)
    if overlap_days <= 1:
        r_comp[:] = ex_vals
    else:
        log_gross = np.log1p(np.clip(ex_vals, -0.99, 10.0))
        csum = np.vstack([np.zeros((1, N)), np.cumsum(log_gross, axis=0)])
        r_comp[overlap_days - 1 :] = np.expm1(
            csum[overlap_days:] - csum[: T - overlap_days + 1]
        )

    lam = 0.5 ** (1.0 / float(half_life))
    cov_arr = np.zeros((T, N, N), dtype=float)
    corr_arr = np.zeros((T, N, N), dtype=float)

    mean_vec = np.zeros(N, dtype=float)
    s_mat = np.eye(N, dtype=float) * 1e-4
    n_obs = 0
    initialized = False

    for t in range(T):
        x = r_comp[t]
        if not np.any(np.isnan(x)):
            if not initialized:
                mean_vec = x.copy()
                s_mat = np.outer(x, x) + 1e-6 * np.eye(N)
                initialized = True
            else:
                mean_vec = lam * mean_vec + (1.0 - lam) * x
                diff = x - mean_vec
                s_mat = lam * s_mat + (1.0 - lam) * np.outer(diff, diff)
            n_obs += 1

        if n_obs < warmup_obs:
            r_t = np.eye(N, dtype=float)
        else:
            r_t = _shrink_and_floor_corr(s_mat, shrink_delta=shrink_delta, min_eig=min_eig)

        v = vol_vals[t]
        if np.any(np.isnan(v)):
            v_clean = np.where(np.isnan(v), 0.15, v)
        else:
            v_clean = v
        cov_t = np.outer(v_clean, v_clean) * r_t
        cov_t = 0.5 * (cov_t + cov_t.T)

        corr_arr[t] = r_t
        cov_arr[t] = cov_t

    return cov_arr, corr_arr


def solve_risk_budgeting_weights(
    cov: np.ndarray, budgets: np.ndarray, max_iter: int = 50
) -> np.ndarray:
    """
    Griveau-Billion / Roncalli closed-form cyclical coordinate descent solving:
      min_{b > 0} 0.5 * b^T cov b - sum_i budgets_i * log(b_i)
    Normalized to unit ex-ante portfolio volatility: sqrt(b^T cov b) = 1.0.
    """
    n = cov.shape[0]
    B = np.asarray(budgets, dtype=float)
    B = np.maximum(B, 1e-12)
    B = B / np.sum(B)

    diag = np.maximum(np.diag(cov), 1e-12)
    b = np.sqrt(B / diag)
    sb = cov @ b

    for _ in range(max_iter):
        for i in range(n):
            c_ii = max(float(cov[i, i]), 1e-12)
            # (cov @ b)_i - c_ii * b_i
            alpha_i = float(sb[i] - c_ii * b[i])
            disc = max(alpha_i * alpha_i + 4.0 * c_ii * float(B[i]), 0.0)
            b_new = (-alpha_i + np.sqrt(disc)) / (2.0 * c_ii)
            delta = b_new - b[i]
            if delta != 0.0:
                b[i] = b_new
                sb = sb + cov[:, i] * delta

    port_vol = float(np.sqrt(max(float(b @ (cov @ b)), 1e-16)))
    return b / port_vol


def compute_four_class_budgets(
    corr: np.ndarray, assets: List[str], mode: str = "equal"
) -> np.ndarray:
    """
    Hierarchical 4-asset-class risk budgeting across Equity / Bond / FX / Commodity:
      - mode == 'equal'    : 25% risk budget to each class, split equally within each class.
      - mode == 'eff_bets' : class budget proportional to sqrt(ParticipationRatio_c),
                             split equally within each class.
    """
    class_groups: Dict[str, List[int]] = {}
    for idx, a in enumerate(assets):
        cls = ASSET_CLASS[a]
        class_groups.setdefault(cls, []).append(idx)

    class_names = sorted(class_groups.keys())
    raw_cls_b: Dict[str, float] = {}
    for cls in class_names:
        idxs = class_groups[cls]
        if mode == "equal" or len(idxs) == 1:
            raw_cls_b[cls] = 1.0
        elif mode == "eff_bets":
            sub_r = corr[np.ix_(idxs, idxs)]
            eigs = np.maximum(np.linalg.eigvalsh(sub_r), 1e-10)
            pr = float((np.sum(eigs) ** 2) / np.sum(eigs ** 2))
            raw_cls_b[cls] = np.sqrt(max(pr, 1.0))
        else:
            raise ValueError(f"Unknown four-class budget mode: {mode}")

    tot = sum(raw_cls_b.values())
    budgets = np.zeros(len(assets), dtype=float)
    for cls, idxs in class_groups.items():
        cls_share = raw_cls_b[cls] / tot
        per_asset = cls_share / float(len(idxs))
        for idx in idxs:
            budgets[idx] = per_asset
    return budgets


def _cluster_variance(cov: np.ndarray, idxs: List[int]) -> float:
    sub = cov[np.ix_(idxs, idxs)]
    ivp = 1.0 / np.maximum(np.diag(sub), 1e-12)
    ivp = ivp / np.sum(ivp)
    return float(max(ivp @ sub @ ivp, 1e-16))


def solve_hrp_weights(cov: np.ndarray, corr: np.ndarray) -> np.ndarray:
    """
    Lopez de Prado Hierarchical Risk Parity (HRP) allocator normalized to
    unit ex-ante portfolio volatility: sqrt(b^T cov b) = 1.0.
    """
    n = cov.shape[0]
    if n == 1:
        vol = float(np.sqrt(max(cov[0, 0], 1e-16)))
        return np.array([1.0 / vol], dtype=float)

    r_clean = np.clip(0.5 * (corr + corr.T), -1.0, 1.0)
    np.fill_diagonal(r_clean, 1.0)
    dist = np.sqrt(np.maximum(0.5 * (1.0 - r_clean), 0.0))
    dist = 0.5 * (dist + dist.T)
    np.fill_diagonal(dist, 0.0)
    condensed = squareform(dist, checks=False)

    link = linkage(condensed, method="single")
    sort_ix = [int(i) for i in leaves_list(link)]

    w = np.ones(n, dtype=float)
    clusters: List[List[int]] = [sort_ix]
    while len(clusters) > 0:
        next_clusters: List[List[int]] = []
        for c_items in clusters:
            if len(c_items) > 1:
                mid = len(c_items) // 2
                left = c_items[:mid]
                right = c_items[mid:]
                v_l = _cluster_variance(cov, left)
                v_r = _cluster_variance(cov, right)
                alpha = 1.0 - v_l / (v_l + v_r)
                for idx in left:
                    w[idx] *= alpha
                for idx in right:
                    w[idx] *= (1.0 - alpha)
                next_clusters.append(left)
                next_clusters.append(right)
        clusters = next_clusters

    w = np.maximum(w, 0.0)
    port_vol = float(np.sqrt(max(float(w @ (cov @ w)), 1e-16)))
    return w / port_vol


def build_cov_risk_budget_weights(
    signals_df: pd.DataFrame,
    cov_arr: np.ndarray,
    corr_arr: np.ndarray,
    assets: Optional[List[str]] = None,
    scheme: str = "erc",
    target_vol: float = 0.10,
    single_asset_cap: float = 0.60,
    gross_lev_cap: float = 1.5,
    vol_boost_cap: float = 2.0,
    deadband: float = 0.02,
    return_raw_targets: bool = False,
) -> pd.DataFrame:
    """
    Strictly causal covariance-aware directional risk-budgeted portfolio constructor
    with bounded ex-ante portfolio volatility targeting.
    """
    active = _resolve_assets(assets)
    S = signals_df[active].values.astype(float)
    T, N = S.shape
    W = np.zeros((T, N), dtype=float)
    w_prev = np.zeros(N, dtype=float)

    for t in range(T):
        sig = S[t]
        if np.any(np.isnan(sig)):
            sig_clean = np.where(np.isnan(sig), 0.0, sig)
        else:
            sig_clean = sig

        cov_t = cov_arr[t]
        corr_t = corr_arr[t]

        if scheme == "erc":
            budgets = np.full(N, 1.0 / float(N), dtype=float)
            b_t = solve_risk_budgeting_weights(cov_t, budgets)
        elif scheme == "hier4_equal":
            budgets = compute_four_class_budgets(corr_t, active, mode="equal")
            b_t = solve_risk_budgeting_weights(cov_t, budgets)
        elif scheme == "hier4_eff_bets":
            budgets = compute_four_class_budgets(corr_t, active, mode="eff_bets")
            b_t = solve_risk_budgeting_weights(cov_t, budgets)
        elif scheme == "hrp":
            b_t = solve_hrp_weights(cov_t, corr_t)
        else:
            raise ValueError(f"Unknown risk-budget scheme: {scheme}")

        w0 = (b_t * target_vol) * sig_clean
        sig_p = float(np.sqrt(max(float(w0 @ (cov_t @ w0)), 0.0)))
        if sig_p > 1e-8:
            scale = min(target_vol / sig_p, vol_boost_cap)
            w_tgt = w0 * scale
        else:
            w_tgt = np.zeros(N, dtype=float)

        w_tgt = np.clip(w_tgt, -single_asset_cap, single_asset_cap)
        gross = float(np.sum(np.abs(w_tgt)))
        if gross > gross_lev_cap and gross > 1e-12:
            w_tgt = w_tgt * (gross_lev_cap / gross)

        if return_raw_targets:
            W[t] = w_tgt
            continue

        w_new = np.empty(N, dtype=float)
        for i in range(N):
            tgt = float(w_tgt[i])
            prv = float(w_prev[i])
            if tgt == 0.0 or prv == 0.0 or (np.sign(tgt) != np.sign(prv)):
                w_new[i] = tgt
            elif abs(tgt - prv) < deadband:
                w_new[i] = prv
            else:
                w_new[i] = tgt

        gross_new = float(np.sum(np.abs(w_new)))
        if gross_new > gross_lev_cap and gross_new > 1e-12:
            w_new = w_new * (gross_lev_cap / gross_new)

        W[t] = w_new
        w_prev = w_new

    return pd.DataFrame(W, index=signals_df.index, columns=active)


def build_vol_parity_cov_brake_weights(
    signals_df: pd.DataFrame,
    vols_df: pd.DataFrame,
    cov_arr: np.ndarray,
    assets: Optional[List[str]] = None,
    target_vol: float = 0.10,
    single_asset_cap: float = 0.35,
    gross_lev_cap: float = 1.5,
    deadband: float = 0.02,
    return_raw_targets: bool = False,
) -> pd.DataFrame:
    """
    Strictly causal Asymmetric Volatility-Parity + Correlation-Aware Crisis Vol Ceiling:
      1. Compute standard Vol-Parity raw target using asymmetric max(RV20, RV120) vols.
      2. Clip single asset to [-single_asset_cap, +single_asset_cap] and gross sum <= gross_lev_cap.
      3. Check ex-ante portfolio volatility sig_p = sqrt(w_tgt^T Sigma_t w_tgt) using
         timezone-corrected covariance. If sig_p > target_vol, scale DOWN immediately
         (downscale-ONLY crisis brake; NEVER boosts weak/choppy sideways signals!).
      4. If return_raw_targets=True, return w_tgt directly for L1 optimization; otherwise
         apply standard deadband rule.
    """
    active = _resolve_assets(assets)
    S = signals_df[active].values.astype(float)
    V = vols_df[active].values.astype(float)
    T, N = S.shape
    risk_budget_per_asset = target_vol / np.sqrt(float(N))

    W = np.zeros((T, N), dtype=float)
    w_prev = np.zeros(N, dtype=float)

    for t in range(T):
        w_tgt = np.zeros(N, dtype=float)
        for i in range(N):
            sig = S[t, i]
            vol = V[t, i]
            if np.isnan(sig) or np.isnan(vol) or vol <= 1e-8 or sig == 0.0:
                w_tgt[i] = 0.0
            else:
                w_tgt[i] = np.clip(sig * risk_budget_per_asset / vol, -single_asset_cap, single_asset_cap)

        gross = float(np.sum(np.abs(w_tgt)))
        if gross > gross_lev_cap and gross > 1e-12:
            w_tgt = w_tgt * (gross_lev_cap / gross)

        # Downscale-only correlation-aware crisis brake
        cov_t = cov_arr[t]
        sig_p = float(np.sqrt(max(float(w_tgt @ (cov_t @ w_tgt)), 0.0)))
        if sig_p > target_vol and sig_p > 1e-8:
            w_tgt = w_tgt * (target_vol / sig_p)

        if return_raw_targets:
            W[t] = w_tgt
            continue

        w_new = np.empty(N, dtype=float)
        for i in range(N):
            tgt = float(w_tgt[i])
            prv = float(w_prev[i])
            if tgt == 0.0 or prv == 0.0 or (np.sign(tgt) != np.sign(prv)):
                w_new[i] = tgt
            elif abs(tgt - prv) < deadband:
                w_new[i] = prv
            else:
                w_new[i] = tgt

        gross_new = float(np.sum(np.abs(w_new)))
        if gross_new > gross_lev_cap and gross_new > 1e-12:
            w_new = w_new * (gross_lev_cap / gross_new)

        W[t] = w_new
        w_prev = w_new

    return pd.DataFrame(W, index=signals_df.index, columns=active)


def _project_l1_box(v: np.ndarray, box_cap: float, l1_cap: float) -> np.ndarray:
    """Exact Euclidean projection onto {z : |z_i| <= box_cap, sum_i |z_i| <= l1_cap}."""
    z = np.clip(v, -box_cap, box_cap)
    if float(np.sum(np.abs(z))) <= l1_cap:
        return z
    lo = 0.0
    hi = float(np.max(np.abs(v)))
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        cand = np.clip(np.sign(v) * np.maximum(np.abs(v) - mid, 0.0), -box_cap, box_cap)
        if float(np.sum(np.abs(cand))) > l1_cap:
            lo = mid
        else:
            hi = mid
    return np.clip(np.sign(v) * np.maximum(np.abs(v) - hi, 0.0), -box_cap, box_cap)


def solve_cost_aware_l1_step(
    cov: np.ndarray,
    w_tgt: np.ndarray,
    w_prev: np.ndarray,
    lam: float = 2.0,
    kappa: float = 3.0,
    cost_rate: float = 0.0003,
    single_asset_cap: float = 0.35,
    gross_lev_cap: float = 1.5,
    n_iter: int = 600,
) -> np.ndarray:
    """
    Solve the Garleanu-Pedersen single-period convex cost-aware rebalance:
      min_{w in C}  (lam / 2) * (w - w_tgt)^T cov (w - w_tgt) + kappa * cost_rate * ||w - w_prev||_1
      s.t.  C = {|w_i| <= single_asset_cap, ||w||_1 <= gross_lev_cap}
    via exact 2-block ADMM with geometric-mean curvature scaling & deterministic early stopping
    (hits ~1e-8 vs cvxpy.CLARABEL and 0.00e+00 truncation invariance).
    """
    n = len(w_tgt)
    w_p = np.asarray(w_prev, dtype=float)
    w_t = np.asarray(w_tgt, dtype=float)
    c_pen = float(kappa * cost_rate)

    # Geometric-mean curvature scaling across heterogeneous asset variances
    diag_cov = np.maximum(np.diag(cov), 1e-12)
    rho = max(float(lam) * float(np.sqrt(float(np.min(diag_cov)) * float(np.max(diag_cov)))) * 0.5, 1e-4)
    h_mat = float(lam) * cov + 2.0 * rho * np.eye(n)
    h_mat = 0.5 * (h_mat + h_mat.T)
    l_chol = np.linalg.cholesky(h_mat)
    l_chol_t = l_chol.T
    rhs_base = float(lam) * (cov @ w_t)

    # Split: z1 = w - w_prev (soft-thresholded), z2 = w (projected onto L1-box)
    w = w_p.copy()
    z1 = np.zeros(n, dtype=float)
    z2 = _project_l1_box(w_p, single_asset_cap, gross_lev_cap)
    u1 = np.zeros(n, dtype=float)
    u2 = np.zeros(n, dtype=float)
    thresh = c_pen / rho

    for k in range(n_iter):
        z1_prev = z1
        z2_prev = z2

        rhs = rhs_base + rho * (w_p + z1 - u1 + z2 - u2)
        y = np.linalg.solve(l_chol, rhs)
        w = np.linalg.solve(l_chol_t, y)

        v1 = w - w_p + u1
        z1 = np.sign(v1) * np.maximum(np.abs(v1) - thresh, 0.0)

        v2 = w + u2
        z2 = _project_l1_box(v2, single_asset_cap, gross_lev_cap)

        u1 = u1 + (w - w_p - z1)
        u2 = u2 + (w - z2)

        if (k + 1) % 10 == 0:
            p_res = max(float(np.max(np.abs(w - w_p - z1))), float(np.max(np.abs(w - z2))))
            d_res = max(float(np.max(np.abs(z1 - z1_prev))), float(np.max(np.abs(z2 - z2_prev))))
            if p_res < 1e-8 and d_res < 1e-8:
                break

    return _project_l1_box(z2, single_asset_cap, gross_lev_cap)


def build_cost_aware_l1_weights(
    target_weights_df: pd.DataFrame,
    cov_arr: np.ndarray,
    assets: Optional[List[str]] = None,
    lam: float = 2.0,
    kappa: float = 3.0,
    cost_rate: float = 0.0003,
    single_asset_cap: float = 0.60,
    gross_lev_cap: float = 1.5,
) -> pd.DataFrame:
    """Apply strictly causal daily Cost-Aware L1 convex rebalancing to target weight series."""
    active = _resolve_assets(assets)
    W_tgt = target_weights_df[active].values.astype(float)
    T, N = W_tgt.shape
    W_out = np.zeros((T, N), dtype=float)
    w_prev = np.zeros(N, dtype=float)

    for t in range(T):
        w_new = solve_cost_aware_l1_step(
            cov=cov_arr[t],
            w_tgt=W_tgt[t],
            w_prev=w_prev,
            lam=lam,
            kappa=kappa,
            cost_rate=cost_rate,
            single_asset_cap=single_asset_cap,
            gross_lev_cap=gross_lev_cap,
        )
        W_out[t] = w_new
        w_prev = w_new

    return pd.DataFrame(W_out, index=target_weights_df.index, columns=active)

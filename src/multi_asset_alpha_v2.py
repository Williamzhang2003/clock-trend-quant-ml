"""
Part 2 Phase A (Model 1 Refactoring — Part 1): Multi-Style Trend Alpha Engine
(`src/multi_asset_alpha_v2.py`) — ZERO Machine Learning, ZERO Per-Asset Fitting,
ZERO Look-Ahead Bias.

Sub-engines (all evaluated uniformly on causal Excess-Return cumulative price indices):
  - A0_Clock_S3            : Frozen Stage 1 winner `S3_Cont_MultiH_EMA5` (benchmark anchor)
  - A1_Breakout_MultiH     : Multi-horizon Donchian/Channel Breakout (20/60/120/252d)
  - A2_TSMOM_WideSpec      : Wide-spectrum vol-scaled TSMOM (1M/3M/6M/12M = 21/63/126/252d)
  - A3_AntiOverext_EWMAC   : CFM non-monotone bell-shaped EWMAC (8/32, 16/64, 32/128, 64/256)
  - A4_Trend_Accel         : Early-inflection Trend Acceleration on normalized EWMAC(16, 64)

Fixed-Prior Multi-Style Ensembles (zero data fitting):
  - A5_Core_MultiStyle     : clip(1.10 * (0.30*A0 + 0.25*A1 + 0.25*A2 + 0.20*A3), -1, +1)
  - A6_Pure_Inst_Trend     : clip(1.10 * (0.30*A1 + 0.35*A2 + 0.35*A3), -1, +1)
  - A7_MultiStyle_Plus_Accel: clip(1.05 * (0.85*A6 + 0.15*A4), -1, +1)
"""
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from multi_asset_engine import ASSET_CLASS
from multi_asset_signals import apply_causal_ema, compute_stage1_signal_variants


def build_excess_return_price_index(
    excess_ret_df: pd.DataFrame, assets: List[str]
) -> pd.DataFrame:
    """
    Build strictly causal cumulative excess-return price index starting at 100.0:
      ER_idx[t, i] = 100.0 * prod_{s=0..t} (1 + r_ex[s, i])
    Properly embeds carry/funding adjustments for SPY, HSI, UST10Y, and USDJPY,
    while matching Bloomberg ER Close indices up to scale for commodities.
    """
    out = {}
    for a in assets:
        r = excess_ret_df[a].astype(float).fillna(0.0).values
        out[a] = 100.0 * np.cumprod(1.0 + r)
    return pd.DataFrame(out, index=excess_ret_df.index, columns=assets)


def _exact_ewmac_rw_std_factor(span_fast: int, span_slow: int) -> float:
    """
    Exact closed-form random-walk std factor of EMA(span_fast)_t - EMA(span_slow)_t
    under i.i.d. unit-variance daily log returns:
      a = 1 - 2/(span_fast+1), b = 1 - 2/(span_slow+1)
      var = b^2/(1-b^2) + a^2/(1-a^2) - 2*a*b/(1-a*b)
    """
    a = 1.0 - 2.0 / (float(span_fast) + 1.0)
    b = 1.0 - 2.0 / (float(span_slow) + 1.0)
    var = (b * b) / (1.0 - b * b) + (a * a) / (1.0 - a * a) - (2.0 * a * b) / (1.0 - a * b)
    return float(np.sqrt(max(var, 1e-12)))


def _cfm_response(z: pd.Series, gamma: float = 2.0) -> pd.Series:
    """
    CFM / Martin non-monotone bell-shaped response function:
      phi(z; gamma) = (z / gamma) * exp(0.5 * (1 - (z / gamma)^2))
    Peaks at +/-1.0 when z = +/-gamma, and smoothly trims exposure in extreme
    parabolic blow-offs (|z| > 2.5*gamma) to reduce V-shaped reversal giveback.
    """
    u = (z / float(gamma)).clip(lower=-6.0, upper=6.0)
    return u * np.exp(0.5 * (1.0 - u * u))


def compute_breakout_multih_signal(er_close: pd.Series) -> pd.Series:
    """A1: Multi-horizon normalized Donchian / Channel Breakout (20/60/120/252d)."""
    log_er = np.log(er_close.astype(float).clip(lower=1e-8))
    sigma_d = log_er.diff(1).ewm(span=60, min_periods=20).std().clip(lower=1e-4)

    horizons = [(20, 0.15), (60, 0.30), (120, 0.30), (252, 0.25)]
    acc = None
    for L, w in horizons:
        rmax = log_er.rolling(L, min_periods=L).max()
        rmin = log_er.rolling(L, min_periods=L).min()
        mid = 0.5 * (rmax + rmin)
        width = (rmax - rmin).clip(lower=0.5 * sigma_d * np.sqrt(float(L)))
        pos_l = (2.0 * (log_er - mid) / width).clip(lower=-1.0, upper=1.0)
        pos_s = apply_causal_ema(pos_l, span=max(3, L // 12))
        term = w * pos_s
        acc = term if acc is None else (acc + term)

    return (1.15 * acc).clip(lower=-1.0, upper=1.0)


def compute_tsmom_widespec_signal(er_close: pd.Series) -> pd.Series:
    """A2: Wide-spectrum vol-scaled Time-Series Momentum (1M/3M/6M/12M = 21/63/126/252d)."""
    log_er = np.log(er_close.astype(float).clip(lower=1e-8))
    sigma_d = log_er.diff(1).ewm(span=60, min_periods=20).std().clip(lower=1e-4)
    log_er_s = log_er.ewm(span=5, adjust=False).mean()

    horizons = [(21, 0.15), (63, 0.25), (126, 0.30), (252, 0.30)]
    acc = None
    for L, w in horizons:
        z_l = (log_er_s - log_er_s.shift(L)) / (sigma_d * np.sqrt(float(L)))
        f_l = np.tanh(z_l / 1.5)
        term = w * f_l
        acc = term if acc is None else (acc + term)

    return (1.15 * acc).clip(lower=-1.0, upper=1.0)


def compute_antioverext_ewmac_signal(er_close: pd.Series, gamma: float = 2.0) -> pd.Series:
    """A3: CFM non-monotone anti-overextension EWMAC across (8/32, 16/64, 32/128, 64/256)."""
    log_er = np.log(er_close.astype(float).clip(lower=1e-8))
    sigma_d = log_er.diff(1).ewm(span=60, min_periods=20).std().clip(lower=1e-4)

    pairs: List[Tuple[int, int, float]] = [
        (8, 32, 0.15),
        (16, 64, 0.30),
        (32, 128, 0.30),
        (64, 256, 0.25),
    ]
    acc = None
    for sf, ss, w in pairs:
        ema_f = log_er.ewm(span=sf, min_periods=sf, adjust=False).mean()
        ema_s = log_er.ewm(span=ss, min_periods=ss, adjust=False).mean()
        rw_fac = _exact_ewmac_rw_std_factor(sf, ss)
        z = (ema_f - ema_s) / (sigma_d * rw_fac)
        f_p = _cfm_response(z, gamma=gamma)
        term = w * f_p
        acc = term if acc is None else (acc + term)

    out = apply_causal_ema(1.15 * acc, span=5)
    return out.clip(lower=-1.0, upper=1.0)


def compute_trend_accel_signal(er_close: pd.Series) -> pd.Series:
    """A4: Early-inflection Trend Acceleration on normalized medium EWMAC(16, 64)."""
    log_er = np.log(er_close.astype(float).clip(lower=1e-8))
    sigma_d = log_er.diff(1).ewm(span=60, min_periods=20).std().clip(lower=1e-4)

    ema16 = log_er.ewm(span=16, min_periods=16, adjust=False).mean()
    ema64 = log_er.ewm(span=64, min_periods=64, adjust=False).mean()
    z16_64 = (ema16 - ema64) / (sigma_d * _exact_ewmac_rw_std_factor(16, 64))

    acc10 = (z16_64 - z16_64.shift(10)) / np.sqrt(10.0 / 16.0)
    acc20 = (z16_64 - z16_64.shift(20)) / np.sqrt(20.0 / 16.0)
    raw = 0.50 * np.tanh(acc10 / 2.0) + 0.50 * np.tanh(acc20 / 2.0)
    return apply_causal_ema(raw, span=5).clip(lower=-1.0, upper=1.0)


def compute_phaseA_trend_variants(
    panel: pd.DataFrame,
    excess_ret_df: pd.DataFrame,
    assets: List[str],
) -> Dict[str, pd.DataFrame]:
    """
    Compute all 8 Phase A trend alpha variants uniformly across `assets`:
      A0_Clock_S3 | A1_Breakout_MultiH | A2_TSMOM_WideSpec | A3_AntiOverext_EWMAC
      A4_Trend_Accel | A5_Core_MultiStyle | A6_Pure_Inst_Trend | A7_MultiStyle_Plus_Accel
    """
    a0_df = compute_stage1_signal_variants(panel, assets=assets)["S3_Cont_MultiH_EMA5"]
    er_df = build_excess_return_price_index(excess_ret_df, assets=assets)

    a1_d, a2_d, a3_d, a4_d = {}, {}, {}, {}
    for a in assets:
        erc = er_df[a]
        a1_d[a] = compute_breakout_multih_signal(erc).values
        a2_d[a] = compute_tsmom_widespec_signal(erc).values
        a3_d[a] = compute_antioverext_ewmac_signal(erc, gamma=2.0).values
        a4_d[a] = compute_trend_accel_signal(erc).values

    a1_df = pd.DataFrame(a1_d, index=panel.index, columns=assets)
    a2_df = pd.DataFrame(a2_d, index=panel.index, columns=assets)
    a3_df = pd.DataFrame(a3_d, index=panel.index, columns=assets)
    a4_df = pd.DataFrame(a4_d, index=panel.index, columns=assets)

    # Fixed-prior ensembles (zero fitting; fillna(0) only during pre-2004 warm-up)
    def _blend(items: List[Tuple[float, pd.DataFrame]], fdm: float) -> pd.DataFrame:
        acc = None
        for w, df in items:
            term = w * df.fillna(0.0)
            acc = term if acc is None else (acc + term)
        return (fdm * acc).clip(lower=-1.0, upper=1.0)

    a5_df = _blend([(0.30, a0_df), (0.25, a1_df), (0.25, a2_df), (0.20, a3_df)], fdm=1.10)
    a6_df = _blend([(0.30, a1_df), (0.35, a2_df), (0.35, a3_df)], fdm=1.10)
    a7_df = _blend([(0.85, a6_df), (0.15, a4_df)], fdm=1.05)

    return {
        "A0_Clock_S3": a0_df,
        "A1_Breakout_MultiH": a1_df,
        "A2_TSMOM_WideSpec": a2_df,
        "A3_AntiOverext_EWMAC": a3_df,
        "A4_Trend_Accel": a4_df,
        "A5_Core_MultiStyle": a5_df,
        "A6_Pure_Inst_Trend": a6_df,
        "A7_MultiStyle_Plus_Accel": a7_df,
    }


# =============================================================================
# Part 2 Phase B (Model 1 Refactoring — Part 2): Orthogonal Non-Trend Alpha Families
#   - B1_CS_Mom_RV     : Cross-Sectional Relative-Value Momentum (skip last 5d)
#   - B2_Native_Carry  : Native US Treasury Curve Slope & USD/JPY Rate-Diff Carry
#   - B3a_TS_Value_5Y  : Time-Series 5Y Value / Mean Reversion (skip recent 1Y)
#   - B3b_CS_Value_5Y  : Cross-Sectional 5Y Value / Mean Reversion (skip recent 1Y)
#   - B4_ST_Reversal   : Extreme-Only Short-Term Liquidity Reversion (|z| > 1.25)
# =============================================================================


def _cross_sectional_scaled_rank(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Strictly row-wise (zero look-ahead) zero-sum scaled rank in [-1, +1]."""
    arr = raw_df.values.astype(float)
    T, N = arr.shape
    out = np.full((T, N), np.nan, dtype=float)
    if N <= 1:
        return pd.DataFrame(0.0, index=raw_df.index, columns=raw_df.columns)
    for t in range(T):
        row = arr[t]
        valid = np.where(~np.isnan(row))[0]
        m = len(valid)
        if m <= 1:
            if m == 1:
                out[t, valid[0]] = 0.0
            continue
        vals = row[valid]
        # Deterministic average-rank tie handling via pandas Series.rank
        ranks = pd.Series(vals).rank(method="average").values
        # Map [1..m] -> [-1..+1], strictly zero-sum when no extreme ties
        scaled = 2.0 * (ranks - 1.0) / float(m - 1) - 1.0
        scaled = scaled - np.mean(scaled)
        out[t, valid] = np.clip(scaled, -1.0, 1.0)
    return pd.DataFrame(out, index=raw_df.index, columns=raw_df.columns)


def compute_cs_mom_rv_signals(
    er_df: pd.DataFrame, assets: List[str], ema_span: int = 10
) -> pd.DataFrame:
    """
    B1: Cross-Sectional Relative-Value Momentum skipping the last 5 trading days.
    Blends 50% global rank + 50% within-class rank for any class with >= 3 assets
    (on 10+1 only Commodity has >= 3; on 28+1 Equity, FX, and Commodity qualify).
    """
    raw_mom = {}
    for a in assets:
        log_er = np.log(er_df[a].astype(float).clip(lower=1e-8))
        sigma_d = log_er.diff(1).ewm(span=60, min_periods=20).std().clip(lower=1e-4)
        lag5 = log_er.shift(5)
        m63 = (lag5 - lag5.shift(63)) / (sigma_d * np.sqrt(63.0))
        m126 = (lag5 - lag5.shift(126)) / (sigma_d * np.sqrt(126.0))
        m252 = (lag5 - lag5.shift(252)) / (sigma_d * np.sqrt(252.0))
        raw_mom[a] = (0.35 * m63 + 0.35 * m126 + 0.30 * m252).values

    raw_df = pd.DataFrame(raw_mom, index=er_df.index, columns=assets)
    g_rank = _cross_sectional_scaled_rank(raw_df)

    classes = sorted({ASSET_CLASS.get(a, "") for a in assets})
    for cls in classes:
        grp = [a for a in assets if ASSET_CLASS.get(a) == cls]
        if len(grp) >= 3:
            c_rank = _cross_sectional_scaled_rank(raw_df[grp])
            for a in grp:
                g_rank[a] = 0.50 * g_rank[a] + 0.50 * c_rank[a]

    out = {}
    for a in assets:
        out[a] = apply_causal_ema(g_rank[a], span=ema_span).clip(-1.0, 1.0).values
    return pd.DataFrame(out, index=er_df.index, columns=assets)


def compute_native_carry_signals(
    panel: pd.DataFrame, assets: List[str], ema_span: int = 10
) -> pd.DataFrame:
    """
    B2: Pure Native Carry — ZERO fabricated proxies for commodities/equities/other FX:
      - Bond with `{a}_yield_pct` (UST2Y, UST10Y): yield curve slope (y - rate3m_lag1)
      - USDJPY                                   : US-JP short rate differential proxy (rate3m_lag1)
      - Others                                   : strictly 0.0
    """
    out = {}
    tbill = panel["rate3m_lag1"].astype(float) if "rate3m_lag1" in panel.columns else pd.Series(0.0, index=panel.index)
    for a in assets:
        ycol = f"{a}_yield_pct"
        if ASSET_CLASS.get(a) == "Bond" and ycol in panel.columns:
            slope = panel[ycol].astype(float) - tbill
            out[a] = apply_causal_ema(np.tanh(slope / 1.5), span=ema_span).clip(-1.0, 1.0).values
        elif a == "USDJPY":
            out[a] = apply_causal_ema(np.tanh(tbill / 2.0), span=ema_span).clip(-1.0, 1.0).values
        else:
            out[a] = np.zeros(len(panel), dtype=float)
    return pd.DataFrame(out, index=panel.index, columns=assets)


def compute_value_5y_signals(
    er_df: pd.DataFrame, assets: List[str], ema_span: int = 20
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    B3a (Time-Series) & B3b (Cross-Sectional) 5-Year Value / Mean Reversion
    skipping the most recent 1Y (Asness-Moskowitz-Pedersen 2013):
      v_i = -(log_er[t-252] - log_er[t-1260]) / (sigma_d * sqrt(1008))
    """
    raw_val = {}
    ts_out = {}
    for a in assets:
        log_er = np.log(er_df[a].astype(float).clip(lower=1e-8))
        sigma_d = log_er.diff(1).ewm(span=60, min_periods=20).std().clip(lower=1e-4)
        v = -(log_er.shift(252) - log_er.shift(1260)) / (sigma_d * np.sqrt(1008.0))
        raw_val[a] = v.values
        ts_out[a] = apply_causal_ema(np.tanh(v / 1.5), span=ema_span).clip(-1.0, 1.0).values

    raw_df = pd.DataFrame(raw_val, index=er_df.index, columns=assets)
    cs_rank = _cross_sectional_scaled_rank(raw_df)
    classes = sorted({ASSET_CLASS.get(a, "") for a in assets})
    for cls in classes:
        grp = [a for a in assets if ASSET_CLASS.get(a) == cls]
        if len(grp) >= 3:
            c_rank = _cross_sectional_scaled_rank(raw_df[grp])
            for a in grp:
                cs_rank[a] = 0.50 * cs_rank[a] + 0.50 * c_rank[a]

    cs_out = {}
    for a in assets:
        cs_out[a] = apply_causal_ema(cs_rank[a], span=ema_span).clip(-1.0, 1.0).values

    return (
        pd.DataFrame(ts_out, index=er_df.index, columns=assets),
        pd.DataFrame(cs_out, index=er_df.index, columns=assets),
    )


def compute_st_reversal_signals(
    er_df: pd.DataFrame, assets: List[str], entry_z: float = 1.25, ema_span: int = 3
) -> pd.DataFrame:
    """
    B4: Extreme-Only Short-Term Liquidity Reversion (negatively correlated with trend!):
      Activates ONLY when |z_rev| > entry_z (0.0 inside normal noise to control turnover).
    """
    out = {}
    for a in assets:
        log_er = np.log(er_df[a].astype(float).clip(lower=1e-8))
        sigma_d = log_er.diff(1).ewm(span=60, min_periods=20).std().clip(lower=1e-4)
        ema20 = log_er.ewm(span=20, min_periods=20, adjust=False).mean()
        z_rev = -(log_er - ema20) / (sigma_d * np.sqrt(10.0))
        excess = np.maximum(z_rev.abs() - entry_z, 0.0)
        raw = np.sign(z_rev) * np.tanh(excess / 1.5)
        out[a] = apply_causal_ema(raw, span=ema_span).clip(-1.0, 1.0).values
    return pd.DataFrame(out, index=er_df.index, columns=assets)


def compute_phaseB_alpha_variants(
    panel: pd.DataFrame,
    excess_ret_df: pd.DataFrame,
    assets: List[str],
) -> Dict[str, pd.DataFrame]:
    """
    Compute frozen Phase A winner `A5_Core_MultiStyle` + all 5 standalone orthogonal
    non-trend families + 5 fixed-prior signal-level netted blends (zero fitting).
    """
    er_df = build_excess_return_price_index(excess_ret_df, assets=assets)
    a5_df = compute_phaseA_trend_variants(panel, excess_ret_df, assets=assets)["A5_Core_MultiStyle"]

    b1_df = compute_cs_mom_rv_signals(er_df, assets=assets)
    b2_df = compute_native_carry_signals(panel, assets=assets)
    b3a_df, b3b_df = compute_value_5y_signals(er_df, assets=assets)
    b4_df = compute_st_reversal_signals(er_df, assets=assets)

    def _f(df: pd.DataFrame) -> pd.DataFrame:
        return df.fillna(0.0)

    b5_df = (1.08 * (0.75 * _f(a5_df) + 0.25 * _f(b1_df))).clip(-1.0, 1.0)
    b6_df = (_f(a5_df) + 0.45 * _f(b2_df)).clip(-1.0, 1.0)
    b7_df = (1.12 * (0.75 * _f(a5_df) + 0.25 * _f(b3b_df))).clip(-1.0, 1.0)
    b8_df = (1.10 * (0.80 * _f(a5_df) + 0.20 * _f(b4_df))).clip(-1.0, 1.0)
    b9_df = (
        1.15 * (0.60 * _f(a5_df) + 0.15 * _f(b1_df) + 0.15 * _f(b3b_df) + 0.10 * _f(b4_df))
        + 0.35 * _f(b2_df)
    ).clip(-1.0, 1.0)

    return {
        "A5_Core_MultiStyle": a5_df,
        "B1_CS_Mom_RV": b1_df,
        "B2_Native_Carry": b2_df,
        "B3a_TS_Value_5Y": b3a_df,
        "B3b_CS_Value_5Y": b3b_df,
        "B4_ST_Reversal": b4_df,
        "B5_Trend_Plus_CSMom": b5_df,
        "B6_Trend_Plus_Carry": b6_df,
        "B7_Trend_Plus_CSVal": b7_df,
        "B8_Trend_Plus_STRev": b8_df,
        "B9_MultiAlpha_All": b9_df,
    }

"""
Country-localized causal feature engineering (`src/features_local_macro.py`):
  - market='spy'  : US local credit spreads + VIX/ATR
  - market='n225' : USD/JPY Carry-Unwind shocks + FX-Equity divergence + Japan MOF JGB yields &
                    US10Y-JGB10Y carry spread + local Nikkei ATR structure
  - market='hsi'  : USD/CNY shocks (with safe peg-era std floors for pre-2005!) + USD/HKD linked-rate
                    peg pressure + Shanghai Composite (`1.000001`) return/vol/divergence + optional
                    HKMA daily HIBOR/Aggregate Balance (auto-included only if coverage <= 2001-01-01)
                    + local Hang Seng ATR structure

STRICT ZERO LOOK-AHEAD:
  Every feature at row `t` depends ONLY on rows `<= t` (and external series are already lagged).
"""
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from features_v2 import compute_v2_features


def _safe_rolling_zscore(
    s: pd.Series, window: int = 252, min_periods: int = 126, std_floor: float = 1e-6
) -> pd.Series:
    mu = s.rolling(window, min_periods=min_periods).mean()
    sd = s.rolling(window, min_periods=min_periods).std().clip(lower=std_floor)
    return ((s - mu) / sd).clip(-4.5, 4.5)


def _safe_rolling_shock_z(
    s: pd.Series,
    diff_days: int = 20,
    window: int = 252,
    min_periods: int = 126,
    std_floor: float = 1e-6,
) -> pd.Series:
    delta = s - s.shift(diff_days)
    sd = delta.rolling(window, min_periods=min_periods).std().clip(lower=std_floor)
    return (delta / sd).clip(-4.5, 4.5)


def compute_local_macro_features(
    raw_df: pd.DataFrame, market: str
) -> Tuple[pd.DataFrame, Dict[str, List[str]]]:
    """
    Build base V2 features plus strictly causal country-localized macro drawer `groups["country_macro"]`,
    `groups["local_atr"]`, and `groups["optional_nan_cols"]`.
    """
    mkey = market.lower()
    if mkey not in ("spy", "n225", "hsi"):
        raise ValueError(f"Unsupported market {market!r}; expected 'spy', 'n225', or 'hsi'")

    df, groups = compute_v2_features(raw_df)
    local_atr_cols = ["natr_pct_rank_252", "natr_14_60_ratio"]
    groups["local_atr"] = list(local_atr_cols)
    groups["optional_nan_cols"] = []

    if mkey == "spy":
        groups["country_macro"] = list(groups.get("credit", [])) + list(groups.get("vix_atr", []))
        return df, groups

    extra = {}
    country_cols: List[str] = []

    if mkey == "n225":
        if "usdjpy_lag1" not in df.columns or "jgb10y_lag1" not in df.columns:
            raise KeyError("Japan dataset missing required columns `usdjpy_lag1` / `jgb10y_lag1`")

        log_fx = np.log(df["usdjpy_lag1"].astype(float).clip(lower=40.0))
        jp_fx_shock_20 = _safe_rolling_shock_z(log_fx, diff_days=20, window=252, min_periods=126, std_floor=0.005)
        jp_fx_shock_5 = _safe_rolling_shock_z(log_fx, diff_days=5, window=252, min_periods=126, std_floor=0.003)
        jp_fx_z252 = _safe_rolling_zscore(log_fx, window=252, min_periods=126, std_floor=0.01)

        # Nikkei rising while Yen strengthens (usdjpy drops -> shock < 0) => fragile divergence!
        n225_z20 = df["ret_20d_norm"].astype(float).clip(-4.0, 4.0)
        extra["jp_usdjpy_shock_20d"] = jp_fx_shock_20
        extra["jp_usdjpy_shock_5d"] = jp_fx_shock_5
        extra["jp_usdjpy_z252"] = jp_fx_z252
        extra["jp_fx_equity_div_20d"] = (n225_z20 - jp_fx_shock_20).clip(-6.0, 6.0)

        jgb10 = df["jgb10y_lag1"].astype(float)
        if "jgb2y_lag1" in df.columns and df["jgb2y_lag1"].notna().sum() > 2000:
            jgb_short = df["jgb2y_lag1"].astype(float)
        else:
            jgb_short = df["jgb1y_lag1"].astype(float)

        # Safe std floor 0.03 prevents ZIRP-era flat-yield blow-ups
        extra["jp_jgb10y_shock_20d"] = _safe_rolling_shock_z(
            jgb10, diff_days=20, window=252, min_periods=126, std_floor=0.03
        )
        extra["jp_yc_slope"] = (jgb10 - jgb_short).clip(-2.0, 4.0)

        us_jp_10y = df["rate10y_lag1"].astype(float) - jgb10
        extra["jp_us_10y_spread_z252"] = _safe_rolling_zscore(
            us_jp_10y, window=252, min_periods=126, std_floor=0.05
        )
        extra["jp_us_10y_spread_shock_20d"] = _safe_rolling_shock_z(
            us_jp_10y, diff_days=20, window=252, min_periods=126, std_floor=0.05
        )

        jp_cols = [
            "jp_usdjpy_shock_20d",
            "jp_usdjpy_shock_5d",
            "jp_usdjpy_z252",
            "jp_fx_equity_div_20d",
            "jp_jgb10y_shock_20d",
            "jp_yc_slope",
            "jp_us_10y_spread_z252",
            "jp_us_10y_spread_shock_20d",
        ]
        country_cols = jp_cols + local_atr_cols

    elif mkey == "hsi":
        for req in ("usdcny_lag1", "usdhkd_lag1", "sse_close_lag1"):
            if req not in df.columns:
                raise KeyError(f"HK dataset missing required column `{req}`")

        # Safe peg-era std floors prevent pre-2005 fixed CNY peg (~8.277) from exploding!
        log_cny = np.log(df["usdcny_lag1"].astype(float).clip(lower=4.0))
        extra["hk_usdcny_shock_20d"] = _safe_rolling_shock_z(
            log_cny, diff_days=20, window=252, min_periods=126, std_floor=0.005
        )
        extra["hk_usdcny_z252"] = _safe_rolling_zscore(
            log_cny, window=252, min_periods=126, std_floor=0.01
        )

        hkd = df["usdhkd_lag1"].astype(float).clip(lower=7.6, upper=7.95)
        extra["hk_usdhkd_peg_pressure"] = ((hkd - 7.75) / 0.10).clip(-0.2, 1.2)
        extra["hk_usdhkd_shock_20d"] = _safe_rolling_shock_z(
            hkd, diff_days=20, window=252, min_periods=126, std_floor=0.003
        )

        # Shanghai Composite (strictly t-1 lagged close & ATR)
        log_sse = np.log(df["sse_close_lag1"].astype(float).clip(lower=50.0))
        sse_rv20 = log_sse.diff(1).rolling(20, min_periods=20).std().clip(lower=0.004)
        sse_ret20_norm = ((log_sse - log_sse.shift(20)) / (sse_rv20 * np.sqrt(20.0))).clip(-4.0, 4.0)
        extra["hk_sse_ret_20d_norm"] = sse_ret20_norm

        if "sse_natr14_lag1" in df.columns and "sse_natr60_lag1" in df.columns:
            sse_n14 = df["sse_natr14_lag1"].astype(float)
            sse_n60 = df["sse_natr60_lag1"].astype(float).clip(lower=1e-5)
            extra["hk_sse_vol_ratio"] = (sse_n14 / sse_n60).clip(0.3, 3.5)
        else:
            sse_rv60 = log_sse.diff(1).rolling(60, min_periods=30).std().clip(lower=0.004)
            extra["hk_sse_vol_ratio"] = (sse_rv20 / sse_rv60).clip(0.3, 3.5)

        hsi_z20 = df["ret_20d_norm"].astype(float).clip(-4.0, 4.0)
        extra["hk_hsi_sse_div_20d"] = (hsi_z20 - sse_ret20_norm).clip(-6.0, 6.0)

        hk_cols = [
            "hk_usdcny_shock_20d",
            "hk_usdcny_z252",
            "hk_usdhkd_peg_pressure",
            "hk_usdhkd_shock_20d",
            "hk_sse_ret_20d_norm",
            "hk_sse_vol_ratio",
            "hk_hsi_sse_div_20d",
        ]

        # Conditional HKMA Daily Interbank Liquidity features (if coverage starts <= 2001-01-01)
        dates_s = df["Date"].astype(str)
        opt_cols: List[str] = []
        if "hibor_1m_lag1" in df.columns:
            h_valid = df.loc[df["hibor_1m_lag1"].notna(), "Date"]
            if len(h_valid) > 2000 and str(h_valid.iloc[0]) <= "2001-01-01":
                hib = df["hibor_1m_lag1"].astype(float)
                r3m = df["rate3m_lag1"].astype(float)
                extra["hk_hibor_us_spread"] = (hib - r3m).clip(-5.0, 10.0)
                extra["hk_hibor_shock_20d"] = _safe_rolling_shock_z(
                    hib, diff_days=20, window=252, min_periods=126, std_floor=0.15
                )
                opt_cols.extend(["hk_hibor_us_spread", "hk_hibor_shock_20d"])

        if "hk_agg_bal_lag1" in df.columns:
            b_valid = df.loc[df["hk_agg_bal_lag1"].notna(), "Date"]
            if len(b_valid) > 2000 and str(b_valid.iloc[0]) <= "2001-01-01":
                log_bal = np.log(df["hk_agg_bal_lag1"].astype(float).clip(lower=100.0))
                extra["hk_agg_bal_chg_20d"] = (log_bal - log_bal.shift(20)).clip(-2.0, 2.0)
                opt_cols.append("hk_agg_bal_chg_20d")

        hk_cols.extend(opt_cols)
        groups["optional_nan_cols"] = opt_cols
        country_cols = hk_cols + local_atr_cols

    out = pd.concat([df, pd.DataFrame(extra, index=df.index)], axis=1)
    groups["country_macro"] = country_cols
    return out, groups

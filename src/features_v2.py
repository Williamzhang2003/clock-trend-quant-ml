"""
Phase 1 (60 -> 80) Orthogonal Feature Engineering:
Combines causal K-line Vibe structure features with cross-market institutional
secondary features across 4 orthogonal drawers:
  - 'vibe'      : 1-year log-scale Clock Angles, >6m Consolidation, MA Ribbon/Mouth, Deduction Prices
  - 'credit'    : Corporate Bond Credit Spread Z-score, 20d/5d Widening Shock, Credit-Equity Divergence
  - 'vix_atr'   : VIX/VRP Ratio (VRPR), VRP Z-score, VIX Spike Ratio, NATR(14) 252d Percentile Rank
  - 'rates_usd' : 10Y-3M Yield Curve Slope, Post-Inversion Steepening, 10Y/3M Rate Shocks, USD Shock

STRICTLY CAUSAL & POINT-IN-TIME:
Every feature at row t uses ONLY rows <= t (and macro/bond/FX inputs are already t-1 lagged).
"""
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from features import compute_features as compute_v1_features


def _rolling_zscore(s: pd.Series, window: int = 252, min_periods: int = 126) -> pd.Series:
    mu = s.rolling(window, min_periods=min_periods).mean()
    sd = s.rolling(window, min_periods=min_periods).std().clip(lower=1e-6)
    return ((s - mu) / sd).clip(-4.5, 4.5)


def _rolling_shock_z(s: pd.Series, diff_days: int = 20, window: int = 252, min_periods: int = 126) -> pd.Series:
    delta = s - s.shift(diff_days)
    sd = delta.rolling(window, min_periods=min_periods).std().clip(lower=1e-6)
    return (delta / sd).clip(-4.5, 4.5)


def compute_v2_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, List[str]]]:
    """
    Compute V1 Vibe features + Phase 1 secondary cross-market & ATR features.
    Returns:
      out_df: DataFrame with all columns
      feature_groups: Dict mapping drawer name -> list of feature column names
    """
    out, v1_cols = compute_v1_features(df)

    close = out["Close"].astype(float)
    high = out["High"].astype(float)
    low = out["Low"].astype(float)
    prev_close = close.shift(1)

    ext_feats = {}
    groups: Dict[str, List[str]] = {
        "vibe": list(v1_cols),
        "credit": [],
        "vix_atr": [],
        "rates_usd": [],
    }

    # --- 1. Internal True Range / ATR Structure & VIX Implied Volatility (vix_atr) ---
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()
    atr60 = tr.rolling(60, min_periods=60).mean()
    natr14 = atr14 / close
    natr60 = atr60 / close

    ext_feats["natr_pct_rank_252"] = natr14.rolling(252, min_periods=126).rank(pct=True)
    ext_feats["natr_14_60_ratio"] = (natr14 / natr60.clip(lower=1e-5)).clip(0.3, 3.5)
    groups["vix_atr"].extend(["natr_pct_rank_252", "natr_14_60_ratio"])

    if "vix_close" in out.columns:
        vix = out["vix_close"].astype(float)
        rv20_pct = (out["realized_vol_20_ann"].astype(float) * 100.0).clip(lower=3.5)

        # Volatility Risk Premium Ratio (VRPR < 1.0 signals realized cash panic exceeding implied vol)
        ext_feats["vrpr_ratio"] = (vix / rv20_pct).clip(0.35, 3.5)
        ext_feats["vrp_spread_z252"] = _rolling_zscore(vix - rv20_pct, 252, 126)
        ext_feats["vix_spike_ratio"] = (
            vix / vix.rolling(60, min_periods=30).mean().clip(lower=5.0)
        ).clip(0.4, 4.0)
        ext_feats["vix_pct_rank_252"] = vix.rolling(252, min_periods=126).rank(pct=True)
        ext_feats["vix_shock_5d"] = _rolling_shock_z(np.log(vix.clip(lower=5.0)), diff_days=5)
        groups["vix_atr"].extend(
            [
                "vrpr_ratio",
                "vrp_spread_z252",
                "vix_spike_ratio",
                "vix_pct_rank_252",
                "vix_shock_5d",
            ]
        )

    # --- 2. Corporate Bond Credit Spreads (credit: Smart Money Drawer) ---
    if "baa10y_lag1" in out.columns:
        baa = out["baa10y_lag1"].astype(float)
        aaa = out["aaa10y_lag1"].astype(float) if "aaa10y_lag1" in out.columns else baa * 0.5

        # 100% time-consistent 1993-2026 corporate credit spread features (Moody's BAA10Y & Baa-Aaa Default Quality)
        ext_feats["credit_spread_z252"] = _rolling_zscore(baa, 252, 126)
        credit_shock_20 = _rolling_shock_z(baa, diff_days=20, window=252, min_periods=126)
        ext_feats["credit_widening_shock_20d"] = credit_shock_20
        ext_feats["credit_widening_shock_5d"] = _rolling_shock_z(baa, diff_days=5, window=252, min_periods=126)

        # Credit-Equity Divergence (stocks up + credit spreads widening = bearish fake-breakout!)
        spy_z20 = out["ret_20d_norm"].astype(float).clip(-4.0, 4.0)
        ext_feats["credit_equity_divergence_20d"] = (spy_z20 + credit_shock_20).clip(-6.0, 6.0)

        log_c = np.log(close)
        vol_60 = log_c.diff(1).rolling(60, min_periods=60).std().clip(lower=1e-4)
        spy_z60 = ((log_c - log_c.shift(60)) / (vol_60 * np.sqrt(60))).clip(-4.0, 4.0)
        shock60_baa = _rolling_shock_z(baa, diff_days=60, window=252, min_periods=126)
        ext_feats["credit_equity_divergence_60d"] = (spy_z60 + shock60_baa).clip(-6.0, 6.0)

        # Default Risk Quality Spread: Moody's (Baa - Aaa) Z-score & 20d shock
        default_qual = (baa - aaa).clip(lower=0.05)
        ext_feats["credit_baa_aaa_z252"] = _rolling_zscore(default_qual, 252, 126)
        ext_feats["credit_baa_aaa_shock20"] = _rolling_shock_z(default_qual, diff_days=20, window=252, min_periods=126)

        groups["credit"].extend(
            [
                "credit_spread_z252",
                "credit_widening_shock_20d",
                "credit_widening_shock_5d",
                "credit_equity_divergence_20d",
                "credit_equity_divergence_60d",
                "credit_baa_aaa_z252",
                "credit_baa_aaa_shock20",
            ]
        )

    # --- 3. Treasury Yield Curve & USD Liquidity Shocks (rates_usd) ---
    if "rate10y_lag1" in out.columns and "rate3m_lag1" in out.columns:
        r10 = out["rate10y_lag1"].astype(float)
        r3m = out["rate3m_lag1"].astype(float)
        yc_slope = r10 - r3m

        ext_feats["yc_10y_3m_slope"] = yc_slope.clip(-3.5, 5.0)
        recent_inv_depth = (-yc_slope.rolling(189, min_periods=63).min()).clip(lower=0.0, upper=2.5)
        steepen_40d = (yc_slope - yc_slope.shift(40)).clip(lower=-0.5, upper=2.5)
        ext_feats["yc_steepening_from_inversion"] = recent_inv_depth * np.maximum(steepen_40d, 0.0)
        ext_feats["rate_10y_shock_20d"] = _rolling_shock_z(r10, diff_days=20, window=252, min_periods=126)
        groups["rates_usd"].extend(
            [
                "yc_10y_3m_slope",
                "yc_steepening_from_inversion",
                "rate_10y_shock_20d",
            ]
        )

    if "dxy_lag1" in out.columns:
        dxy = out["dxy_lag1"].astype(float).clip(lower=10.0)
        log_dxy = np.log(dxy)
        ext_feats["dxy_shock_20d"] = _rolling_shock_z(log_dxy, diff_days=20, window=252, min_periods=126)
        groups["rates_usd"].extend(["dxy_shock_20d"])

    ext_df = pd.DataFrame(ext_feats, index=out.index)
    out = pd.concat([out, ext_df], axis=1)
    return out, groups

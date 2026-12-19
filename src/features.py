"""
Causal, Scale-Invariant Feature Engineering translating the trader's Vibe:
1. 1-year (252d) log-scale coordinate normalization & clock angles (12:00 to 6:00)
   for Price and MA 20 / 60 / 120.
2. Five clock regimes:
   - Consolidation (2:30 - 3:30, [-15 deg, +15 deg]) & duration (>6 months = 126d)
   - Accelerating breakout up (12:00 - 1:00, > +60 deg) & down (5:00 - 6:00, < -60 deg)
   - Steady trend up (1:00 - 2:30, +15 to +60 deg) & down (3:30 - 5:00, -60 to -15 deg)
3. MA 20/60/120 ribbon compression, bullish/bearish mouth fan-out, MA60/120 parallelism,
   and post-breakout pullback / sideways-waiting dynamics.
4. Moving Average Deduction Prices (抵扣价: P[t-19], P[t-59], P[t-119] and upcoming
   5-day historical deduction window) + volatility-normalized safety cushions.

STRICTLY CAUSAL & STATIONARY:
Every feature at index t uses ONLY data at indices <= t, and all distances/spreads
are normalized by causal 1-year log range or realized volatility to prevent decade-era memorization.
"""
from typing import List, Tuple

import numpy as np
import pandas as pd


CHART_WINDOW = 252        # 1 trading year on X-axis
CHART_ASPECT = 1.6        # Standard 16:10 chart aspect ratio for visual clock angle


def _visual_clock_angle_deg(
    log_series: pd.Series, lookback: int, y_span_252: pd.Series
) -> pd.Series:
    """
    Compute visual angle in degrees [-90, +90] on a 1-year (252-bar) log-price chart.
    3:00 o'clock = 0 deg, 12:00 = +90 deg, 1:00 = +60 deg, 2:30 = +15 deg,
    3:30 = -15 deg, 5:00 = -60 deg, 6:00 = -90 deg.
    """
    dy = (log_series - log_series.shift(lookback)) / y_span_252
    dx = (lookback / CHART_WINDOW) * CHART_ASPECT
    return np.degrees(np.arctan2(dy, dx))


def classify_clock_regime(angle_deg: pd.Series) -> pd.Series:
    """
    Encode the 5 clock regimes as integers:
      +2 : 12:00 - 1:00  (> +60 deg)   Upward accelerating breakout
      +1 :  1:00 - 2:30  (+15..+60)    Upward steady trend
       0 :  2:30 - 3:30  (-15..+15)    Dense consolidation zone (密集成交区)
      -1 :  3:30 - 5:00  (-60..-15)    Downward steady trend
      -2 :  5:00 - 6:00  (< -60 deg)   Downward accelerating breakout
    """
    regime = pd.Series(np.nan, index=angle_deg.index, dtype=float)
    valid = angle_deg.notna()
    a = angle_deg[valid]
    r = np.zeros(len(a), dtype=float)
    r[a > 60.0] = 2.0
    r[(a > 15.0) & (a <= 60.0)] = 1.0
    r[(a >= -60.0) & (a < -15.0)] = -1.0
    r[a < -60.0] = -2.0
    regime.loc[valid] = r
    return regime


def compute_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """
    Given clean daily OHLCV dataframe sorted by Date, return a copy with all causal
    features and the list of model feature column names.
    """
    out = df.copy()
    close = out["Close"].astype(float)
    high = out["High"].astype(float)
    low = out["Low"].astype(float)
    volume = out["Volume"].astype(float)

    # 1. Core Moving Averages & Log Coordinates
    ma20 = close.rolling(20, min_periods=20).mean()
    ma60 = close.rolling(60, min_periods=60).mean()
    ma120 = close.rolling(120, min_periods=120).mean()

    out["MA20"] = ma20
    out["MA60"] = ma60
    out["MA120"] = ma120

    log_c = np.log(close)
    log_h = np.log(high)
    log_l = np.log(low)
    log_ma20 = np.log(ma20)
    log_ma60 = np.log(ma60)
    log_ma120 = np.log(ma120)

    # Causal 1-year (252d) log-price vertical span on chart
    y_max_252 = log_h.rolling(CHART_WINDOW, min_periods=CHART_WINDOW).max()
    y_min_252 = log_l.rolling(CHART_WINDOW, min_periods=CHART_WINDOW).min()
    y_span_252 = (y_max_252 - y_min_252).clip(lower=0.08)
    out["y_span_252"] = y_span_252

    # Realized 20d, 60d, 252d daily return volatility
    ret_1d = log_c.diff(1)
    vol_20 = ret_1d.rolling(20, min_periods=20).std().clip(lower=1e-4)
    vol_60 = ret_1d.rolling(60, min_periods=60).std().clip(lower=1e-4)
    vol_252 = ret_1d.rolling(252, min_periods=252).std().clip(lower=1e-4)
    out["realized_vol_20_ann"] = vol_20 * np.sqrt(252.0)

    feat = {}

    # 2. Clock Angles (1-year log chart visual degrees)
    feat["ang_p_10"] = _visual_clock_angle_deg(log_c, 10, y_span_252)
    feat["ang_p_20"] = _visual_clock_angle_deg(log_c, 20, y_span_252)
    feat["ang_ma20_5"] = _visual_clock_angle_deg(log_ma20, 5, y_span_252)
    feat["ang_ma20_10"] = _visual_clock_angle_deg(log_ma20, 10, y_span_252)
    feat["ang_ma60_10"] = _visual_clock_angle_deg(log_ma60, 10, y_span_252)
    feat["ang_ma60_20"] = _visual_clock_angle_deg(log_ma60, 20, y_span_252)
    feat["ang_ma120_20"] = _visual_clock_angle_deg(log_ma120, 20, y_span_252)

    composite_ang = (
        0.35 * feat["ang_p_20"]
        + 0.30 * feat["ang_ma20_10"]
        + 0.20 * feat["ang_ma60_20"]
        + 0.15 * feat["ang_ma120_20"]
    )
    feat["clock_angle_composite"] = composite_ang
    feat["clock_regime"] = classify_clock_regime(composite_ang)
    feat["ma20_clock_regime"] = classify_clock_regime(feat["ang_ma20_10"])
    feat["ma60_clock_regime"] = classify_clock_regime(feat["ang_ma60_20"])

    # Angular acceleration (turning from 3 o'clock consolidation into breakout)
    feat["ang_accel_p10"] = feat["ang_p_10"] - feat["ang_p_10"].shift(10)
    feat["ang_accel_ma20"] = feat["ang_ma20_5"] - feat["ang_ma20_5"].shift(10)

    # Volatility-adjusted trend t-statistics (stationary across low/high vol decades)
    feat["tstat_slope_ma20"] = (log_ma20 - log_ma20.shift(5)) / (vol_60 * np.sqrt(5))
    feat["tstat_slope_ma60"] = (log_ma60 - log_ma60.shift(10)) / (vol_60 * np.sqrt(10))
    feat["tstat_slope_ma120"] = (log_ma120 - log_ma120.shift(20)) / (vol_252 * np.sqrt(20))

    # 3. Consolidation Zone (2:30 - 3:30) & Duration (> 6 months = 126 trading days)
    in_consol_ma60 = (feat["ang_ma60_20"].abs() <= 15.0).astype(float)
    in_consol_comp = (composite_ang.abs() <= 15.0).astype(float)

    feat["consol_ratio_63d"] = in_consol_ma60.rolling(63, min_periods=63).mean()
    feat["consol_ratio_126d"] = in_consol_ma60.rolling(126, min_periods=126).mean()
    feat["consol_comp_126d"] = in_consol_comp.rolling(126, min_periods=126).mean()
    feat["consol_ratio_126d_lag10"] = feat["consol_ratio_126d"].shift(10)
    feat["consol_ratio_126d_lag20"] = feat["consol_ratio_126d"].shift(20)

    # 6-month (126d) box tightness relative to 1-year range & breakout position [0..1]
    box_min_126 = log_l.rolling(126, min_periods=126).min()
    box_max_126 = log_h.rolling(126, min_periods=126).max()
    box_range_126 = (box_max_126 - box_min_126).clip(lower=0.03)
    feat["box_tightness_ratio"] = box_range_126 / y_span_252
    feat["box_breakout_pos_126"] = (log_c - box_min_126) / box_range_126
    feat["pos_in_252d_range"] = (log_c - y_min_252) / y_span_252

    # 4. MA 20/60/120 Ribbon Compression, Bull/Bear Mouth Opening & MA60/120 Parallelism
    ma_max = pd.concat([log_ma20, log_ma60, log_ma120], axis=1).max(axis=1)
    ma_min = pd.concat([log_ma20, log_ma60, log_ma120], axis=1).min(axis=1)
    ma_spread = ma_max - ma_min

    feat["ma_ribbon_spread_norm"] = ma_spread / y_span_252
    feat["ma_ribbon_spread_lag10"] = ma_spread.shift(10) / y_span_252
    feat["mouth_spread_change_5d"] = (ma_spread - ma_spread.shift(5)) / y_span_252
    feat["mouth_fan_20_60"] = feat["ang_ma20_5"] - feat["ang_ma60_10"]
    feat["mouth_fan_60_120"] = feat["ang_ma60_10"] - feat["ang_ma120_20"]

    tightness_weight = np.exp(-(ma_spread.shift(5) / y_span_252) / 0.15)
    bull_fan = (
        (feat["ang_ma20_5"] > feat["ang_ma60_10"])
        & (feat["ang_ma60_10"] > feat["ang_ma120_20"])
        & (feat["ang_ma20_5"] > 10.0)
    ).astype(float)
    bear_fan = (
        (feat["ang_ma20_5"] < feat["ang_ma60_10"])
        & (feat["ang_ma60_10"] < feat["ang_ma120_20"])
        & (feat["ang_ma20_5"] < -10.0)
    ).astype(float)
    feat["mouth_open_signal"] = tightness_weight * (
        bull_fan * feat["ang_ma20_5"] + bear_fan * feat["ang_ma20_5"]
    ) / 45.0

    align_score = (
        np.sign(log_c - log_ma20)
        + np.sign(log_ma20 - log_ma60)
        + np.sign(log_ma60 - log_ma120)
    ) / 3.0
    feat["ma_alignment_score"] = align_score
    feat["gap_ma20_60"] = (log_ma20 - log_ma60) / y_span_252
    feat["gap_ma60_120"] = (log_ma60 - log_ma120) / y_span_252

    slope_diff_60_120 = (feat["ang_ma60_20"] - feat["ang_ma120_20"]).abs()
    mean_ang_60_120 = 0.5 * (feat["ang_ma60_20"] + feat["ang_ma120_20"])
    feat["ma60_120_parallel_trend"] = (
        mean_ang_60_120 / (1.0 + slope_diff_60_120 / 15.0)
    ) / 45.0

    # 5. Price vs MAs (Fake breakout reversal vs sideways waiting vs steady trend)
    feat["z_dist_p_ma20"] = (log_c - log_ma20) / (vol_20 * np.sqrt(20))
    feat["z_dist_p_ma60"] = (log_c - log_ma60) / (vol_60 * np.sqrt(60))
    feat["z_dist_p_ma120"] = (log_c - log_ma120) / (vol_252 * np.sqrt(120))
    feat["dist_ma20_change_5d"] = ((log_c - log_ma20) - (log_c - log_ma20).shift(5)) / (vol_20 * np.sqrt(5))
    feat["ret_5d_norm"] = (log_c - log_c.shift(5)) / (vol_20 * np.sqrt(5))
    feat["ret_20d_norm"] = (log_c - log_c.shift(20)) / (vol_20 * np.sqrt(20))

    # 6. Deduction Prices (抵扣价 / 扣抵值) — 100% Causal Historical Prices!
    deduct_20 = close.shift(19)
    deduct_60 = close.shift(59)
    deduct_120 = close.shift(119)

    out["Deduct20"] = deduct_20
    out["Deduct60"] = deduct_60
    out["Deduct120"] = deduct_120

    deduct_20_next5 = close.shift(15).rolling(5, min_periods=5).mean()
    deduct_60_next5 = close.shift(55).rolling(5, min_periods=5).mean()
    deduct_120_next5 = close.shift(115).rolling(5, min_periods=5).mean()

    # Volatility-normalized cushion above/below Deduction Prices
    feat["z_dist_deduct20"] = np.log(close / deduct_20) / (vol_20 * np.sqrt(20))
    feat["z_dist_deduct60"] = np.log(close / deduct_60) / (vol_60 * np.sqrt(60))
    feat["z_dist_deduct120"] = np.log(close / deduct_120) / (vol_252 * np.sqrt(120))

    feat["z_dist_deduct20_next5"] = np.log(close / deduct_20_next5) / (vol_20 * np.sqrt(20))
    feat["z_dist_deduct60_next5"] = np.log(close / deduct_60_next5) / (vol_60 * np.sqrt(60))
    feat["z_dist_deduct120_next5"] = np.log(close / deduct_120_next5) / (vol_252 * np.sqrt(120))

    # Exact Rule-of-Thumb Encodings:
    # Rule 2: Pullback below MA_N while holding ABOVE its Deduction Price
    pullback_bull_20 = ((close < ma20) & (close > deduct_20)).astype(float)
    pullback_bull_60 = ((close < ma60) & (close > deduct_60)).astype(float)
    pullback_bull_120 = ((close < ma120) & (close > deduct_120)).astype(float)
    feat["rule2_bull_pullback"] = (
        pullback_bull_20 + 1.5 * pullback_bull_60 + 2.0 * pullback_bull_120
    ) * (feat["ang_ma60_20"] > 0.0).astype(float)

    pullback_bear_20 = ((close > ma20) & (close < deduct_20)).astype(float)
    pullback_bear_60 = ((close > ma60) & (close < deduct_60)).astype(float)
    pullback_bear_120 = ((close > ma120) & (close < deduct_120)).astype(float)
    feat["rule2_bear_pullback"] = (
        pullback_bear_20 + 1.5 * pullback_bear_60 + 2.0 * pullback_bear_120
    ) * (feat["ang_ma60_20"] < 0.0).astype(float)

    # Rule 3: Break below BOTH MA_N and its Deduction Price (composite breakdown score)
    bd_20 = ((close < ma20) & (close < deduct_20)).astype(float)
    bd_60 = ((close < ma60) & (close < deduct_60)).astype(float)
    bd_120 = ((close < ma120) & (close < deduct_120)).astype(float)
    feat["rule3_breakdown_score"] = (bd_20 + bd_60 + bd_120) / 3.0

    bu_20 = ((close > ma20) & (close > deduct_20)).astype(float)
    bu_60 = ((close > ma60) & (close > deduct_60)).astype(float)
    bu_120 = ((close > ma120) & (close > deduct_120)).astype(float)
    feat["rule3_breakup_score"] = (bu_20 + bu_60 + bu_120) / 3.0

    # Stationary Volatility & Volume ratios
    vol_ma20 = volume.rolling(20, min_periods=20).mean()
    vol_ma120 = volume.rolling(120, min_periods=120).mean()
    feat["rel_volume_20_120"] = np.log((vol_ma20 + 1.0) / (vol_ma120 + 1.0))
    feat["vol_ratio_20_60"] = vol_20 / vol_60
    feat["vol_regime_20_252"] = vol_20 / vol_252

    feat_df = pd.DataFrame(feat, index=out.index)
    feature_cols = list(feat_df.columns)
    out = pd.concat([out, feat_df], axis=1)
    return out, feature_cols

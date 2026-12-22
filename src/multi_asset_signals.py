"""
Part 2 Stage 1 (40 -> 65 pts): Pure-Math Continuous Multi-Horizon Signal Engine
(`src/multi_asset_signals.py`) — ZERO Machine Learning, ZERO Asset-Specific Tuning,
ZERO Look-Ahead Bias.

Translates the trader's core Clock-Trend intuition into smooth continuous forecasts
f_{i,t} in [-1, +1] using exact random-walk analytical standardizations and fixed
cross-asset prior constants:
  1. Trend Slope (s_slope):        Normalized log-MA slopes across fast/mid/slow legs.
  2. Bull/Bear Mouth (s_mouth):    Normalized log-MA spread fan (fast-mid, mid-slow).
  3. Deduction Cushion (s_deduct): Continuous distance vs P[t-(N-1)] deduction prices.
  4. Coiling Booster (b_coil):     Mild breakout boost (up to +25%) when prior dense
                                   ribbon consolidation expands into an active mouth.

Multi-Horizon Prior Ensemble (fixed, zero grid search):
  - Short  : MA (10, 30, 60)   weight 0.25
  - Medium : MA (20, 60, 120)  weight 0.50
  - Slow   : MA (40, 120, 240) weight 0.25
  - Fixed Forecast Diversification Multiplier (FDM) = 1.15, clipped to [-1, +1].
"""
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

HORIZON_SHORT: Tuple[int, int, int] = (10, 30, 60)
HORIZON_MED: Tuple[int, int, int] = (20, 60, 120)
HORIZON_SLOW: Tuple[int, int, int] = (40, 120, 240)
HORIZON_WEIGHTS: Tuple[float, float, float] = (0.25, 0.50, 0.25)
FDM_PRIOR: float = 1.15
TANH_SCALE: float = 1.5


def _rw_std_ma_change(sigma_d: pd.Series, n: int, lag: int) -> pd.Series:
    """Exact std of log-SMA(n)_t - log-SMA(n)_{t-lag} under i.i.d. daily vol sigma_d."""
    lag_eff = min(lag, n)
    factor = np.sqrt((lag_eff ** 2 * (3.0 * n - lag_eff)) / (3.0 * (n ** 2)))
    return (sigma_d * factor).clip(lower=1e-6)


def _rw_std_ma_diff(sigma_d: pd.Series, a: int, b: int) -> pd.Series:
    """Exact asymptotic std of log-SMA(a)_t - log-SMA(b)_t (a < b) under i.i.d. vol sigma_d."""
    factor = (float(b) - float(a)) / np.sqrt(3.0 * float(b))
    return (sigma_d * factor).clip(lower=1e-6)


def compute_single_horizon_continuous_signal(
    close: pd.Series,
    n_fast: int = 20,
    n_mid: int = 60,
    n_slow: int = 120,
    tanh_scale: float = TANH_SCALE,
) -> pd.Series:
    """
    Strictly causal single-horizon continuous clock-trend signal in [-1.0, +1.0].
    All scaling constants are universal analytical priors (zero per-asset fitting).
    """
    c = close.astype(float)
    log_c = np.log(c)

    # Smooth causal daily log-return volatility
    sigma_d = log_c.diff(1).ewm(span=60, min_periods=20).std().clip(lower=1e-4)

    # Simple moving averages
    ma_f = c.rolling(n_fast, min_periods=n_fast).mean()
    ma_m = c.rolling(n_mid, min_periods=n_mid).mean()
    ma_s = c.rolling(n_slow, min_periods=n_slow).mean()

    log_ma_f = np.log(ma_f)
    log_ma_m = np.log(ma_m)
    log_ma_s = np.log(ma_s)

    # Component 1: Trend Slope (normalized log-MA slopes)
    l_f = max(5, n_fast // 2)
    l_m = max(10, n_mid // 3)
    l_s = max(15, n_slow // 4)

    z_sf = (log_ma_f - log_ma_f.shift(l_f)) / _rw_std_ma_change(sigma_d, n_fast, l_f)
    z_sm = (log_ma_m - log_ma_m.shift(l_m)) / _rw_std_ma_change(sigma_d, n_mid, l_m)
    z_ss = (log_ma_s - log_ma_s.shift(l_s)) / _rw_std_ma_change(sigma_d, n_slow, l_s)
    s_slope = np.tanh((0.25 * z_sf + 0.45 * z_sm + 0.30 * z_ss) / tanh_scale)

    # Component 2: Bull/Bear Mouth Opening (fast-mid & mid-slow log-MA spread)
    z_fm = (log_ma_f - log_ma_m) / _rw_std_ma_diff(sigma_d, n_fast, n_mid)
    z_ms = (log_ma_m - log_ma_s) / _rw_std_ma_diff(sigma_d, n_mid, n_slow)
    s_mouth = np.tanh((0.55 * z_fm + 0.45 * z_ms) / tanh_scale)

    # Component 3: Continuous Deduction Price Cushion (close vs P[t-(N-1)])
    z_df = (log_c - log_c.shift(n_fast - 1)) / (sigma_d * np.sqrt(float(n_fast - 1)))
    z_dm = (log_c - log_c.shift(n_mid - 1)) / (sigma_d * np.sqrt(float(n_mid - 1)))
    z_ds = (log_c - log_c.shift(n_slow - 1)) / (sigma_d * np.sqrt(float(n_slow - 1)))
    s_deduct = np.tanh((0.25 * z_df + 0.45 * z_dm + 0.30 * z_ds) / tanh_scale)

    base_f = 0.35 * s_slope + 0.40 * s_mouth + 0.25 * s_deduct

    # Component 4: Dense Consolidation Coiling Booster
    ma_stack = pd.concat([log_ma_f, log_ma_m, log_ma_s], axis=1)
    ribbon_w = (ma_stack.max(axis=1) - ma_stack.min(axis=1)) / (sigma_d * np.sqrt(float(n_slow)))
    lag_k = max(5, n_fast // 2)
    prior_w = ribbon_w.rolling(n_mid, min_periods=n_mid).mean().shift(lag_k)
    pct_w = prior_w.rolling(504, min_periods=126).rank(pct=True)

    coil_score = np.clip((0.50 - pct_w) * 2.0, 0.0, 1.0).fillna(0.0)
    fan_expand = np.clip((s_mouth.abs() - s_mouth.abs().shift(lag_k)) * 2.0, 0.0, 1.0).fillna(0.0)
    boost = 1.0 + 0.25 * coil_score * fan_expand

    # Preserve NaN during warm-up period where base_f is NaN
    f_h = (base_f * boost).clip(lower=-1.0, upper=1.0)
    return f_h


def compute_multi_horizon_continuous_signal(
    close: pd.Series,
    horizons: Sequence[Tuple[int, int, int]] = (HORIZON_SHORT, HORIZON_MED, HORIZON_SLOW),
    weights: Sequence[float] = HORIZON_WEIGHTS,
    fdm: float = FDM_PRIOR,
) -> pd.Series:
    """
    Fixed-weight causal ensemble of Short (10/30/60), Medium (20/60/120),
    and Slow (40/120/240) continuous clock-trend signals.
    """
    parts = [
        compute_single_horizon_continuous_signal(close, nf, nm, ns)
        for (nf, nm, ns) in horizons
    ]
    w_sum = float(sum(weights))
    acc = None
    for w, p in zip(weights, parts):
        term = (w / w_sum) * p
        acc = term if acc is None else (acc + term)
    return (fdm * acc).clip(lower=-1.0, upper=1.0)


def apply_causal_ema(sig: pd.Series, span: int) -> pd.Series:
    """Causal EMA smoother preserving leading NaNs before the first valid observation."""
    if span <= 1:
        return sig.copy()
    return sig.ewm(span=span, adjust=False).mean()


def apply_signal_hysteresis(
    sig: pd.Series,
    enter_th: float = 0.15,
    exit_th: float = 0.08,
    step_deadband: float = 0.08,
) -> pd.Series:
    """
    Stateful causal hysteresis & step-deadband filter on continuous signal f in [-1, +1]:
      - When flat (curr == 0): remain flat until |f| >= enter_th.
      - When active (curr != 0):
          * Exit to 0.0 if same-side |f| <= exit_th (or opposite-side |f| < enter_th and <= exit_th).
          * Flip immediately if opposite-side |f| >= enter_th.
          * If opposite-side with |f| < enter_th (and > exit_th): exit to 0.0 (avoid whipsaw flip).
          * If same-side above exit_th: update curr = f only when |f - curr| >= step_deadband.
    """
    vals = sig.values.astype(float)
    n = len(vals)
    out = np.full(n, np.nan, dtype=float)
    curr = 0.0

    for t in range(n):
        f = vals[t]
        if np.isnan(f):
            out[t] = np.nan
            curr = 0.0
            continue

        af = abs(f)
        if curr == 0.0:
            if af >= enter_th:
                curr = f
        else:
            if np.sign(f) == np.sign(curr):
                if af <= exit_th:
                    curr = 0.0
                elif abs(f - curr) >= step_deadband:
                    curr = f
            else:
                # Signal crossed zero
                if af >= enter_th:
                    curr = f
                else:
                    curr = 0.0

        out[t] = curr

    return pd.Series(out, index=sig.index, name=sig.name)


def compute_stage1_signal_variants(
    panel: pd.DataFrame, assets: List[str]
) -> Dict[str, pd.DataFrame]:
    """
    Compute all 5 pure-math continuous Stage 1 signal variants uniformly across `assets`:
      - S1_Cont_SingleH        : Single horizon MA (20/60/120), raw
      - S2_Cont_MultiH_Raw     : Multi-horizon (10/30/60, 20/60/120, 40/120/240), raw
      - S3_Cont_MultiH_EMA5    : Multi-horizon + causal EMA(span=5)
      - S4_Cont_MultiH_EMA10   : Multi-horizon + causal EMA(span=10)
      - S5_Cont_MultiH_EMA5_Hyst : Multi-horizon + causal EMA(span=5) + hysteresis
    """
    variant_names = [
        "S1_Cont_SingleH",
        "S2_Cont_MultiH_Raw",
        "S3_Cont_MultiH_EMA5",
        "S4_Cont_MultiH_EMA10",
        "S5_Cont_MultiH_EMA5_Hyst",
    ]
    store: Dict[str, Dict[str, np.ndarray]] = {v: {} for v in variant_names}

    for a in assets:
        close = panel[f"{a}_Close"].astype(float)
        s_single = compute_single_horizon_continuous_signal(close, *HORIZON_MED)
        s_multi = compute_multi_horizon_continuous_signal(close)
        s_ema5 = apply_causal_ema(s_multi, span=5)
        s_ema10 = apply_causal_ema(s_multi, span=10)
        s_hyst = apply_signal_hysteresis(s_ema5, enter_th=0.15, exit_th=0.08, step_deadband=0.08)

        store["S1_Cont_SingleH"][a] = s_single.values
        store["S2_Cont_MultiH_Raw"][a] = s_multi.values
        store["S3_Cont_MultiH_EMA5"][a] = s_ema5.values
        store["S4_Cont_MultiH_EMA10"][a] = s_ema10.values
        store["S5_Cont_MultiH_EMA5_Hyst"][a] = s_hyst.values

    return {
        v: pd.DataFrame(store[v], index=panel.index, columns=assets)
        for v in variant_names
    }

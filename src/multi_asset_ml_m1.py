"""
Part 2 (60 -> 80 pts, Step 1): Cross-Asset Pooled Odd-Symmetric ML Trend Engine (Model 1)
(`src/multi_asset_ml_m1.py`)

Strictly enforces:
  1. Zero Holdout Leakage: callers truncate ALL CSVs to `Date <= end_date` before entry.
  2. Cross-Asset Pooling: NO asset_id one-hot encoding, equal per-asset daily weights
     (with optional Financial-vs-Commodity balanced weight support for Scenario E).
  3. Exact Antithetic Odd-Function Symmetry:
       - Training augmentation: [ (+X_dir, X_ctx, +y), (-X_dir, X_ctx, -y) ]
       - Exact odd inference  : 0.5 * [ f(+X_dir, X_ctx) - f(-X_dir, X_ctx) ]
       - Verified hard unit test: |y_hat(0, X_ctx)| < 1e-15 & y_hat(-X_dir, X_ctx) == -y_hat(+X_dir, X_ctx)
  4. Four-Layer Progressive Feature Drawers (D1 -> D2 -> D3 -> D4):
       - D1 (9 X_dir)         : Clock slopes, mouth spreads, deduction distance, breakouts, raw overext
       - D2 (6 X_ctx)         : Prior coiling, dispersion, efficiency, vol ratio/pct, VR autocorr
       - D3 (3 X_ctx)         : Per-year strictly causal 3-state LocalTrendWeatherHMM forward probs
       - D4 (4 X_ctx + 3 X_dir): Credit spread z, VIX/VRPR z, peer agree, stock-bond corr,
                                 and causal macro-beta projections (Credit, Dollar, Cu/Au)
  5. Date-Grouped 4-Fold Purged Expanding Inner-CV (purge_gap = H + 5) with cost-aware scoring.
  6. Deterministic LightGBM (`deterministic=True, force_col_wise=True, n_jobs=1, random_state=42`).
"""
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from multi_asset_alpha_v2 import (
    build_excess_return_price_index,
    compute_breakout_multih_signal,
    compute_phaseA_trend_variants,
)
from multi_asset_engine import ASSET_CLASS, GOLDEN10_ASSETS
from multi_asset_meta import LocalTrendWeatherHMM
from multi_asset_signals import (
    HORIZON_MED,
    HORIZON_SHORT,
    HORIZON_SLOW,
    _rw_std_ma_change,
    _rw_std_ma_diff,
    apply_causal_ema,
)

warnings.filterwarnings("ignore", message="X does not have valid feature names")

HORIZONS: Tuple[int, int, int] = (10, 20, 60)
HORIZON_WEIGHTS: Dict[int, float] = {10: 0.25, 20: 0.50, 60: 0.25}
RIDGE_ALPHAS: Tuple[float, ...] = (50.0, 300.0, 1500.0, 8000.0, 30000.0)
LGBM_TREES_GRID: Tuple[int, ...] = (35, 70, 120)
ETA_GRID: Tuple[float, ...] = (0.0, 0.25, 0.50, 0.75, 1.0)
SEED = 42

# Exact feature drawer definitions
D1_DIR_COLS = [
    "clk_slope_short",
    "clk_slope_med",
    "clk_slope_slow",
    "clk_mouth_med",
    "clk_mouth_slow",
    "clk_deduct_med",
    "brk_60",
    "brk_252",
    "overext_ma20_z",
]
D2_CTX_COLS = [
    "consol_tightness_prior",
    "horizon_dispersion",
    "efficiency_20",
    "vol_ratio_20_120",
    "vol_pct_252",
    "vr_autocorr_252",
]
D3_CTX_COLS = [
    "hmm_p_smooth",
    "hmm_p_whipsaw",
    "hmm_whipsaw_delta_5d",
]
D4_CTX_COLS = [
    "credit_spread_z252",
    "vix_vrpr_z252",
    "same_class_agree",
    "stock_bond_corr_60",
]
D4_DIR_COLS = [
    "proj_credit",
    "proj_dollar",
    "proj_cuau",
]
D4_EXT_DIR_COLS = [
    "proj_ust_curve",
    "proj_usdcny",
]

ALL_BASE_DIR_COLS = D1_DIR_COLS + D4_DIR_COLS
ALL_BASE_CTX_COLS = D2_CTX_COLS + D3_CTX_COLS + D4_CTX_COLS

DRAWER_SPECS: Dict[str, Tuple[List[str], List[str]]] = {
    "D1": (list(D1_DIR_COLS), []),
    "D12": (list(D1_DIR_COLS), list(D2_CTX_COLS)),
    "D123": (list(D1_DIR_COLS), list(D2_CTX_COLS) + list(D3_CTX_COLS)),
    "D1234": (
        list(D1_DIR_COLS) + list(D4_DIR_COLS),
        list(D2_CTX_COLS) + list(D3_CTX_COLS) + list(D4_CTX_COLS),
    ),
}

FINANCIAL_ASSETS = {"SPY", "HSI", "UST10Y", "USDJPY"}
COMMODITY_ASSETS = {"GC1", "CO1", "HG1", "S1", "LC1", "SB1"}


def load_and_align_macro(
    panel: pd.DataFrame,
    macro_csv_path: Path,
    end_date: str,
    include_extended_macro: bool = False,
    global28_csv_path: Optional[Path] = None,
    hsi_macro_csv_path: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Load local macro CSV(s), immediately physically drop rows > end_date,
    and align strictly causally to `panel['Date']`.

    Zero same-day leakage guarantee:
      - `baa10y_lag1`, `aaa10y_lag1`, `dxy_lag1`, `rate10y_lag1`, `usdcny_lag1` are
        already lagged in source CSVs -> `merge_asof(..., allow_exact_matches=True)`.
      - `vix_close` is contemporaneous US close -> MUST merge with
        `allow_exact_matches=False` (strict Date_macro < Date_panel -> `vix_lag1`).
      - `UST2Y_yield_pct` (from global28) is shifted by 1 day -> `ust2y_lag1`.
    """
    p_dates = pd.DataFrame({"Date_dt": pd.to_datetime(panel["Date"])})
    p_dates = p_dates.sort_values("Date_dt").reset_index(drop=True)
    max_dt = pd.to_datetime(min(str(end_date), str(panel["Date"].max())))

    sm = pd.read_csv(macro_csv_path)
    sm = sm[sm["Date"] <= max_dt.strftime("%Y-%m-%d")].copy()
    sm["Date_dt"] = pd.to_datetime(sm["Date"])
    sm = sm.sort_values("Date_dt").reset_index(drop=True)

    # Pre-lagged columns
    lagged_cols = ["Date_dt", "baa10y_lag1", "aaa10y_lag1", "dxy_lag1", "rate10y_lag1"]
    out = pd.merge_asof(
        p_dates,
        sm[lagged_cols],
        on="Date_dt",
        direction="backward",
        allow_exact_matches=True,
    )

    # Contemporaneous VIX: strict t-1 merge
    vix_src = sm[["Date_dt", "vix_close"]].rename(columns={"vix_close": "vix_lag1"})
    out = pd.merge_asof(
        out,
        vix_src,
        on="Date_dt",
        direction="backward",
        allow_exact_matches=False,
    )

    # Hard assertion: verify no contemporaneous VIX leakage
    sm_vix_map = sm.set_index("Date_dt")["vix_close"]
    for check_pos in [10, 500, min(2000, len(out) - 1)]:
        dt_t = out.loc[check_pos, "Date_dt"]
        dt_prev = out.loc[check_pos - 1, "Date_dt"]
        if dt_prev in sm_vix_map.index:
            assert np.isclose(
                float(out.loc[check_pos, "vix_lag1"]),
                float(sm_vix_map.loc[dt_prev]),
                rtol=0.0,
                atol=1e-12,
            ), f"VIX lag check failed at {dt_t}"

    # Optional extended macro (for Scenario A contingency ONLY)
    if include_extended_macro:
        if global28_csv_path is not None and global28_csv_path.exists():
            g28 = pd.read_csv(global28_csv_path, usecols=["Date", "UST2Y_yield_pct", "UST10Y_yield_pct"])
            g28 = g28[g28["Date"] <= max_dt.strftime("%Y-%m-%d")].copy()
            g28["Date_dt"] = pd.to_datetime(g28["Date"])
            g28 = g28.sort_values("Date_dt").reset_index(drop=True)
            g28["ust_curve_10_2"] = g28["UST10Y_yield_pct"].astype(float) - g28["UST2Y_yield_pct"].astype(float)
            out = pd.merge_asof(
                out,
                g28[["Date_dt", "ust_curve_10_2"]].rename(columns={"ust_curve_10_2": "ust_curve_10_2_lag1"}),
                on="Date_dt",
                direction="backward",
                allow_exact_matches=False,
            )
        if hsi_macro_csv_path is not None and hsi_macro_csv_path.exists():
            hm = pd.read_csv(hsi_macro_csv_path, usecols=["Date", "usdcny_lag1"])
            hm = hm[hm["Date"] <= max_dt.strftime("%Y-%m-%d")].copy()
            hm["Date_dt"] = pd.to_datetime(hm["Date"])
            hm = hm.sort_values("Date_dt").reset_index(drop=True)
            out = pd.merge_asof(
                out,
                hm[["Date_dt", "usdcny_lag1"]],
                on="Date_dt",
                direction="backward",
                allow_exact_matches=True,
            )

    # Verify exact row alignment to panel['Date']
    assert len(out) == len(panel)
    assert (out["Date_dt"].values == pd.to_datetime(panel["Date"]).values).all()
    out["Date"] = panel["Date"].values
    return out


def _rolling_zscore_causal(s: pd.Series, window: int = 252, min_periods: int = 60, clip_v: float = 3.5) -> pd.Series:
    mu = s.rolling(window, min_periods=min_periods).mean()
    sd = s.rolling(window, min_periods=min_periods).std().clip(lower=1e-6)
    return ((s - mu) / sd).clip(lower=-clip_v, upper=clip_v)


def _compute_clock_components(er_close: pd.Series, n_fast: int, n_mid: int, n_slow: int) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Exact random-walk-normalized slope, mouth opening, and deduction distance (reusing Stage 1 formulas)."""
    c = er_close.astype(float).clip(lower=1e-8)
    log_c = np.log(c)
    sigma_d = log_c.diff(1).ewm(span=60, min_periods=20).std().clip(lower=1e-4)

    log_ma_f = np.log(c.rolling(n_fast, min_periods=n_fast).mean())
    log_ma_m = np.log(c.rolling(n_mid, min_periods=n_mid).mean())
    log_ma_s = np.log(c.rolling(n_slow, min_periods=n_slow).mean())

    l_f = max(5, n_fast // 2)
    l_m = max(10, n_mid // 3)
    l_s = max(15, n_slow // 4)

    z_sf = (log_ma_f - log_ma_f.shift(l_f)) / _rw_std_ma_change(sigma_d, n_fast, l_f)
    z_sm = (log_ma_m - log_ma_m.shift(l_m)) / _rw_std_ma_change(sigma_d, n_mid, l_m)
    z_ss = (log_ma_s - log_ma_s.shift(l_s)) / _rw_std_ma_change(sigma_d, n_slow, l_s)
    slope = np.tanh((0.25 * z_sf + 0.45 * z_sm + 0.30 * z_ss) / 1.5)

    z_fm = (log_ma_f - log_ma_m) / _rw_std_ma_diff(sigma_d, n_fast, n_mid)
    z_ms = (log_ma_m - log_ma_s) / _rw_std_ma_diff(sigma_d, n_mid, n_slow)
    mouth = np.tanh((0.55 * z_fm + 0.45 * z_ms) / 1.5)

    z_df = (log_c - log_c.shift(n_fast - 1)) / (sigma_d * np.sqrt(float(n_fast - 1)))
    z_dm = (log_c - log_c.shift(n_mid - 1)) / (sigma_d * np.sqrt(float(n_mid - 1)))
    z_ds = (log_c - log_c.shift(n_slow - 1)) / (sigma_d * np.sqrt(float(n_slow - 1)))
    deduct = np.tanh((0.25 * z_df + 0.45 * z_dm + 0.30 * z_ds) / 1.5)
    return slope, mouth, deduct


def _compute_donchian_pos(log_er: pd.Series, sigma_d: pd.Series, L: int) -> pd.Series:
    rmax = log_er.rolling(L, min_periods=L).max()
    rmin = log_er.rolling(L, min_periods=L).min()
    mid = 0.5 * (rmax + rmin)
    width = (rmax - rmin).clip(lower=0.5 * sigma_d * np.sqrt(float(L)))
    pos_l = (2.0 * (log_er - mid) / width).clip(lower=-1.0, upper=1.0)
    return apply_causal_ema(pos_l, span=max(3, L // 12))


def compute_ml_labels(
    excess_ret_df: pd.DataFrame,
    assets: List[str] = GOLDEN10_ASSETS,
    horizons: Sequence[int] = HORIZONS,
) -> Dict[int, np.ndarray]:
    """
    Strictly causal denominator sigma_d[t] for forward H-day risk-normalized log excess returns:
      y_H[t, i] = clip((log_er[t+H, i] - log_er[t, i]) / (sigma_d[t, i] * sqrt(H)), -3.0, +3.0)
    """
    er_df = build_excess_return_price_index(excess_ret_df, assets=assets)
    T = len(er_df)
    N = len(assets)
    labels: Dict[int, np.ndarray] = {H: np.full((T, N), np.nan, dtype=float) for H in horizons}
    for i, a in enumerate(assets):
        log_er = np.log(er_df[a].astype(float).clip(lower=1e-8))
        sigma_d = log_er.diff(1).ewm(span=60, min_periods=20).std().clip(lower=1e-4)
        for H in horizons:
            fwd = (log_er.shift(-H) - log_er) / (sigma_d * np.sqrt(float(H)))
            labels[H][:, i] = fwd.clip(lower=-3.0, upper=3.0).values
    return labels


def build_ml_m1_feature_tensors(
    panel: pd.DataFrame,
    excess_ret_df: pd.DataFrame,
    macro_df: pd.DataFrame,
    corr_arr: np.ndarray,
    assets: List[str] = GOLDEN10_ASSETS,
    macro_corr_mode: str = "roll252",
    include_extended_macro: bool = False,
) -> dict:
    """
    Build all strictly causal D1 + D2 + D4 feature tensors, HMM raw obs tensor,
    forward labels, and prior A5 signal anchor.

    D3 (causal 3-state HMM probabilities) is fitted per expanding year inside
    `precompute_yearly_hmm_features(...)` to guarantee zero future parameter leakage.
    """
    T = len(panel)
    N = len(assets)
    er_df = build_excess_return_price_index(excess_ret_df, assets=assets)
    a5_df = compute_phaseA_trend_variants(panel, excess_ret_df, assets=assets)["A5_Core_MultiStyle"]
    a5_vals = np.nan_to_num(a5_df[assets].values.astype(float), nan=0.0)

    # Allocate base dicts mapping col_name -> (T, N) float64 array
    dir_feats: Dict[str, np.ndarray] = {c: np.full((T, N), np.nan, dtype=float) for c in D1_DIR_COLS + D4_DIR_COLS}
    ctx_feats: Dict[str, np.ndarray] = {c: np.full((T, N), np.nan, dtype=float) for c in D2_CTX_COLS + D4_CTX_COLS}
    if include_extended_macro:
        for c in D4_EXT_DIR_COLS:
            dir_feats[c] = np.full((T, N), np.nan, dtype=float)

    hmm_obs_arr = np.full((T, N, 3), np.nan, dtype=float)
    vol_causal_arr = np.full((T, N), np.nan, dtype=float)
    log_er_5d_dict: Dict[str, pd.Series] = {}

    for i, a in enumerate(assets):
        erc = er_df[a].astype(float)
        log_er = np.log(erc.clip(lower=1e-8))
        r1 = log_er.diff(1)
        sigma_d = r1.ewm(span=60, min_periods=20).std().clip(lower=1e-4)
        vol_causal_arr[:, i] = (sigma_d * np.sqrt(252.0)).values
        log_er_5d_dict[a] = log_er.diff(5)

        # D1: Clock slopes, mouth openings, deduction cushion, breakouts, raw overext
        sl_s, _, _ = _compute_clock_components(erc, *HORIZON_SHORT)
        sl_m, mo_m, de_m = _compute_clock_components(erc, *HORIZON_MED)
        sl_l, mo_l, _ = _compute_clock_components(erc, *HORIZON_SLOW)
        b60 = _compute_donchian_pos(log_er, sigma_d, 60)
        b252 = _compute_donchian_pos(log_er, sigma_d, 252)
        ema20 = log_er.ewm(span=20, min_periods=20, adjust=False).mean()
        overext = ((log_er - ema20) / (sigma_d * np.sqrt(10.0))).clip(-3.5, 3.5)

        dir_feats["clk_slope_short"][:, i] = sl_s.values
        dir_feats["clk_slope_med"][:, i] = sl_m.values
        dir_feats["clk_slope_slow"][:, i] = sl_l.values
        dir_feats["clk_mouth_med"][:, i] = mo_m.values
        dir_feats["clk_mouth_slow"][:, i] = mo_l.values
        dir_feats["clk_deduct_med"][:, i] = de_m.values
        dir_feats["brk_60"][:, i] = b60.values
        dir_feats["brk_252"][:, i] = b252.values
        dir_feats["overext_ma20_z"][:, i] = overext.values

        # D2: Consolidation tightness, dispersion, efficiency, vol dynamics, VR autocorr
        log_ma20 = np.log(erc.rolling(20, min_periods=20).mean())
        log_ma60 = np.log(erc.rolling(60, min_periods=60).mean())
        log_ma120 = np.log(erc.rolling(120, min_periods=120).mean())
        ma_stack = pd.concat([log_ma20, log_ma60, log_ma120], axis=1)
        rib = (ma_stack.max(axis=1) - ma_stack.min(axis=1)) / (sigma_d * np.sqrt(120.0))
        prior_w = rib.rolling(60, min_periods=60).mean().shift(5)
        pct_w = prior_w.rolling(504, min_periods=126).rank(pct=True)
        # Higher = tighter prior dense consolidation
        consol_tight = (1.0 - pct_w).clip(0.0, 1.0).fillna(0.5)

        h_stack = np.vstack([sl_s.values, sl_m.values, sl_l.values, b60.values, b252.values])
        with np.errstate(all="ignore"):
            h_disp = np.nanstd(h_stack, axis=0)

        abs_step = r1.abs().rolling(20, min_periods=20).sum().clip(lower=1e-6)
        eff20 = ((log_er - log_er.shift(20)).abs() / abs_step).clip(0.0, 1.0)

        rv20 = (r1.rolling(20, min_periods=20).std() * np.sqrt(252.0)).clip(lower=1e-4)
        rv60_d = r1.rolling(60, min_periods=30).std().clip(lower=1e-4)
        rv120 = (r1.rolling(120, min_periods=60).std() * np.sqrt(252.0)).clip(lower=1e-4)
        vol_ratio = np.log((rv20 / rv120).clip(lower=0.1, upper=10.0)).clip(-2.0, 2.0)
        vol_pct = rv20.rolling(252, min_periods=60).rank(pct=True).fillna(0.5)

        r10 = log_er.diff(10)
        var10 = r10.rolling(252, min_periods=120).var().clip(lower=1e-10)
        var1 = r1.rolling(252, min_periods=120).var().clip(lower=1e-11)
        vr_log = np.log((var10 / (10.0 * var1)).clip(lower=0.1, upper=10.0)).clip(-1.5, 1.5).fillna(0.0)

        ctx_feats["consol_tightness_prior"][:, i] = consol_tight.values
        ctx_feats["horizon_dispersion"][:, i] = np.nan_to_num(h_disp, nan=0.0)
        ctx_feats["efficiency_20"][:, i] = eff20.values
        ctx_feats["vol_ratio_20_120"][:, i] = vol_ratio.values
        ctx_feats["vol_pct_252"][:, i] = vol_pct.values
        ctx_feats["vr_autocorr_252"][:, i] = vr_log.values

        # D3 raw HMM observations: exact match to Stage 3
        hmm_obs_arr[:, i, 0] = np.log(rv20.values)
        hmm_obs_arr[:, i, 1] = eff20.values
        hmm_obs_arr[:, i, 2] = (r1.abs() / rv60_d).clip(0.0, 6.0).values

    # D4 Context features (even)
    credit_spread = (macro_df["baa10y_lag1"].astype(float) - macro_df["aaa10y_lag1"].astype(float))
    credit_z = _rolling_zscore_causal(credit_spread, 252, 60, 3.5).fillna(0.0).values

    i_spy = assets.index("SPY")
    i_ust = assets.index("UST10Y")
    spy_rv20_pct = (
        np.log(er_df["SPY"].astype(float).clip(lower=1e-8)).diff(1).rolling(20, min_periods=20).std()
        * np.sqrt(252.0) * 100.0
    ).clip(lower=1.0)
    vix_lag1 = macro_df["vix_lag1"].astype(float).ffill().fillna(spy_rv20_pct)
    vrpr = (vix_lag1.values / spy_rv20_pct.values)
    vix_vrpr_z = _rolling_zscore_causal(pd.Series(vrpr), 252, 60, 3.5).fillna(0.0).values

    # Stock-bond 60d causal 5d-return correlation (strictly lagged corr_arr or direct 60d)
    r5_spy = log_er_5d_dict["SPY"]
    r5_ust = log_er_5d_dict["UST10Y"]
    sb_corr60 = r5_spy.rolling(60, min_periods=30).corr(r5_ust).clip(-1.0, 1.0).fillna(0.0).values

    # Same-class / peer agreement (even under market sign flip)
    same_agree = np.zeros((T, N), dtype=float)
    for i, a in enumerate(assets):
        cls = ASSET_CLASS[a]
        peers = [j for j, b in enumerate(assets) if ASSET_CLASS[b] == cls and j != i]
        sgn_i = np.sign(a5_vals[:, i])
        if peers:
            same_agree[:, i] = np.clip(sgn_i * np.mean(a5_vals[:, peers], axis=1), -1.0, 1.0)
        else:
            # For singleton classes (Bond/FX), use strictly lagged correlation-weighted peer resonance
            for t in range(1, T):
                c_prev = corr_arr[t - 1, i].copy()
                c_prev[i] = 0.0
                denom = float(np.sum(np.abs(c_prev)))
                if denom > 1e-6:
                    same_agree[t, i] = float(np.clip(sgn_i[t] * np.dot(c_prev, a5_vals[t]) / denom, -1.0, 1.0))

    for i in range(N):
        ctx_feats["credit_spread_z252"][:, i] = credit_z
        ctx_feats["vix_vrpr_z252"][:, i] = vix_vrpr_z
        ctx_feats["stock_bond_corr_60"][:, i] = sb_corr60
        ctx_feats["same_class_agree"][:, i] = same_agree[:, i]

    # D4 Directional Macro-Beta Projections (strictly odd!)
    def _build_pulse_and_proj(pulse_level_5d: pd.Series, pulse_z: pd.Series, out_col: str) -> None:
        z_arr = pulse_z.fillna(0.0).clip(-3.0, 3.0).values
        for i, a in enumerate(assets):
            r5_a = log_er_5d_dict[a]
            if macro_corr_mode == "ewma504":
                rho = r5_a.ewm(halflife=180, min_periods=120).corr(pulse_level_5d)
            else:
                rho = r5_a.rolling(252, min_periods=120).corr(pulse_level_5d)
            rho_lag1 = rho.shift(1).clip(-1.0, 1.0).fillna(0.0).values
            dir_feats[out_col][:, i] = np.clip(0.50 * rho_lag1 * z_arr, -3.0, 3.0)

    # Credit pulse: negative change in credit spread (tightening = positive)
    d5_credit = -credit_spread.diff(5)
    d20_credit = -credit_spread.diff(20)
    z_credit = d20_credit / d20_credit.rolling(252, min_periods=60).std().clip(lower=1e-4)
    _build_pulse_and_proj(d5_credit, z_credit, "proj_credit")

    # Dollar liquidity pulse: negative log change in DXY (easing = positive)
    log_dxy = np.log(macro_df["dxy_lag1"].astype(float).clip(lower=1e-4))
    d5_dxy = -log_dxy.diff(5)
    d20_dxy = -log_dxy.diff(20)
    z_dxy = d20_dxy / d20_dxy.rolling(252, min_periods=60).std().clip(lower=1e-4)
    _build_pulse_and_proj(d5_dxy, z_dxy, "proj_dollar")

    # Copper/Gold growth pulse (endogenous on ER indices)
    log_cuau = np.log(er_df["HG1"].astype(float).clip(lower=1e-8)) - np.log(er_df["GC1"].astype(float).clip(lower=1e-8))
    d5_cuau = log_cuau.diff(5)
    d60_cuau = log_cuau.diff(60)
    z_cuau = d60_cuau / d60_cuau.rolling(252, min_periods=60).std().clip(lower=1e-4)
    _build_pulse_and_proj(d5_cuau, z_cuau, "proj_cuau")

    if include_extended_macro:
        if "ust_curve_10_2_lag1" in macro_df.columns:
            curve = macro_df["ust_curve_10_2_lag1"].astype(float)
            d5_cv = curve.diff(5)
            d20_cv = curve.diff(20)
            z_cv = d20_cv / d20_cv.rolling(252, min_periods=60).std().clip(lower=1e-4)
            _build_pulse_and_proj(d5_cv, z_cv, "proj_ust_curve")
        else:
            dir_feats["proj_ust_curve"][:] = 0.0

        if "usdcny_lag1" in macro_df.columns:
            log_cny = np.log(macro_df["usdcny_lag1"].astype(float).clip(lower=1e-4))
            d5_cny = -log_cny.diff(5)
            d20_cny = -log_cny.diff(20)
            z_cny = d20_cny / d20_cny.rolling(252, min_periods=60).std().clip(lower=1e-4)
            _build_pulse_and_proj(d5_cny, z_cny, "proj_usdcny")
        else:
            dir_feats["proj_usdcny"][:] = 0.0

    labels = compute_ml_labels(excess_ret_df, assets=assets, horizons=HORIZONS)

    return {
        "dates": panel["Date"].values,
        "years": pd.to_datetime(panel["Date"]).dt.year.values,
        "assets": list(assets),
        "dir_feats": dir_feats,
        "ctx_feats": ctx_feats,
        "hmm_obs_arr": hmm_obs_arr,
        "labels": labels,
        "excess_ret_vals": excess_ret_df[assets].values.astype(float),
        "vol_causal_arr": vol_causal_arr,
        "a5_vals": a5_vals,
    }


def precompute_yearly_hmm_features(
    hmm_obs_arr: np.ndarray,
    years: np.ndarray,
    oos_years: Sequence[int],
) -> Dict[int, Dict[str, np.ndarray]]:
    """
    Fit 10 strictly causal LocalTrendWeatherHMM models per expanding year Y
    using ONLY rows with `Date.year <= Y - 1`. Forward-filter through end of year Y.
    Returns dict: Y -> {'hmm_p_smooth': (<=Y_end, N), 'hmm_p_whipsaw': ..., 'hmm_whipsaw_delta_5d': ...}
    """
    T, N, _ = hmm_obs_arr.shape
    cache: Dict[int, Dict[str, np.ndarray]] = {}
    for Y in oos_years:
        tr_end = int(np.where(years <= Y - 1)[0][-1])
        yr_end = int(np.where(years <= Y)[0][-1])
        L = yr_end + 1
        p_smooth = np.full((L, N), np.nan, dtype=float)
        p_whip = np.full((L, N), np.nan, dtype=float)
        d5_whip = np.full((L, N), np.nan, dtype=float)
        for i in range(N):
            obs = hmm_obs_arr[:L, i, :]
            valid_tr = np.all(np.isfinite(obs[: tr_end + 1]), axis=1)
            idx_tr = np.where(valid_tr)[0]
            first_valid = int(idx_tr[0])
            obs_fit = obs[idx_tr]
            hmm = LocalTrendWeatherHMM(n_states=3, max_iter=50, tol=1e-4)
            hmm.fit(obs_fit)

            # Forward-filter contiguously from first_valid through yr_end
            seq = obs[first_valid:L].copy()
            # Safety forward-fill inside causal loop only (never backward)
            for col in range(seq.shape[1]):
                bad = ~np.isfinite(seq[:, col])
                if np.any(bad):
                    for t in range(len(seq)):
                        if bad[t]:
                            seq[t, col] = seq[t - 1, col] if t > 0 else hmm.mean_[col]
            alpha = hmm.filter_causal(seq)
            p_smooth[first_valid:L, i] = alpha[:, 0]
            p_whip[first_valid:L, i] = alpha[:, 2]
            pw_s = pd.Series(p_whip[:, i])
            d5_whip[:, i] = pw_s.diff(5).fillna(0.0).values
        cache[Y] = {
            "hmm_p_smooth": p_smooth,
            "hmm_p_whipsaw": p_whip,
            "hmm_whipsaw_delta_5d": d5_whip,
        }
    return cache


def _extract_feature_matrix(
    feat_bundle: dict,
    hmm_year_dict: Dict[str, np.ndarray],
    dir_cols: List[str],
    ctx_cols: List[str],
    end_idx_inclusive: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract (L, N, d_dir) and (L, N, d_ctx) arrays up to end_idx_inclusive."""
    L = end_idx_inclusive + 1
    N = len(feat_bundle["assets"])
    if dir_cols:
        X_dir = np.stack([feat_bundle["dir_feats"][c][:L, :] for c in dir_cols], axis=-1)
    else:
        X_dir = np.zeros((L, N, 0), dtype=float)

    ctx_list = []
    for c in ctx_cols:
        if c in hmm_year_dict:
            ctx_list.append(hmm_year_dict[c][:L, :])
        else:
            ctx_list.append(feat_bundle["ctx_feats"][c][:L, :])
    if ctx_list:
        X_ctx = np.stack(ctx_list, axis=-1)
    else:
        X_ctx = np.zeros((L, N, 0), dtype=float)
    return X_dir, X_ctx


def filter_collinear_features(
    X_dir_tr: np.ndarray,
    dir_cols: List[str],
    X_ctx_tr: np.ndarray,
    ctx_cols: List[str],
    y20_tr: np.ndarray,
    a5_tr: np.ndarray,
    corr_thresh: float = 0.88,
) -> Tuple[List[int], List[int], List[Tuple[str, str, float]]]:
    """
    Training-only collinearity funnel: within X_dir and within X_ctx separately,
    if |Pearson_r| > corr_thresh, drop the feature with lower training relevance IC.
    """
    dropped_log: List[Tuple[str, str, float]] = []

    def _safe_abs_corr(a: np.ndarray, b: np.ndarray) -> float:
        sa, sb = float(np.std(a)), float(np.std(b))
        if sa < 1e-10 or sb < 1e-10:
            return 0.0
        return float(abs(np.corrcoef(a, b)[0, 1]))

    def _prune(X: np.ndarray, cols: List[str], target: np.ndarray) -> List[int]:
        if len(cols) <= 1:
            return list(range(len(cols)))
        rel = np.array([_safe_abs_corr(X[:, j], target) for j in range(len(cols))], dtype=float)
        kept = list(range(len(cols)))
        # Compute correlation matrix once
        valid_cols = [j for j in range(len(cols)) if float(np.std(X[:, j])) > 1e-10]
        if len(valid_cols) <= 1:
            return kept
        C = np.corrcoef(X[:, valid_cols].T)
        C = np.atleast_2d(C)
        to_drop = set()
        for a_i in range(len(valid_cols)):
            ja = valid_cols[a_i]
            if ja in to_drop:
                continue
            for b_i in range(a_i + 1, len(valid_cols)):
                jb = valid_cols[b_i]
                if jb in to_drop:
                    continue
                r = float(C[a_i, b_i])
                if np.isfinite(r) and abs(r) > corr_thresh:
                    drop_j = jb if rel[ja] >= rel[jb] else ja
                    keep_j = ja if drop_j == jb else jb
                    to_drop.add(drop_j)
                    dropped_log.append((cols[drop_j], cols[keep_j], round(r, 3)))
                    if drop_j == ja:
                        break
        return [j for j in kept if j not in to_drop]

    dir_keep = _prune(X_dir_tr, dir_cols, y20_tr)
    # Relevance for context features: correlation with directional trend profitability
    ctx_target = np.sign(a5_tr) * y20_tr
    ctx_keep = _prune(X_ctx_tr, ctx_cols, ctx_target)
    return dir_keep, ctx_keep, dropped_log


def _build_ridge_interaction_matrix(
    X_dir: np.ndarray, X_ctx: np.ndarray
) -> np.ndarray:
    """
    Construct strictly odd interaction columns for M1_SymRidge so the linear baseline
    can fairly leverage context features: core_dir_avg * X_ctx (strictly odd in X_dir!).
    """
    if X_ctx.shape[1] == 0:
        return X_dir
    core_dir = np.mean(X_dir, axis=1, keepdims=True)
    inter = core_dir * X_ctx
    return np.hstack([X_dir, inter])


class SymmetricModelWrapper:
    """
    Exact Antithetic Odd-Function Symmetry Wrapper:
      - X_dir scaled by origin-preserving RMS (`sqrt(mean(X_dir^2))`)
      - X_ctx scaled by training (mean, std)
      - Trained on 2x antithetic dataset: [(+X_dir, X_ctx, +y), (-X_dir, X_ctx, -y)]
      - Prediction: 0.5 * [f(+X_dir_s, X_ctx_s) - f(-X_dir_s, X_ctx_s)]
    Guarantees f(0, X_ctx) == 0.0 and f(-X_dir, X_ctx) == -f(+X_dir, X_ctx) to < 1e-15!
    """

    def __init__(self, model_kind: str, params: dict):
        self.model_kind = model_kind  # 'ridge' or 'lgbm'
        self.params = dict(params)
        self.dir_rms_ = None
        self.ctx_mean_ = None
        self.ctx_std_ = None
        self.model_ = None
        self.n_dir_ = 0
        self.n_ctx_ = 0

    def _fit_scalers(self, X_dir: np.ndarray, X_ctx: np.ndarray) -> None:
        self.n_dir_ = X_dir.shape[1]
        self.n_ctx_ = X_ctx.shape[1]
        if self.n_dir_ > 0:
            self.dir_rms_ = np.maximum(np.sqrt(np.mean(X_dir * X_dir, axis=0)), 1e-4)
        else:
            self.dir_rms_ = np.zeros(0, dtype=float)
        if self.n_ctx_ > 0:
            self.ctx_mean_ = np.mean(X_ctx, axis=0)
            self.ctx_std_ = np.maximum(np.std(X_ctx, axis=0), 1e-4)
        else:
            self.ctx_mean_ = np.zeros(0, dtype=float)
            self.ctx_std_ = np.ones(0, dtype=float)

    def _scale_pair(self, X_dir: np.ndarray, X_ctx: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        Xd = X_dir / self.dir_rms_ if self.n_dir_ > 0 else X_dir
        Xc = (X_ctx - self.ctx_mean_) / self.ctx_std_ if self.n_ctx_ > 0 else X_ctx
        return np.clip(Xd, -6.0, 6.0), np.clip(Xc, -6.0, 6.0)

    def fit(
        self,
        X_dir: np.ndarray,
        X_ctx: np.ndarray,
        y: np.ndarray,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "SymmetricModelWrapper":
        self._fit_scalers(X_dir, X_ctx)
        Xd, Xc = self._scale_pair(X_dir, X_ctx)
        X_pos = np.hstack([Xd, Xc]) if self.n_ctx_ > 0 else Xd
        X_neg = np.hstack([-Xd, Xc]) if self.n_ctx_ > 0 else -Xd
        X_aug = np.vstack([X_pos, X_neg])
        y_aug = np.concatenate([y, -y])
        if sample_weight is not None:
            w_aug = np.concatenate([sample_weight, sample_weight])
        else:
            w_aug = np.ones(len(y_aug), dtype=float)

        if self.model_kind == "ridge":
            self.model_ = Ridge(
                alpha=float(self.params["alpha"]),
                fit_intercept=False,
                solver="cholesky",
            )
            self.model_.fit(X_aug, y_aug, sample_weight=w_aug)
        elif self.model_kind == "lgbm":
            p = dict(self.params)
            # Dynamic sample-size-adaptive leaf floor (>= 4% of augmented train rows, min 400)
            p["min_child_samples"] = max(400, int(0.04 * len(y_aug)))
            p.setdefault("objective", "huber")
            p.setdefault("alpha", 1.35)
            p.setdefault("learning_rate", 0.03)
            p.setdefault("subsample", 0.7)
            p.setdefault("subsample_freq", 1)
            p.setdefault("random_state", SEED)
            p.setdefault("deterministic", True)
            p.setdefault("force_col_wise", True)
            p.setdefault("n_jobs", 1)
            p.setdefault("verbosity", -1)
            self.model_ = lgb.LGBMRegressor(**p)
            self.model_.fit(X_aug, y_aug, sample_weight=w_aug)
        else:
            raise ValueError(f"Unknown model_kind: {self.model_kind}")
        return self

    def predict(
        self,
        X_dir: np.ndarray,
        X_ctx: np.ndarray,
        num_iteration: Optional[int] = None,
    ) -> np.ndarray:
        Xd, Xc = self._scale_pair(X_dir, X_ctx)
        X_pos = np.hstack([Xd, Xc]) if self.n_ctx_ > 0 else Xd
        X_neg = np.hstack([-Xd, Xc]) if self.n_ctx_ > 0 else -Xd
        if self.model_kind == "lgbm":
            p_pos = self.model_.predict(X_pos, num_iteration=num_iteration)
            p_neg = self.model_.predict(X_neg, num_iteration=num_iteration)
        else:
            p_pos = self.model_.predict(X_pos)
            p_neg = self.model_.predict(X_neg)
        return 0.5 * (p_pos - p_neg)

    def feature_importances_gain(self) -> np.ndarray:
        if self.model_kind != "lgbm":
            return np.zeros(self.n_dir_ + self.n_ctx_, dtype=float)
        return self.model_.booster_.feature_importance(importance_type="gain").astype(float)


def assert_odd_symmetry(
    wrapper: SymmetricModelWrapper,
    X_dir_sample: np.ndarray,
    X_ctx_sample: np.ndarray,
    tol: float = 1e-15,
    num_iteration: Optional[int] = None,
) -> Dict[str, float]:
    """Hard unit test asserting exact odd-function symmetry and zero directional bias."""
    m = min(100, len(X_dir_sample))
    Xd = X_dir_sample[:m]
    Xc = X_ctx_sample[:m]
    zeros_d = np.zeros_like(Xd)

    pred_zero = wrapper.predict(zeros_d, Xc, num_iteration=num_iteration)
    pred_pos = wrapper.predict(Xd, Xc, num_iteration=num_iteration)
    pred_neg = wrapper.predict(-Xd, Xc, num_iteration=num_iteration)

    max_zero_err = float(np.max(np.abs(pred_zero)))
    max_flip_err = float(np.max(np.abs(pred_neg + pred_pos)))
    assert max_zero_err < tol, f"Odd-symmetry zero-bias violation: {max_zero_err:.3e}"
    assert max_flip_err < tol, f"Odd-symmetry flip violation: {max_flip_err:.3e}"
    return {"max_zero_err": max_zero_err, "max_flip_err": max_flip_err}


def _lgbm_specs(extra_trees: bool = False) -> List[dict]:
    return [
        # Spec A: ultra-stable 2-way interaction tree
        {
            "max_depth": 2,
            "num_leaves": 4,
            "colsample_bytree": 0.7,
            "reg_lambda": 20.0,
            "extra_trees": extra_trees,
            "n_estimators": max(LGBM_TREES_GRID),
        },
        # Spec B: refined 3-way interaction tree
        {
            "max_depth": 3,
            "num_leaves": 6,
            "colsample_bytree": 0.6,
            "reg_lambda": 30.0,
            "extra_trees": extra_trees,
            "n_estimators": max(LGBM_TREES_GRID),
        },
    ]


def _make_sample_weights(assets: List[str], weight_mode: str = "equal") -> np.ndarray:
    """
    Per-asset weights:
      - 'equal'      : every asset has weight 1.0 (Commodity 60% / Financial 40%)
      - 'fin_com_50' : Financial 4 assets sum to 5.0 (1.25 each), Commodity 6 sum to 5.0 (0.833 each)
    """
    w = np.ones(len(assets), dtype=float)
    if weight_mode == "fin_com_50":
        n_fin = sum(1 for a in assets if a in FINANCIAL_ASSETS)
        n_com = sum(1 for a in assets if a in COMMODITY_ASSETS)
        for i, a in enumerate(assets):
            if a in FINANCIAL_ASSETS:
                w[i] = 5.0 / max(n_fin, 1)
            else:
                w[i] = 5.0 / max(n_com, 1)
    return w


def _winsorized_rms(arr: np.ndarray, q: float = 99.0) -> float:
    x = arr[np.isfinite(arr)]
    if len(x) == 0:
        return 1.0
    cap = float(np.percentile(np.abs(x), q))
    cap = max(cap, 1e-6)
    xc = np.clip(x, -cap, cap)
    return float(max(np.sqrt(np.mean(xc * xc)), 1e-5))


def _expanding_date_folds(n_dates: int, n_folds: int = 4) -> List[Tuple[int, int, int]]:
    """
    Return list of (train_end_pos, val_start_pos, val_end_pos) on sorted unique dates.
    Expanding splits: [0..40%] -> val [40..55%], [0..55%] -> val [55..70%], etc.
    """
    edges = np.linspace(0.40, 1.00, n_folds + 1)
    folds = []
    for k in range(n_folds):
        vs = int(np.floor(edges[k] * n_dates))
        ve = int(np.floor(edges[k + 1] * n_dates)) if k < n_folds - 1 else n_dates
        if ve > vs + 5:
            folds.append((vs, vs, ve))
    return folds


def _score_oof_predictions(
    oof_preds_by_h: Dict[int, np.ndarray],  # each shape (T_val_all, N)
    ex_ret_val: np.ndarray,                 # (T_val_all, N) aligned to oof_preds rows
    vol_val: np.ndarray,                    # (T_val_all, N) causal annual vol
    y20_val: np.ndarray,                    # (T_val_all, N) for OOF IC
    ema_span: int = 5,
    tau: float = 1.15,
) -> dict:
    """
    Cost-aware Inner-CV scoring on stitched date-grouped OOF validation dates:
      Score = 0.45 * IR_net_3bps + 0.35 * IR_net_10bps + 0.20 * (sqrt(12) * IC_OOF)
    """
    rms_h: Dict[int, float] = {}
    for H in HORIZONS:
        rms_h[H] = _winsorized_rms(oof_preds_by_h[H], q=99.0)

    z_ens = np.zeros_like(y20_val, dtype=float)
    for H in HORIZONS:
        p = np.nan_to_num(oof_preds_by_h[H], nan=0.0)
        z_ens += HORIZON_WEIGHTS[H] * (p / rms_h[H])

    rms_ens = _winsorized_rms(z_ens, q=99.0)
    z_norm = z_ens / rms_ens
    raw_sig = np.tanh(z_norm / tau)

    # Causal EMA across stitched validation timeline
    sig_df = pd.DataFrame(raw_sig).ewm(span=ema_span, adjust=False).mean()
    sig_vals = sig_df.values

    # Compute OOF IC vs y20
    mask_ic = np.isfinite(z_norm) & np.isfinite(y20_val)
    if np.sum(mask_ic) >= 20 and float(np.std(z_norm[mask_ic])) > 1e-8 and float(np.std(y20_val[mask_ic])) > 1e-8:
        ic_oof = float(np.corrcoef(z_norm[mask_ic], y20_val[mask_ic])[0, 1])
    else:
        ic_oof = 0.0

    # Simplified equal-vol daily portfolio simulation on validation dates
    Tv, N = sig_vals.shape
    v_safe = np.clip(np.nan_to_num(vol_val, nan=0.15), 0.04, 0.90)
    # Target ~10% vol scaling per asset divided by sqrt(N)
    w = (sig_vals * (0.10 / v_safe)) / np.sqrt(float(N))
    w = np.clip(w, -0.35, 0.35)
    gross = np.sum(np.abs(w), axis=1, keepdims=True)
    scale = np.minimum(1.0, 1.5 / np.maximum(gross, 1e-8))
    w = w * scale

    w_prev = np.vstack([np.zeros((1, N)), w[:-1]])
    ex_clean = np.nan_to_num(ex_ret_val, nan=0.0)
    gross_ret = np.sum(w_prev * ex_clean, axis=1)
    turn_d = np.sum(np.abs(w - w_prev), axis=1)

    def _ir(cost: float) -> float:
        r = gross_ret - cost * turn_d
        sd = float(np.std(r))
        return float(np.mean(r) / sd * np.sqrt(252.0)) if sd > 1e-8 else 0.0

    ir3 = _ir(0.0003)
    ir10 = _ir(0.0010)
    score = 0.45 * ir3 + 0.35 * ir10 + 0.20 * (np.sqrt(12.0) * ic_oof)

    # Also compute per-horizon IC for Scenario C diagnostics
    h_ics = {}
    for H in HORIZONS:
        pH = oof_preds_by_h[H]
        m = np.isfinite(pH) & np.isfinite(y20_val)
        if np.sum(m) >= 20 and float(np.std(pH[m])) > 1e-8:
            h_ics[H] = float(np.corrcoef(pH[m], y20_val[m])[0, 1])
        else:
            h_ics[H] = 0.0

    return {
        "score": float(score),
        "ir3": float(ir3),
        "ir10": float(ir10),
        "ic_oof": float(ic_oof),
        "h_ics": h_ics,
        "rms_h": rms_h,
        "rms_ens": float(rms_ens),
        "sig_rms": float(np.sqrt(np.mean(sig_vals * sig_vals))),
        "ann_turn": float(np.mean(turn_d) * 252.0),
    }


def _flatten_valid_panel(
    X_dir: np.ndarray, X_ctx: np.ndarray, y: np.ndarray, w_asset: np.ndarray, date_idx: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Flatten (date_idx, asset) pairs with all finite features and finite target."""
    Xd = X_dir[date_idx]  # (D, N, fd)
    Xc = X_ctx[date_idx]  # (D, N, fc)
    yy = y[date_idx]      # (D, N)
    D, N = yy.shape

    ok = np.isfinite(yy)
    if Xd.shape[2] > 0:
        ok &= np.all(np.isfinite(Xd), axis=2)
    if Xc.shape[2] > 0:
        ok &= np.all(np.isfinite(Xc), axis=2)

    di, ai = np.where(ok)
    return (
        Xd[di, ai],
        Xc[di, ai],
        yy[di, ai],
        w_asset[ai],
        date_idx[di],
    )


def run_expanding_ml_strategy(
    feat_bundle: dict,
    hmm_cache: Dict[int, Dict[str, np.ndarray]],
    drawer_name: str,
    model_arch: str,
    oos_years: Sequence[int],
    extra_trees: bool = False,
    ema_span: int = 5,
    weight_mode: str = "equal",
    per_horizon_eta: bool = False,
    group_shrinkage: bool = False,
    run_symmetry_check: bool = True,
) -> dict:
    """
    Full strictly causal Expanding Walk-Forward ML Model 1 runner for a given
    (drawer_name, model_arch). Zero post-cutoff information enters ANY step!

    Returns:
      - signals_df       : (T_full, N) DataFrame (NaN before first OOS year, seamless EMA across years)
      - raw_signals_df   : (T_full, N) pre-EMA raw tanh(z_norm / 1.15)
      - yearly_logs      : list of dicts (Inner-CV score, chosen alpha/trees/eta, dropped cols, symmetry)
      - mean_inner_cv    : float mean across OOS years
      - gain_importance  : dict feature_name -> mean gain share (for LightGBM models)
      - oof_class_ic     : dict class -> mean OOF IC across years (for Scenario E diagnostics)
    """
    assert model_arch in ("M1_SymRidge", "M2_SymLGBM_Direct", "M3_SymResidual_Hybrid")
    dir_cols_base, ctx_cols_base = DRAWER_SPECS[drawer_name]
    if drawer_name == "D1234" and "proj_ust_curve" in feat_bundle["dir_feats"]:
        dir_cols_base = dir_cols_base + [c for c in D4_EXT_DIR_COLS if c in feat_bundle["dir_feats"]]

    years = feat_bundle["years"]
    assets = feat_bundle["assets"]
    T = len(years)
    N = len(assets)
    w_asset = _make_sample_weights(assets, weight_mode=weight_mode)
    specs = _lgbm_specs(extra_trees=extra_trees)
    tau = 1.15

    raw_sig_full = np.full((T, N), np.nan, dtype=float)
    yearly_logs = []
    gain_accum: Dict[str, List[float]] = {}
    class_ic_accum: Dict[str, List[float]] = {c: [] for c in ["Equity", "Bond", "FX", "Commodity"]}
    sym_audit_result = None

    # Asset group masks for Scenario E 2-group hierarchical shrinkage
    fin_mask = np.array([a in FINANCIAL_ASSETS for a in assets], dtype=bool)
    com_mask = np.array([a in COMMODITY_ASSETS for a in assets], dtype=bool)

    for Y in oos_years:
        tr_end = int(np.where(years <= Y - 1)[0][-1])
        yr_mask = years == Y
        yr_idx = np.where(yr_mask)[0]
        yr_end = int(yr_idx[-1])

        X_dir_all, X_ctx_all = _extract_feature_matrix(
            feat_bundle, hmm_cache[Y], dir_cols_base, ctx_cols_base, yr_end
        )

        # Training-only collinearity funnel (strictly <= tr_end - 20)
        cutoff20 = tr_end - 20
        d_fit_idx = np.where((years[: cutoff20 + 1] >= 1999))[0]
        Xd_col, Xc_col, y20_col, _, d_col_rows = _flatten_valid_panel(
            X_dir_all, X_ctx_all, feat_bundle["labels"][20], w_asset, d_fit_idx
        )
        # Align a5 for ctx relevance
        a5_col = np.zeros_like(y20_col)
        # Quick map: recompute mask identical to _flatten_valid_panel
        ok_col = np.isfinite(feat_bundle["labels"][20][d_fit_idx])
        if X_dir_all.shape[2] > 0:
            ok_col &= np.all(np.isfinite(X_dir_all[d_fit_idx]), axis=2)
        if X_ctx_all.shape[2] > 0:
            ok_col &= np.all(np.isfinite(X_ctx_all[d_fit_idx]), axis=2)
        di_c, ai_c = np.where(ok_col)
        a5_col = feat_bundle["a5_vals"][d_fit_idx[di_c], ai_c]

        dir_keep, ctx_keep, dropped_pairs = filter_collinear_features(
            Xd_col, dir_cols_base, Xc_col, ctx_cols_base, y20_col, a5_col, corr_thresh=0.88
        )
        dir_cols = [dir_cols_base[j] for j in dir_keep]
        ctx_cols = [ctx_cols_base[j] for j in ctx_keep]
        X_dir = X_dir_all[:, :, dir_keep]
        X_ctx = X_ctx_all[:, :, ctx_keep]

        # Build common unique validation date timeline using strictest horizon H=60 cutoff
        # so all 3 horizons are scored on the EXACT same validation dates!
        common_dates = np.where((years[: tr_end - 60 + 1] >= 1999))[0]
        folds = _expanding_date_folds(len(common_dates), n_folds=4)
        val_date_slices = [common_dates[vs:ve] for (_, vs, ve) in folds]
        val_dates_all = np.concatenate(val_date_slices)
        Tv = len(val_dates_all)

        # Shared validation references
        ex_val = feat_bundle["excess_ret_vals"][val_dates_all]
        vol_val = feat_bundle["vol_causal_arr"][val_dates_all]
        y20_val = feat_bundle["labels"][20][val_dates_all]

        # Precompute helper to build safe fold predictions of shape (Tv, N)
        def _init_oof_dict() -> Dict[int, np.ndarray]:
            return {H: np.full((Tv, N), np.nan, dtype=float) for H in HORIZONS}

        def _predict_slice(wrapper: SymmetricModelWrapper, d_idx: np.ndarray, num_iter: Optional[int] = None,
                           ridge_inter: bool = False, use_ctx: bool = True) -> np.ndarray:
            D_len = len(d_idx)
            Xd_s = np.nan_to_num(X_dir[d_idx], nan=0.0).reshape(D_len * N, X_dir.shape[2])
            if use_ctx and X_ctx.shape[2] > 0:
                Xc_s = np.nan_to_num(X_ctx[d_idx], nan=0.0).reshape(D_len * N, X_ctx.shape[2])
            else:
                Xc_s = np.zeros((D_len * N, 0), dtype=float)
            if ridge_inter:
                Xd_s = _build_ridge_interaction_matrix(Xd_s, Xc_s)
                Xc_s = np.zeros((D_len * N, 0), dtype=float)
            pred_flat = wrapper.predict(Xd_s, Xc_s, num_iteration=num_iter)
            return pred_flat.reshape(D_len, N)

        def _get_fold_train_dates(vs_pos: int, H: int) -> np.ndarray:
            # Purge H + 5 trading days before fold validation start date
            val_start_date_idx = int(common_dates[vs_pos])
            max_tr_idx = val_start_date_idx - (H + 5)
            return np.where((years[: max(max_tr_idx + 1, 0)] >= 1999))[0]

        # ------------------------------------------------------------------
        # 1) Ridge Inner-CV (needed directly for M1 and as Stage 1 for M3!)
        # ------------------------------------------------------------------
        best_alpha = RIDGE_ALPHAS[2]
        best_ridge_eval = None
        ridge_oof_by_alpha: Dict[float, Dict[int, np.ndarray]] = {}
        use_ridge_inter = (model_arch == "M1_SymRidge" and len(ctx_cols) > 0)

        if model_arch in ("M1_SymRidge", "M3_SymResidual_Hybrid"):
            for alpha in RIDGE_ALPHAS:
                oof_d = _init_oof_dict()
                pos = 0
                for (_, vs, ve), v_dates in zip(folds, val_date_slices):
                    lv = len(v_dates)
                    for H in HORIZONS:
                        tr_d = _get_fold_train_dates(vs, H)
                        Xd_tr, Xc_tr, y_tr, w_tr, _ = _flatten_valid_panel(
                            X_dir, X_ctx, feat_bundle["labels"][H], w_asset, tr_d
                        )
                        if len(y_tr) < 100:
                            oof_d[H][pos : pos + lv] = 0.0
                            continue
                        if use_ridge_inter:
                            Xd_in = _build_ridge_interaction_matrix(Xd_tr, Xc_tr)
                            Xc_in = np.zeros((len(y_tr), 0), dtype=float)
                        else:
                            Xd_in = Xd_tr
                            Xc_in = np.zeros((len(y_tr), 0), dtype=float)
                        m = SymmetricModelWrapper("ridge", {"alpha": alpha}).fit(Xd_in, Xc_in, y_tr, w_tr)
                        oof_d[H][pos : pos + lv] = _predict_slice(
                            m, v_dates, ridge_inter=use_ridge_inter, use_ctx=use_ridge_inter
                        )
                    pos += lv
                ridge_oof_by_alpha[alpha] = oof_d
                ev = _score_oof_predictions(oof_d, ex_val, vol_val, y20_val, ema_span=ema_span, tau=tau)
                if best_ridge_eval is None or ev["score"] > best_ridge_eval["score"]:
                    best_ridge_eval = ev
                    best_alpha = alpha

        chosen_eval = None
        chosen_params = {"alpha": best_alpha}
        chosen_oof_final = None
        chosen_trees = None
        chosen_eta = 0.0
        chosen_eta_by_h: Optional[Dict[int, float]] = None

        # ------------------------------------------------------------------
        # 2) Model-specific Inner-CV & Final Refit
        # ------------------------------------------------------------------
        if model_arch == "M1_SymRidge":
            chosen_eval = best_ridge_eval
            chosen_oof_final = ridge_oof_by_alpha[best_alpha]
            # Final refit per horizon on full <= cutoff(Y-1, H)
            yr_preds_h: Dict[int, np.ndarray] = {}
            for H in HORIZONS:
                tr_d = np.where(years[: tr_end - H + 1] >= 1999)[0]
                Xd_tr, Xc_tr, y_tr, w_tr, _ = _flatten_valid_panel(
                    X_dir, X_ctx, feat_bundle["labels"][H], w_asset, tr_d
                )
                Xd_in = _build_ridge_interaction_matrix(Xd_tr, Xc_tr) if use_ridge_inter else Xd_tr
                Xc_in = np.zeros((len(y_tr), 0), dtype=float)
                m_final = SymmetricModelWrapper("ridge", {"alpha": best_alpha}).fit(Xd_in, Xc_in, y_tr, w_tr)
                if run_symmetry_check and sym_audit_result is None and H == 20 and Y == oos_years[-1]:
                    sym_audit_result = assert_odd_symmetry(m_final, Xd_in, Xc_in)
                yr_preds_h[H] = _predict_slice(m_final, yr_idx, ridge_inter=use_ridge_inter, use_ctx=use_ridge_inter)

        elif model_arch == "M2_SymLGBM_Direct":
            # Fit ONCE per fold/horizon/spec at max_trees=120, slice [35, 70, 120]
            oof_by_trees = {nt: _init_oof_dict() for nt in LGBM_TREES_GRID}
            pos = 0
            for (_, vs, ve), v_dates in zip(folds, val_date_slices):
                lv = len(v_dates)
                for H in HORIZONS:
                    tr_d = _get_fold_train_dates(vs, H)
                    Xd_tr, Xc_tr, y_tr, w_tr, _ = _flatten_valid_panel(
                        X_dir, X_ctx, feat_bundle["labels"][H], w_asset, tr_d
                    )
                    if len(y_tr) < 500:
                        for nt in LGBM_TREES_GRID:
                            oof_by_trees[nt][H][pos : pos + lv] = 0.0
                        continue
                    models_sp = [
                        SymmetricModelWrapper("lgbm", sp).fit(Xd_tr, Xc_tr, y_tr, w_tr)
                        for sp in specs
                    ]
                    for nt in LGBM_TREES_GRID:
                        p_avg = np.mean([_predict_slice(ms, v_dates, num_iter=nt) for ms in models_sp], axis=0)
                        oof_by_trees[nt][H][pos : pos + lv] = p_avg
                pos += lv

            best_nt = LGBM_TREES_GRID[0]
            for nt in LGBM_TREES_GRID:
                ev = _score_oof_predictions(oof_by_trees[nt], ex_val, vol_val, y20_val, ema_span=ema_span, tau=tau)
                if chosen_eval is None or ev["score"] > chosen_eval["score"]:
                    chosen_eval = ev
                    best_nt = nt
            chosen_trees = best_nt
            chosen_oof_final = oof_by_trees[best_nt]
            chosen_params = {"n_estimators": best_nt}

            # Final refit per horizon on full <= cutoff(Y-1, H)
            yr_preds_h = {}
            gain_yr = np.zeros(len(dir_cols) + len(ctx_cols), dtype=float)
            gain_cnt = 0
            for H in HORIZONS:
                tr_d = np.where(years[: tr_end - H + 1] >= 1999)[0]
                Xd_tr, Xc_tr, y_tr, w_tr, _ = _flatten_valid_panel(
                    X_dir, X_ctx, feat_bundle["labels"][H], w_asset, tr_d
                )
                sp_list = []
                for sp in specs:
                    sp_nt = dict(sp)
                    sp_nt["n_estimators"] = best_nt
                    m_sp = SymmetricModelWrapper("lgbm", sp_nt).fit(Xd_tr, Xc_tr, y_tr, w_tr)
                    sp_list.append(m_sp)
                    gain_yr += m_sp.feature_importances_gain()
                    gain_cnt += 1
                if run_symmetry_check and sym_audit_result is None and H == 20 and Y == oos_years[-1]:
                    sym_audit_result = assert_odd_symmetry(sp_list[0], Xd_tr, Xc_tr)
                p_glob = np.mean([_predict_slice(ms, yr_idx) for ms in sp_list], axis=0)

                if group_shrinkage and len(y_tr) >= 1000:
                    # 2-Group Hierarchical Shrinkage: 0.65*global + 0.35*group (Financial / Commodity)
                    p_grp = p_glob.copy()
                    for gmask in (fin_mask, com_mask):
                        sub_ok = np.isfinite(feat_bundle["labels"][H][tr_d][:, gmask])
                        if X_dir.shape[2] > 0:
                            sub_ok &= np.all(np.isfinite(X_dir[tr_d][:, gmask]), axis=2)
                        if X_ctx.shape[2] > 0:
                            sub_ok &= np.all(np.isfinite(X_ctx[tr_d][:, gmask]), axis=2)
                        di_g, ai_g = np.where(sub_ok)
                        if len(di_g) >= 500:
                            g_idx = np.where(gmask)[0]
                            Xd_g = X_dir[tr_d[di_g], g_idx[ai_g]]
                            Xc_g = X_ctx[tr_d[di_g], g_idx[ai_g]]
                            y_g = feat_bundle["labels"][H][tr_d[di_g], g_idx[ai_g]]
                            sp_g = dict(specs[0])
                            sp_g["n_estimators"] = best_nt
                            m_g = SymmetricModelWrapper("lgbm", sp_g).fit(Xd_g, Xc_g, y_g)
                            g_len = int(np.sum(gmask))
                            Xd_gy = np.nan_to_num(X_dir[yr_idx][:, gmask, :], nan=0.0).reshape(len(yr_idx) * g_len, X_dir.shape[2])
                            Xc_gy = np.nan_to_num(X_ctx[yr_idx][:, gmask, :], nan=0.0).reshape(len(yr_idx) * g_len, X_ctx.shape[2])
                            p_grp[:, gmask] = m_g.predict(Xd_gy, Xc_gy).reshape(len(yr_idx), g_len)
                    p_glob = 0.65 * p_glob + 0.35 * p_grp

                yr_preds_h[H] = p_glob

            if gain_cnt > 0 and float(np.sum(gain_yr)) > 0:
                g_norm = gain_yr / float(np.sum(gain_yr))
                for col_name, gval in zip(dir_cols + ctx_cols, g_norm):
                    gain_accum.setdefault(col_name, []).append(float(gval))

        elif model_arch == "M3_SymResidual_Hybrid":
            # Stage 1: pure linear skeleton on X_dir with best_alpha
            # Stage 2: fit shallow SymLGBM on residual e = y - yhat_lin using X_dir + X_ctx
            res_oof_by_trees = {nt: _init_oof_dict() for nt in LGBM_TREES_GRID}
            pos = 0
            for (_, vs, ve), v_dates in zip(folds, val_date_slices):
                lv = len(v_dates)
                for H in HORIZONS:
                    tr_d = _get_fold_train_dates(vs, H)
                    Xd_tr, Xc_tr, y_tr, w_tr, _ = _flatten_valid_panel(
                        X_dir, X_ctx, feat_bundle["labels"][H], w_asset, tr_d
                    )
                    if len(y_tr) < 500:
                        for nt in LGBM_TREES_GRID:
                            res_oof_by_trees[nt][H][pos : pos + lv] = 0.0
                        continue
                    lin_m = SymmetricModelWrapper("ridge", {"alpha": best_alpha}).fit(
                        Xd_tr, np.zeros((len(y_tr), 0), dtype=float), y_tr, w_tr
                    )
                    y_lin_tr = lin_m.predict(Xd_tr, np.zeros((len(y_tr), 0), dtype=float))
                    resid_tr = y_tr - y_lin_tr
                    models_sp = [
                        SymmetricModelWrapper("lgbm", sp).fit(Xd_tr, Xc_tr, resid_tr, w_tr)
                        for sp in specs
                    ]
                    for nt in LGBM_TREES_GRID:
                        e_avg = np.mean([_predict_slice(ms, v_dates, num_iter=nt) for ms in models_sp], axis=0)
                        res_oof_by_trees[nt][H][pos : pos + lv] = e_avg
                pos += lv

            lin_oof = ridge_oof_by_alpha[best_alpha]
            if not per_horizon_eta:
                best_nt, best_eta = LGBM_TREES_GRID[0], 0.0
                for nt in LGBM_TREES_GRID:
                    for eta in ETA_GRID:
                        cand_oof = {H: lin_oof[H] + eta * res_oof_by_trees[nt][H] for H in HORIZONS}
                        ev = _score_oof_predictions(cand_oof, ex_val, vol_val, y20_val, ema_span=ema_span, tau=tau)
                        if chosen_eval is None or ev["score"] > chosen_eval["score"]:
                            chosen_eval = ev
                            best_nt = nt
                            best_eta = eta
                            chosen_oof_final = cand_oof
                chosen_eta_by_h = {H: best_eta for H in HORIZONS}
            else:
                # Scenario C contingency: choose eta_H independently by per-horizon OOF IC
                best_nt = LGBM_TREES_GRID[0]
                best_h_sum = -np.inf
                best_eh = {H: 0.0 for H in HORIZONS}
                for nt in LGBM_TREES_GRID:
                    eh_map = {}
                    s_sum = 0.0
                    for H in HORIZONS:
                        yH_val = feat_bundle["labels"][H][val_dates_all]
                        b_ic, b_e = -np.inf, 0.0
                        for eta in ETA_GRID:
                            cand = lin_oof[H] + eta * res_oof_by_trees[nt][H]
                            mk = np.isfinite(cand) & np.isfinite(yH_val)
                            ic = float(np.corrcoef(cand[mk], yH_val[mk])[0, 1]) if np.sum(mk) > 20 and np.std(cand[mk]) > 1e-8 else 0.0
                            if ic > b_ic:
                                b_ic, b_e = ic, eta
                        eh_map[H] = b_e
                        s_sum += HORIZON_WEIGHTS[H] * b_ic
                    if s_sum > best_h_sum:
                        best_h_sum = s_sum
                        best_nt = nt
                        best_eh = eh_map
                best_eta = float(sum(HORIZON_WEIGHTS[H] * best_eh[H] for H in HORIZONS))
                chosen_eta_by_h = best_eh
                chosen_oof_final = {H: lin_oof[H] + best_eh[H] * res_oof_by_trees[nt][H] for H in HORIZONS}
                chosen_eval = _score_oof_predictions(chosen_oof_final, ex_val, vol_val, y20_val, ema_span=ema_span, tau=tau)

            chosen_trees = best_nt
            chosen_eta = best_eta
            chosen_params = {"alpha": best_alpha, "n_estimators": best_nt, "eta": best_eta, "eta_by_h": chosen_eta_by_h}

            # Final refit on full <= cutoff(Y-1, H)
            yr_preds_h = {}
            gain_yr = np.zeros(len(dir_cols) + len(ctx_cols), dtype=float)
            gain_cnt = 0
            for H in HORIZONS:
                tr_d = np.where(years[: tr_end - H + 1] >= 1999)[0]
                Xd_tr, Xc_tr, y_tr, w_tr, _ = _flatten_valid_panel(
                    X_dir, X_ctx, feat_bundle["labels"][H], w_asset, tr_d
                )
                lin_final = SymmetricModelWrapper("ridge", {"alpha": best_alpha}).fit(
                    Xd_tr, np.zeros((len(y_tr), 0), dtype=float), y_tr, w_tr
                )
                p_lin = _predict_slice(lin_final, yr_idx, use_ctx=False)

                e_h = chosen_eta_by_h[H]
                if e_h > 0.0:
                    y_lin_tr = lin_final.predict(Xd_tr, np.zeros((len(y_tr), 0), dtype=float))
                    resid_tr = y_tr - y_lin_tr
                    sp_list = []
                    for sp in specs:
                        sp_nt = dict(sp)
                        sp_nt["n_estimators"] = best_nt
                        m_sp = SymmetricModelWrapper("lgbm", sp_nt).fit(Xd_tr, Xc_tr, resid_tr, w_tr)
                        sp_list.append(m_sp)
                        gain_yr += m_sp.feature_importances_gain()
                        gain_cnt += 1
                    p_res = np.mean([_predict_slice(ms, yr_idx) for ms in sp_list], axis=0)
                    if run_symmetry_check and sym_audit_result is None and H == 20 and Y == oos_years[-1]:
                        sym_audit_result = assert_odd_symmetry(sp_list[0], Xd_tr, Xc_tr)
                    yr_preds_h[H] = p_lin + e_h * p_res
                else:
                    if run_symmetry_check and sym_audit_result is None and H == 20 and Y == oos_years[-1]:
                        sym_audit_result = assert_odd_symmetry(lin_final, Xd_tr, np.zeros((len(y_tr), 0), dtype=float))
                    yr_preds_h[H] = p_lin

            if gain_cnt > 0 and float(np.sum(gain_yr)) > 0:
                g_norm = gain_yr / float(np.sum(gain_yr))
                for col_name, gval in zip(dir_cols + ctx_cols, g_norm):
                    gain_accum.setdefault(col_name, []).append(float(gval))

        # ------------------------------------------------------------------
        # 3) Locked OOF-RMS calibration (zero Year-Y leakage!)
        # ------------------------------------------------------------------
        z_ens_yr = np.zeros((len(yr_idx), N), dtype=float)
        for H in HORIZONS:
            z_ens_yr += HORIZON_WEIGHTS[H] * (yr_preds_h[H] / chosen_eval["rms_h"][H])
        z_norm_yr = z_ens_yr / chosen_eval["rms_ens"]
        raw_sig_full[yr_idx] = np.tanh(z_norm_yr / tau)

        # Track 4-class OOF IC for Scenario E diagnostics
        z_oof_20 = np.nan_to_num(chosen_oof_final[20], nan=0.0)
        for cls_name in class_ic_accum:
            c_idx = [j for j, a in enumerate(assets) if ASSET_CLASS[a] == cls_name]
            pv = z_oof_20[:, c_idx].ravel()
            yv = y20_val[:, c_idx].ravel()
            mk = np.isfinite(pv) & np.isfinite(yv)
            if np.sum(mk) >= 20 and float(np.std(pv[mk])) > 1e-8 and float(np.std(yv[mk])) > 1e-8:
                class_ic_accum[cls_name].append(float(np.corrcoef(pv[mk], yv[mk])[0, 1]))

        yearly_logs.append({
            "year": int(Y),
            "inner_cv_score": round(chosen_eval["score"], 4),
            "inner_cv_ir3": round(chosen_eval["ir3"], 4),
            "inner_cv_ir10": round(chosen_eval["ir10"], 4),
            "inner_cv_ic": round(chosen_eval["ic_oof"], 4),
            "h_ics": {str(k): round(v, 4) for k, v in chosen_eval["h_ics"].items()},
            "alpha": float(best_alpha),
            "n_estimators": int(chosen_trees) if chosen_trees is not None else None,
            "eta": float(chosen_eta),
            "eta_by_h": {str(k): float(v) for k, v in chosen_eta_by_h.items()} if chosen_eta_by_h else None,
            "n_dir_kept": len(dir_cols),
            "n_ctx_kept": len(ctx_cols),
            "dropped_pairs": dropped_pairs,
        })

    # Seamless cross-year causal EMA (single call across concatenated OOS period!)
    raw_df = pd.DataFrame(raw_sig_full, index=range(T), columns=assets)
    sig_df = raw_df.ewm(span=ema_span, adjust=False).mean().clip(-1.0, 1.0)

    mean_gain = {k: float(np.mean(v)) for k, v in sorted(gain_accum.items(), key=lambda kv: -np.mean(kv[1]))}
    mean_cls_ic = {k: float(np.mean(v)) if v else 0.0 for k, v in class_ic_accum.items()}

    return {
        "drawer": drawer_name,
        "arch": model_arch,
        "tag": f"{drawer_name}__{model_arch}",
        "raw_signals_df": raw_df,
        "signals_df": sig_df,
        "yearly_logs": yearly_logs,
        "mean_inner_cv": float(np.mean([r["inner_cv_score"] for r in yearly_logs])),
        "mean_inner_ic": float(np.mean([r["inner_cv_ic"] for r in yearly_logs])),
        "mean_inner_ir3": float(np.mean([r["inner_cv_ir3"] for r in yearly_logs])),
        "mean_inner_ir10": float(np.mean([r["inner_cv_ir10"] for r in yearly_logs])),
        "gain_importance": mean_gain,
        "oof_class_ic": mean_cls_ic,
        "symmetry_unit_test": sym_audit_result,
    }


def build_dynamic_inner_cv_champion(
    candidates: List[dict],
    years: np.ndarray,
    oos_years: Sequence[int],
    ema_span: int = 5,
    assets: List[str] = GOLDEN10_ASSETS,
) -> dict:
    """
    M4_InnerCV_Champion: strictly causal annual selector — in year Y, picks the single
    candidate (drawer, arch) with the highest cumulative mean Inner-CV score across
    all historical years <= Y (each year's Inner-CV uses strictly <= Y-1 data!).
    """
    T = len(years)
    N = len(assets)
    raw_full = np.full((T, N), np.nan, dtype=float)
    picks = []

    for yi, Y in enumerate(oos_years):
        best_c = None
        best_cum_cv = -np.inf
        for cand in candidates:
            # Causal cumulative mean Inner-CV score using ONLY years <= Y (each fit on <= Y-1)
            cum_cv = float(np.mean([r["inner_cv_score"] for r in cand["yearly_logs"][: yi + 1]]))
            if cum_cv > best_cum_cv:
                best_cum_cv = cum_cv
                best_c = cand
        yr_idx = np.where(years == Y)[0]
        raw_full[yr_idx] = best_c["raw_signals_df"].values[yr_idx]
        picks.append({
            "year": int(Y),
            "picked_tag": best_c["tag"],
            "cum_inner_cv": round(best_cum_cv, 4),
            "yr_inner_cv": best_c["yearly_logs"][yi]["inner_cv_score"],
            "eta": best_c["yearly_logs"][yi]["eta"],
        })

    raw_df = pd.DataFrame(raw_full, index=range(T), columns=assets)
    sig_df = raw_df.ewm(span=ema_span, adjust=False).mean().clip(-1.0, 1.0)
    return {
        "drawer": "Dynamic",
        "arch": "M4_InnerCV_Champion",
        "tag": "M4_InnerCV_Champion",
        "raw_signals_df": raw_df,
        "signals_df": sig_df,
        "yearly_picks": picks,
        "mean_inner_cv": float(np.mean([p["yr_inner_cv"] for p in picks])),
    }

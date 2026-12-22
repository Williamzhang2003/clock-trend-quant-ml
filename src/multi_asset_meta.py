"""
Part 2 Stage 3 (75 -> 85+ pts): Pooled Shallow Meta-Sizing & Strictly Causal 3-State HMM
(`src/multi_asset_meta.py`) — ZERO Look-Ahead Bias, ZERO Post-2018 Leakage.

Architecture:
  - Model 1 (FROZEN Direction Engine): Stage 1 winner `S3_Cont_MultiH_EMA5` f_{i,t} in [-1, +1]
  - Model 2 (Pooled Shallow Meta-Sizing): All 10 assets pooled into ONE training set
      Outputs continuous confidence multiplier m_{i,t} in [0.30, 1.30]
      Final sized signal: s_{i,t} = f_{i,t} * m_{i,t}
  - Asset-Local 3-State Causal HMM (`LocalTrendWeatherHMM`):
      Observations: (log_rv20, efficiency_20, abs_ret_z) — pure weather, NO trading commands!
      Fitted strictly on <= cutoff(Y-1); inferred via forward-only causal filtering.
  - Feature Hierarchy:
      Tier 3A (17 universal features): trend structure/crowding (6) + vol/smoothness (3)
                                       + 4-class macro resonance (5) + HMM weather (3)
      Tier 3B (+1 native carry):       UST10Y curve slope & USDJPY rate differential (0 for others)
  - Validation:
      Annual Expanding Walk-Forward (2004..end_year) with Purged & Embargoed 4-fold
      time-grouped Expanding Inner-CV (H = 20, purge_gap = 25 trading days).
"""
import warnings
from typing import Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from multi_asset_engine import ASSET_CLASS
from multi_asset_signals import (
    HORIZON_MED,
    HORIZON_SHORT,
    HORIZON_SLOW,
    apply_causal_ema,
    compute_single_horizon_continuous_signal,
    compute_stage1_signal_variants,
)

warnings.filterwarnings("ignore", message="X does not have valid feature names")

HMM_WEATHER_COLS = ["hmm_p_smooth", "hmm_p_whipsaw", "hmm_whipsaw_delta_5d"]

TIER_3A_NON_HMM_COLS = [
    # Trend structure & crowding (6)
    "sig_abs",
    "horizon_concordance",
    "horizon_dispersion",
    "overextension_z",
    "consol_tightness_prior",
    "sig_momentum_10d",
    # Volatility & smoothness (3)
    "vol_ratio_20_120",
    "vol_pct_252",
    "efficiency_20",
    # Cross-market 4-class macro resonance (5)
    "same_class_resonance",
    "macro_trend_breadth",
    "macro_risk_on_abs",
    "mkt_avg_corr_pct",
    "stock_bond_corr",
]

TIER_3A_COLS = TIER_3A_NON_HMM_COLS + HMM_WEATHER_COLS  # 17 universal features
TIER_3B_CARRY_COL = "native_carry_aligned"
TIER_3B_COLS = TIER_3A_COLS + [TIER_3B_CARRY_COL]  # 18 features

ARCTANH_04 = float(np.arctanh(0.40))  # maps z=0 -> 0.80 + 0.50*0.40 = 1.00


class LocalTrendWeatherHMM:
    """
    Deterministic 3-state diagonal-covariance Gaussian HMM for asset-local trend weather:
      - State 0: Smooth Calm Trend (`hmm_p_smooth`)
      - State 1: High-Vol Breakout
      - State 2: High-Vol Two-Way Whipsaw (`hmm_p_whipsaw`)
    Fitted strictly via Rabiner-scaled Baum-Welch EM on historical rows <= train_end;
    inferred strictly via forward-only causal filtering alpha[t] = P(S_t | X_{0:t}).
    """

    def __init__(
        self,
        n_states: int = 3,
        max_iter: int = 50,
        tol: float = 1e-4,
        var_floor: float = 0.06,
        alpha_diag: float = 6.0,
        alpha_off: float = 0.25,
    ):
        self.n_states = n_states
        self.max_iter = max_iter
        self.tol = tol
        self.var_floor = var_floor
        self.alpha_diag = alpha_diag
        self.alpha_off = alpha_off
        self.mean_ = np.zeros(3)
        self.std_ = np.ones(3)
        self.pi_ = np.ones(n_states) / n_states
        self.A_ = np.eye(n_states)
        self.means_ = np.zeros((n_states, 3))
        self.vars_ = np.ones((n_states, 3))

    def _standardize(self, X_raw: np.ndarray) -> np.ndarray:
        return np.clip((X_raw - self.mean_) / self.std_, -5.0, 5.0)

    def _scaled_emissions(self, Z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        T, D = Z.shape
        K = self.n_states
        log_emit = np.empty((T, K), dtype=float)
        const_term = -0.5 * D * np.log(2.0 * np.pi)
        for k in range(K):
            v = self.vars_[k]
            diff = Z - self.means_[k]
            log_emit[:, k] = const_term - 0.5 * np.sum(np.log(v) + (diff * diff) / v, axis=1)
        log_max = np.max(log_emit, axis=1, keepdims=True)
        emit = np.exp(log_emit - log_max)
        return emit, log_max[:, 0]

    def _forward_scaled(self, emit: np.ndarray, log_max: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        T, K = emit.shape
        alpha = np.empty((T, K), dtype=float)
        c = np.empty(T, dtype=float)
        A = self.A_

        a0 = self.pi_ * emit[0]
        s0 = float(np.sum(a0))
        if s0 <= 1e-300:
            a0 = np.full(K, 1.0 / K)
            s0 = 1.0
        c[0] = s0
        alpha[0] = a0 / s0

        for t in range(1, T):
            at = (alpha[t - 1] @ A) * emit[t]
            st = float(np.sum(at))
            if st <= 1e-300:
                at = np.full(K, 1.0 / K)
                st = 1.0
            c[t] = st
            alpha[t] = at / st

        ll = float(np.sum(np.log(c)) + np.sum(log_max))
        return alpha, c, ll

    def _backward_train_only(self, emit: np.ndarray, c: np.ndarray) -> np.ndarray:
        T, K = emit.shape
        beta = np.empty((T, K), dtype=float)
        beta[-1] = 1.0
        A = self.A_
        for t in range(T - 2, -1, -1):
            bt = A @ (emit[t + 1] * beta[t + 1])
            bt /= c[t + 1]
            beta[t] = bt
        return beta

    def fit(self, X_train_raw: np.ndarray) -> "LocalTrendWeatherHMM":
        X = np.asarray(X_train_raw, dtype=float)
        self.mean_ = np.mean(X, axis=0)
        self.std_ = np.maximum(np.std(X, axis=0, ddof=1), 1e-4)
        Z = self._standardize(X)
        T, D = Z.shape
        K = self.n_states

        # Whipsaw stress score: high vol, low efficiency, large daily shock
        stress = Z[:, 0] - Z[:, 1] + 0.5 * Z[:, 2]
        q35, q75 = np.percentile(stress, [35.0, 75.0])
        masks = [stress <= q35, (stress > q35) & (stress <= q75), stress > q75]

        self.means_ = np.zeros((K, D), dtype=float)
        self.vars_ = np.ones((K, D), dtype=float)
        for k, mk in enumerate(masks):
            if np.sum(mk) >= 10:
                self.means_[k] = np.mean(Z[mk], axis=0)
                self.vars_[k] = np.maximum(np.var(Z[mk], axis=0), self.var_floor)

        self.pi_ = np.array([0.45, 0.35, 0.20], dtype=float)
        self.A_ = np.full((K, K), 0.03, dtype=float)
        np.fill_diagonal(self.A_, 0.94)

        prior_A = np.full((K, K), self.alpha_off, dtype=float)
        np.fill_diagonal(prior_A, self.alpha_diag)

        prev_ll = -np.inf
        for _ in range(self.max_iter):
            emit, log_max = self._scaled_emissions(Z)
            alpha, c, ll = self._forward_scaled(emit, log_max)
            beta = self._backward_train_only(emit, c)

            gamma = alpha * beta
            gamma /= np.maximum(np.sum(gamma, axis=1, keepdims=True), 1e-300)

            eb_scaled = (emit[1:] * beta[1:]) / c[1:, None]
            xi_sum = (alpha[:-1].T @ eb_scaled) * self.A_

            self.pi_ = np.clip(gamma[0] + 1e-3, 1e-6, None)
            self.pi_ /= np.sum(self.pi_)

            A_num = xi_sum + prior_A
            self.A_ = A_num / np.sum(A_num, axis=1, keepdims=True)

            nk = np.maximum(np.sum(gamma, axis=0), 1e-4)
            for k in range(K):
                w = gamma[:, k : k + 1]
                mu_k = np.sum(w * Z, axis=0) / nk[k]
                diff = Z - mu_k
                var_k = np.sum(w * (diff * diff), axis=0) / nk[k]
                self.means_[k] = mu_k
                self.vars_[k] = np.maximum(var_k, self.var_floor)

            if abs(ll - prev_ll) < self.tol:
                break
            prev_ll = ll

        # Canonical ordering: ascending by whipsaw-stress centroid
        centroids = self.means_[:, 0] - self.means_[:, 1] + 0.5 * self.means_[:, 2]
        order = np.argsort(centroids)
        self.pi_ = self.pi_[order]
        self.A_ = self.A_[np.ix_(order, order)]
        self.means_ = self.means_[order]
        self.vars_ = self.vars_[order]
        return self

    def filter_causal(self, X_seq_raw: np.ndarray) -> np.ndarray:
        Z = self._standardize(np.asarray(X_seq_raw, dtype=float))
        emit, log_max = self._scaled_emissions(Z)
        alpha, _, _ = self._forward_scaled(emit, log_max)
        return alpha


def _map_pred_to_multiplier(pred: np.ndarray, mu_tr: float, std_tr: float, beta: float) -> np.ndarray:
    """Smooth bounded multiplier centered at 1.0 when z=0, strictly in [0.30, 1.30]."""
    z = np.clip((pred - mu_tr) / max(std_tr, 1e-6), -4.0, 4.0)
    return np.clip(0.80 + 0.50 * np.tanh(beta * z + ARCTANH_04), 0.30, 1.30)


def build_stage3_feature_panel(
    panel: pd.DataFrame,
    ex_ret_df: pd.DataFrame,
    corr_arr: np.ndarray,
    asym_vols_df: pd.DataFrame,
    assets: List[str],
    horizon: int = 20,
) -> dict:
    """
    Build strictly causal Tier 3A (non-HMM) + Tier 3B (native carry) feature tensors
    and HMM raw observation tensors for all `assets`.
    Shape convention: (T, N) or (T, N, F) aligned to `panel.index`.
    """
    T = len(panel)
    N = len(assets)
    s3_df = compute_stage1_signal_variants(panel, assets=assets)["S3_Cont_MultiH_EMA5"]
    f_vals = s3_df[assets].values.astype(float)

    # Precompute cross-market correlation weather features from strictly causal corr_arr
    off_mask = ~np.eye(N, dtype=bool)
    mkt_avg_corr = np.array([float(np.mean(corr_arr[t][off_mask])) for t in range(T)], dtype=float)
    mkt_avg_corr_pct = (
        pd.Series(mkt_avg_corr).rolling(252, min_periods=60).rank(pct=True).fillna(0.5).values
    )
    i_spy = assets.index("SPY")
    i_hsi = assets.index("HSI")
    i_ust = assets.index("UST10Y")
    i_jpy = assets.index("USDJPY")
    i_hg = assets.index("HG1")
    i_gc = assets.index("GC1")
    stock_bond_corr = corr_arr[:, i_spy, i_ust].astype(float)

    # Global macro resonance series (uses only causal S3 signals at time t)
    f_clean = np.nan_to_num(f_vals, nan=0.0)
    macro_trend_breadth = np.mean(np.abs(f_clean), axis=1)
    r_on = (
        0.30 * 0.5 * (f_clean[:, i_spy] + f_clean[:, i_hsi])
        - 0.25 * f_clean[:, i_ust]
        + 0.20 * f_clean[:, i_jpy]
        + 0.25 * (f_clean[:, i_hg] - f_clean[:, i_gc])
    )
    macro_risk_on_abs = np.abs(r_on)

    # Class index lookup for same-class resonance
    class_peers: List[List[int]] = []
    for i, a in enumerate(assets):
        cls = ASSET_CLASS[a]
        peers = [j for j, b in enumerate(assets) if ASSET_CLASS[b] == cls and j != i]
        class_peers.append(peers)

    # Allocate feature arrays
    feat_non_hmm = np.full((T, N, len(TIER_3A_NON_HMM_COLS)), np.nan, dtype=float)
    carry_arr = np.zeros((T, N), dtype=float)
    hmm_obs_arr = np.full((T, N, 3), np.nan, dtype=float)

    # Native yield inputs for Tier 3B
    ust_yield = panel["UST10Y_yield_pct"].astype(float).values if "UST10Y_yield_pct" in panel.columns else np.zeros(T)
    tbill = panel["rate3m_lag1"].astype(float).values if "rate3m_lag1" in panel.columns else np.zeros(T)

    # Precompute volatility-normalized forward H-day excess returns (for training labels ONLY)
    ex_vals = ex_ret_df[assets].values.astype(float)
    log_ex_gross = np.log1p(np.clip(ex_vals, -0.99, 10.0))
    csum_ex = np.vstack([np.zeros((1, N)), np.cumsum(log_ex_gross, axis=0)])
    fwd_ret_h = np.full((T, N), np.nan, dtype=float)
    if T > horizon:
        fwd_ret_h[: T - horizon] = np.expm1(csum_ex[1 + horizon :] - csum_ex[1 : T - horizon + 1])

    vol_vals = asym_vols_df[assets].values.astype(float)
    vol_h = vol_vals * np.sqrt(float(horizon) / 252.0)

    for i, a in enumerate(assets):
        c = panel[f"{a}_Close"].astype(float)
        log_c = np.log(c)
        r1 = log_c.diff(1)
        sigma_d = r1.ewm(span=60, min_periods=20).std().clip(lower=1e-4)

        rv20 = (r1.rolling(20, min_periods=20).std() * np.sqrt(252.0)).clip(lower=1e-4)
        rv60_d = r1.rolling(60, min_periods=30).std().clip(lower=1e-4)
        rv120 = (r1.rolling(120, min_periods=60).std() * np.sqrt(252.0)).clip(lower=1e-4)

        # Kaufman Efficiency Ratio (20d)
        abs_step = r1.abs().rolling(20, min_periods=20).sum().clip(lower=1e-6)
        eff20 = ((log_c - log_c.shift(20)).abs() / abs_step).clip(0.0, 1.0)
        abs_ret_z = (r1.abs() / rv60_d).clip(0.0, 6.0)

        hmm_obs_arr[:, i, 0] = np.log(rv20.values)
        hmm_obs_arr[:, i, 1] = eff20.values
        hmm_obs_arr[:, i, 2] = abs_ret_z.values

        # Individual smoothed horizons for concordance & dispersion
        fs = apply_causal_ema(compute_single_horizon_continuous_signal(c, *HORIZON_SHORT), 5).values
        fm = apply_causal_ema(compute_single_horizon_continuous_signal(c, *HORIZON_MED), 5).values
        fl = apply_causal_ema(compute_single_horizon_continuous_signal(c, *HORIZON_SLOW), 5).values
        fi = f_vals[:, i]
        sgn = np.sign(np.nan_to_num(fi, nan=0.0))

        sig_abs = np.abs(fi)
        h_conc = sgn * (fs + fm + fl) / 3.0
        h_stack = np.vstack([fs, fm, fl])
        h_disp = np.std(h_stack, axis=0)

        # Overextension relative to MA120 aligned to trade direction
        ma120 = c.rolling(120, min_periods=120).mean()
        overext = sgn * ((log_c - np.log(ma120)) / (sigma_d * np.sqrt(120.0))).values
        overext = np.clip(overext, -4.0, 4.0)

        # Prior 60d ribbon tightness rank (strictly causal)
        ma20 = np.log(c.rolling(20, min_periods=20).mean())
        ma60 = np.log(c.rolling(60, min_periods=60).mean())
        ma120_l = np.log(ma120)
        rib = (pd.concat([ma20, ma60, ma120_l], axis=1).max(axis=1)
               - pd.concat([ma20, ma60, ma120_l], axis=1).min(axis=1)) / (sigma_d * np.sqrt(120.0))
        rib_prior = rib.rolling(60, min_periods=60).mean().shift(5)
        consol_tight = rib_prior.rolling(504, min_periods=126).rank(pct=True).fillna(0.5).values

        sig_mom_10d = pd.Series(sig_abs).diff(10).values
        vol_ratio = np.log((rv20 / rv120).clip(lower=0.1, upper=10.0)).values
        vol_pct_252 = rv20.rolling(252, min_periods=60).rank(pct=True).fillna(0.5).values

        peers = class_peers[i]
        if peers:
            same_res = sgn * np.mean(f_clean[:, peers], axis=1)
        else:
            same_res = np.zeros(T, dtype=float)

        # Fill Tier 3A non-HMM columns in exact TIER_3A_NON_HMM_COLS order
        feat_non_hmm[:, i, 0] = sig_abs
        feat_non_hmm[:, i, 1] = h_conc
        feat_non_hmm[:, i, 2] = h_disp
        feat_non_hmm[:, i, 3] = overext
        feat_non_hmm[:, i, 4] = consol_tight
        feat_non_hmm[:, i, 5] = sig_mom_10d
        feat_non_hmm[:, i, 6] = vol_ratio
        feat_non_hmm[:, i, 7] = vol_pct_252
        feat_non_hmm[:, i, 8] = eff20.values
        feat_non_hmm[:, i, 9] = same_res
        feat_non_hmm[:, i, 10] = macro_trend_breadth
        feat_non_hmm[:, i, 11] = macro_risk_on_abs
        feat_non_hmm[:, i, 12] = mkt_avg_corr_pct
        feat_non_hmm[:, i, 13] = stock_bond_corr

        # Tier 3B native carry (independent ablation; zero for equities/commodities)
        if a == "UST10Y":
            carry_arr[:, i] = sgn * np.clip((ust_yield - tbill) / 2.5, -2.0, 2.0)
        elif a == "USDJPY":
            carry_arr[:, i] = sgn * np.clip(tbill / 2.5, -2.0, 2.0)
        else:
            carry_arr[:, i] = 0.0

    # Volatility-normalized trade-aligned forward target (for training ONLY)
    sgn_all = np.sign(np.nan_to_num(f_vals, nan=0.0))
    y_reg = np.clip((sgn_all * fwd_ret_h) / np.maximum(vol_h, 1e-4), -3.0, 3.0)
    y_cls = (y_reg > 0.0).astype(float)
    y_cls[np.isnan(y_reg)] = np.nan

    return {
        "s3_df": s3_df,
        "f_vals": f_vals,
        "feat_non_hmm": feat_non_hmm,
        "carry_arr": carry_arr,
        "hmm_obs_arr": hmm_obs_arr,
        "y_reg": y_reg,
        "y_cls": y_cls,
    }


def compute_yearly_causal_hmm_weather(
    hmm_obs_arr: np.ndarray,
    years: np.ndarray,
    oos_years: List[int],
) -> Dict[int, np.ndarray]:
    """
    For each OOS year Y, fit 10 asset-local 3-state HMMs strictly on rows <= cutoff(Y-1)
    and run forward-only causal filtering up to the last row of year Y.
    Returns dict: Y -> array of shape (eval_end_idx + 1, N, 3) containing
                  [hmm_p_smooth, hmm_p_whipsaw, hmm_whipsaw_delta_5d].
    """
    _, N, _ = hmm_obs_arr.shape
    cache: Dict[int, np.ndarray] = {}

    for oos_year in oos_years:
        hist_idx = np.where(years < oos_year)[0]
        oos_idx = np.where(years == oos_year)[0]
        if len(hist_idx) == 0 or len(oos_idx) == 0:
            continue
        cutoff = int(hist_idx[-1])
        eval_end = int(oos_idx[-1])

        out = np.full((eval_end + 1, N, 3), np.nan, dtype=float)
        for i in range(N):
            obs_sub = hmm_obs_arr[: eval_end + 1, i, :]
            valid_mask = ~np.isnan(obs_sub).any(axis=1)
            valid_idx = np.where(valid_mask)[0]
            tr_mask = valid_mask[: cutoff + 1]
            X_tr = obs_sub[: cutoff + 1][tr_mask]
            if len(X_tr) < 120:
                continue
            hmm = LocalTrendWeatherHMM(n_states=3).fit(X_tr)
            probs = hmm.filter_causal(obs_sub[valid_mask])
            out[valid_idx, i, 0] = probs[:, 0]  # smooth
            out[valid_idx, i, 1] = probs[:, 2]  # whipsaw
            # Strict causal 5-row delta on asset i
            p_whip = pd.Series(out[:, i, 1])
            out[:, i, 2] = (p_whip - p_whip.shift(5)).values

        cache[int(oos_year)] = out

    return cache


def _fit_predict_model(
    model_family: str,
    cfg: dict,
    X_tr: np.ndarray,
    y_tr_reg: np.ndarray,
    y_tr_cls: np.ndarray,
    sw_tr: np.ndarray,
    X_ev: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Fit single regularized shallow model and return (pred_tr, pred_ev, raw_importance_or_coef)."""
    if model_family == "ridge":
        scaler = StandardScaler()
        Xtr_s = np.clip(scaler.fit_transform(X_tr), -5.0, 5.0)
        Xev_s = np.clip(scaler.transform(X_ev), -5.0, 5.0)
        m = Ridge(alpha=float(cfg["alpha"]))
        m.fit(Xtr_s, y_tr_reg, sample_weight=sw_tr)
        return m.predict(Xtr_s), m.predict(Xev_s), m.coef_.copy()
    elif model_family == "logistic":
        scaler = StandardScaler()
        Xtr_s = np.clip(scaler.fit_transform(X_tr), -5.0, 5.0)
        Xev_s = np.clip(scaler.transform(X_ev), -5.0, 5.0)
        m = LogisticRegression(C=float(cfg["C"]), max_iter=300, solver="lbfgs")
        m.fit(Xtr_s, (y_tr_cls > 0.5).astype(int), sample_weight=sw_tr)
        return m.decision_function(Xtr_s), m.decision_function(Xev_s), m.coef_[0].copy()
    elif model_family == "lgbm":
        m = lgb.LGBMRegressor(
            objective="huber",
            alpha=0.8,
            n_estimators=int(cfg["n_estimators"]),
            max_depth=int(cfg["max_depth"]),
            num_leaves=int(cfg["num_leaves"]),
            min_child_samples=300,
            learning_rate=0.03,
            subsample=0.75,
            subsample_freq=1,
            colsample_bytree=0.70,
            reg_alpha=5.0,
            reg_lambda=50.0,
            random_state=42,
            n_jobs=1,
            deterministic=True,
            verbose=-1,
        )
        m.fit(X_tr, y_tr_reg, sample_weight=sw_tr)
        imp = m.feature_importances_.astype(float)
        if np.sum(imp) > 0:
            imp = imp / np.sum(imp)
        return m.predict(X_tr), m.predict(X_ev), imp
    else:
        raise ValueError(f"Unknown model_family: {model_family}")


def _pool_active_rows(
    X_full: np.ndarray,
    f_vals: np.ndarray,
    y_reg: np.ndarray,
    y_cls: np.ndarray,
    t_indices: np.ndarray,
    active_th: float = 0.05,
    require_label: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Flatten (time, asset) slice into active pooled observations with equal per-asset weights."""
    X_sub = X_full[t_indices]  # (L, N, F)
    f_sub = f_vals[t_indices]
    yr_sub = y_reg[t_indices]
    yc_sub = y_cls[t_indices]
    L, N, F = X_sub.shape

    valid = (~np.isnan(X_sub).any(axis=2)) & (~np.isnan(f_sub)) & (np.abs(f_sub) >= active_th)
    if require_label:
        valid = valid & (~np.isnan(yr_sub)) & (~np.isnan(yc_sub))

    ti_local, ai_local = np.where(valid)
    X_flat = X_sub[ti_local, ai_local]
    yr_flat = yr_sub[ti_local, ai_local]
    yc_flat = yc_sub[ti_local, ai_local]

    # Equal per-asset sample weight balancing so no single asset dominates
    sw = np.ones(len(ai_local), dtype=float)
    if len(ai_local) > 0:
        counts = np.bincount(ai_local, minlength=N).astype(float)
        nonzero = counts > 0
        target = float(len(ai_local)) / float(np.sum(nonzero))
        for i in range(N):
            if counts[i] > 0:
                sw[ai_local == i] = target / counts[i]
    return X_flat, yr_flat, yc_flat, sw, ai_local


def run_pooled_meta_sizing(
    dates: pd.Series,
    bundle: dict,
    hmm_cache: Dict[int, np.ndarray],
    assets: List[str],
    model_family: str = "ridge",
    use_carry: bool = False,
    first_oos_year: int = 2004,
    horizon: int = 20,
    purge_gap: int = 25,
    active_th: float = 0.05,
    ema_span: int = 5,
) -> dict:
    """
    Execute Purged & Embargoed Pooled Expanding Walk-Forward Meta-Sizing.
    Returns dict with `mult_df`, `sized_sig_df`, `yearly_logs`, `avg_inner_cv`,
    `feature_cols`, `feature_summary`, and `symmetry_audit`.
    """
    dt_years = pd.to_datetime(dates).dt.year.values
    oos_years = sorted(int(y) for y in np.unique(dt_years) if y >= first_oos_year)

    f_vals = bundle["f_vals"]
    feat_non_hmm = bundle["feat_non_hmm"]
    carry_arr = bundle["carry_arr"]
    y_reg = bundle["y_reg"]
    y_cls = bundle["y_cls"]
    T, N = f_vals.shape
    feat_cols = list(TIER_3B_COLS if use_carry else TIER_3A_COLS)

    if model_family == "ridge":
        cfgs = [{"alpha": 200.0}, {"alpha": 1000.0}, {"alpha": 4000.0}]
    elif model_family == "logistic":
        cfgs = [{"C": 0.005}, {"C": 0.02}, {"C": 0.1}]
    elif model_family == "lgbm":
        cfgs = [
            {"max_depth": 2, "num_leaves": 4, "n_estimators": 60},
            {"max_depth": 3, "num_leaves": 6, "n_estimators": 60},
        ]
    else:
        raise ValueError(f"Unknown model_family: {model_family}")
    betas = [0.35, 0.65]

    mult_raw_oos = np.full((T, N), np.nan, dtype=float)
    mult_smooth_oos = np.full((T, N), 1.0, dtype=float)
    ema_alpha = 2.0 / (float(ema_span) + 1.0)
    prev_ema = np.ones(N, dtype=float)

    yearly_logs = []
    feat_accum = np.zeros(len(feat_cols), dtype=float)
    feat_count = 0

    for oos_year in oos_years:
        if oos_year not in hmm_cache:
            continue
        hist_idx = np.where(dt_years < oos_year)[0]
        oos_idx = np.where(dt_years == oos_year)[0]
        if len(hist_idx) < 400 or len(oos_idx) == 0:
            continue

        cutoff = int(hist_idx[-1])
        eval_end = int(oos_idx[-1])
        hmm_slice = hmm_cache[oos_year]  # (eval_end+1, N, 3)

        if use_carry:
            X_full = np.concatenate(
                [feat_non_hmm[: eval_end + 1], hmm_slice, carry_arr[: eval_end + 1, :, None]], axis=2
            )
        else:
            X_full = np.concatenate([feat_non_hmm[: eval_end + 1], hmm_slice], axis=2)

        # Strictly purged training timeline: t + horizon <= cutoff
        max_tr_t = cutoff - horizon
        tr_timeline = np.arange(0, max_tr_t + 1)

        # Find first valid date with sufficient pooled active samples for inner expanding CV
        f_valid_dates = np.where(
            np.sum((~np.isnan(X_full[tr_timeline]).any(axis=2)) & (np.abs(f_vals[tr_timeline]) >= active_th) & (~np.isnan(y_reg[tr_timeline])), axis=1) >= 3
        )[0]
        if len(f_valid_dates) < 400:
            continue

        t0_valid = int(f_valid_dates[0])
        t_end_valid = int(f_valid_dates[-1])
        span = t_end_valid - t0_valid + 1
        init_end = t0_valid + max(250, int(0.35 * span))
        splits = np.linspace(init_end, t_end_valid + 1, 5, dtype=int)

        best_obj = -1e9
        best_cfg = cfgs[0]
        best_beta = betas[0]

        for cfg in cfgs:
            oof_m_by_beta = {b: [] for b in betas}
            oof_y_list = []
            for fold in range(4):
                v_start, v_end = int(splits[fold]), int(splits[fold + 1])
                tr_end = v_start - purge_gap
                if tr_end <= t0_valid + 180 or v_end <= v_start:
                    continue
                X_tr, yr_tr, yc_tr, sw_tr, _ = _pool_active_rows(
                    X_full, f_vals, y_reg, y_cls, np.arange(t0_valid, tr_end), active_th, True
                )
                X_va, yr_va, yc_va, _, _ = _pool_active_rows(
                    X_full, f_vals, y_reg, y_cls, np.arange(v_start, v_end), active_th, True
                )
                if len(X_tr) < 500 or len(X_va) < 100:
                    continue
                pred_tr, pred_va, _ = _fit_predict_model(model_family, cfg, X_tr, yr_tr, yc_tr, sw_tr, X_va)
                mu_p = float(np.mean(pred_tr))
                sd_p = float(np.std(pred_tr, ddof=1))
                oof_y_list.append(yr_va)
                for b in betas:
                    oof_m_by_beta[b].append(_map_pred_to_multiplier(pred_va, mu_p, sd_p, b))

            if not oof_y_list:
                continue
            y_oof = np.concatenate(oof_y_list)
            for b in betas:
                m_oof = np.concatenate(oof_m_by_beta[b])
                pnl_oof = m_oof * y_oof
                sd_oof = float(np.std(pnl_oof, ddof=1))
                obj = float(np.mean(pnl_oof) / sd_oof) if sd_oof > 1e-8 else -10.0
                if obj > best_obj:
                    best_obj = obj
                    best_cfg = cfg
                    best_beta = b

        # Final causal fit on ALL purged training rows <= cutoff - H
        X_tr_all, yr_all, yc_all, sw_all, _ = _pool_active_rows(
            X_full, f_vals, y_reg, y_cls, np.arange(t0_valid, max_tr_t + 1), active_th, True
        )
        if len(X_tr_all) < 500:
            continue

        # Predict on OOS year (all valid feature rows; flat rows default to m=1.0)
        oos_X = X_full[oos_idx]  # (Loos, N, F)
        Loos = len(oos_idx)
        valid_oos = ~np.isnan(oos_X).any(axis=2)
        ti_o, ai_o = np.where(valid_oos)
        X_ev_flat = oos_X[ti_o, ai_o]

        pred_tr_all, pred_oos_flat, f_imp = _fit_predict_model(
            model_family, best_cfg, X_tr_all, yr_all, yc_all, sw_all, X_ev_flat
        )
        mu_all = float(np.mean(pred_tr_all))
        sd_all = float(np.std(pred_tr_all, ddof=1))
        m_oos_flat = _map_pred_to_multiplier(pred_oos_flat, mu_all, sd_all, best_beta)

        m_year_raw = np.ones((Loos, N), dtype=float)
        m_year_raw[ti_o, ai_o] = m_oos_flat
        mult_raw_oos[oos_idx] = m_year_raw

        # Causal EMA smoothing seamless across year boundary
        for k in range(Loos):
            t_glob = int(oos_idx[k])
            for i in range(N):
                val = float(m_year_raw[k, i])
                if not valid_oos[k, i] or np.isnan(f_vals[t_glob, i]) or abs(f_vals[t_glob, i]) < active_th:
                    # Gently decay toward neutral 1.0 when inactive
                    prev_ema[i] = ema_alpha * 1.0 + (1.0 - ema_alpha) * prev_ema[i]
                else:
                    prev_ema[i] = ema_alpha * val + (1.0 - ema_alpha) * prev_ema[i]
                mult_smooth_oos[t_glob, i] = prev_ema[i]

        if f_imp is not None:
            feat_accum += f_imp
            feat_count += 1

        yearly_logs.append(
            {
                "oos_year": int(oos_year),
                "train_rows": int(len(X_tr_all)),
                "best_cfg": str(best_cfg),
                "best_beta": float(best_beta),
                "inner_cv_obj": round(float(best_obj), 4),
                "oos_mean_m": round(float(np.mean(m_oos_flat)), 4),
                "oos_std_m": round(float(np.std(m_oos_flat)), 4),
            }
        )

    mult_df = pd.DataFrame(mult_smooth_oos, index=dates.index, columns=assets)
    sized_sig_df = pd.DataFrame(
        np.clip(f_vals * mult_smooth_oos, -1.30, 1.30), index=dates.index, columns=assets
    )

    # Symmetry audit strictly on OOS active observations
    oos_mask = dt_years >= first_oos_year
    m_o = mult_smooth_oos[oos_mask]
    f_o = f_vals[oos_mask]
    long_vals = m_o[(~np.isnan(f_o)) & (f_o >= active_th)]
    short_vals = m_o[(~np.isnan(f_o)) & (f_o <= -active_th)]

    cls_stats = {}
    for cls in ["Equity", "Bond", "FX", "Commodity"]:
        idxs = [i for i, a in enumerate(assets) if ASSET_CLASS[a] == cls]
        vals = []
        for i in idxs:
            fi = f_o[:, i]
            mi = m_o[:, i]
            vals.append(mi[(~np.isnan(fi)) & (np.abs(fi) >= active_th)])
        arr = np.concatenate(vals) if vals else np.array([1.0])
        cls_stats[cls] = {
            "mean": round(float(np.mean(arr)), 4),
            "std": round(float(np.std(arr)), 4),
            "q25": round(float(np.percentile(arr, 25)), 4),
            "q75": round(float(np.percentile(arr, 75)), 4),
            "n_obs": int(len(arr)),
        }

    symmetry_audit = {
        "long": {
            "mean": round(float(np.mean(long_vals)), 4) if len(long_vals) else 1.0,
            "std": round(float(np.std(long_vals)), 4) if len(long_vals) else 0.0,
            "q25": round(float(np.percentile(long_vals, 25)), 4) if len(long_vals) else 1.0,
            "q75": round(float(np.percentile(long_vals, 75)), 4) if len(long_vals) else 1.0,
            "n_obs": int(len(long_vals)),
        },
        "short": {
            "mean": round(float(np.mean(short_vals)), 4) if len(short_vals) else 1.0,
            "std": round(float(np.std(short_vals)), 4) if len(short_vals) else 0.0,
            "q25": round(float(np.percentile(short_vals, 25)), 4) if len(short_vals) else 1.0,
            "q75": round(float(np.percentile(short_vals, 75)), 4) if len(short_vals) else 1.0,
            "n_obs": int(len(short_vals)),
        },
        "by_class": cls_stats,
        "long_minus_short_mean": round(
            float((np.mean(long_vals) - np.mean(short_vals)) if len(long_vals) and len(short_vals) else 0.0), 4
        ),
    }

    feat_summary = (
        pd.Series(feat_accum / max(feat_count, 1), index=feat_cols)
        .sort_values(key=np.abs, ascending=False)
        .to_dict()
    )
    avg_inner_cv = float(np.mean([lg["inner_cv_obj"] for lg in yearly_logs])) if yearly_logs else 0.0

    return {
        "mult_df": mult_df,
        "sized_sig_df": sized_sig_df,
        "yearly_logs": yearly_logs,
        "avg_inner_cv": round(avg_inner_cv, 4),
        "feature_cols": feat_cols,
        "feature_summary": {k: round(float(v), 5) for k, v in feat_summary.items()},
        "symmetry_audit": symmetry_audit,
    }

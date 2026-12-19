"""
Flexible Route 1 Rule-M1 Meta-Labeling Engine (`src/strategies_route1_fullauth.py`):
  - Model 1 is ALWAYS Zero-Training Pure Human Vibe Rules (`human_rule_strategy`).
  - Supports TWO Model 2 authority modes:
      1. `authority="veto_only"`     : Confirm / Half-Cut / Veto ONLY (no reverse, no solo entry)
      2. `authority="full_override"` : FULL Override Authority — Confirm, Veto, Reverse (L<->S),
                                       and Solo-Enter (Flat -> Long/Short) across {-1, -0.5, 0, +0.5, +1}!
  - Supports TWO Causal 3-State HMM modes:
      1. `hmm_mode="local"`         : Pure local OHLCV 4-channel HMM (zero external macro)
      2. `hmm_mode="country_macro"` : Country-specific causal HMM (US credit+VIX / JP USDJPY / HK CNY+HKD)
  - Supports T-Bill-aware validation objective (`cash_earns_rf=True/False`) matching backtest accounting!
"""
import warnings
from typing import Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd

from hmm_regime import HMM_FEATURE_COLS, HMM_OBS_COLS, build_hmm_observations
from strategies import (
    SymmetricTierParams,
    human_rule_strategy,
    map_symmetric_kelly_to_positions,
)
from strategies_route1_meta import (
    LOCAL_ATR_COLS,
    LOCAL_HMM_OBS_COLS,
    build_local_hmm_observations,
    fit_and_filter_custom_hmm_slice,
    smooth_meta_scores_by_side,
)
from strategies_v2 import build_purged_sharpe_and_vol_labels
from strategies_v3_meta import MetaTierParams, map_meta_scores_to_positions

warnings.filterwarnings("ignore", message="X does not have valid feature names")


COUNTRY_HMM_OBS_COLS = {
    "spy": list(HMM_OBS_COLS),
    "n225": ["hmm_obs_ret1d", "hmm_obs_log_natr14", "hmm_obs_jp_fx_stress", "hmm_obs_dd60"],
    "hsi": ["hmm_obs_ret1d", "hmm_obs_log_natr14", "hmm_obs_hk_fx_stress", "hmm_obs_dd60"],
}


def build_country_hmm_observations(df: pd.DataFrame, market: str) -> pd.DataFrame:
    """
    Build 4-channel country-specific causal HMM observations matching CausalGaussianHMM's
    canonical stress centroid: stress = Z[:, 1] + Z[:, 3] + Z[:, 2] - 0.5 * Z[:, 0].
    """
    mkey = market.lower()
    if mkey == "spy":
        return build_hmm_observations(df)

    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    natr14 = (tr.rolling(14, min_periods=14).mean() / close).clip(lower=1e-4)
    dd60 = -(close / close.rolling(60, min_periods=20).max() - 1.0).clip(upper=0.0)

    if mkey == "n225":
        # Yen surge (usdjpy drops -> shock < 0) = Carry Unwind stress -> negate so higher = stress!
        fx_stress = -df["jp_usdjpy_shock_20d"].astype(float)
        return pd.DataFrame(
            {
                "hmm_obs_ret1d": np.log(close / prev_close),
                "hmm_obs_log_natr14": np.log(natr14),
                "hmm_obs_jp_fx_stress": fx_stress,
                "hmm_obs_dd60": dd60,
            },
            index=df.index,
        )
    elif mkey == "hsi":
        # CNY weakening (shock > 0) + HKD weak-side outflow (shock > 0) -> higher = stress!
        fx_stress = 0.5 * df["hk_usdcny_shock_20d"].astype(float) + 0.5 * df["hk_usdhkd_shock_20d"].astype(float)
        return pd.DataFrame(
            {
                "hmm_obs_ret1d": np.log(close / prev_close),
                "hmm_obs_log_natr14": np.log(natr14),
                "hmm_obs_hk_fx_stress": fx_stress,
                "hmm_obs_dd60": dd60,
            },
            index=df.index,
        )
    raise ValueError(f"Unsupported market: {market!r}")


def compute_m1_days_in_state(p1_side: np.ndarray) -> np.ndarray:
    """Strictly causal log1p count of consecutive trading days in the current Model 1 side."""
    n = len(p1_side)
    days = np.zeros(n, dtype=float)
    run = 0
    prev = 999.0
    for t in range(n):
        s = float(p1_side[t])
        if np.isnan(s):
            run = 0
            prev = 999.0
        elif s == prev:
            run += 1
        else:
            run = 1
            prev = s
        days[t] = np.log1p(run)
    return days


def evaluate_tbill_validation_score(
    pos: np.ndarray,
    ret: np.ndarray,
    rf_daily: np.ndarray,
    cash_earns_rf: bool = True,
    cost_rate: float = 0.0003,
) -> float:
    """
    Validation objective consistent with backtest cash accounting & Excess Sharpe over 13W T-Bill.
    """
    held = np.roll(pos, 1)
    held[0] = 0.0
    turnover = np.abs(pos - held)
    idle_w = np.maximum(0.0, 1.0 - np.abs(held)) if cash_earns_rf else np.zeros(len(held), dtype=float)
    net_r = held * ret + idle_w * rf_daily - turnover * cost_rate
    ex_r = net_r - rf_daily

    sd_ex = np.std(ex_r, ddof=1)
    if sd_ex < 1e-8:
        return -10.0
    ex_sharpe = (np.mean(ex_r) / sd_ex) * np.sqrt(252.0)

    eq = np.cumprod(1.0 + net_r)
    max_dd = abs(np.min(eq / np.maximum.accumulate(eq) - 1.0))
    years = len(net_r) / 252.0
    cagr = eq[-1] ** (1.0 / years) - 1.0 if eq[-1] > 0 else -1.0
    calmar = cagr / max(max_dd, 0.08)

    mkt_eq = np.cumprod(1.0 + ret)
    mkt_dd = mkt_eq / np.maximum.accumulate(mkt_eq) - 1.0
    stress = mkt_dd < -0.10
    if np.sum(stress) > 30:
        rs = ex_r[stress]
        sds = np.std(rs, ddof=1)
        crisis_ex_sh = (np.mean(rs) / sds) * np.sqrt(252.0) if sds > 1e-8 else 0.0
    else:
        crisis_ex_sh = 0.0

    penalty = 0.0
    if np.std(held) < 0.10 or np.mean(held < 0.99) < 0.15:
        penalty += 1.5
    if np.mean(np.abs(held)) < 0.15:
        penalty += 1.5
    ann_reb = np.sum(turnover > 1e-9) / years
    if ann_reb > 35.0:
        penalty += 0.025 * (ann_reb - 35.0)

    return 0.50 * ex_sharpe + 0.30 * min(calmar, 3.0) + 0.20 * crisis_ex_sh - penalty


def select_veto_plateau_tbill(
    p1_side: np.ndarray,
    meta_smooth_scores: np.ndarray,
    ret: np.ndarray,
    rf_daily: np.ndarray,
    cash_earns_rf: bool,
    cost_rate: float = 0.0003,
) -> Tuple[MetaTierParams, float]:
    th_full_vals = [0.35, 0.50, 0.65, 0.80, 0.95]
    th_half_vals = [0.00, 0.12, 0.25, 0.38]
    n_f, n_h = len(th_full_vals), len(th_half_vals)

    raw_grid = np.full((n_f, n_h), -10.0, dtype=float)
    for i, tf in enumerate(th_full_vals):
        for j, th in enumerate(th_half_vals):
            if th >= tf - 0.12:
                continue
            cand = MetaTierParams(th_full=tf, th_half=th, hysteresis=0.05)
            pos_cand = map_meta_scores_to_positions(p1_side, meta_smooth_scores, cand, init_pos=0.0)
            raw_grid[i, j] = evaluate_tbill_validation_score(
                pos_cand, ret, rf_daily, cash_earns_rf=cash_earns_rf, cost_rate=cost_rate
            )

    best_p, best_i, best_j = -1e9, 1, 1
    for i in range(n_f):
        for j in range(n_h):
            if raw_grid[i, j] <= -9.0:
                continue
            sub = raw_grid[max(0, i - 1) : min(n_f, i + 2), max(0, j - 1) : min(n_h, j + 2)]
            v = sub[sub > -9.0]
            if len(v) == 0:
                continue
            ps = float(np.mean(v) - 0.50 * np.std(v))
            if ps > best_p:
                best_p, best_i, best_j = ps, i, j

    return MetaTierParams(th_full=th_full_vals[best_i], th_half=th_half_vals[best_j], hysteresis=0.05), best_p


def select_fullauth_plateau_tbill(
    smooth_scores: np.ndarray,
    ret: np.ndarray,
    rf_daily: np.ndarray,
    cash_earns_rf: bool,
    cost_rate: float = 0.0003,
) -> Tuple[SymmetricTierParams, float]:
    th_full_vals = [0.45, 0.60, 0.75, 0.90, 1.08]
    th_half_vals = [0.12, 0.22, 0.34, 0.46]
    n_f, n_h = len(th_full_vals), len(th_half_vals)

    raw_grid = np.full((n_f, n_h), -10.0, dtype=float)
    for i, tf in enumerate(th_full_vals):
        for j, th in enumerate(th_half_vals):
            if th >= tf - 0.12:
                continue
            cand = SymmetricTierParams(th_full=tf, th_half=th, hysteresis=0.07)
            pos_cand = map_symmetric_kelly_to_positions(smooth_scores, cand, init_pos=0.0)
            raw_grid[i, j] = evaluate_tbill_validation_score(
                pos_cand, ret, rf_daily, cash_earns_rf=cash_earns_rf, cost_rate=cost_rate
            )

    best_p, best_i, best_j = -1e9, 1, 1
    for i in range(n_f):
        for j in range(n_h):
            if raw_grid[i, j] <= -9.0:
                continue
            sub = raw_grid[max(0, i - 1) : min(n_f, i + 2), max(0, j - 1) : min(n_h, j + 2)]
            v = sub[sub > -9.0]
            if len(v) == 0:
                continue
            ps = float(np.mean(v) - 0.50 * np.std(v))
            if ps > best_p:
                best_p, best_i, best_j = ps, i, j

    return SymmetricTierParams(th_full=th_full_vals[best_i], th_half=th_half_vals[best_j], hysteresis=0.07), best_p


class WalkForwardRuleM1FlexibleMeta:
    """
    Unified Rule-M1 + Causal HMM + Flexible-Authority Model 2 Walk-Forward Strategy.
    Model 1 is strictly zero-training `human_rule_strategy`.
    """

    M2_SPECS = [
        {"horizon": 5, "max_depth": 2, "num_leaves": 4, "min_child_samples": 65, "n_estimators": 65, "lr": 0.03, "bal": 0.0, "seed_off": 101},
        {"horizon": 5, "max_depth": 3, "num_leaves": 6, "min_child_samples": 95, "n_estimators": 65, "lr": 0.025, "bal": 0.20, "seed_off": 102},
        {"horizon": 15, "max_depth": 2, "num_leaves": 4, "min_child_samples": 65, "n_estimators": 70, "lr": 0.03, "bal": 0.0, "seed_off": 103},
        {"horizon": 15, "max_depth": 3, "num_leaves": 6, "min_child_samples": 95, "n_estimators": 70, "lr": 0.025, "bal": 0.20, "seed_off": 104},
        {"horizon": 30, "max_depth": 2, "num_leaves": 4, "min_child_samples": 70, "n_estimators": 70, "lr": 0.03, "bal": 0.0, "seed_off": 105},
        {"horizon": 30, "max_depth": 3, "num_leaves": 6, "min_child_samples": 95, "n_estimators": 70, "lr": 0.025, "bal": 0.20, "seed_off": 106},
    ]

    VETO_M1_COLS = ["m1_side", "m1_conviction", "box_tightness_ratio", "mouth_fan_60_120"]
    FULLAUTH_M1_COLS = [
        "m1_pos",
        "m1_side",
        "m1_conviction",
        "m1_days_in_state",
        "box_tightness_ratio",
        "mouth_fan_60_120",
        "ang_ma20_5",
        "ang_ma60_20",
        "z_dist_p_ma20",
        "z_dist_deduct20",
    ]

    def __init__(
        self,
        market: str,
        feature_groups: Dict[str, List[str]],
        authority: str = "full_override",
        hmm_mode: str = "country_macro",
        cash_earns_rf: bool = True,
        first_oos_year: int = 2004,
        cost_rate: float = 0.0003,
        seed: int = 42,
        hmm_cache: Optional[Dict[Tuple[str, int, int], pd.DataFrame]] = None,
    ):
        if authority not in ("veto_only", "full_override"):
            raise ValueError(f"Invalid authority={authority!r}")
        if hmm_mode not in ("local", "country_macro"):
            raise ValueError(f"Invalid hmm_mode={hmm_mode!r}")

        self.market = market.lower()
        self.feature_groups = feature_groups
        self.authority = authority
        self.hmm_mode = hmm_mode
        self.cash_earns_rf = cash_earns_rf
        self.first_oos_year = first_oos_year
        self.cost_rate = cost_rate
        self.seed = seed
        self.hmm_cache = hmm_cache

        self.macro_cols = (
            list(LOCAL_ATR_COLS)
            if self.hmm_mode == "local"
            else list(self.feature_groups.get("country_macro", []))
        )
        self.optional_nan_cols = set(self.feature_groups.get("optional_nan_cols", []))
        self.m1_context_cols = (
            list(self.VETO_M1_COLS) if self.authority == "veto_only" else list(self.FULLAUTH_M1_COLS)
        )
        self.meta_feature_cols = list(HMM_FEATURE_COLS) + self.macro_cols + self.m1_context_cols
        self.req_non_nan_cols = [
            c for c in (self.macro_cols + [k for k in self.m1_context_cols if not k.startswith("m1_")])
            if c not in self.optional_nan_cols
        ]
        # Indices in X_meta_all that must be non-NaN during training (optional HKMA columns excluded)
        self.req_meta_idx = [
            i for i, c in enumerate(self.meta_feature_cols) if c not in self.optional_nan_cols
        ]
        self.use_live_vix_risk = (self.market == "spy") and (self.hmm_mode == "country_macro")

        self.yearly_logs: List[Dict] = []
        self.meta_feature_importances_: Optional[pd.Series] = None
        self.avg_inner_cv_score_: float = 0.0

    def _fit_tree(
        self, X: np.ndarray, y: np.ndarray, spec: Dict, sample_weight: Optional[np.ndarray] = None
    ) -> lgb.LGBMRegressor:
        model = lgb.LGBMRegressor(
            objective="huber",
            alpha=1.0,
            n_estimators=spec["n_estimators"],
            max_depth=spec["max_depth"],
            num_leaves=spec["num_leaves"],
            min_child_samples=spec["min_child_samples"],
            learning_rate=spec["lr"],
            subsample=0.75,
            subsample_freq=1,
            colsample_bytree=0.80 if self.authority == "full_override" else 0.85,
            reg_alpha=2.0,
            reg_lambda=8.0,
            monotone_constraints=None,
            random_state=self.seed + spec["seed_off"],
            n_jobs=1,
            deterministic=True,
            verbose=-1,
        )
        model.fit(X, y, sample_weight=sample_weight)
        return model

    @staticmethod
    def _regime_weights(y: np.ndarray, bal: float) -> Optional[np.ndarray]:
        if bal <= 0.0:
            return None
        w = np.ones(len(y), dtype=float)
        pos = y > 0.0
        neg = ~pos
        np_c, nn_c = np.sum(pos), np.sum(neg)
        if np_c > 0 and nn_c > 0:
            tot = len(y)
            w[pos] = (1.0 - bal) + bal * (0.5 * tot / np_c)
            w[neg] = (1.0 - bal) + bal * (0.5 * tot / nn_c)
        return w

    def _fit_predict_m2_ensemble(
        self,
        X_meta_all: np.ndarray,
        p1_side_all: np.ndarray,
        labels_by_h: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]],
        train_row_mask: np.ndarray,
        train_max_row_idx: int,
        X_target: np.ndarray,
        sigma_live_target: np.ndarray,
        collect_imp: bool = False,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        preds_accum = np.zeros(len(X_target), dtype=float)
        imp_accum = np.zeros(X_meta_all.shape[1], dtype=float) if collect_imp else None
        valid_models = 0

        req_valid_meta = ~np.isnan(X_meta_all[: train_max_row_idx + 1][:, self.req_meta_idx]).any(axis=1)

        for spec in self.M2_SPECS:
            h = spec["horizon"]
            sh_arr, _, m_arr = labels_by_h[h]
            limit = train_max_row_idx - h
            if limit < 200:
                continue
            tr_idx = np.where(
                m_arr[: limit + 1]
                & train_row_mask[: limit + 1]
                & req_valid_meta[: limit + 1]
            )[0]
            if len(tr_idx) < 160:
                continue

            if self.authority == "veto_only":
                # Direction-aligned Meta target (active proposals only)
                y_target = p1_side_all[tr_idx] * sh_arr[tr_idx]
            else:
                # Signed Forward Realized Sharpe across ALL days (allows solo-entry & reversal!)
                y_target = sh_arr[tr_idx]

            w_tr = self._regime_weights(y_target, spec["bal"])
            m_meta = self._fit_tree(X_meta_all[tr_idx], y_target, spec, sample_weight=w_tr)
            preds_accum += m_meta.predict(X_target)
            if collect_imp and imp_accum is not None:
                imp_accum += m_meta.feature_importances_ / max(1.0, np.sum(m_meta.feature_importances_))
            valid_models += 1

        if valid_models == 0:
            return np.zeros(len(X_target), dtype=float), imp_accum
        if collect_imp and imp_accum is not None:
            imp_accum /= valid_models
        return (preds_accum / valid_models) / np.clip(sigma_live_target, 0.08, 0.90), imp_accum

    def _get_hmm_slice(
        self, obs_df: pd.DataFrame, obs_cols: List[str], train_end_idx: int, eval_end_idx: int
    ) -> pd.DataFrame:
        key = (f"{self.market}_{self.hmm_mode}", int(train_end_idx), int(eval_end_idx))
        if self.hmm_cache is not None and key in self.hmm_cache:
            return self.hmm_cache[key]
        res = fit_and_filter_custom_hmm_slice(
            obs_df, obs_cols=obs_cols, train_end_idx=train_end_idx, eval_end_idx=eval_end_idx
        )
        if self.hmm_cache is not None:
            self.hmm_cache[key] = res
        return res

    def _assemble_meta_matrix(
        self,
        df_slice: pd.DataFrame,
        hmm_slice: pd.DataFrame,
        p1_pos: np.ndarray,
        p1_side: np.ndarray,
        m1_conv: np.ndarray,
        m1_days: np.ndarray,
    ) -> np.ndarray:
        cols_data = {}
        for c in HMM_FEATURE_COLS:
            cols_data[c] = hmm_slice[c].values
        for c in self.macro_cols:
            cols_data[c] = df_slice[c].values
        cols_data["m1_pos"] = p1_pos
        cols_data["m1_side"] = p1_side
        cols_data["m1_conviction"] = m1_conv
        cols_data["m1_days_in_state"] = m1_days
        for c in self.m1_context_cols:
            if not c.startswith("m1_"):
                cols_data[c] = df_slice[c].values
        return np.column_stack([cols_data[c] for c in self.meta_feature_cols]).astype(float)

    def fit_predict_walk_forward(
        self, df: pd.DataFrame, label_shuffle_seed: Optional[int] = None
    ) -> pd.DataFrame:
        dates = pd.to_datetime(df["Date"])
        years = dates.dt.year.values
        close = df["Close"].values.astype(float)
        true_ret = pd.Series(close).pct_change().fillna(0.0).values
        rf_daily = (
            (df["rate3m_lag1"].astype(float).fillna(0.0).values / 100.0) / 252.0
            if "rate3m_lag1" in df.columns
            else np.zeros(len(df), dtype=float)
        )

        # Zero-training, strictly causal Pure Human Rules Model 1
        p1_pos_all = human_rule_strategy(df).values.astype(float)
        p1_side_all = np.sign(p1_pos_all)
        m1_conv_all = np.abs(p1_pos_all)
        m1_days_all = compute_m1_days_in_state(p1_side_all)

        rv20 = np.clip(np.nan_to_num(df["realized_vol_20_ann"].values.astype(float), nan=0.16), 0.08, 0.90)
        if self.use_live_vix_risk and "vix_close" in df.columns:
            vix_dec = np.clip(np.nan_to_num(df["vix_close"].values.astype(float) / 100.0, nan=0.16), 0.08, 0.90)
            sigma_live_all = 0.60 * rv20 + 0.40 * vix_dec
        else:
            sigma_live_all = rv20

        base_valid = ~np.isnan(df[self.req_non_nan_cols].values.astype(float)).any(axis=1)
        if self.hmm_mode == "local":
            obs_df = build_local_hmm_observations(df)
            obs_cols = list(LOCAL_HMM_OBS_COLS)
        else:
            obs_df = build_country_hmm_observations(df, self.market)
            obs_cols = list(COUNTRY_HMM_OBS_COLS[self.market])
        obs_valid = ~obs_df[obs_cols].isna().any(axis=1).values
        all_valid = base_valid & obs_valid

        n = len(df)
        out = pd.DataFrame(
            {
                "pos": np.full(n, np.nan, dtype=float),
                "score": np.full(n, np.nan, dtype=float),
                "p1_pos": p1_pos_all,
                "p1_side": p1_side_all,
                "hmm_prob_calm": np.full(n, np.nan, dtype=float),
                "hmm_prob_choppy": np.full(n, np.nan, dtype=float),
                "hmm_prob_crisis": np.full(n, np.nan, dtype=float),
            },
            index=df.index,
        )

        unique_oos_years = sorted(y for y in np.unique(years) if y >= self.first_oos_year)
        m2_imp_global = pd.Series(0.0, index=self.meta_feature_cols, dtype=float)
        imp_years = 0
        inner_scores: List[float] = []

        ema_alpha = 0.50 if self.authority == "veto_only" else 0.45
        running_ema: Optional[float] = None
        prev_p1_side: float = 0.0
        prev_pos: float = 0.0

        rng_perm = np.random.default_rng(label_shuffle_seed) if label_shuffle_seed is not None else None
        self.yearly_logs = []

        for oos_year in unique_oos_years:
            hist_indices = np.where(years < oos_year)[0]
            oos_indices = np.where(years == oos_year)[0]
            if len(hist_indices) == 0 or len(oos_indices) == 0:
                continue

            cutoff_idx = int(hist_indices[-1])
            oos_end_idx = int(oos_indices[-1])

            hist_ret = true_ret[: cutoff_idx + 1].copy()
            if rng_perm is not None:
                n_blocks = int(np.ceil(len(hist_ret) / 21))
                signs = np.repeat(rng_perm.choice([-1.0, 1.0], size=n_blocks), 21)[: len(hist_ret)]
                hist_ret = hist_ret * signs

            labels_raw: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
            for h in (5, 15, 30):
                sh_h, vol_h, m_h = build_purged_sharpe_and_vol_labels(hist_ret, h, cutoff_idx)
                labels_raw[h] = (sh_h, vol_h, m_h & all_valid[: cutoff_idx + 1])

            valid_15_idx = np.where(labels_raw[15][2])[0]
            if len(valid_15_idx) < 650:
                continue

            if self.authority == "veto_only":
                train_row_mask = all_valid[: cutoff_idx + 1] & (p1_side_all[: cutoff_idx + 1] != 0.0)
            else:
                train_row_mask = all_valid[: cutoff_idx + 1].copy()

            first_valid = int(valid_15_idx[0])
            usable_span = cutoff_idx - first_valid
            init_end = first_valid + max(550, int(0.35 * usable_span))
            bounds = np.linspace(init_end, cutoff_idx + 1, 5, dtype=int)

            m2_oof_raw = np.full(cutoff_idx + 1, np.nan, dtype=float)
            for b in range(4):
                vs, ve = int(bounds[b]), int(bounds[b + 1])
                tr_end = vs - 1
                if ve <= vs or tr_end < first_valid + 350:
                    continue
                hmm_inner = self._get_hmm_slice(obs_df, obs_cols, tr_end, ve - 1)
                X_meta_inner = self._assemble_meta_matrix(
                    df.iloc[:ve],
                    hmm_inner,
                    p1_pos_all[:ve],
                    p1_side_all[:ve],
                    m1_conv_all[:ve],
                    m1_days_all[:ve],
                )
                fold_m2, _ = self._fit_predict_m2_ensemble(
                    X_meta_inner,
                    p1_side_all[:ve],
                    labels_raw,
                    train_row_mask=train_row_mask[:ve],
                    train_max_row_idx=tr_end,
                    X_target=X_meta_inner[vs:ve],
                    sigma_live_target=sigma_live_all[vs:ve],
                    collect_imp=False,
                )
                m2_oof_raw[vs:ve] = fold_m2

            valid_oof = (~np.isnan(m2_oof_raw)) & all_valid[: cutoff_idx + 1]
            rms_mask = (
                valid_oof & (p1_side_all[: cutoff_idx + 1] != 0.0)
                if self.authority == "veto_only"
                else valid_oof
            )
            m2_rms = (
                float(max(np.sqrt(np.mean(m2_oof_raw[rms_mask] ** 2)), 0.15))
                if np.sum(rms_mask) > 30
                else 1.0
            )
            oof_idx = np.where(valid_oof)[0]
            oof_norm = np.clip(m2_oof_raw[oof_idx] / m2_rms, -2.2, 2.2)

            if self.authority == "veto_only":
                oof_smooth, _, _ = smooth_meta_scores_by_side(
                    p1_side_all[oof_idx], oof_norm, alpha=ema_alpha, prev_side=0.0, prev_ema=None
                )
                best_tier, plateau_obj = select_veto_plateau_tbill(
                    p1_side_all[oof_idx],
                    oof_smooth,
                    hist_ret[oof_idx],
                    rf_daily[oof_idx],
                    cash_earns_rf=self.cash_earns_rf,
                    cost_rate=self.cost_rate,
                )
            else:
                oof_smooth = pd.Series(oof_norm).ewm(alpha=ema_alpha, adjust=False).mean().values
                best_tier, plateau_obj = select_fullauth_plateau_tbill(
                    oof_smooth,
                    hist_ret[oof_idx],
                    rf_daily[oof_idx],
                    cash_earns_rf=self.cash_earns_rf,
                    cost_rate=self.cost_rate,
                )
            inner_scores.append(plateau_obj)

            # Final refit on 100% of historical rows <= cutoff_idx
            hmm_full = self._get_hmm_slice(obs_df, obs_cols, cutoff_idx, oos_end_idx)
            X_meta_hist = self._assemble_meta_matrix(
                df.iloc[: cutoff_idx + 1],
                hmm_full.iloc[: cutoff_idx + 1],
                p1_pos_all[: cutoff_idx + 1],
                p1_side_all[: cutoff_idx + 1],
                m1_conv_all[: cutoff_idx + 1],
                m1_days_all[: cutoff_idx + 1],
            )
            w_idx = np.arange(cutoff_idx - 29, cutoff_idx + 1)
            X_meta_oos = self._assemble_meta_matrix(
                df.iloc[oos_indices],
                hmm_full.iloc[oos_indices],
                p1_pos_all[oos_indices],
                p1_side_all[oos_indices],
                m1_conv_all[oos_indices],
                m1_days_all[oos_indices],
            )
            X_combo = np.vstack([X_meta_hist[-30:], X_meta_oos])
            sig_combo = np.concatenate([sigma_live_all[w_idx], sigma_live_all[oos_indices]])

            combo_raw, imp_yr = self._fit_predict_m2_ensemble(
                X_meta_hist,
                p1_side_all[: cutoff_idx + 1],
                labels_raw,
                train_row_mask=train_row_mask,
                train_max_row_idx=cutoff_idx,
                X_target=X_combo,
                sigma_live_target=sig_combo,
                collect_imp=True,
            )
            combo_norm = np.clip(combo_raw / m2_rms, -2.2, 2.2)
            oos_norm = combo_norm[30:].copy()
            oos_norm[~all_valid[oos_indices]] = np.nan

            if imp_yr is not None:
                m2_imp_global += pd.Series(imp_yr, index=self.meta_feature_cols)
                imp_years += 1

            is_first_yr = len(self.yearly_logs) == 0
            if self.authority == "veto_only":
                if is_first_yr:
                    warm_norm = combo_norm[:30].copy()
                    warm_norm[~all_valid[w_idx]] = np.nan
                    _, prev_p1_side, running_ema = smooth_meta_scores_by_side(
                        p1_side_all[w_idx], warm_norm, alpha=ema_alpha, prev_side=0.0, prev_ema=None
                    )
                oos_smooth, prev_p1_side, running_ema = smooth_meta_scores_by_side(
                    p1_side_all[oos_indices], oos_norm, alpha=ema_alpha, prev_side=prev_p1_side, prev_ema=running_ema
                )
                yr_pos = map_meta_scores_to_positions(
                    p1_side_all[oos_indices], oos_smooth, best_tier, init_pos=prev_pos
                )
            else:
                if is_first_yr:
                    for val in combo_norm[:30]:
                        if np.isnan(val):
                            continue
                        running_ema = (
                            float(val)
                            if running_ema is None
                            else ema_alpha * float(val) + (1.0 - ema_alpha) * running_ema
                        )
                oos_smooth = np.zeros(len(oos_indices), dtype=float)
                for i, val in enumerate(oos_norm):
                    if np.isnan(val):
                        oos_smooth[i] = np.nan
                    else:
                        running_ema = (
                            float(val)
                            if running_ema is None
                            else ema_alpha * float(val) + (1.0 - ema_alpha) * running_ema
                        )
                        oos_smooth[i] = running_ema
                yr_pos = map_symmetric_kelly_to_positions(oos_smooth, best_tier, init_pos=prev_pos)

            prev_pos = float(yr_pos[-1])

            out.loc[oos_indices, "pos"] = yr_pos
            out.loc[oos_indices, "score"] = oos_smooth
            out.loc[oos_indices, "hmm_prob_calm"] = hmm_full.iloc[oos_indices]["hmm_prob_calm"].values
            out.loc[oos_indices, "hmm_prob_choppy"] = hmm_full.iloc[oos_indices]["hmm_prob_choppy"].values
            out.loc[oos_indices, "hmm_prob_crisis"] = hmm_full.iloc[oos_indices]["hmm_prob_crisis"].values

            self.yearly_logs.append(
                {
                    "oos_year": int(oos_year),
                    "cutoff_date": str(df["Date"].iloc[cutoff_idx]),
                    "n_train": int(np.sum(train_row_mask)),
                    "plateau_cv_score": round(float(plateau_obj), 4),
                    "th_full": best_tier.th_full,
                    "th_half": best_tier.th_half,
                    "avg_oos_pos": round(float(np.mean(yr_pos)), 3),
                }
            )

        if imp_years > 0:
            self.meta_feature_importances_ = (
                m2_imp_global / max(float(m2_imp_global.sum()), 1e-9)
            ).sort_values(ascending=False)
        if len(inner_scores) > 0:
            self.avg_inner_cv_score_ = float(np.mean(inner_scores))

        return out

"""
Phase 2 (80 -> 90) Two-Stage Meta-Labeling + Causal 3-State HMM (`src/strategies_v3_meta.py`):
  - Model 1 (Primary Model): Pure K-line Vibe High-Recall Proposal Layer
    * Uses ONLY `<= 16` pruned pure K-line Vibe features (ZERO macro/credit/VIX/HMM).
    * Emits high-recall directional proposals `p1_side` in {-1, 0, +1}.
  - Model 2 (Meta Model): Environment Verification & Sizing Layer
    * Strict Authority Boundary: Model 2 NEVER opens positions on its own (`p1_side == 0 => pos = 0.0`).
    * Sees Causal 3-State HMM Weather Probabilities + Cross-Market Smart Money Drawers + Model 1 Summary.
    * Trained strictly on Model 1's causal Out-of-Fold active proposals to predict direction-aligned
      forward Sharpe `p1_side * (mu / vol)`, divided by live causal risk, RMS-normalized, and mapped
      via 2D Parameter Plateau (`Mean_3x3 - 0.5 * Std_3x3`) into discrete sizes {0.0, 0.5, 1.0} * p1_side.
  - Also includes `WalkForwardV25WithHMM`: single-stage control baseline that puts Causal HMM
    features + Credit + VIX/ATR + Vibe together into one flat ensemble (to test whether two-stage
    Meta-Labeling decoupling outperforms putting everything in one pot).
"""
import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd

from feature_selection import run_causal_feature_funnel
from hmm_regime import HMM_FEATURE_COLS, build_hmm_observations, fit_and_filter_hmm_slice
from strategies import SymmetricTierParams, map_symmetric_kelly_to_positions
from strategies_v2 import (
    build_purged_sharpe_and_vol_labels,
    evaluate_inner_validation_score,
    select_plateau_tier_params,
)

warnings.filterwarnings("ignore", message="X does not have valid feature names")


@dataclass
class MetaTierParams:
    th_full: float
    th_half: float
    hysteresis: float = 0.06


def map_proposals_to_side(
    p1_scores: np.ndarray, th_prop: float = 0.14, hysteresis: float = 0.04, init_side: float = 0.0
) -> np.ndarray:
    """Map Model 1 normalized causal score to high-recall directional proposal {-1.0, 0.0, +1.0}."""
    n = len(p1_scores)
    out = np.zeros(n, dtype=float)
    curr = init_side
    for i in range(n):
        s = p1_scores[i]
        if np.isnan(s):
            curr = 0.0
            out[i] = 0.0
            continue
        if curr == 0.0:
            if s >= th_prop + hysteresis:
                curr = 1.0
            elif s <= -(th_prop + hysteresis):
                curr = -1.0
        elif curr > 0.0:
            if s <= -(th_prop + hysteresis):
                curr = -1.0
            elif s < th_prop - hysteresis:
                curr = 0.0
        else:
            if s >= th_prop + hysteresis:
                curr = 1.0
            elif s > -(th_prop - hysteresis):
                curr = 0.0
        out[i] = curr
    return out


def map_meta_scores_to_positions(
    p1_side: np.ndarray,
    meta_scores: np.ndarray,
    params: MetaTierParams,
    init_pos: float = 0.0,
) -> np.ndarray:
    """
    Map Model 1 proposal `p1_side` in {-1, 0, +1} and Model 2 approval `meta_scores`
    to final discrete position in {-1.0, -0.5, 0.0, +0.5, +1.0}.
    STRICT AUTHORITY BOUNDARY: Whenever `p1_side == 0`, final position is forced `0.0`.
    """
    n = len(p1_side)
    out = np.zeros(n, dtype=float)
    curr = init_pos
    tf = params.th_full
    th = params.th_half
    h = params.hysteresis

    for i in range(n):
        side = p1_side[i]
        ms = meta_scores[i]
        if side == 0.0 or np.isnan(ms):
            curr = 0.0
            out[i] = 0.0
            continue

        # Determine target magnitude in {0.0, 0.5, 1.0}
        curr_side = np.sign(curr)
        curr_mag = abs(curr) if curr_side == side else 0.0

        if ms >= tf:
            raw_mag = 1.0
        elif ms >= th:
            raw_mag = 0.5
        else:
            raw_mag = 0.0

        if curr_side != side:
            # Entering fresh side from flat or flipping side: apply entry hysteresis
            if ms >= tf + h:
                mag = 1.0
            elif ms >= th + h:
                mag = 0.5
            else:
                mag = 0.0
        else:
            if raw_mag == curr_mag:
                mag = curr_mag
            elif raw_mag > curr_mag:
                if raw_mag == 1.0 and ms >= tf + h:
                    mag = 1.0
                elif curr_mag < 0.5 and ms >= th + h:
                    mag = 0.5
                else:
                    mag = curr_mag
            else:
                if raw_mag == 0.0 and ms <= th - h:
                    mag = 0.0
                elif curr_mag == 1.0 and ms <= tf - h:
                    mag = 0.5 if ms > th - h else 0.0
                else:
                    mag = curr_mag

        curr = side * mag
        out[i] = curr
    return out


def select_meta_plateau_params(
    p1_side: np.ndarray,
    meta_norm_scores: np.ndarray,
    spy_ret: np.ndarray,
    cost_rate: float = 0.0003,
) -> Tuple[MetaTierParams, float, np.ndarray]:
    """
    2D Parameter Plateau selection (`Neighborhood_Mean_3x3 - 0.5 * Neighborhood_Std_3x3`)
    for Model 2 sizing/veto thresholds `(th_full, th_half)`.
    """
    th_full_vals = [0.40, 0.55, 0.70, 0.85, 1.00]
    th_half_vals = [0.05, 0.18, 0.30, 0.42]
    n_f, n_h = len(th_full_vals), len(th_half_vals)

    raw_grid = np.full((n_f, n_h), -10.0, dtype=float)
    for i, tf in enumerate(th_full_vals):
        for j, th in enumerate(th_half_vals):
            if th >= tf - 0.12:
                continue
            cand = MetaTierParams(th_full=tf, th_half=th, hysteresis=0.06)
            pos_cand = map_meta_scores_to_positions(p1_side, meta_norm_scores, cand, init_pos=0.0)
            raw_grid[i, j] = evaluate_inner_validation_score(pos_cand, spy_ret, cost_rate=cost_rate)

    plateau_grid = np.full((n_f, n_h), -10.0, dtype=float)
    best_p_score = -1e9
    best_i, best_j = 1, 1

    for i in range(n_f):
        for j in range(n_h):
            if raw_grid[i, j] <= -9.0:
                continue
            sub = raw_grid[max(0, i - 1) : min(n_f, i + 2), max(0, j - 1) : min(n_h, j + 2)]
            valid_neighbors = sub[sub > -9.0]
            if len(valid_neighbors) == 0:
                continue
            p_score = float(np.mean(valid_neighbors) - 0.50 * np.std(valid_neighbors))
            plateau_grid[i, j] = p_score
            if p_score > best_p_score:
                best_p_score = p_score
                best_i, best_j = i, j

    best_params = MetaTierParams(
        th_full=th_full_vals[best_i], th_half=th_half_vals[best_j], hysteresis=0.06
    )
    return best_params, best_p_score, plateau_grid


class WalkForwardMetaV3:
    """
    Phase 2 Two-Stage Meta-Labeling + Causal 3-State HMM Walk-Forward Strategy.
    """

    M1_SPECS = [
        {"horizon": 5, "max_depth": 2, "num_leaves": 4, "min_child_samples": 110, "n_estimators": 70, "lr": 0.03, "bal": 0.0, "seed_off": 1},
        {"horizon": 5, "max_depth": 3, "num_leaves": 6, "min_child_samples": 140, "n_estimators": 70, "lr": 0.03, "bal": 0.25, "seed_off": 2},
        {"horizon": 15, "max_depth": 2, "num_leaves": 4, "min_child_samples": 115, "n_estimators": 75, "lr": 0.03, "bal": 0.0, "seed_off": 3},
        {"horizon": 15, "max_depth": 3, "num_leaves": 6, "min_child_samples": 145, "n_estimators": 75, "lr": 0.025, "bal": 0.25, "seed_off": 4},
        {"horizon": 30, "max_depth": 2, "num_leaves": 4, "min_child_samples": 120, "n_estimators": 75, "lr": 0.03, "bal": 0.0, "seed_off": 5},
        {"horizon": 30, "max_depth": 3, "num_leaves": 6, "min_child_samples": 150, "n_estimators": 75, "lr": 0.025, "bal": 0.25, "seed_off": 6},
    ]

    M2_SPECS = [
        {"horizon": 5, "max_depth": 2, "num_leaves": 4, "min_child_samples": 65, "n_estimators": 65, "lr": 0.03, "bal": 0.0, "seed_off": 101},
        {"horizon": 5, "max_depth": 3, "num_leaves": 6, "min_child_samples": 95, "n_estimators": 65, "lr": 0.025, "bal": 0.20, "seed_off": 102},
        {"horizon": 15, "max_depth": 2, "num_leaves": 4, "min_child_samples": 65, "n_estimators": 70, "lr": 0.03, "bal": 0.0, "seed_off": 103},
        {"horizon": 15, "max_depth": 3, "num_leaves": 6, "min_child_samples": 95, "n_estimators": 70, "lr": 0.025, "bal": 0.20, "seed_off": 104},
        {"horizon": 30, "max_depth": 2, "num_leaves": 4, "min_child_samples": 70, "n_estimators": 70, "lr": 0.03, "bal": 0.0, "seed_off": 105},
        {"horizon": 30, "max_depth": 3, "num_leaves": 6, "min_child_samples": 95, "n_estimators": 70, "lr": 0.025, "bal": 0.20, "seed_off": 106},
    ]

    M1_SUMMARY_COLS = ["m1_side", "m1_conviction", "box_tightness_ratio", "mouth_fan_60_120"]

    def __init__(
        self,
        feature_groups: Dict[str, List[str]],
        meta_drawers: List[str],
        first_oos_year: int = 2004,
        cost_rate: float = 0.0003,
        max_vibe_features: int = 16,
        prop_threshold: float = 0.14,
        seed: int = 42,
        hmm_cache: Optional[Dict[Tuple[int, int], pd.DataFrame]] = None,
    ):
        self.feature_groups = feature_groups
        self.meta_drawers = meta_drawers  # subset of ["credit", "vix_atr", "rates_usd"]
        self.first_oos_year = first_oos_year
        self.cost_rate = cost_rate
        self.max_vibe_features = max_vibe_features
        self.prop_threshold = prop_threshold
        self.seed = seed
        self.hmm_cache = hmm_cache

        self.use_live_vix_risk = "vix_atr" in meta_drawers

        # Assemble fixed list of Model 2 feature names
        self.meta_feature_cols: List[str] = list(HMM_FEATURE_COLS)
        for d in self.meta_drawers:
            self.meta_feature_cols.extend(self.feature_groups.get(d, []))
        self.meta_feature_cols.extend(self.M1_SUMMARY_COLS)

        self.yearly_logs: List[Dict] = []
        self.meta_feature_importances_: Optional[pd.Series] = None
        self.m1_feature_importances_: Optional[pd.Series] = None
        self.avg_inner_cv_score_: float = 0.0
        self.last_plateau_grid_: Optional[np.ndarray] = None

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
            colsample_bytree=0.75,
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

    def _fit_predict_m1_ensemble(
        self,
        X_m1: np.ndarray,
        labels_by_h: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]],
        train_max_row_idx: int,
        X_target: np.ndarray,
        sigma_kline_target: np.ndarray,
        collect_imp: bool = False,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        preds_accum = np.zeros(len(X_target), dtype=float)
        imp_accum = np.zeros(X_m1.shape[1], dtype=float) if collect_imp else None
        valid_models = 0

        for spec in self.M1_SPECS:
            h = spec["horizon"]
            sh_arr, _, m_arr = labels_by_h[h]
            limit = train_max_row_idx - h
            if limit < 350:
                continue
            tr_idx = np.where(m_arr[: limit + 1])[0]
            if len(tr_idx) < 350:
                continue

            y_sh = sh_arr[tr_idx]
            w_tr = self._regime_weights(y_sh, spec["bal"])
            m_sh = self._fit_tree(X_m1[tr_idx], y_sh, spec, sample_weight=w_tr)
            preds_accum += m_sh.predict(X_target)
            if collect_imp and imp_accum is not None:
                imp_accum += m_sh.feature_importances_ / max(1.0, np.sum(m_sh.feature_importances_))
            valid_models += 1

        if valid_models == 0:
            return np.zeros(len(X_target), dtype=float), imp_accum
        if collect_imp and imp_accum is not None:
            imp_accum /= valid_models
        return (preds_accum / valid_models) / np.clip(sigma_kline_target, 0.08, 0.90), imp_accum

    def _fit_predict_m2_ensemble(
        self,
        X_meta_all: np.ndarray,
        p1_side_all: np.ndarray,
        labels_by_h: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]],
        active_train_mask: np.ndarray,
        train_max_row_idx: int,
        X_target: np.ndarray,
        sigma_live_target: np.ndarray,
        collect_imp: bool = False,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        preds_accum = np.zeros(len(X_target), dtype=float)
        imp_accum = np.zeros(X_meta_all.shape[1], dtype=float) if collect_imp else None
        valid_models = 0

        for spec in self.M2_SPECS:
            h = spec["horizon"]
            sh_arr, _, m_arr = labels_by_h[h]
            limit = train_max_row_idx - h
            if limit < 200:
                continue
            tr_idx = np.where(
                m_arr[: limit + 1]
                & active_train_mask[: limit + 1]
                & (~np.isnan(X_meta_all[: limit + 1]).any(axis=1))
            )[0]
            if len(tr_idx) < 160:
                continue

            # Direction-aligned Meta Target: positive when Model 1's proposal succeeds!
            y_meta = p1_side_all[tr_idx] * sh_arr[tr_idx]
            w_tr = self._regime_weights(y_meta, spec["bal"])
            m_meta = self._fit_tree(X_meta_all[tr_idx], y_meta, spec, sample_weight=w_tr)
            preds_accum += m_meta.predict(X_target)
            if collect_imp and imp_accum is not None:
                imp_accum += m_meta.feature_importances_ / max(1.0, np.sum(m_meta.feature_importances_))
            valid_models += 1

        if valid_models == 0:
            return np.zeros(len(X_target), dtype=float), imp_accum
        if collect_imp and imp_accum is not None:
            imp_accum /= valid_models
        return (preds_accum / valid_models) / np.clip(sigma_live_target, 0.08, 0.90), imp_accum

    def _get_hmm_slice(self, obs_df: pd.DataFrame, train_end_idx: int, eval_end_idx: int) -> pd.DataFrame:
        key = (int(train_end_idx), int(eval_end_idx))
        if self.hmm_cache is not None and key in self.hmm_cache:
            return self.hmm_cache[key]
        res = fit_and_filter_hmm_slice(obs_df, train_end_idx=train_end_idx, eval_end_idx=eval_end_idx)
        if self.hmm_cache is not None:
            self.hmm_cache[key] = res
        return res

    def _assemble_meta_matrix(
        self,
        df_slice: pd.DataFrame,
        hmm_slice: pd.DataFrame,
        p1_side: np.ndarray,
        p1_score: np.ndarray,
    ) -> np.ndarray:
        """Assemble Model 2 feature matrix strictly aligned with `self.meta_feature_cols`."""
        cols_data = {}
        for c in HMM_FEATURE_COLS:
            cols_data[c] = hmm_slice[c].values
        for d in self.meta_drawers:
            for c in self.feature_groups.get(d, []):
                cols_data[c] = df_slice[c].values
        cols_data["m1_side"] = p1_side
        cols_data["m1_conviction"] = np.abs(p1_score)
        cols_data["box_tightness_ratio"] = df_slice["box_tightness_ratio"].values
        cols_data["mouth_fan_60_120"] = df_slice["mouth_fan_60_120"].values
        return np.column_stack([cols_data[c] for c in self.meta_feature_cols]).astype(float)

    def fit_predict_walk_forward(
        self, df: pd.DataFrame, label_shuffle_seed: Optional[int] = None
    ) -> pd.DataFrame:
        """
        Run full Expanding Walk-Forward Causal HMM + Two-Stage Meta-Labeling (2004-2026).
        Returns DataFrame indexed like `df` with columns:
          v3_pos, meta_score, p1_side, p1_score, hmm_prob_calm, hmm_prob_choppy, hmm_prob_crisis
        """
        dates = pd.to_datetime(df["Date"])
        years = dates.dt.year.values
        close = df["Close"].values.astype(float)
        true_spy_ret = pd.Series(close).pct_change().fillna(0.0).values

        rv20 = np.clip(np.nan_to_num(df["realized_vol_20_ann"].values.astype(float), nan=0.16), 0.08, 0.90)
        if self.use_live_vix_risk and "vix_close" in df.columns:
            vix_dec = np.clip(np.nan_to_num(df["vix_close"].values.astype(float) / 100.0, nan=0.16), 0.08, 0.90)
            sigma_live_all = 0.60 * rv20 + 0.40 * vix_dec
        else:
            sigma_live_all = rv20

        vibe_cols = self.feature_groups["vibe"]
        X_vibe_all = df[vibe_cols].values.astype(float)
        vibe_valid = ~np.isnan(X_vibe_all).any(axis=1)

        macro_check_cols = []
        for d in self.meta_drawers:
            macro_check_cols.extend(self.feature_groups.get(d, []))
        macro_valid = (
            ~np.isnan(df[macro_check_cols].values.astype(float)).any(axis=1)
            if len(macro_check_cols) > 0
            else np.ones(len(df), dtype=bool)
        )
        all_valid = vibe_valid & macro_valid

        obs_df = build_hmm_observations(df)

        n = len(df)
        out = pd.DataFrame(
            {
                "v3_pos": np.full(n, np.nan, dtype=float),
                "meta_score": np.full(n, np.nan, dtype=float),
                "p1_side": np.full(n, np.nan, dtype=float),
                "p1_score": np.full(n, np.nan, dtype=float),
                "hmm_prob_calm": np.full(n, np.nan, dtype=float),
                "hmm_prob_choppy": np.full(n, np.nan, dtype=float),
                "hmm_prob_crisis": np.full(n, np.nan, dtype=float),
            },
            index=df.index,
        )

        unique_oos_years = sorted(y for y in np.unique(years) if y >= self.first_oos_year)
        m1_imp_global = pd.Series(0.0, index=vibe_cols, dtype=float)
        m2_imp_global = pd.Series(0.0, index=self.meta_feature_cols, dtype=float)
        imp_years = 0
        inner_scores = []

        m1_ema_alpha = 0.45
        m2_ema_alpha = 0.50
        running_m1_ema: Optional[float] = None
        prev_p1_side: float = 0.0
        running_m2_ema: Optional[float] = None
        prev_v3_pos: float = 0.0

        rng_perm = np.random.default_rng(label_shuffle_seed) if label_shuffle_seed is not None else None
        self.yearly_logs = []

        for oos_year in unique_oos_years:
            hist_indices = np.where(years < oos_year)[0]
            oos_indices = np.where(years == oos_year)[0]
            if len(hist_indices) == 0 or len(oos_indices) == 0:
                continue

            cutoff_idx = int(hist_indices[-1])
            oos_end_idx = int(oos_indices[-1])

            hist_ret = true_spy_ret[: cutoff_idx + 1].copy()
            if rng_perm is not None:
                n_blocks = int(np.ceil(len(hist_ret) / 21))
                signs = np.repeat(rng_perm.choice([-1.0, 1.0], size=n_blocks), 21)[: len(hist_ret)]
                hist_ret = hist_ret * signs

            labels_raw: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
            for h in (5, 15, 30):
                sh_h, vol_h, m_h = build_purged_sharpe_and_vol_labels(hist_ret, h, cutoff_idx)
                labels_raw[h] = (sh_h, vol_h, m_h & all_valid[: cutoff_idx + 1])

            funnel_idx = np.where(labels_raw[15][2])[0]
            if len(funnel_idx) < 650:
                continue

            # --- Step A: Model 1 Pure K-Line Vibe Feature Slimming (<= cutoff_idx) ---
            sel_vibe_cols, _ = run_causal_feature_funnel(
                X_vibe_all[funnel_idx],
                vibe_cols,
                {"vibe": vibe_cols},
                labels_raw[15][0][funnel_idx],
                labels_raw[15][1][funnel_idx],
                corr_threshold=0.75,
                max_vibe_features=self.max_vibe_features,
            )
            if len(sel_vibe_cols) < 6:
                sel_vibe_cols = list(vibe_cols[:15])
            sel_vibe_idx = [vibe_cols.index(c) for c in sel_vibe_cols]
            X_m1_hist = X_vibe_all[: cutoff_idx + 1, sel_vibe_idx]
            rv_hist = rv20[: cutoff_idx + 1]

            # --- Step B: Generate Strictly Causal Expanding OOF Proposals from Model 1 ---
            first_valid = int(funnel_idx[0])
            usable_span = cutoff_idx - first_valid
            m1_init_end = first_valid + max(550, int(0.35 * usable_span))
            m1_bounds = np.linspace(m1_init_end, cutoff_idx + 1, 5, dtype=int)

            p1_oof_raw = np.full(cutoff_idx + 1, np.nan, dtype=float)
            for b in range(4):
                vs, ve = int(m1_bounds[b]), int(m1_bounds[b + 1])
                if ve <= vs or vs - 1 < first_valid + 400:
                    continue
                fold_p1, _ = self._fit_predict_m1_ensemble(
                    X_m1_hist,
                    labels_raw,
                    train_max_row_idx=vs - 1,
                    X_target=X_m1_hist[vs:ve],
                    sigma_kline_target=rv_hist[vs:ve],
                    collect_imp=False,
                )
                p1_oof_raw[vs:ve] = fold_p1

            valid_m1_oof_mask = (~np.isnan(p1_oof_raw)) & all_valid[: cutoff_idx + 1]
            m1_oof_rms = float(max(np.sqrt(np.mean(p1_oof_raw[valid_m1_oof_mask] ** 2)), 0.15))

            p1_oof_norm = np.full(cutoff_idx + 1, np.nan, dtype=float)
            p1_oof_norm[valid_m1_oof_mask] = np.clip(p1_oof_raw[valid_m1_oof_mask] / m1_oof_rms, -2.2, 2.2)

            m1_oof_idx = np.where(valid_m1_oof_mask)[0]
            p1_oof_smooth = np.full(cutoff_idx + 1, np.nan, dtype=float)
            p1_oof_smooth[m1_oof_idx] = (
                pd.Series(p1_oof_norm[m1_oof_idx]).ewm(alpha=m1_ema_alpha, adjust=False).mean().values
            )
            p1_oof_side = np.zeros(cutoff_idx + 1, dtype=float)
            p1_oof_side[m1_oof_idx] = map_proposals_to_side(
                p1_oof_smooth[m1_oof_idx], th_prop=self.prop_threshold, hysteresis=0.04, init_side=0.0
            )
            active_oof_mask = valid_m1_oof_mask & (p1_oof_side != 0.0)

            # --- Step C: Model 2 Expanding Forward Validation (with Strictly Causal Inner HMM!) ---
            # Evaluate on last 3 forward blocks of M1's OOF window (so M2 has >= ~45% M1 OOF history to train)
            m2_start_pos = max(int(0.40 * len(m1_oof_idx)), 250)
            m2_bounds = np.linspace(m2_start_pos, len(m1_oof_idx), 4, dtype=int)

            m2_oof_raw = np.full(cutoff_idx + 1, np.nan, dtype=float)
            for b in range(3):
                rs_pos, re_pos = int(m2_bounds[b]), int(m2_bounds[b + 1])
                if re_pos <= rs_pos:
                    continue
                vs = int(m1_oof_idx[rs_pos])
                ve = int(m1_oof_idx[re_pos - 1]) + 1
                tr_end = vs - 1

                # Fit inner HMM strictly <= tr_end, forward-filter up to ve - 1
                hmm_inner = self._get_hmm_slice(obs_df, tr_end, ve - 1)
                X_meta_inner = self._assemble_meta_matrix(
                    df.iloc[:ve], hmm_inner, p1_oof_side[:ve], p1_oof_smooth[:ve]
                )
                fold_m2, _ = self._fit_predict_m2_ensemble(
                    X_meta_inner,
                    p1_oof_side[:ve],
                    labels_raw,
                    active_train_mask=active_oof_mask[:ve],
                    train_max_row_idx=tr_end,
                    X_target=X_meta_inner[vs:ve],
                    sigma_live_target=sigma_live_all[vs:ve],
                    collect_imp=False,
                )
                m2_oof_raw[vs:ve] = fold_m2

            valid_m2_oof = (~np.isnan(m2_oof_raw)) & valid_m1_oof_mask
            active_m2_oof = valid_m2_oof & (p1_oof_side != 0.0)
            m2_rms = (
                float(max(np.sqrt(np.mean(m2_oof_raw[active_m2_oof] ** 2)), 0.15))
                if np.sum(active_m2_oof) > 30
                else 1.0
            )
            m2_oof_idx = np.where(valid_m2_oof)[0]
            m2_norm_vals = np.clip(m2_oof_raw[m2_oof_idx] / m2_rms, -2.2, 2.2)
            m2_smooth_vals = pd.Series(m2_norm_vals).ewm(alpha=m2_ema_alpha, adjust=False).mean().values

            best_tier, plateau_obj, plateau_grid = select_meta_plateau_params(
                p1_oof_side[m2_oof_idx],
                m2_smooth_vals,
                hist_ret[m2_oof_idx],
                cost_rate=self.cost_rate,
            )
            self.last_plateau_grid_ = plateau_grid
            inner_scores.append(plateau_obj)

            # --- Step D: Final Refit on ALL History <= cutoff_idx & Causal Blind OOS Inference ---
            # 1) Refit Model 1 on <= cutoff_idx, predict warmup[-30:] + OOS year Y
            X_m1_target = np.vstack([X_m1_hist[-30:], X_vibe_all[oos_indices][:, sel_vibe_idx]])
            rv_target = np.concatenate([rv_hist[-30:], rv20[oos_indices]])
            m1_combo_raw, m1_imp_yr = self._fit_predict_m1_ensemble(
                X_m1_hist,
                labels_raw,
                train_max_row_idx=cutoff_idx,
                X_target=X_m1_target,
                sigma_kline_target=rv_target,
                collect_imp=True,
            )
            m1_combo_norm = np.clip(m1_combo_raw / m1_oof_rms, -2.2, 2.2)
            if m1_imp_yr is not None:
                for cname, val in zip(sel_vibe_cols, m1_imp_yr):
                    m1_imp_global[cname] += float(val)

            if running_m1_ema is None:
                for val in m1_combo_norm[:30]:
                    running_m1_ema = (
                        float(val)
                        if running_m1_ema is None
                        else m1_ema_alpha * float(val) + (1.0 - m1_ema_alpha) * running_m1_ema
                    )

            m1_oos_smooth = np.zeros(len(oos_indices), dtype=float)
            for i, val in enumerate(m1_combo_norm[30:]):
                if not all_valid[oos_indices[i]]:
                    m1_oos_smooth[i] = np.nan
                else:
                    running_m1_ema = (
                        float(val)
                        if running_m1_ema is None
                        else m1_ema_alpha * float(val) + (1.0 - m1_ema_alpha) * running_m1_ema
                    )
                    m1_oos_smooth[i] = running_m1_ema

            m1_oos_side = map_proposals_to_side(
                m1_oos_smooth, th_prop=self.prop_threshold, hysteresis=0.04, init_side=prev_p1_side
            )
            prev_p1_side = float(m1_oos_side[-1])

            # 2) Fit Causal HMM strictly <= cutoff_idx, forward-filter up to oos_end_idx
            hmm_full = self._get_hmm_slice(obs_df, cutoff_idx, oos_end_idx)

            # Build historical Model 2 training matrix (using OOF M1 proposals <= cutoff_idx)
            X_meta_hist = self._assemble_meta_matrix(
                df.iloc[: cutoff_idx + 1], hmm_full.iloc[: cutoff_idx + 1], p1_oof_side, p1_oof_smooth
            )
            # Build Model 2 target matrix (last 30 history warmup + OOS year Y)
            w_idx = np.arange(cutoff_idx - 29, cutoff_idx + 1)
            X_meta_warmup = X_meta_hist[-30:]
            X_meta_oos = self._assemble_meta_matrix(
                df.iloc[oos_indices], hmm_full.iloc[oos_indices], m1_oos_side, m1_oos_smooth
            )
            X_meta_combo = np.vstack([X_meta_warmup, X_meta_oos])
            sig_combo = np.concatenate([sigma_live_all[w_idx], sigma_live_all[oos_indices]])

            m2_combo_raw, m2_imp_yr = self._fit_predict_m2_ensemble(
                X_meta_hist,
                p1_oof_side,
                labels_raw,
                active_train_mask=active_oof_mask,
                train_max_row_idx=cutoff_idx,
                X_target=X_meta_combo,
                sigma_live_target=sig_combo,
                collect_imp=True,
            )
            m2_combo_norm = np.clip(m2_combo_raw / m2_rms, -2.2, 2.2)
            if m2_imp_yr is not None:
                m2_imp_global += pd.Series(m2_imp_yr, index=self.meta_feature_cols)
                imp_years += 1

            if running_m2_ema is None:
                for val in m2_combo_norm[:30]:
                    running_m2_ema = (
                        float(val)
                        if running_m2_ema is None
                        else m2_ema_alpha * float(val) + (1.0 - m2_ema_alpha) * running_m2_ema
                    )

            m2_oos_smooth = np.zeros(len(oos_indices), dtype=float)
            for i, val in enumerate(m2_combo_norm[30:]):
                if not all_valid[oos_indices[i]]:
                    m2_oos_smooth[i] = np.nan
                else:
                    running_m2_ema = (
                        float(val)
                        if running_m2_ema is None
                        else m2_ema_alpha * float(val) + (1.0 - m2_ema_alpha) * running_m2_ema
                    )
                    m2_oos_smooth[i] = running_m2_ema

            v3_year_pos = map_meta_scores_to_positions(
                m1_oos_side, m2_oos_smooth, best_tier, init_pos=prev_v3_pos
            )
            prev_v3_pos = float(v3_year_pos[-1])

            out.loc[oos_indices, "v3_pos"] = v3_year_pos
            out.loc[oos_indices, "meta_score"] = m2_oos_smooth
            out.loc[oos_indices, "p1_side"] = m1_oos_side
            out.loc[oos_indices, "p1_score"] = m1_oos_smooth
            out.loc[oos_indices, "hmm_prob_calm"] = hmm_full.iloc[oos_indices]["hmm_prob_calm"].values
            out.loc[oos_indices, "hmm_prob_choppy"] = hmm_full.iloc[oos_indices]["hmm_prob_choppy"].values
            out.loc[oos_indices, "hmm_prob_crisis"] = hmm_full.iloc[oos_indices]["hmm_prob_crisis"].values

            n_prop = int(np.sum(m1_oos_side != 0.0))
            n_veto = int(np.sum((m1_oos_side != 0.0) & (v3_year_pos == 0.0)))
            self.yearly_logs.append(
                {
                    "oos_year": int(oos_year),
                    "cutoff_date": str(df["Date"].iloc[cutoff_idx]),
                    "n_vibe_feats": len(sel_vibe_cols),
                    "n_m2_active_train": int(np.sum(active_oof_mask)),
                    "plateau_cv_score": round(float(plateau_obj), 4),
                    "th_full": best_tier.th_full,
                    "th_half": best_tier.th_half,
                    "m1_proposal_days": n_prop,
                    "m2_veto_days": n_veto,
                    "avg_oos_pos": round(float(np.mean(v3_year_pos)), 3),
                }
            )

        if imp_years > 0:
            self.m1_feature_importances_ = (
                m1_imp_global / max(float(m1_imp_global.sum()), 1e-9)
            ).sort_values(ascending=False)
            self.meta_feature_importances_ = (
                m2_imp_global / max(float(m2_imp_global.sum()), 1e-9)
            ).sort_values(ascending=False)
        if len(inner_scores) > 0:
            self.avg_inner_cv_score_ = float(np.mean(inner_scores))

        return out


class WalkForwardV25SingleStageWithHMM:
    """
    Single-Stage Control Baseline (`V2.5`):
    Feeds Causal 3-State HMM + Credit + VIX/ATR + Slimmed Vibe all together into ONE flat
    6-member ensemble (no Meta-Labeling decoupling), with strictly causal inner HMM fitting.
    """

    SPECS = WalkForwardMetaV3.M1_SPECS

    def __init__(
        self,
        feature_groups: Dict[str, List[str]],
        drawers: List[str] = ["credit", "vix_atr"],
        first_oos_year: int = 2004,
        cost_rate: float = 0.0003,
        max_vibe_features: int = 16,
        seed: int = 42,
        hmm_cache: Optional[Dict[Tuple[int, int], pd.DataFrame]] = None,
    ):
        self.feature_groups = feature_groups
        self.drawers = drawers
        self.first_oos_year = first_oos_year
        self.cost_rate = cost_rate
        self.max_vibe_features = max_vibe_features
        self.seed = seed
        self.hmm_cache = hmm_cache
        self.avg_inner_cv_score_: float = 0.0

    def _fit_tree(self, X: np.ndarray, y: np.ndarray, spec: Dict, sample_weight: Optional[np.ndarray]) -> lgb.LGBMRegressor:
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
            colsample_bytree=0.70,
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

    def _fit_predict_flat(
        self,
        X_all_slice: np.ndarray,
        labels_by_h: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]],
        train_max_row_idx: int,
        X_target: np.ndarray,
        sig_target: np.ndarray,
    ) -> np.ndarray:
        preds = np.zeros(len(X_target), dtype=float)
        cnt = 0
        for spec in self.SPECS:
            h = spec["horizon"]
            sh_arr, _, m_arr = labels_by_h[h]
            limit = train_max_row_idx - h
            if limit < 350:
                continue
            tr_idx = np.where(m_arr[: limit + 1] & (~np.isnan(X_all_slice[: limit + 1]).any(axis=1)))[0]
            if len(tr_idx) < 350:
                continue
            w = WalkForwardMetaV3._regime_weights(sh_arr[tr_idx], spec["bal"])
            m = self._fit_tree(X_all_slice[tr_idx], sh_arr[tr_idx], spec, w)
            preds += m.predict(X_target)
            cnt += 1
        if cnt == 0:
            return np.zeros(len(X_target), dtype=float)
        return (preds / cnt) / np.clip(sig_target, 0.08, 0.90)

    def fit_predict_walk_forward(self, df: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
        dates = pd.to_datetime(df["Date"])
        years = dates.dt.year.values
        close = df["Close"].values.astype(float)
        true_spy_ret = pd.Series(close).pct_change().fillna(0.0).values

        rv20 = np.clip(np.nan_to_num(df["realized_vol_20_ann"].values.astype(float), nan=0.16), 0.08, 0.90)
        if "vix_atr" in self.drawers and "vix_close" in df.columns:
            vix_dec = np.clip(np.nan_to_num(df["vix_close"].values.astype(float) / 100.0, nan=0.16), 0.08, 0.90)
            sig_all = np.maximum(rv20, vix_dec)
        else:
            sig_all = rv20

        cand_cols = list(self.feature_groups["vibe"])
        for d in self.drawers:
            cand_cols.extend(self.feature_groups.get(d, []))

        X_cand = df[cand_cols].values.astype(float)
        feat_valid = ~np.isnan(X_cand).any(axis=1)
        obs_df = build_hmm_observations(df)

        n = len(df)
        oos_pos = np.full(n, np.nan, dtype=float)
        oos_score = np.full(n, np.nan, dtype=float)
        unique_oos_years = sorted(y for y in np.unique(years) if y >= self.first_oos_year)

        ema_alpha = 0.45
        running_ema: Optional[float] = None
        prev_pos: float = 0.0
        inner_scores = []

        for oos_year in unique_oos_years:
            hist_indices = np.where(years < oos_year)[0]
            oos_indices = np.where(years == oos_year)[0]
            if len(hist_indices) == 0 or len(oos_indices) == 0:
                continue
            cutoff_idx = int(hist_indices[-1])
            oos_end_idx = int(oos_indices[-1])

            labels_raw = {}
            for h in (5, 15, 30):
                sh_h, vol_h, m_h = build_purged_sharpe_and_vol_labels(true_spy_ret[: cutoff_idx + 1], h, cutoff_idx)
                labels_raw[h] = (sh_h, vol_h, m_h & feat_valid[: cutoff_idx + 1])

            funnel_idx = np.where(labels_raw[15][2])[0]
            if len(funnel_idx) < 600:
                continue

            sel_cols, _ = run_causal_feature_funnel(
                X_cand[funnel_idx],
                cand_cols,
                self.feature_groups,
                labels_raw[15][0][funnel_idx],
                labels_raw[15][1][funnel_idx],
                corr_threshold=0.75,
                max_vibe_features=self.max_vibe_features,
            )
            sel_idx = [cand_cols.index(c) for c in sel_cols]

            first_valid = int(funnel_idx[0])
            init_end = first_valid + max(550, int(0.36 * (cutoff_idx - first_valid)))
            bounds = np.linspace(init_end, cutoff_idx + 1, 5, dtype=int)

            oof_raw = np.full(cutoff_idx + 1, np.nan, dtype=float)
            for b in range(4):
                vs, ve = int(bounds[b]), int(bounds[b + 1])
                if ve <= vs or vs - 1 < first_valid + 400:
                    continue
                if self.hmm_cache is not None and (vs - 1, ve - 1) in self.hmm_cache:
                    hmm_in = self.hmm_cache[(vs - 1, ve - 1)]
                else:
                    hmm_in = fit_and_filter_hmm_slice(obs_df, vs - 1, ve - 1)
                    if self.hmm_cache is not None:
                        self.hmm_cache[(vs - 1, ve - 1)] = hmm_in
                X_in = np.hstack([X_cand[:ve, sel_idx], hmm_in[HMM_FEATURE_COLS].values])
                oof_raw[vs:ve] = self._fit_predict_flat(
                    X_in, labels_raw, vs - 1, X_in[vs:ve], sig_all[vs:ve]
                )

            valid_oof = (~np.isnan(oof_raw)) & feat_valid[: cutoff_idx + 1]
            oof_rms = float(max(np.sqrt(np.mean(oof_raw[valid_oof] ** 2)), 0.15))
            oof_norm = np.clip(oof_raw[valid_oof] / oof_rms, -2.2, 2.2)
            oof_smooth = pd.Series(oof_norm).ewm(alpha=ema_alpha, adjust=False).mean().values

            best_tier, plateau_obj, _ = select_plateau_tier_params(
                oof_smooth, true_spy_ret[: cutoff_idx + 1][valid_oof], cost_rate=self.cost_rate
            )
            inner_scores.append(plateau_obj)

            if self.hmm_cache is not None and (cutoff_idx, oos_end_idx) in self.hmm_cache:
                hmm_full = self.hmm_cache[(cutoff_idx, oos_end_idx)]
            else:
                hmm_full = fit_and_filter_hmm_slice(obs_df, cutoff_idx, oos_end_idx)
                if self.hmm_cache is not None:
                    self.hmm_cache[(cutoff_idx, oos_end_idx)] = hmm_full
            X_full_sel = np.hstack([X_cand[: oos_end_idx + 1, sel_idx], hmm_full[HMM_FEATURE_COLS].values])
            X_tgt = np.vstack([X_full_sel[cutoff_idx - 29 : cutoff_idx + 1], X_full_sel[oos_indices]])
            sig_tgt = np.concatenate([sig_all[cutoff_idx - 29 : cutoff_idx + 1], sig_all[oos_indices]])
            combo_raw = self._fit_predict_flat(
                X_full_sel[: cutoff_idx + 1], labels_raw, cutoff_idx, X_tgt, sig_tgt
            )
            combo_norm = np.clip(combo_raw / oof_rms, -2.2, 2.2)

            if running_ema is None:
                for val in combo_norm[:30]:
                    running_ema = float(val) if running_ema is None else ema_alpha * float(val) + (1.0 - ema_alpha) * running_ema

            oos_sm = np.zeros(len(oos_indices), dtype=float)
            for i, val in enumerate(combo_norm[30:]):
                if not feat_valid[oos_indices[i]]:
                    oos_sm[i] = np.nan
                else:
                    running_ema = float(val) if running_ema is None else ema_alpha * float(val) + (1.0 - ema_alpha) * running_ema
                    oos_sm[i] = running_ema

            yr_pos = map_symmetric_kelly_to_positions(oos_sm, best_tier, init_pos=prev_pos)
            prev_pos = float(yr_pos[-1])
            oos_score[oos_indices] = oos_sm
            oos_pos[oos_indices] = yr_pos

        if len(inner_scores) > 0:
            self.avg_inner_cv_score_ = float(np.mean(inner_scores))

        return (
            pd.Series(oos_pos, index=df.index, name="v25_pos"),
            pd.Series(oos_score, index=df.index, name="v25_score"),
        )

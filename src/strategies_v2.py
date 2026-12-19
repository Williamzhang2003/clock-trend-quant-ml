"""
Phase 1 (60 -> 80) Model Upgrade (`strategies_v2.py`):
  1. Unconstrained Nonlinear Freedom: `monotone_constraints = None` (lets trees freely combine
     macro credit/VIX signals with Vibe trend & panic-exhaustion structures).
  2. Multi-Hyperparameter x Multi-Horizon Ensembling (replaces inner-CV hyperparameter Argmax):
     Averages predictions across horizons H in {5d, 15d, 30d} and regularized depths {2, 3}.
  3. Cauchy-Schwarz Sharpe-Optimal Decomposition (`w* ~ E[Sharpe_fwd | X_t] / sigma_live_t`):
     - Trees predict bounded, homoskedastic Forward Realized Sharpe `mu_{t,H} / vol_{t,H}` in [-3, +3]
       (preventing high-volatility bear-market dead-cat bounces from dominating tree gradients!).
     - Real-time causal risk denominator `sigma_live_t` (`max(RV_20, VIX/100)` when VIX drawer is active,
       else `RV_20`) scales position inversely to instantaneous market risk without 140-sample leaf lag!
     - Origin-preserving causal OOF RMS normalization + 2D Parameter Plateau (`Mean_3x3 - 0.5*Std_3x3`)
       selects robust symmetric discrete position thresholds in {-1.0, -0.5, 0.0, +0.5, +1.0}.
  4. Embedded Causal Feature Funnel:
     Runs Stages 1-3 strictly inside each Walk-Forward training cutoff `<= cutoff(Y-1)`.
"""
import warnings
from typing import Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd

from feature_selection import run_causal_feature_funnel
from strategies import (
    SymmetricTierParams,
    map_symmetric_kelly_to_positions,
)

warnings.filterwarnings("ignore", message="X does not have valid feature names")


def build_purged_sharpe_and_vol_labels(
    daily_ret: np.ndarray, horizon: int, max_valid_idx: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute annualized forward realized Sharpe ratio `mu_{t,H} / vol_{t,H}` (clipped to [-3, +3])
    and forward RMS volatility `vol_{t,H}` over `daily_ret[t+1 .. t+horizon]`.
    STRICT PURGE: ONLY indices `t <= max_valid_idx - horizon` are computed!
    """
    n = max_valid_idx + 1
    sh_fwd = np.full(n, np.nan, dtype=float)
    vol_ann = np.full(n, np.nan, dtype=float)
    valid_mask = np.zeros(n, dtype=bool)

    limit = max_valid_idx - horizon
    if limit <= 0:
        return sh_fwd, vol_ann, valid_mask

    r = daily_ret[: max_valid_idx + 1]
    r2 = r * r
    cs1 = np.concatenate([[0.0], np.cumsum(r)])
    cs2 = np.concatenate([[0.0], np.cumsum(r2)])

    idx = np.arange(0, limit + 1)
    m_ann = ((cs1[idx + horizon + 1] - cs1[idx + 1]) / horizon) * 252.0
    v_ann = np.sqrt(np.maximum(((cs2[idx + horizon + 1] - cs2[idx + 1]) / horizon) * 252.0, 1e-6))

    sh_fwd[idx] = np.clip(m_ann / np.maximum(v_ann, 0.07), -3.0, 3.0)
    vol_ann[idx] = np.clip(v_ann, 0.06, 0.90)
    valid_mask[idx] = True
    return sh_fwd, vol_ann, valid_mask


def evaluate_inner_validation_score(
    pos: np.ndarray, spy_ret: np.ndarray, cost_rate: float = 0.0003
) -> float:
    """
    Inner-CV objective combining Net Sharpe, Calmar Ratio, and Crisis/Drawdown Regime
    protection across historical regimes (spanning 1999 bull, 2000-2002 -49% bear, etc.).
    """
    held = np.roll(pos, 1)
    held[0] = 0.0
    turnover = np.abs(pos - held)
    net_r = held * spy_ret - turnover * cost_rate

    std_d = np.std(net_r, ddof=1)
    if std_d < 1e-8:
        return -10.0
    sharpe = (np.mean(net_r) / std_d) * np.sqrt(252.0)

    eq = np.cumprod(1.0 + net_r)
    max_dd = abs(np.min(eq / np.maximum.accumulate(eq) - 1.0))
    years = len(net_r) / 252.0
    cagr = eq[-1] ** (1.0 / years) - 1.0 if eq[-1] > 0 else -1.0
    calmar = cagr / max(max_dd, 0.08)

    spy_eq = np.cumprod(1.0 + spy_ret)
    spy_dd = spy_eq / np.maximum.accumulate(spy_eq) - 1.0
    stress = spy_dd < -0.10
    if np.sum(stress) > 30:
        r_s = net_r[stress]
        sd_s = np.std(r_s, ddof=1)
        crisis_sharpe = (np.mean(r_s) / sd_s) * np.sqrt(252.0) if sd_s > 1e-8 else 0.0
    else:
        crisis_sharpe = 0.0

    penalty = 0.0
    if np.std(held) < 0.16 or np.mean(held < 0.99) < 0.16:
        penalty += 1.5
    if np.mean(np.abs(held)) < 0.30:
        penalty += 1.5
    ann_reb = np.sum(turnover > 1e-9) / years
    if ann_reb > 35.0:
        penalty += 0.025 * (ann_reb - 35.0)

    return 0.50 * sharpe + 0.30 * min(calmar, 3.0) + 0.20 * crisis_sharpe - penalty


def select_plateau_tier_params(
    oof_norm_scores: np.ndarray,
    spy_ret: np.ndarray,
    cost_rate: float = 0.0003,
) -> Tuple[SymmetricTierParams, float, np.ndarray]:
    """
    On origin-preserving RMS-normalized scores (`RMS(s_oof) = 1.0`), evaluate a 2D grid
    of `(th_full, th_half)` and pick the parameter plateau center maximizing
    `Neighborhood_Mean_3x3 - 0.5 * Neighborhood_Std_3x3`.
    """
    th_full_vals = [0.50, 0.65, 0.80, 0.95, 1.12]
    th_half_vals = [0.15, 0.26, 0.38, 0.50]
    n_f, n_h = len(th_full_vals), len(th_half_vals)

    raw_grid = np.full((n_f, n_h), -10.0, dtype=float)
    for i, tf in enumerate(th_full_vals):
        for j, th in enumerate(th_half_vals):
            if th >= tf - 0.13:
                continue
            cand = SymmetricTierParams(th_full=tf, th_half=th, hysteresis=0.08)
            pos_cand = map_symmetric_kelly_to_positions(oof_norm_scores, cand, init_pos=0.0)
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

    best_params = SymmetricTierParams(
        th_full=th_full_vals[best_i], th_half=th_half_vals[best_j], hysteresis=0.08
    )
    return best_params, best_p_score, plateau_grid


class WalkForwardEnsembleV2:
    """
    Unconstrained Hyperparameter & Multi-Horizon LightGBM Ensemble predicting Forward Realized
    Sharpe divided by Real-Time Causal Volatility (`E[Sharpe_fwd | X_t] / sigma_live_t`),
    with Causal 4-Stage Feature Funnel and 2D Parameter Plateau Sizing.
    """

    ENSEMBLE_SPECS = [
        {"horizon": 5, "max_depth": 2, "num_leaves": 4, "min_child_samples": 110, "n_estimators": 70, "lr": 0.03, "bal": 0.0, "seed_off": 1},
        {"horizon": 5, "max_depth": 3, "num_leaves": 6, "min_child_samples": 140, "n_estimators": 70, "lr": 0.03, "bal": 0.25, "seed_off": 2},
        {"horizon": 15, "max_depth": 2, "num_leaves": 4, "min_child_samples": 115, "n_estimators": 75, "lr": 0.03, "bal": 0.0, "seed_off": 3},
        {"horizon": 15, "max_depth": 3, "num_leaves": 6, "min_child_samples": 145, "n_estimators": 75, "lr": 0.025, "bal": 0.25, "seed_off": 4},
        {"horizon": 30, "max_depth": 2, "num_leaves": 4, "min_child_samples": 120, "n_estimators": 75, "lr": 0.03, "bal": 0.0, "seed_off": 5},
        {"horizon": 30, "max_depth": 3, "num_leaves": 6, "min_child_samples": 150, "n_estimators": 75, "lr": 0.025, "bal": 0.25, "seed_off": 6},
    ]

    def __init__(
        self,
        candidate_cols: List[str],
        feature_groups: Dict[str, List[str]],
        first_oos_year: int = 2004,
        cost_rate: float = 0.0003,
        use_funnel: bool = True,
        max_vibe_features: int = 16,
        seed: int = 42,
    ):
        self.candidate_cols = candidate_cols
        self.feature_groups = feature_groups
        self.first_oos_year = first_oos_year
        self.cost_rate = cost_rate
        self.use_funnel = use_funnel
        self.max_vibe_features = max_vibe_features
        self.seed = seed

        # Check whether option-implied volatility drawer (`vix_atr`) is permitted in this candidate set
        self.use_live_vix_risk = any(c in feature_groups.get("vix_atr", []) for c in candidate_cols)

        self.yearly_logs: List[Dict] = []
        self.feature_importances_: Optional[pd.Series] = None
        self.last_funnel_audit_: Optional[pd.DataFrame] = None
        self.last_plateau_grid_: Optional[np.ndarray] = None
        self.avg_inner_cv_score_: float = 0.0

    def _fit_tree(
        self,
        X: np.ndarray,
        y: np.ndarray,
        spec: Dict,
        sample_weight: Optional[np.ndarray] = None,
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

    def _fit_and_predict_sharpe_ensemble(
        self,
        X_Pool: np.ndarray,
        labels_by_h: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]],
        train_max_row_idx: int,
        X_target: np.ndarray,
        sigma_live_target: np.ndarray,
        collect_imp: bool = False,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Fit all 6 heterogeneous forward-Sharpe sub-models strictly purged inside `<= train_max_row_idx`
        and return equal-weighted `E[Sharpe_fwd | X_t] / sigma_live_t`.
        """
        preds_accum = np.zeros(len(X_target), dtype=float)
        imp_accum = np.zeros(X_Pool.shape[1], dtype=float) if collect_imp else None
        valid_models = 0

        for spec in self.ENSEMBLE_SPECS:
            h = spec["horizon"]
            sh_arr, _, m_arr = labels_by_h[h]
            limit = train_max_row_idx - h
            if limit < 350:
                continue
            tr_idx = np.where(m_arr[: limit + 1])[0]
            if len(tr_idx) < 350:
                continue

            X_tr = X_Pool[tr_idx]
            y_sh = sh_arr[tr_idx]
            w_tr = self._regime_weights(y_sh, spec["bal"])

            m_sh = self._fit_tree(X_tr, y_sh, spec, sample_weight=w_tr)
            p_sh = m_sh.predict(X_target)

            if collect_imp and imp_accum is not None:
                imp_accum += m_sh.feature_importances_ / max(1.0, np.sum(m_sh.feature_importances_))

            preds_accum += p_sh
            valid_models += 1

        if valid_models == 0:
            return np.zeros(len(X_target), dtype=float), imp_accum
        if collect_imp and imp_accum is not None:
            imp_accum /= valid_models

        mean_pred_sharpe = preds_accum / valid_models
        # Cauchy-Schwarz optimal Sharpe weight: E[mu/sigma] / sigma_live
        raw_kelly = mean_pred_sharpe / np.clip(sigma_live_target, 0.08, 0.95)
        return raw_kelly, imp_accum

    def fit_predict_walk_forward(
        self, df: pd.DataFrame, label_shuffle_seed: Optional[int] = None
    ) -> Tuple[pd.Series, pd.Series]:
        dates = pd.to_datetime(df["Date"])
        years = dates.dt.year.values
        close = df["Close"].values.astype(float)
        true_spy_ret = pd.Series(close).pct_change().fillna(0.0).values

        rv20 = df["realized_vol_20_ann"].values.astype(float)
        if self.use_live_vix_risk and "vix_close" in df.columns:
            vix_dec = df["vix_close"].values.astype(float) / 100.0
            sigma_live_all = np.maximum(np.nan_to_num(rv20, nan=0.16), np.nan_to_num(vix_dec, nan=0.16))
        else:
            sigma_live_all = np.nan_to_num(rv20, nan=0.16)
        sigma_live_all = np.clip(sigma_live_all, 0.08, 0.90)

        X_full_cand = df[self.candidate_cols].values.astype(float)
        feat_valid = ~np.isnan(X_full_cand).any(axis=1)

        n = len(df)
        oos_pos = np.full(n, np.nan, dtype=float)
        oos_score = np.full(n, np.nan, dtype=float)

        unique_oos_years = sorted(y for y in np.unique(years) if y >= self.first_oos_year)
        global_imp = pd.Series(0.0, index=self.candidate_cols, dtype=float)
        imp_years = 0
        inner_scores = []

        ema_alpha = 0.45
        running_ema: Optional[float] = None
        prev_pos: float = 0.0

        rng_perm = np.random.default_rng(label_shuffle_seed) if label_shuffle_seed is not None else None
        self.yearly_logs = []

        for oos_year in unique_oos_years:
            hist_indices = np.where(years < oos_year)[0]
            oos_indices = np.where(years == oos_year)[0]
            if len(hist_indices) == 0 or len(oos_indices) == 0:
                continue

            cutoff_idx = int(hist_indices[-1])

            hist_ret = true_spy_ret[: cutoff_idx + 1].copy()
            if rng_perm is not None:
                n_blocks = int(np.ceil(len(hist_ret) / 21))
                signs = np.repeat(rng_perm.choice([-1.0, 1.0], size=n_blocks), 21)[: len(hist_ret)]
                hist_ret = hist_ret * signs

            labels_raw: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
            for h in (5, 15, 30):
                sh_h, vol_h, m_h = build_purged_sharpe_and_vol_labels(hist_ret, h, cutoff_idx)
                labels_raw[h] = (sh_h, vol_h, m_h & feat_valid[: cutoff_idx + 1])

            funnel_idx = np.where(labels_raw[15][2])[0]
            if len(funnel_idx) < 600:
                continue

            if self.use_funnel:
                selected_cols, audit_df = run_causal_feature_funnel(
                    X_full_cand[funnel_idx],
                    self.candidate_cols,
                    self.feature_groups,
                    labels_raw[15][0][funnel_idx],
                    labels_raw[15][1][funnel_idx],
                    corr_threshold=0.75,
                    max_vibe_features=self.max_vibe_features,
                )
                if len(selected_cols) < 6:
                    selected_cols = list(self.candidate_cols[:15])
                self.last_funnel_audit_ = audit_df
            else:
                selected_cols = list(self.candidate_cols)

            sel_col_indices = [self.candidate_cols.index(c) for c in selected_cols]
            X_sel_hist = X_full_cand[: cutoff_idx + 1, sel_col_indices]
            sig_hist = sigma_live_all[: cutoff_idx + 1]

            first_valid = int(funnel_idx[0])
            usable_span = cutoff_idx - first_valid
            init_end = first_valid + max(550, int(0.36 * usable_span))
            inner_bounds = np.linspace(init_end, cutoff_idx + 1, 5, dtype=int)

            oof_raw = np.full(cutoff_idx + 1, np.nan, dtype=float)
            for b in range(4):
                v_start, v_end = int(inner_bounds[b]), int(inner_bounds[b + 1])
                if v_end <= v_start or v_start - 1 < first_valid + 400:
                    continue
                fold_pred, _ = self._fit_and_predict_sharpe_ensemble(
                    X_sel_hist,
                    labels_raw,
                    train_max_row_idx=v_start - 1,
                    X_target=X_sel_hist[v_start:v_end],
                    sigma_live_target=sig_hist[v_start:v_end],
                    collect_imp=False,
                )
                oof_raw[v_start:v_end] = fold_pred

            valid_oof = (~np.isnan(oof_raw)) & feat_valid[: cutoff_idx + 1]
            oof_rms = float(max(np.sqrt(np.mean(oof_raw[valid_oof] ** 2)), 0.15))
            oof_norm = np.clip(oof_raw[valid_oof] / oof_rms, -2.2, 2.2)
            oof_smooth = pd.Series(oof_norm).ewm(alpha=ema_alpha, adjust=False).mean().values

            best_tier, plateau_obj, plateau_grid = select_plateau_tier_params(
                oof_smooth, hist_ret[valid_oof], cost_rate=self.cost_rate
            )
            self.last_plateau_grid_ = plateau_grid
            inner_scores.append(plateau_obj)

            # Final Ensemble Refit on ALL Purged History <= cutoff_idx (6 trees total -> super fast!)
            X_target_combo = np.vstack(
                [
                    X_sel_hist[-30:],
                    X_full_cand[oos_indices][:, sel_col_indices],
                ]
            )
            sig_target_combo = np.concatenate([sig_hist[-30:], sigma_live_all[oos_indices]])

            combo_raw, year_imp = self._fit_and_predict_sharpe_ensemble(
                X_sel_hist,
                labels_raw,
                train_max_row_idx=cutoff_idx,
                X_target=X_target_combo,
                sigma_live_target=sig_target_combo,
                collect_imp=True,
            )
            combo_norm = np.clip(combo_raw / oof_rms, -2.2, 2.2)
            warmup_preds = combo_norm[:30]
            norm_oos_preds = combo_norm[30:]

            if year_imp is not None:
                for cname, val in zip(selected_cols, year_imp):
                    global_imp[cname] += float(val)
                imp_years += 1

            if running_ema is None:
                for val in warmup_preds:
                    running_ema = (
                        float(val)
                        if running_ema is None
                        else ema_alpha * float(val) + (1.0 - ema_alpha) * running_ema
                    )

            smoothed_oos = np.zeros(len(oos_indices), dtype=float)
            for i, val in enumerate(norm_oos_preds):
                if not feat_valid[oos_indices[i]]:
                    smoothed_oos[i] = np.nan
                else:
                    running_ema = (
                        float(val)
                        if running_ema is None
                        else ema_alpha * float(val) + (1.0 - ema_alpha) * running_ema
                    )
                    smoothed_oos[i] = running_ema

            year_pos = map_symmetric_kelly_to_positions(smoothed_oos, best_tier, init_pos=prev_pos)
            prev_pos = float(year_pos[-1])

            oos_score[oos_indices] = smoothed_oos
            oos_pos[oos_indices] = year_pos

            self.yearly_logs.append(
                {
                    "oos_year": int(oos_year),
                    "cutoff_date": str(df["Date"].iloc[cutoff_idx]),
                    "n_selected_features": len(selected_cols),
                    "oof_rms_scale": round(oof_rms, 3),
                    "plateau_cv_score": round(float(plateau_obj), 4),
                    "th_full": best_tier.th_full,
                    "th_half": best_tier.th_half,
                    "avg_oos_pos": round(float(np.mean(year_pos)), 3),
                }
            )

        if imp_years > 0:
            norm_imp = global_imp / max(float(global_imp.sum()), 1e-9)
            self.feature_importances_ = norm_imp.sort_values(ascending=False)
        if len(inner_scores) > 0:
            self.avg_inner_cv_score_ = float(np.mean(inner_scores))

        return (
            pd.Series(oos_pos, index=df.index, name="v2_pos"),
            pd.Series(oos_score, index=df.index, name="v2_score"),
        )

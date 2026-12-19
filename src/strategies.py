"""
Strategies on SPY daily close:
1. Benchmark 1: Buy & Hold (+1.0 constant)
2. Benchmark 2: Pure Human Rule-Based Vibe Strategy (stateful causal translation of
   clock consolidation/breakout, MA ribbon alignment, and Deduction Price entry/exit)
3. AI Black-Box: Monotone-Constrained Two-Head Sharpe-Optimal Walk-Forward LightGBM
   - Enforces Trend-Following Vibe monotonicity on drift head (preventing mean-reversion
     falling-knife bottom-fishing at 52-week lows, while allowing unconstrained nonlinear
     interactions with >6-month consolidation duration, ribbon compression, and volume)
   - Head 1 predicts conditional forward trend drift E[R | X_t] (5d + 20d horizons)
   - Head 2 predicts conditional forward realized second moment E[r^2 | X_t]
   - Cauchy-Schwarz Sharpe-maximizing score s_t = clip(0.25 * E[R] / E[r^2], -1.6, +1.6)
   - Mapped via SYMMETRIC zero-centered thresholds (+th_full, +th_half, -th_half, -th_full)
     into discrete positions {-1.0, -0.5, 0.0, +0.5, +1.0}.

STRICT ZERO LOOK-AHEAD GUARANTEE:
For any OOS year Y (2004..2026), all inner expanding validation folds, threshold selection,
and final model refits use ONLY rows t <= cutoff(Y-1), with every forward H-day label
strictly purged so t + H <= cutoff_bound.
"""
import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message="X does not have valid feature names")


def _build_trend_monotone_constraints(feature_cols: List[str]) -> List[int]:
    """
    Encode the Trend-Following directional prior so LightGBM learns optimal nonlinear
    thresholds and consolidation interactions WITHOUT inverting into mean-reversion
    falling-knife buying during market crashes:
      +1 : higher value = stronger uptrend / safer above deduction price
      -1 : higher value = bearish breakdown / resistance below deduction price
       0 : unconstrained regime/context modifier (consolidation >6m, ribbon tightness, vol, volume)
    """
    pos_prefixes = (
        "ang_",
        "clock_",
        "ma20_clock",
        "ma60_clock",
        "tstat_slope_",
        "box_breakout_pos",
        "pos_in_252d",
        "mouth_fan_",
        "mouth_open_signal",
        "ma_alignment_score",
        "gap_ma",
        "ma60_120_parallel",
        "z_dist_p_ma",
        "dist_ma20_change",
        "ret_",
        "z_dist_deduct",
        "rule2_bull_",
        "rule3_breakup_",
    )
    neg_prefixes = (
        "rule2_bear_",
        "rule3_breakdown_",
    )
    constraints = []
    for col in feature_cols:
        if any(col.startswith(p) for p in pos_prefixes):
            constraints.append(1)
        elif any(col.startswith(p) for p in neg_prefixes):
            constraints.append(-1)
        else:
            constraints.append(0)
    return constraints


def human_rule_strategy(df: pd.DataFrame) -> pd.Series:
    """
    Causal stateful encoding of the trader's explicit rules of thumb into {-1, -0.5, 0, +0.5, +1}.
    """
    n = len(df)
    pos = np.zeros(n, dtype=float)

    close = df["Close"].values
    ma20 = df["MA20"].values
    ma60 = df["MA60"].values
    ma120 = df["MA120"].values
    d20 = df["Deduct20"].values
    d60 = df["Deduct60"].values
    d120 = df["Deduct120"].values

    ang20 = df["ang_ma20_5"].values
    ang60 = df["ang_ma60_20"].values
    ang120 = df["ang_ma120_20"].values
    consol_lag10 = df["consol_ratio_126d_lag10"].values
    spread_lag10 = df["ma_ribbon_spread_lag10"].values

    curr = 0.0
    for t in range(n):
        if np.isnan(ang120[t]) or np.isnan(consol_lag10[t]):
            pos[t] = 0.0
            continue

        c = close[t]
        # Rule 3: Exit when breaking both MA20 and its Deduction Price
        if curr > 0.0 and (c < ma20[t]) and (c < d20[t]):
            curr = 0.0
        elif curr < 0.0 and (c > ma20[t]) and (c > d20[t]):
            curr = 0.0

        prior_dense = (consol_lag10[t] >= 0.45) or (spread_lag10[t] <= 0.14)
        bull_mouth = (ang20[t] > ang60[t] > ang120[t]) and (ang20[t] > 15.0)
        bear_mouth = (ang20[t] < ang60[t] < ang120[t]) and (ang20[t] < -15.0)

        bull_trend = (c > ma20[t] > ma60[t] > ma120[t]) and (ang60[t] > 12.0) and (c > d20[t])
        bear_trend = (c < ma20[t] < ma60[t] < ma120[t]) and (ang60[t] < -12.0) and (c < d20[t])

        # Rule 2: Pullback below MA without breaking Deduction Price
        uptrend_bg = (ma60[t] > ma120[t]) and (ang60[t] > 5.0)
        bull_pullback = uptrend_bg and (
            ((c < ma20[t]) and (c > d20[t]))
            or ((c < ma60[t]) and (c > d60[t]))
            or ((c < ma120[t]) and (c > d120[t]))
        )

        downtrend_bg = (ma60[t] < ma120[t]) and (ang60[t] < -5.0)
        bear_pullback = downtrend_bg and (
            ((c > ma20[t]) and (c < d20[t]))
            or ((c > ma60[t]) and (c < d60[t]))
        )

        if (prior_dense and bull_mouth and c > ma20[t] and c > d20[t]) or bull_trend:
            curr = 1.0
        elif bull_pullback:
            curr = max(curr, 0.5) if curr == 0.0 else curr
        elif (prior_dense and bear_mouth and c < ma20[t] and c < d20[t]) or bear_trend:
            curr = -1.0
        elif bear_pullback and curr <= 0.0:
            curr = min(curr, -0.5)
        elif curr == 0.0:
            if (c > ma20[t] > ma60[t]) and (c > d20[t]) and (ang20[t] > 15.0):
                curr = 0.5
            elif (c < ma20[t] < ma60[t]) and (c < d20[t]) and (ang20[t] < -20.0):
                curr = -0.5

        pos[t] = curr

    return pd.Series(pos, index=df.index, name="human_pos")


@dataclass
class SymmetricTierParams:
    """
    Strictly symmetric zero-centered thresholds on clipped Quarter-Kelly score w*:
      w* >= +th_full             -> +1.0
      +th_half <= w* < +th_full  -> +0.5
      -th_half <  w* < +th_half  ->  0.0
      -th_full <  w* <= -th_half -> -0.5
      w* <= -th_full             -> -1.0
    """
    th_full: float
    th_half: float
    hysteresis: float = 0.06


def map_symmetric_kelly_to_positions(
    kelly_scores: np.ndarray, params: SymmetricTierParams, init_pos: float = 0.0
) -> np.ndarray:
    n = len(kelly_scores)
    out = np.zeros(n, dtype=float)
    curr = init_pos
    tf = params.th_full
    th = params.th_half
    h = params.hysteresis

    for i in range(n):
        s = kelly_scores[i]
        if np.isnan(s):
            out[i] = 0.0
            curr = 0.0
            continue

        if s >= tf:
            raw = 1.0
        elif s >= th:
            raw = 0.5
        elif s <= -tf:
            raw = -1.0
        elif s <= -th:
            raw = -0.5
        else:
            raw = 0.0

        if raw == curr:
            out[i] = curr
            continue

        if raw > curr:
            if s >= tf + h:
                curr = 1.0
            elif curr < 0.5 and s >= th + h:
                curr = 0.5
            elif curr < 0.0 and s >= -th + h:
                curr = 0.0
            elif curr == -1.0 and s >= -tf + h:
                curr = -0.5
        else:
            if s <= -tf - h:
                curr = -1.0
            elif curr > -0.5 and s <= -th - h:
                curr = -0.5
            elif curr > 0.0 and s <= th - h:
                curr = 0.0
            elif curr == 1.0 and s <= tf - h:
                curr = 0.5

        out[i] = curr
    return out


def _build_purged_drift_and_var_labels(
    daily_ret: np.ndarray, horizon: int, max_valid_idx: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute annualized forward mean return mu_{t,H} and annualized forward second moment
    E[r^2]_{t,H} over daily_ret[t+1 .. t+horizon], strictly purged so t + horizon <= max_valid_idx!
    """
    n = max_valid_idx + 1
    mu_ann = np.full(n, np.nan, dtype=float)
    log_var_ann = np.full(n, np.nan, dtype=float)
    valid_mask = np.zeros(n, dtype=bool)

    limit = max_valid_idx - horizon
    if limit <= 0:
        return mu_ann, log_var_ann, valid_mask

    for t in range(0, limit + 1):
        w = daily_ret[t + 1 : t + horizon + 1]
        m = float(np.mean(w) * 252.0)
        v = float(np.mean(w ** 2) * 252.0)
        mu_ann[t] = np.clip(m, -1.2, 1.2)
        log_var_ann[t] = np.log(np.clip(v, 0.005 ** 2 * 252, 0.10 ** 2 * 252))
        valid_mask[t] = True

    return mu_ann, log_var_ann, valid_mask


def _evaluate_sharpe_calmar_objective(
    pos: np.ndarray, spy_ret: np.ndarray, cost_rate: float = 0.0003
) -> float:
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

    penalty = 0.0
    if np.std(held) < 0.15 or np.mean(held < 0.99) < 0.12:
        penalty += 1.5
    if np.mean(np.abs(held)) < 0.30:
        penalty += 1.5
    ann_reb = np.sum(turnover > 1e-9) / years
    if ann_reb > 35.0:
        penalty += 0.025 * (ann_reb - 35.0)

    return 0.65 * sharpe + 0.35 * min(calmar, 3.0) - penalty


class WalkForwardTreeStrategy:
    """
    Monotone-Constrained Two-Head Sharpe-Optimal Expanding Walk-Forward LightGBM Strategy.
    """

    def __init__(
        self,
        feature_cols: List[str],
        first_oos_year: int = 2004,
        cost_rate: float = 0.0003,
        seed: int = 42,
    ):
        self.feature_cols = feature_cols
        self.monotone_constraints = _build_trend_monotone_constraints(feature_cols)
        self.first_oos_year = first_oos_year
        self.cost_rate = cost_rate
        self.seed = seed
        self.yearly_logs: List[Dict] = []
        self.feature_importances_: Optional[pd.Series] = None
        self.last_models_: List[lgb.LGBMRegressor] = []

    def _fit_lgbm(
        self,
        X: np.ndarray,
        y: np.ndarray,
        cfg: Dict,
        objective: str = "huber",
        use_monotone: bool = False,
        sample_weight: Optional[np.ndarray] = None,
    ) -> lgb.LGBMRegressor:
        model = lgb.LGBMRegressor(
            objective=objective,
            alpha=0.8 if objective == "huber" else None,
            n_estimators=cfg["n_estimators"],
            max_depth=cfg["max_depth"],
            num_leaves=cfg["num_leaves"],
            min_child_samples=cfg["min_child_samples"],
            learning_rate=cfg["learning_rate"],
            subsample=0.75,
            subsample_freq=1,
            colsample_bytree=0.65,
            reg_alpha=2.0,
            reg_lambda=8.0,
            monotone_constraints=self.monotone_constraints if use_monotone else None,
            random_state=self.seed,
            n_jobs=1,
            deterministic=True,
            verbose=-1,
        )
        model.fit(X, y, sample_weight=sample_weight)
        return model

    @staticmethod
    def _compute_clipped_kelly(pred_mu: np.ndarray, pred_lv: np.ndarray) -> np.ndarray:
        pred_var = np.exp(np.clip(pred_lv, -6.0, 0.5))
        # Anti-windup clip to [-1.5, +1.5] so EMA reacts immediately to regime breakdowns
        return np.clip(0.25 * (pred_mu / pred_var), -1.5, 1.5)

    @staticmethod
    def _regime_weights(y: np.ndarray, balance_alpha: float) -> np.ndarray:
        w = np.ones(len(y), dtype=float)
        if balance_alpha <= 0.0:
            return w
        pos = y > 0.0
        neg = ~pos
        np_c, nn_c = np.sum(pos), np.sum(neg)
        if np_c > 0 and nn_c > 0:
            tot = len(y)
            w[pos] = (1.0 - balance_alpha) + balance_alpha * (0.5 * tot / np_c)
            w[neg] = (1.0 - balance_alpha) + balance_alpha * (0.5 * tot / nn_c)
        return w

    def fit_predict_walk_forward(
        self, df: pd.DataFrame, label_shuffle_seed: Optional[int] = None
    ) -> Tuple[pd.Series, pd.Series]:
        dates = pd.to_datetime(df["Date"])
        years = dates.dt.year.values
        close = df["Close"].values.astype(float)
        true_spy_ret = pd.Series(close).pct_change().fillna(0.0).values
        X_all = df[self.feature_cols].values.astype(float)
        feat_valid = ~np.isnan(X_all).any(axis=1)

        n = len(df)
        oos_pos = np.full(n, np.nan, dtype=float)
        oos_score = np.full(n, np.nan, dtype=float)

        max_h = 20

        model_candidates = [
            {
                "name": "mono_d2_emp",
                "max_depth": 2,
                "num_leaves": 4,
                "min_child_samples": 110,
                "n_estimators": 80,
                "learning_rate": 0.03,
                "balance_alpha": 0.0,
            },
            {
                "name": "mono_d2_mildbal",
                "max_depth": 2,
                "num_leaves": 4,
                "min_child_samples": 110,
                "n_estimators": 80,
                "learning_rate": 0.03,
                "balance_alpha": 0.25,
            },
            {
                "name": "mono_d3_mildbal",
                "max_depth": 3,
                "num_leaves": 6,
                "min_child_samples": 120,
                "n_estimators": 85,
                "learning_rate": 0.03,
                "balance_alpha": 0.25,
            },
        ]

        tier_grid = [
            SymmetricTierParams(th_full=0.55, th_half=0.20, hysteresis=0.06),
            SymmetricTierParams(th_full=0.70, th_half=0.25, hysteresis=0.07),
            SymmetricTierParams(th_full=0.85, th_half=0.32, hysteresis=0.07),
            SymmetricTierParams(th_full=0.42, th_half=0.15, hysteresis=0.06),
            SymmetricTierParams(th_full=1.00, th_half=0.40, hysteresis=0.08),
        ]

        unique_oos_years = sorted(y for y in np.unique(years) if y >= self.first_oos_year)
        accum_importances = np.zeros(len(self.feature_cols), dtype=float)
        imp_count = 0

        ema_alpha = 0.45
        running_kelly_ema: Optional[float] = None
        prev_pos: float = 0.0

        rng_perm = np.random.default_rng(label_shuffle_seed) if label_shuffle_seed is not None else None
        self.yearly_logs = []

        for oos_year in unique_oos_years:
            hist_indices = np.where(years < oos_year)[0]
            oos_indices = np.where(years == oos_year)[0]
            if len(hist_indices) == 0 or len(oos_indices) == 0:
                continue

            cutoff_idx = int(hist_indices[-1])

            hist_ret_series = true_spy_ret[: cutoff_idx + 1].copy()
            if rng_perm is not None:
                n_blocks = int(np.ceil(len(hist_ret_series) / 21))
                signs = np.repeat(rng_perm.choice([-1.0, 1.0], size=n_blocks), 21)[: len(hist_ret_series)]
                hist_ret_series = hist_ret_series * signs

            mu5, lv5, m5 = _build_purged_drift_and_var_labels(hist_ret_series, 5, cutoff_idx)
            mu20, lv20, m20 = _build_purged_drift_and_var_labels(hist_ret_series, max_h, cutoff_idx)

            valid_train_idx = np.where(feat_valid[: cutoff_idx + 1] & m5 & m20)[0]
            if len(valid_train_idx) < 800:
                continue

            mu_target = 0.35 * mu5[valid_train_idx] + 0.65 * mu20[valid_train_idx]
            lv_target = 0.50 * lv5[valid_train_idx] + 0.50 * lv20[valid_train_idx]
            X_hist = X_all[valid_train_idx]
            ret_hist = hist_ret_series[valid_train_idx]

            n_samples = len(valid_train_idx)
            init_train_end = max(550, int(0.35 * n_samples))
            inner_blocks = np.linspace(init_train_end, n_samples, 5, dtype=int)
            purge_gap = max_h + 5

            best_obj = -1e9
            best_cfg = model_candidates[0]
            best_tier = tier_grid[0]

            for cfg in model_candidates:
                oof_kelly = np.full(n_samples, np.nan, dtype=float)
                for b in range(4):
                    v_start, v_end = inner_blocks[b], inner_blocks[b + 1]
                    tr_end = v_start - purge_gap
                    if tr_end < 400 or v_end <= v_start:
                        continue
                    w_tr = self._regime_weights(mu_target[:tr_end], cfg["balance_alpha"])
                    m_mu = self._fit_lgbm(
                        X_hist[:tr_end],
                        mu_target[:tr_end],
                        cfg,
                        objective="huber",
                        use_monotone=True,
                        sample_weight=w_tr,
                    )
                    m_lv = self._fit_lgbm(
                        X_hist[:tr_end],
                        lv_target[:tr_end],
                        cfg,
                        objective="regression",
                        use_monotone=False,
                    )
                    oof_kelly[v_start:v_end] = self._compute_clipped_kelly(
                        m_mu.predict(X_hist[v_start:v_end]),
                        m_lv.predict(X_hist[v_start:v_end]),
                    )

                valid_oof = ~np.isnan(oof_kelly)
                if np.sum(valid_oof) < 300:
                    continue

                oof_smooth = pd.Series(oof_kelly[valid_oof]).ewm(alpha=ema_alpha, adjust=False).mean().values
                for tier in tier_grid:
                    pos_cand = map_symmetric_kelly_to_positions(oof_smooth, tier, init_pos=0.0)
                    obj = _evaluate_sharpe_calmar_objective(
                        pos_cand, ret_hist[valid_oof], cost_rate=self.cost_rate
                    )
                    if obj > best_obj:
                        best_obj = obj
                        best_cfg = cfg
                        best_tier = tier

            w_full = self._regime_weights(mu_target, best_cfg["balance_alpha"])
            m_final_mu = self._fit_lgbm(
                X_hist, mu_target, best_cfg, objective="huber", use_monotone=True, sample_weight=w_full
            )
            m_final_lv = self._fit_lgbm(
                X_hist, lv_target, best_cfg, objective="regression", use_monotone=False
            )
            self.last_models_ = [m_final_mu, m_final_lv]

            imp = 0.65 * (
                m_final_mu.feature_importances_ / max(1.0, np.sum(m_final_mu.feature_importances_))
            ) + 0.35 * (
                m_final_lv.feature_importances_ / max(1.0, np.sum(m_final_lv.feature_importances_))
            )
            accum_importances += imp
            imp_count += 1

            if running_kelly_ema is None:
                w_slice = X_hist[-30:]
                w_kelly = self._compute_clipped_kelly(
                    m_final_mu.predict(w_slice), m_final_lv.predict(w_slice)
                )
                for val in w_kelly:
                    running_kelly_ema = (
                        float(val)
                        if running_kelly_ema is None
                        else ema_alpha * float(val) + (1.0 - ema_alpha) * running_kelly_ema
                    )

            X_oos = X_all[oos_indices]
            raw_kelly = self._compute_clipped_kelly(
                m_final_mu.predict(X_oos), m_final_lv.predict(X_oos)
            )

            smoothed_oos = np.zeros(len(oos_indices), dtype=float)
            for i, val in enumerate(raw_kelly):
                if not feat_valid[oos_indices[i]]:
                    smoothed_oos[i] = np.nan
                else:
                    running_kelly_ema = (
                        float(val)
                        if running_kelly_ema is None
                        else ema_alpha * float(val) + (1.0 - ema_alpha) * running_kelly_ema
                    )
                    smoothed_oos[i] = running_kelly_ema

            year_pos = map_symmetric_kelly_to_positions(smoothed_oos, best_tier, init_pos=prev_pos)
            prev_pos = float(year_pos[-1])

            oos_score[oos_indices] = smoothed_oos
            oos_pos[oos_indices] = year_pos

            self.yearly_logs.append(
                {
                    "oos_year": int(oos_year),
                    "train_samples": int(n_samples),
                    "train_end_date": str(df["Date"].iloc[valid_train_idx[-1]]),
                    "cutoff_date": str(df["Date"].iloc[cutoff_idx]),
                    "selected_model": best_cfg["name"],
                    "balance_alpha": best_cfg["balance_alpha"],
                    "inner_cv_obj": round(float(best_obj), 4),
                    "th_full": best_tier.th_full,
                    "th_half": best_tier.th_half,
                    "avg_oos_pos": round(float(np.mean(year_pos)), 3),
                }
            )

        if imp_count > 0:
            self.feature_importances_ = pd.Series(
                accum_importances / imp_count, index=self.feature_cols
            ).sort_values(ascending=False)

        return (
            pd.Series(oos_pos, index=df.index, name="ai_pos"),
            pd.Series(oos_score, index=df.index, name="ai_score"),
        )

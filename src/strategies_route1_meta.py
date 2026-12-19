"""
Route 1: True Standard Meta-Labeling (`src/strategies_route1_meta.py`)
  - Model 1 (Primary Model): Zero-training, drift-free, strictly causal Pure Human Vibe Rules
    (`human_rule_strategy` from `src/strategies.py`), emitting directional proposals in {-1, 0, +1}
    and rule conviction in {0.0, 0.5, 1.0}.
  - Model 2 (Meta Model): Uses 100% of available historical active rule proposals (NO sample-halving
    "hard flaw B"!), Causal 3-State Gaussian HMM weather probabilities (either pure LOCAL market
    observations with ZERO US macro data, or GLOBAL credit+VIX observations), and cross-market / local
    risk drawers to predict direction-aligned forward realized Sharpe `p1_side * (mu / vol)`.
  - Strict Authority Boundary: Model 2 NEVER opens positions on its own (`p1_side == 0 => pos = 0.0`).
  - Side-reset EMA smoothing prevents cross-side EMA bleeding and flat-day OOD pollution.

STRICT ZERO LOOK-AHEAD GUARANTEE:
  - Every OOS year Y >= first_oos_year fits inner/final HMM and Model 2 ONLY on rows <= cutoff(Y-1),
    with forward H-day labels purged so t + H <= train_end.
  - HMM inference uses strictly forward-only causal filtering (`alpha[t] = P(S_t | X_{0:t})`).
"""
import warnings
from typing import Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd

from hmm_regime import (
    HMM_FEATURE_COLS,
    HMM_OBS_COLS,
    CausalGaussianHMM,
    build_hmm_observations,
)
from strategies import human_rule_strategy
from strategies_v2 import build_purged_sharpe_and_vol_labels
from strategies_v3_meta import MetaTierParams, map_meta_scores_to_positions

warnings.filterwarnings("ignore", message="X does not have valid feature names")


LOCAL_HMM_OBS_COLS = [
    "local_obs_ret1d",
    "local_obs_log_natr14",
    "local_obs_vol_ratio",
    "local_obs_dd60",
]

LOCAL_ATR_COLS = ["natr_pct_rank_252", "natr_14_60_ratio"]


def build_local_hmm_observations(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build 4 pure-local causal HMM observation channels (ZERO US macro data!):
      0. local_obs_ret1d      : log(Close[t] / Close[t-1])            (higher = calm)
      1. local_obs_log_natr14 : log(ATR(14) / Close)                  (higher = stress)
      2. local_obs_vol_ratio  : natr_14_60_ratio                      (higher = stress)
      3. local_obs_dd60       : -(Close / rolling_max_60 - 1) >= 0    (higher = stress)
    Matches CausalGaussianHMM's canonical centroid ordering:
      stress = Z[:, 1] + Z[:, 3] + Z[:, 2] - 0.5 * Z[:, 0].
    """
    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()
    natr14 = (atr14 / close).clip(lower=1e-4)

    if "natr_14_60_ratio" in df.columns:
        vol_ratio = df["natr_14_60_ratio"].astype(float)
    else:
        atr60 = tr.rolling(60, min_periods=60).mean()
        natr60 = (atr60 / close).clip(lower=1e-5)
        vol_ratio = (natr14 / natr60).clip(0.3, 3.5)

    roll_max_60 = close.rolling(60, min_periods=20).max()
    dd60_depth = -(close / roll_max_60 - 1.0).clip(upper=0.0)

    obs = pd.DataFrame(
        {
            "local_obs_ret1d": np.log(close / prev_close),
            "local_obs_log_natr14": np.log(natr14),
            "local_obs_vol_ratio": vol_ratio,
            "local_obs_dd60": dd60_depth,
        },
        index=df.index,
    )
    return obs


def fit_and_filter_custom_hmm_slice(
    obs_df: pd.DataFrame,
    obs_cols: List[str],
    train_end_idx: int,
    eval_end_idx: int,
) -> pd.DataFrame:
    """
    Fit CausalGaussianHMM(n_states=3) strictly on valid rows <= `train_end_idx`, then run
    strictly causal forward-only filtering across all valid rows up to `eval_end_idx`.
    Outputs the standard 5 `HMM_FEATURE_COLS`.
    """
    sub = obs_df.iloc[: eval_end_idx + 1][obs_cols]
    valid_mask = ~sub.isna().any(axis=1).values
    valid_indices = np.where(valid_mask)[0]

    train_valid_mask = valid_mask[: train_end_idx + 1]
    X_train = sub.iloc[: train_end_idx + 1].values[train_valid_mask]

    hmm = CausalGaussianHMM(n_states=3).fit(X_train)

    X_eval = sub.values[valid_mask]
    probs_eval = hmm.filter_causal(X_eval)

    out = pd.DataFrame(np.nan, index=sub.index, columns=HMM_FEATURE_COLS, dtype=float)
    out.iloc[valid_indices, 0] = probs_eval[:, 0]  # hmm_prob_calm
    out.iloc[valid_indices, 1] = probs_eval[:, 1]  # hmm_prob_choppy
    out.iloc[valid_indices, 2] = probs_eval[:, 2]  # hmm_prob_crisis
    out["hmm_crisis_delta_5d"] = out["hmm_prob_crisis"] - out["hmm_prob_crisis"].shift(5)
    out["hmm_stress_expected"] = 0.5 * out["hmm_prob_choppy"] + 1.0 * out["hmm_prob_crisis"]
    return out


def smooth_meta_scores_by_side(
    p1_side: np.ndarray,
    raw_scores: np.ndarray,
    alpha: float = 0.50,
    prev_side: float = 0.0,
    prev_ema: Optional[float] = None,
) -> Tuple[np.ndarray, float, Optional[float]]:
    """
    Causal side-reset EMA smoothing on Model 2 scores:
      - Whenever `p1_side == 0` or `raw_scores` is NaN -> emit NaN and reset state.
      - Whenever `p1_side` enters from flat or flips (+1 <-> -1) -> reset EMA to current raw score.
      - While `p1_side` stays constant and nonzero -> standard causal EMA update.
    Prevents cross-side EMA bleeding and flat-day OOD pollution.
    """
    n = len(raw_scores)
    out = np.full(n, np.nan, dtype=float)
    cur_side = float(prev_side)
    cur_ema = prev_ema

    for i in range(n):
        side = float(p1_side[i])
        val = float(raw_scores[i])
        if side == 0.0 or np.isnan(val):
            out[i] = np.nan
            cur_side = 0.0
            cur_ema = None
        elif side == cur_side and cur_ema is not None:
            cur_ema = alpha * val + (1.0 - alpha) * cur_ema
            out[i] = cur_ema
        else:
            cur_ema = val
            cur_side = side
            out[i] = cur_ema

    return out, cur_side, cur_ema


def evaluate_route1_validation_score(
    pos: np.ndarray, ret: np.ndarray, cost_rate: float = 0.0003
) -> float:
    """
    Same objective structure as V2/V3 (`0.50*Sharpe + 0.30*Calmar + 0.20*CrisisSharpe - penalty`),
    with relaxed minimum exposure floors (0.15 exposure / 0.10 std) so Model 2 is genuinely
    allowed to veto 40-60% of Model 1's proposals in choppy/bear regimes without hitting a cliff.
    """
    held = np.roll(pos, 1)
    held[0] = 0.0
    turnover = np.abs(pos - held)
    net_r = held * ret - turnover * cost_rate

    std_d = np.std(net_r, ddof=1)
    if std_d < 1e-8:
        return -10.0
    sharpe = (np.mean(net_r) / std_d) * np.sqrt(252.0)

    eq = np.cumprod(1.0 + net_r)
    max_dd = abs(np.min(eq / np.maximum.accumulate(eq) - 1.0))
    years = len(net_r) / 252.0
    cagr = eq[-1] ** (1.0 / years) - 1.0 if eq[-1] > 0 else -1.0
    calmar = cagr / max(max_dd, 0.08)

    mkt_eq = np.cumprod(1.0 + ret)
    mkt_dd = mkt_eq / np.maximum.accumulate(mkt_eq) - 1.0
    stress = mkt_dd < -0.10
    if np.sum(stress) > 30:
        r_s = net_r[stress]
        sd_s = np.std(r_s, ddof=1)
        crisis_sharpe = (np.mean(r_s) / sd_s) * np.sqrt(252.0) if sd_s > 1e-8 else 0.0
    else:
        crisis_sharpe = 0.0

    penalty = 0.0
    if np.std(held) < 0.10 or np.mean(held < 0.99) < 0.16:
        penalty += 1.5
    if np.mean(np.abs(held)) < 0.15:
        penalty += 1.5
    ann_reb = np.sum(turnover > 1e-9) / years
    if ann_reb > 35.0:
        penalty += 0.025 * (ann_reb - 35.0)

    return 0.50 * sharpe + 0.30 * min(calmar, 3.0) + 0.20 * crisis_sharpe - penalty


def select_route1_plateau_params(
    p1_side: np.ndarray,
    meta_smooth_scores: np.ndarray,
    ret: np.ndarray,
    cost_rate: float = 0.0003,
) -> Tuple[MetaTierParams, float, np.ndarray]:
    """
    2D Parameter Plateau (`Mean_3x3 - 0.50 * Std_3x3`) over Model 2 thresholds `(th_full, th_half)`.
    `th_half` is strictly >= 0.0 so negative expected aligned Sharpe is ALWAYS vetoed.
    """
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
            raw_grid[i, j] = evaluate_route1_validation_score(pos_cand, ret, cost_rate=cost_rate)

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
        th_full=th_full_vals[best_i], th_half=th_half_vals[best_j], hysteresis=0.05
    )
    return best_params, best_p_score, plateau_grid


class WalkForwardRoute1RuleMeta:
    """
    Route 1 Standard Meta-Labeling:
      - Model 1: Deterministic Zero-Training `human_rule_strategy` (drift-free, multi-directional)
      - Model 2: 6-member Multi-Horizon LightGBM Huber Ensemble on 100% of available active history
    """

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
        hmm_mode: str = "global",
        meta_drawers: List[str] = ["credit"],
        first_oos_year: int = 2004,
        cost_rate: float = 0.0003,
        seed: int = 42,
        hmm_cache: Optional[Dict[Tuple[str, int, int], pd.DataFrame]] = None,
    ):
        if hmm_mode not in ("local", "global"):
            raise ValueError(f"hmm_mode must be 'local' or 'global', got {hmm_mode!r}")
        self.feature_groups = feature_groups
        self.hmm_mode = hmm_mode
        self.meta_drawers = list(meta_drawers)
        self.first_oos_year = first_oos_year
        self.cost_rate = cost_rate
        self.seed = seed
        self.hmm_cache = hmm_cache

        self.use_live_vix_risk = "vix_atr" in self.meta_drawers

        self.meta_feature_cols: List[str] = list(HMM_FEATURE_COLS)
        for d in self.meta_drawers:
            if d == "local_atr":
                self.meta_feature_cols.extend(LOCAL_ATR_COLS)
            else:
                self.meta_feature_cols.extend(self.feature_groups.get(d, []))
        self.meta_feature_cols.extend(self.M1_SUMMARY_COLS)

        self.yearly_logs: List[Dict] = []
        self.meta_feature_importances_: Optional[pd.Series] = None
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
            colsample_bytree=0.85,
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

            # Direction-aligned Meta target: positive when Model 1's rule proposal wins!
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

    def _get_hmm_slice(
        self, obs_df: pd.DataFrame, obs_cols: List[str], train_end_idx: int, eval_end_idx: int
    ) -> pd.DataFrame:
        key = (self.hmm_mode, int(train_end_idx), int(eval_end_idx))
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
        p1_side: np.ndarray,
        m1_conv: np.ndarray,
    ) -> np.ndarray:
        cols_data = {}
        for c in HMM_FEATURE_COLS:
            cols_data[c] = hmm_slice[c].values
        for d in self.meta_drawers:
            d_cols = LOCAL_ATR_COLS if d == "local_atr" else self.feature_groups.get(d, [])
            for c in d_cols:
                cols_data[c] = df_slice[c].values
        cols_data["m1_side"] = p1_side
        cols_data["m1_conviction"] = m1_conv
        cols_data["box_tightness_ratio"] = df_slice["box_tightness_ratio"].values
        cols_data["mouth_fan_60_120"] = df_slice["mouth_fan_60_120"].values
        return np.column_stack([cols_data[c] for c in self.meta_feature_cols]).astype(float)

    def fit_predict_walk_forward(
        self, df: pd.DataFrame, label_shuffle_seed: Optional[int] = None
    ) -> pd.DataFrame:
        """
        Run full Expanding Walk-Forward Route 1 Standard Meta-Labeling (2004-2026).
        Returns DataFrame indexed like `df` with columns:
          r1_pos, meta_score, p1_side, p1_conviction, hmm_prob_calm, hmm_prob_choppy, hmm_prob_crisis
        """
        dates = pd.to_datetime(df["Date"])
        years = dates.dt.year.values
        close = df["Close"].values.astype(float)
        true_ret = pd.Series(close).pct_change().fillna(0.0).values

        # Deterministic, zero-training, strictly causal Model 1!
        human_pos = human_rule_strategy(df).values.astype(float)
        p1_side_all = np.sign(human_pos)
        m1_conv_all = np.abs(human_pos)

        rv20 = np.clip(np.nan_to_num(df["realized_vol_20_ann"].values.astype(float), nan=0.16), 0.08, 0.90)
        if self.use_live_vix_risk and "vix_close" in df.columns:
            vix_dec = np.clip(np.nan_to_num(df["vix_close"].values.astype(float) / 100.0, nan=0.16), 0.08, 0.90)
            sigma_live_all = 0.60 * rv20 + 0.40 * vix_dec
        else:
            sigma_live_all = rv20

        # Feature validity mask across all non-HMM inputs required by Model 2
        check_cols = ["box_tightness_ratio", "mouth_fan_60_120"]
        for d in self.meta_drawers:
            check_cols.extend(LOCAL_ATR_COLS if d == "local_atr" else self.feature_groups.get(d, []))
        base_valid = ~np.isnan(df[check_cols].values.astype(float)).any(axis=1)

        if self.hmm_mode == "local":
            obs_df = build_local_hmm_observations(df)
            obs_cols = LOCAL_HMM_OBS_COLS
        else:
            obs_df = build_hmm_observations(df)
            obs_cols = HMM_OBS_COLS
        obs_valid = ~obs_df[obs_cols].isna().any(axis=1).values
        all_valid = base_valid & obs_valid

        n = len(df)
        out = pd.DataFrame(
            {
                "r1_pos": np.full(n, np.nan, dtype=float),
                "meta_score": np.full(n, np.nan, dtype=float),
                "p1_side": np.full(n, np.nan, dtype=float),
                "p1_conviction": np.full(n, np.nan, dtype=float),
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

        m2_ema_alpha = 0.50
        running_m2_ema: Optional[float] = None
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

            active_all_mask = all_valid[: cutoff_idx + 1] & (p1_side_all[: cutoff_idx + 1] != 0.0)
            first_valid = int(valid_15_idx[0])
            usable_span = cutoff_idx - first_valid

            # --- 4-Fold Expanding Forward Inner-CV on 100% of History (NO sample-halving!) ---
            m2_init_end = first_valid + max(550, int(0.35 * usable_span))
            m2_bounds = np.linspace(m2_init_end, cutoff_idx + 1, 5, dtype=int)

            m2_oof_raw = np.full(cutoff_idx + 1, np.nan, dtype=float)
            for b in range(4):
                vs, ve = int(m2_bounds[b]), int(m2_bounds[b + 1])
                tr_end = vs - 1
                if ve <= vs or tr_end < first_valid + 350:
                    continue

                hmm_inner = self._get_hmm_slice(obs_df, obs_cols, tr_end, ve - 1)
                X_meta_inner = self._assemble_meta_matrix(
                    df.iloc[:ve], hmm_inner, p1_side_all[:ve], m1_conv_all[:ve]
                )
                fold_m2, _ = self._fit_predict_m2_ensemble(
                    X_meta_inner,
                    p1_side_all[:ve],
                    labels_raw,
                    active_train_mask=active_all_mask[:ve],
                    train_max_row_idx=tr_end,
                    X_target=X_meta_inner[vs:ve],
                    sigma_live_target=sigma_live_all[vs:ve],
                    collect_imp=False,
                )
                m2_oof_raw[vs:ve] = fold_m2

            valid_m2_oof = (~np.isnan(m2_oof_raw)) & all_valid[: cutoff_idx + 1]
            active_m2_oof = valid_m2_oof & (p1_side_all[: cutoff_idx + 1] != 0.0)
            m2_rms = (
                float(max(np.sqrt(np.mean(m2_oof_raw[active_m2_oof] ** 2)), 0.15))
                if np.sum(active_m2_oof) > 30
                else 1.0
            )

            m2_oof_idx = np.where(valid_m2_oof)[0]
            m2_oof_norm = np.clip(m2_oof_raw[m2_oof_idx] / m2_rms, -2.2, 2.2)
            m2_oof_smooth, _, _ = smooth_meta_scores_by_side(
                p1_side_all[m2_oof_idx], m2_oof_norm, alpha=m2_ema_alpha, prev_side=0.0, prev_ema=None
            )

            best_tier, plateau_obj, plateau_grid = select_route1_plateau_params(
                p1_side_all[m2_oof_idx],
                m2_oof_smooth,
                hist_ret[m2_oof_idx],
                cost_rate=self.cost_rate,
            )
            self.last_plateau_grid_ = plateau_grid
            inner_scores.append(plateau_obj)

            # --- Final Refit on ALL Active Rule Proposals <= cutoff_idx & Blind OOS Year Y ---
            hmm_full = self._get_hmm_slice(obs_df, obs_cols, cutoff_idx, oos_end_idx)
            X_meta_hist = self._assemble_meta_matrix(
                df.iloc[: cutoff_idx + 1],
                hmm_full.iloc[: cutoff_idx + 1],
                p1_side_all[: cutoff_idx + 1],
                m1_conv_all[: cutoff_idx + 1],
            )
            w_idx = np.arange(cutoff_idx - 29, cutoff_idx + 1)
            X_meta_warmup = X_meta_hist[-30:]
            p1_oos_side = p1_side_all[oos_indices]
            m1_oos_conv = m1_conv_all[oos_indices]

            X_meta_oos = self._assemble_meta_matrix(
                df.iloc[oos_indices], hmm_full.iloc[oos_indices], p1_oos_side, m1_oos_conv
            )
            X_meta_combo = np.vstack([X_meta_warmup, X_meta_oos])
            sig_combo = np.concatenate([sigma_live_all[w_idx], sigma_live_all[oos_indices]])

            m2_combo_raw, m2_imp_yr = self._fit_predict_m2_ensemble(
                X_meta_hist,
                p1_side_all[: cutoff_idx + 1],
                labels_raw,
                active_train_mask=active_all_mask,
                train_max_row_idx=cutoff_idx,
                X_target=X_meta_combo,
                sigma_live_target=sig_combo,
                collect_imp=True,
            )
            m2_combo_norm = np.clip(m2_combo_raw / m2_rms, -2.2, 2.2)
            # Ensure invalid OOS feature rows stay NaN
            m2_oos_norm = m2_combo_norm[30:].copy()
            m2_oos_norm[~all_valid[oos_indices]] = np.nan

            if m2_imp_yr is not None:
                m2_imp_global += pd.Series(m2_imp_yr, index=self.meta_feature_cols)
                imp_years += 1

            # Warm up side-reset EMA strictly before the very first OOS year only
            if running_m2_ema is None and prev_p1_side == 0.0 and len(self.yearly_logs) == 0:
                m2_warm_norm = m2_combo_norm[:30].copy()
                m2_warm_norm[~all_valid[w_idx]] = np.nan
                _, prev_p1_side, running_m2_ema = smooth_meta_scores_by_side(
                    p1_side_all[w_idx], m2_warm_norm, alpha=m2_ema_alpha, prev_side=0.0, prev_ema=None
                )

            m2_oos_smooth, prev_p1_side, running_m2_ema = smooth_meta_scores_by_side(
                p1_oos_side, m2_oos_norm, alpha=m2_ema_alpha, prev_side=prev_p1_side, prev_ema=running_m2_ema
            )

            r1_year_pos = map_meta_scores_to_positions(
                p1_oos_side, m2_oos_smooth, best_tier, init_pos=prev_pos
            )
            prev_pos = float(r1_year_pos[-1])

            out.loc[oos_indices, "r1_pos"] = r1_year_pos
            out.loc[oos_indices, "meta_score"] = m2_oos_smooth
            out.loc[oos_indices, "p1_side"] = p1_oos_side
            out.loc[oos_indices, "p1_conviction"] = m1_oos_conv
            out.loc[oos_indices, "hmm_prob_calm"] = hmm_full.iloc[oos_indices]["hmm_prob_calm"].values
            out.loc[oos_indices, "hmm_prob_choppy"] = hmm_full.iloc[oos_indices]["hmm_prob_choppy"].values
            out.loc[oos_indices, "hmm_prob_crisis"] = hmm_full.iloc[oos_indices]["hmm_prob_crisis"].values

            n_prop = int(np.sum(p1_oos_side != 0.0))
            n_veto = int(np.sum((p1_oos_side != 0.0) & (r1_year_pos == 0.0)))
            self.yearly_logs.append(
                {
                    "oos_year": int(oos_year),
                    "cutoff_date": str(df["Date"].iloc[cutoff_idx]),
                    "n_m2_active_train": int(np.sum(active_all_mask)),
                    "n_m2_long_train": int(np.sum(active_all_mask & (p1_side_all[: cutoff_idx + 1] > 0))),
                    "n_m2_short_train": int(np.sum(active_all_mask & (p1_side_all[: cutoff_idx + 1] < 0))),
                    "plateau_cv_score": round(float(plateau_obj), 4),
                    "th_full": best_tier.th_full,
                    "th_half": best_tier.th_half,
                    "m1_proposal_days": n_prop,
                    "m2_veto_days": n_veto,
                    "avg_oos_pos": round(float(np.mean(r1_year_pos)), 3),
                }
            )

        if imp_years > 0:
            self.meta_feature_importances_ = (
                m2_imp_global / max(float(m2_imp_global.sum()), 1e-9)
            ).sort_values(ascending=False)
        if len(inner_scores) > 0:
            self.avg_inner_cv_score_ = float(np.mean(inner_scores))

        return out

"""
Hardcore Anti-Cheating & Zero Look-Ahead Bias Verification Suite:
1. Feature Physical Truncation Invariance Test (25 dates across 1995-2026)
2. End-to-End Full ML Pipeline Physical Truncation Test (re-computes features,
   re-trains Walk-Forward LightGBM + Inner Expanding Validation from scratch on truncated data)
3. Block Sign-Flip Permutation Sanity Check (destroys future return signal & drift across 5 seeds
   to prove zero look-ahead leakage) + Equal-Exposure Timing Monte Carlo (200 circular shifts
   with identical long/flat/short counts to isolate pure timing skill from US equity drift).
"""
from typing import Dict, List

import numpy as np
import pandas as pd

from backtest import compute_metrics, run_backtest
from features import compute_features
from strategies import WalkForwardTreeStrategy, human_rule_strategy


def run_feature_truncation_test(
    raw_df: pd.DataFrame, full_feat_df: pd.DataFrame, feature_cols: List[str], n_checks: int = 25
) -> Dict:
    rng = np.random.default_rng(2026)
    candidate_indices = np.arange(450, len(raw_df) - 1)
    chosen = sorted(rng.choice(candidate_indices, size=min(n_checks, len(candidate_indices)), replace=False))

    max_abs_diff = 0.0
    details = []
    for idx in chosen:
        raw_trunc = raw_df.iloc[: idx + 1].copy().reset_index(drop=True)
        trunc_feat, _ = compute_features(raw_trunc)

        v_full = full_feat_df.loc[idx, feature_cols].values.astype(float)
        v_trunc = trunc_feat.loc[idx, feature_cols].values.astype(float)

        diff = np.nanmax(np.abs(v_full - v_trunc))
        max_abs_diff = max(max_abs_diff, float(diff))
        details.append({"date": str(raw_df.loc[idx, "Date"]), "idx": int(idx), "max_diff": float(diff)})
        if diff > 1e-10 or np.any(np.isnan(v_full) != np.isnan(v_trunc)):
            raise AssertionError(
                f"LOOK-AHEAD BIAS DETECTED in features at {raw_df.loc[idx, 'Date']}! max_diff={diff}"
            )

    return {
        "passed": True,
        "n_dates_checked": len(chosen),
        "max_abs_feature_diff": max_abs_diff,
        "sample_checks": details[:6],
    }


def run_pipeline_truncation_test(
    raw_df: pd.DataFrame,
    full_feat_df: pd.DataFrame,
    feature_cols: List[str],
    full_ai_pos: pd.Series,
    full_ai_score: pd.Series,
    full_human_pos: pd.Series,
    first_oos_year: int = 2004,
    cost_rate: float = 0.0003,
) -> Dict:
    target_dates = [
        "2005-06-15",
        "2008-10-15",
        "2015-08-25",
        "2020-03-23",
        "2022-09-30",
    ]
    dates_series = pd.to_datetime(raw_df["Date"])
    checkpoints = []
    for td in target_dates:
        idx_arr = np.where(dates_series >= pd.to_datetime(td))[0]
        if len(idx_arr) > 0:
            checkpoints.append(int(idx_arr[0]))

    max_score_diff = 0.0
    max_pos_diff = 0.0
    records = []

    for idx in checkpoints:
        raw_trunc = raw_df.iloc[: idx + 1].copy().reset_index(drop=True)
        feat_trunc, _ = compute_features(raw_trunc)

        wf_trunc = WalkForwardTreeStrategy(
            feature_cols, first_oos_year=first_oos_year, cost_rate=cost_rate
        )
        pos_trunc, score_trunc = wf_trunc.fit_predict_walk_forward(feat_trunc)
        human_trunc = human_rule_strategy(feat_trunc)

        s_diff = abs(float(full_ai_score.iloc[idx]) - float(score_trunc.iloc[idx]))
        p_diff = abs(float(full_ai_pos.iloc[idx]) - float(pos_trunc.iloc[idx]))
        h_diff = abs(float(full_human_pos.iloc[idx]) - float(human_trunc.iloc[idx]))

        max_score_diff = max(max_score_diff, s_diff)
        max_pos_diff = max(max_pos_diff, p_diff, h_diff)

        records.append(
            {
                "date": str(raw_df.loc[idx, "Date"]),
                "full_score": round(float(full_ai_score.iloc[idx]), 6),
                "trunc_score": round(float(score_trunc.iloc[idx]), 6),
                "score_diff": float(s_diff),
                "full_pos": float(full_ai_pos.iloc[idx]),
                "trunc_pos": float(pos_trunc.iloc[idx]),
                "human_pos_diff": float(h_diff),
            }
        )
        if s_diff > 1e-10 or p_diff > 1e-10 or h_diff > 1e-10:
            raise AssertionError(
                f"LOOK-AHEAD BIAS DETECTED in pipeline at {raw_df.loc[idx, 'Date']}! "
                f"s_diff={s_diff}, p_diff={p_diff}, h_diff={h_diff}"
            )

    return {
        "passed": True,
        "n_checkpoints": len(checkpoints),
        "max_score_diff": max_score_diff,
        "max_pos_diff": max_pos_diff,
        "checkpoints": records,
    }


def run_permutation_test(
    feat_df: pd.DataFrame,
    feature_cols: List[str],
    real_sharpe: float,
    first_oos_year: int = 2004,
    cost_rate: float = 0.0003,
    seeds: List[int] = [101, 202, 303, 404, 505],
) -> Dict:
    shuffled_sharpes = []
    shuffled_cagrs = []
    oos_base = feat_df[feat_df["ai_pos"].notna()].copy().reset_index(drop=True)

    for sd in seeds:
        wf_perm = WalkForwardTreeStrategy(
            feature_cols, first_oos_year=first_oos_year, cost_rate=cost_rate
        )
        pos_perm, _ = wf_perm.fit_predict_walk_forward(feat_df, label_shuffle_seed=sd)
        p_oos = pos_perm[pos_perm.notna()].reset_index(drop=True)
        bt, tr = run_backtest(oos_base["Date"], oos_base["Close"], p_oos, cost_rate=cost_rate)
        m = compute_metrics(bt, tr)
        shuffled_sharpes.append(round(m["sharpe"], 4))
        shuffled_cagrs.append(round(m["cagr"], 4))

    # Also run 200 circular-shift Monte Carlo trials with IDENTICAL position distribution
    # (isolates pure timing skill from SPY's unconditional bull drift!)
    real_pos_arr = oos_base["ai_pos"].values
    n_oos = len(real_pos_arr)
    rng_mc = np.random.default_rng(777)
    shifts = rng_mc.integers(252, n_oos - 252, size=200)
    mc_sharpes = []
    mc_max_dds = []
    for sh in shifts:
        shifted_pos = pd.Series(np.roll(real_pos_arr, int(sh)))
        bt_mc, tr_mc = run_backtest(oos_base["Date"], oos_base["Close"], shifted_pos, cost_rate=cost_rate)
        m_mc = compute_metrics(bt_mc, tr_mc)
        mc_sharpes.append(m_mc["sharpe"])
        mc_max_dds.append(m_mc["max_dd"])

    mean_shuf = float(np.mean(shuffled_sharpes))
    mc_mean_sharpe = float(np.mean(mc_sharpes))
    mc_mean_dd = float(np.mean(mc_max_dds))
    mc_pct_rank_sharpe = float(np.mean(real_sharpe > np.array(mc_sharpes)) * 100.0)

    return {
        "passed": bool(real_sharpe > mean_shuf + 0.25),
        "real_oos_sharpe": round(real_sharpe, 4),
        "shuffled_sharpes": shuffled_sharpes,
        "shuffled_cagrs": shuffled_cagrs,
        "mean_shuffled_sharpe": round(mean_shuf, 4),
        "equal_exposure_mc_mean_sharpe": round(mc_mean_sharpe, 4),
        "equal_exposure_mc_mean_max_dd": round(mc_mean_dd, 4),
        "equal_exposure_sharpe_percentile": round(mc_pct_rank_sharpe, 1),
    }

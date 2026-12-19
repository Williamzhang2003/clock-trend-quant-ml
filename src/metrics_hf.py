"""
Phase 1 (Section 3) Hedge-Fund Evaluation Metrics & V2 Anti-Leakage Audit Suite:
  1. Crisis Alpha:
     - SPY Drawdown > 10% underwater days annualized return & excess defense over SPY
     - Event returns across 2008 GFC, 2020 COVID Crash, 2022 Rate-Hike Bear, and 2004-2009 Non-Bull Cycle
  2. Portfolio Marginal Contribution (50% SPY Buy & Hold + 50% AI Strategy):
     - Marginal Sharpe lift, Sortino lift, Calmar lift, and Max Drawdown reduction
  3. Equal-Exposure Random Timing Monte Carlo (200 circular shifts):
     - Pure timing Sharpe percentile & Calmar percentile controlling for exact long/flat/short counts
  4. Full V2 Zero Look-Ahead Physical Truncation Tests (0.0 tolerance) & Block Sign-Flip Permutation Test
"""
from typing import Dict, List

import numpy as np
import pandas as pd

from backtest import compute_metrics, run_backtest
from features_v2 import compute_v2_features
from strategies_v2 import WalkForwardEnsembleV2


def compute_hedge_fund_metrics(
    bt_strat: pd.DataFrame,
    bt_bh: pd.DataFrame,
    trades: pd.DataFrame,
    cash_earns_rf: bool = False,
) -> Dict:
    """Compute base metrics + Crisis Alpha + 50/50 Portfolio Marginal Value + Equal-Exposure MC."""
    base = compute_metrics(bt_strat, trades)
    dates = pd.to_datetime(bt_strat["Date"])
    r_s = bt_strat["net_ret"].values
    r_m = bt_bh["net_ret"].values

    # 1. Crisis Alpha: SPY > 10% underwater days & worst 5% SPY tail months/days
    spy_eq = bt_bh["equity"].values
    spy_dd = spy_eq / np.maximum.accumulate(spy_eq) - 1.0
    underwater_10 = spy_dd < -0.10
    if np.sum(underwater_10) > 20:
        ca_strat_ann = float(np.mean(r_s[underwater_10]) * 252.0)
        ca_spy_ann = float(np.mean(r_m[underwater_10]) * 252.0)
    else:
        ca_strat_ann, ca_spy_ann = 0.0, 0.0

    # Worst 10% of SPY daily selloffs (tail convexity / crisis beta)
    q10_spy = np.percentile(r_m, 10)
    tail_days = r_m <= q10_spy
    cov_tail = np.cov(r_s[tail_days], r_m[tail_days])
    downside_crisis_beta = float(cov_tail[0, 1] / cov_tail[1, 1]) if cov_tail[1, 1] > 1e-12 else 0.0

    # Specific historical crisis / non-bull episodes
    episodes = {
        "2004_2009_NonBull_Era": ("2004-01-02", "2009-12-31"),
        "2008_GFC_PeakToTrough": ("2007-10-09", "2009-03-09"),
        "2020_COVID_Crash": ("2020-02-19", "2020-03-23"),
        "2022_RateHike_Bear": ("2022-01-03", "2022-10-12"),
    }
    episode_results = {}
    for ename, (s_dt, e_dt) in episodes.items():
        mask = (dates >= pd.to_datetime(s_dt)) & (dates <= pd.to_datetime(e_dt))
        if np.sum(mask) > 5:
            ret_strat_ep = float(np.prod(1.0 + r_s[mask]) - 1.0)
            ret_spy_ep = float(np.prod(1.0 + r_m[mask]) - 1.0)
            episode_results[ename] = {
                "strategy_cum_ret": round(ret_strat_ep, 4),
                "spy_cum_ret": round(ret_spy_ep, 4),
                "crisis_outperformance": round(ret_strat_ep - ret_spy_ep, 4),
            }

    # 2. Portfolio Marginal Contribution (50% SPY Buy & Hold + 50% Active Strategy, daily rebalanced)
    rf_d = bt_strat["rf_daily"].values if "rf_daily" in bt_strat.columns else np.zeros(len(r_s), dtype=float)
    r_blend = 0.50 * r_m + 0.50 * r_s
    ex_blend = r_blend - rf_d
    eq_blend = np.cumprod(1.0 + r_blend)
    years = len(r_blend) / 252.0
    cagr_blend = float(eq_blend[-1] ** (1.0 / years) - 1.0)
    sd_ex_blend = float(np.std(ex_blend, ddof=1))
    sharpe_blend = float((np.mean(ex_blend) / sd_ex_blend) * np.sqrt(252.0)) if sd_ex_blend > 1e-12 else 0.0
    dd_blend = float(np.min(eq_blend / np.maximum.accumulate(eq_blend) - 1.0))
    calmar_blend = float(cagr_blend / abs(dd_blend)) if abs(dd_blend) > 1e-12 else 0.0
    down_sd_ex_blend = float(np.sqrt(np.mean(np.minimum(ex_blend, 0.0) ** 2)) * np.sqrt(252.0))
    sortino_blend = float((np.mean(ex_blend) * 252.0) / down_sd_ex_blend) if down_sd_ex_blend > 1e-12 else 0.0

    spy_base = compute_metrics(bt_bh, pd.DataFrame())

    # 3. Equal-Exposure Random Timing Monte Carlo (200 circular shifts)
    pos_arr = bt_strat["pos"].values
    rf_series = pd.Series(rf_d * 25200.0)
    n_oos = len(pos_arr)
    rng_mc = np.random.default_rng(777)
    shifts = rng_mc.integers(252, n_oos - 252, size=200)
    mc_sharpes = []
    mc_calmars = []
    mc_max_dds = []
    for sh in shifts:
        shifted_pos = pd.Series(np.roll(pos_arr, int(sh)))
        bt_mc, tr_mc = run_backtest(
            bt_strat["Date"],
            bt_strat["Close"],
            shifted_pos,
            cost_rate=0.0003,
            rf_annual_pct=rf_series,
            cash_earns_rf=cash_earns_rf,
        )
        m_mc = compute_metrics(bt_mc, tr_mc)
        mc_sharpes.append(m_mc["sharpe"])
        mc_calmars.append(m_mc["calmar"])
        mc_max_dds.append(m_mc["max_dd"])

    base["crisis_alpha"] = {
        "underwater10_strat_ann_ret": round(ca_strat_ann, 4),
        "underwater10_spy_ann_ret": round(ca_spy_ann, 4),
        "underwater10_excess_ann": round(ca_strat_ann - ca_spy_ann, 4),
        "downside_tail_beta": round(downside_crisis_beta, 4),
        "episodes": episode_results,
    }
    base["portfolio_50_50_blend"] = {
        "cagr": round(cagr_blend, 4),
        "sharpe": round(sharpe_blend, 4),
        "sortino": round(sortino_blend, 4),
        "max_dd": round(dd_blend, 4),
        "calmar": round(calmar_blend, 4),
        "sharpe_lift_vs_spy": round(sharpe_blend - spy_base["sharpe"], 4),
        "calmar_lift_vs_spy": round(calmar_blend - spy_base["calmar"], 4),
        "max_dd_reduction_vs_spy": round(dd_blend - spy_base["max_dd"], 4),
    }
    base["equal_exposure_mc"] = {
        "mc_mean_sharpe": round(float(np.mean(mc_sharpes)), 4),
        "mc_mean_calmar": round(float(np.mean(mc_calmars)), 4),
        "mc_mean_max_dd": round(float(np.mean(mc_max_dds)), 4),
        "sharpe_percentile": round(float(np.mean(base["sharpe"] > np.array(mc_sharpes)) * 100.0), 1),
        "calmar_percentile": round(float(np.mean(base["calmar"] > np.array(mc_calmars)) * 100.0), 1),
    }
    return base


def run_v2_truncation_and_permutation_audits(
    raw_macro_df: pd.DataFrame,
    full_v2_df: pd.DataFrame,
    candidate_cols: List[str],
    feature_groups: Dict[str, List[str]],
    full_v2_pos: pd.Series,
    full_v2_score: pd.Series,
    real_v2_sharpe: float,
    first_oos_year: int = 2004,
    cost_rate: float = 0.0003,
) -> Dict:
    """
    Verify 0.0 look-ahead bias across ALL V2 features (macro + Vibe), causal feature funnel,
    multi-horizon ensemble, and 2D plateau selection, plus 5-seed block sign-flip permutation check.
    """
    # 1. Feature Truncation (25 random dates)
    rng = np.random.default_rng(2026)
    cand_idx = np.arange(450, len(raw_macro_df) - 1)
    chosen = sorted(rng.choice(cand_idx, size=25, replace=False))
    max_f_diff = 0.0
    for idx in chosen:
        sub_raw = raw_macro_df.iloc[: idx + 1].copy().reset_index(drop=True)
        sub_feat, _ = compute_v2_features(sub_raw)
        v_full = full_v2_df.loc[idx, candidate_cols].values.astype(float)
        v_sub = sub_feat.loc[idx, candidate_cols].values.astype(float)
        d = float(np.nanmax(np.abs(v_full - v_sub)))
        max_f_diff = max(max_f_diff, d)
        if d > 1e-10 or np.any(np.isnan(v_full) != np.isnan(v_sub)):
            raise AssertionError(f"V2 Feature look-ahead detected at {raw_macro_df.loc[idx, 'Date']}: diff={d}")

    # 2. Full End-to-End V2 Pipeline Truncation (5 multi-regime checkpoints)
    target_dates = ["2005-06-15", "2008-10-15", "2015-08-25", "2020-03-23", "2022-09-30"]
    dt_s = pd.to_datetime(raw_macro_df["Date"])
    checkpoints = [int(np.where(dt_s >= pd.to_datetime(td))[0][0]) for td in target_dates]

    max_s_diff = 0.0
    max_p_diff = 0.0
    cp_logs = []
    for idx in checkpoints:
        sub_raw = raw_macro_df.iloc[: idx + 1].copy().reset_index(drop=True)
        sub_feat, sub_groups = compute_v2_features(sub_raw)
        wf_sub = WalkForwardEnsembleV2(
            candidate_cols, sub_groups, first_oos_year=first_oos_year, cost_rate=cost_rate
        )
        p_sub, s_sub = wf_sub.fit_predict_walk_forward(sub_feat)
        sd = abs(float(full_v2_score.iloc[idx]) - float(s_sub.iloc[idx]))
        pd_val = abs(float(full_v2_pos.iloc[idx]) - float(p_sub.iloc[idx]))
        max_s_diff = max(max_s_diff, sd)
        max_p_diff = max(max_p_diff, pd_val)
        cp_logs.append(
            {
                "date": str(raw_macro_df.loc[idx, "Date"]),
                "full_score": round(float(full_v2_score.iloc[idx]), 6),
                "trunc_score": round(float(s_sub.iloc[idx]), 6),
                "score_diff": sd,
                "full_pos": float(full_v2_pos.iloc[idx]),
                "trunc_pos": float(p_sub.iloc[idx]),
            }
        )
        if sd > 1e-10 or pd_val > 1e-10:
            raise AssertionError(f"V2 Pipeline look-ahead at {raw_macro_df.loc[idx, 'Date']}: sd={sd}, pd={pd_val}")

    # 3. Block Sign-Flip Permutation Check (5 seeds)
    oos_base = full_v2_df[full_v2_pos.notna()].copy().reset_index(drop=True)
    shuf_sharpes = []
    for seed in [101, 202, 303, 404, 505]:
        wf_p = WalkForwardEnsembleV2(
            candidate_cols, feature_groups, first_oos_year=first_oos_year, cost_rate=cost_rate
        )
        pos_p, _ = wf_p.fit_predict_walk_forward(full_v2_df, label_shuffle_seed=seed)
        rf_perm = oos_base["rate3m_lag1"] if "rate3m_lag1" in oos_base.columns else None
        bt_p, tr_p = run_backtest(
            oos_base["Date"], oos_base["Close"], pos_p[pos_p.notna()].reset_index(drop=True), cost_rate=cost_rate, rf_annual_pct=rf_perm
        )
        shuf_sharpes.append(round(compute_metrics(bt_p, tr_p)["sharpe"], 4))

    mean_shuf = float(np.mean(shuf_sharpes))
    return {
        "feature_truncation": {
            "passed": True,
            "n_dates_checked": 25,
            "max_abs_feature_diff": max_f_diff,
        },
        "pipeline_truncation": {
            "passed": True,
            "n_checkpoints": len(checkpoints),
            "max_score_diff": max_s_diff,
            "max_pos_diff": max_p_diff,
            "checkpoints": cp_logs,
        },
        "label_permutation": {
            "passed": bool(real_v2_sharpe > mean_shuf + 0.25),
            "real_oos_sharpe": round(real_v2_sharpe, 4),
            "shuffled_sharpes": shuf_sharpes,
            "mean_shuffled_sharpe": round(mean_shuf, 4),
        },
    }


def run_v3_truncation_and_permutation_audits(
    raw_macro_df: pd.DataFrame,
    full_v3_df: pd.DataFrame,
    feature_groups: Dict[str, List[str]],
    meta_drawers: List[str],
    full_v3_out: pd.DataFrame,
    real_v3_sharpe: float,
    first_oos_year: int = 2004,
    cost_rate: float = 0.0003,
    hmm_cache: Dict = None,
) -> Dict:
    """
    Verify 0.0 look-ahead bias across ALL Phase 2 components:
      V2 features + Causal 3-State HMM + Model 1 (Vibe) + Model 2 (Meta-Labeling),
      re-running the ENTIRE pipeline from scratch on 5 physically truncated slices,
      plus 5-seed Block Sign-Flip Permutation Check under unified 13-week T-Bill Excess Sharpe.
    """
    from strategies_v3_meta import WalkForwardMetaV3

    target_dates = ["2005-06-15", "2008-10-15", "2015-08-25", "2020-03-23", "2022-09-30"]
    dt_s = pd.to_datetime(raw_macro_df["Date"])
    checkpoints = [int(np.where(dt_s >= pd.to_datetime(td))[0][0]) for td in target_dates]

    max_hmm_diff = 0.0
    max_m1_diff = 0.0
    max_m2_diff = 0.0
    max_pos_diff = 0.0
    cp_logs = []

    for idx in checkpoints:
        sub_raw = raw_macro_df.iloc[: idx + 1].copy().reset_index(drop=True)
        sub_df, sub_groups = compute_v2_features(sub_raw)
        wf_sub = WalkForwardMetaV3(
            sub_groups, meta_drawers=meta_drawers, first_oos_year=first_oos_year, cost_rate=cost_rate
        )
        sub_out = wf_sub.fit_predict_walk_forward(sub_df)

        hmm_d = float(np.max(np.abs(
            full_v3_out.iloc[idx][["hmm_prob_calm", "hmm_prob_choppy", "hmm_prob_crisis"]].values
            - sub_out.iloc[idx][["hmm_prob_calm", "hmm_prob_choppy", "hmm_prob_crisis"]].values
        )))
        m1_d = abs(float(full_v3_out.iloc[idx]["p1_score"]) - float(sub_out.iloc[idx]["p1_score"]))
        m2_d = abs(float(full_v3_out.iloc[idx]["meta_score"]) - float(sub_out.iloc[idx]["meta_score"]))
        pos_d = abs(float(full_v3_out.iloc[idx]["v3_pos"]) - float(sub_out.iloc[idx]["v3_pos"]))

        max_hmm_diff = max(max_hmm_diff, hmm_d)
        max_m1_diff = max(max_m1_diff, m1_d)
        max_m2_diff = max(max_m2_diff, m2_d)
        max_pos_diff = max(max_pos_diff, pos_d)

        cp_logs.append(
            {
                "date": str(raw_macro_df.loc[idx, "Date"]),
                "hmm_diff": hmm_d,
                "m1_diff": m1_d,
                "m2_diff": m2_d,
                "full_pos": float(full_v3_out.iloc[idx]["v3_pos"]),
                "trunc_pos": float(sub_out.iloc[idx]["v3_pos"]),
                "pos_diff": pos_d,
            }
        )
        if hmm_d > 1e-10 or m1_d > 1e-10 or m2_d > 1e-10 or pos_d > 1e-10:
            raise AssertionError(
                f"V3 Pipeline look-ahead at {raw_macro_df.loc[idx, 'Date']}: "
                f"hmm={hmm_d}, m1={m1_d}, m2={m2_d}, pos={pos_d}"
            )

    # Block Sign-Flip Permutation Check (5 seeds) under unified 13-week T-Bill Excess Sharpe
    oos_mask = full_v3_out["v3_pos"].notna().values
    oos_base = full_v3_df.loc[oos_mask].copy().reset_index(drop=True)
    rf_perm = oos_base["rate3m_lag1"] if "rate3m_lag1" in oos_base.columns else None

    shuf_sharpes = []
    for seed in [101, 202, 303, 404, 505]:
        wf_p = WalkForwardMetaV3(
            feature_groups, meta_drawers=meta_drawers, first_oos_year=first_oos_year, cost_rate=cost_rate, hmm_cache=hmm_cache
        )
        out_p = wf_p.fit_predict_walk_forward(full_v3_df, label_shuffle_seed=seed)
        p_oos = out_p.loc[oos_mask, "v3_pos"].reset_index(drop=True)
        bt_p, tr_p = run_backtest(
            oos_base["Date"], oos_base["Close"], p_oos, cost_rate=cost_rate, rf_annual_pct=rf_perm
        )
        shuf_sharpes.append(round(compute_metrics(bt_p, tr_p)["sharpe"], 4))

    mean_shuf = float(np.mean(shuf_sharpes))
    return {
        "pipeline_truncation": {
            "passed": True,
            "n_checkpoints": len(checkpoints),
            "max_hmm_diff": max_hmm_diff,
            "max_m1_diff": max_m1_diff,
            "max_m2_diff": max_m2_diff,
            "max_pos_diff": max_pos_diff,
            "checkpoints": cp_logs,
        },
        "label_permutation": {
            "passed": bool(real_v3_sharpe > mean_shuf + 0.25),
            "real_oos_excess_sharpe": round(real_v3_sharpe, 4),
            "shuffled_excess_sharpes": shuf_sharpes,
            "mean_shuffled_excess_sharpe": round(mean_shuf, 4),
        },
    }

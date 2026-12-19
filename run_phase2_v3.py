"""
Master Phase 2 (80 -> 90) Execution & Verification Pipeline (`run_phase2_v3.py`):
  1. Unified 13-Week US T-Bill Excess Sharpe evaluation across ALL models
     (V1, V2, V2.5 Control, V3 Meta-Labeling variants, Pure Human Rules, SPY Buy & Hold)
  2. Causal 3-State Gaussian HMM Market Weather + Two-Stage Meta-Labeling (`V3`):
     - Model 1: Pure K-Line Vibe High-Recall Proposal Layer (`<= 16` Vibe features)
     - Model 2: Environment Verification & Sizing Layer (Veto/Half-Cut/Full-Size ONLY, no solo entry)
     - Evaluates `V3_Meta_HMM_Credit`, `V3_Meta_HMM_Credit_VIX`, `V3_Meta_Full` and selects
       V3 Champion STRICTLY by Historical Inner-CV Plateau Score (zero OOS cherry-picking!)
  3. Full End-to-End Physical Truncation Test (5 checkpoints: HMM + Model 1 + Model 2 from scratch)
     + 5-seed Block Sign-Flip Permutation Test + 200-trial Equal-Exposure MC
  4. Exports CSVs, JSON summary, and 4 diagnostic/audit charts
"""
import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

import numpy as np
import pandas as pd

from backtest import compute_metrics, run_backtest
from features_v2 import compute_v2_features
from metrics_hf import compute_hedge_fund_metrics, run_v3_truncation_and_permutation_audits
from strategies import WalkForwardTreeStrategy, human_rule_strategy
from strategies_v2 import WalkForwardEnsembleV2
from strategies_v3_meta import WalkForwardMetaV3, WalkForwardV25SingleStageWithHMM
from visualize_v3 import (
    plot_hmm_weather_regimes,
    plot_meta_importances_and_audits,
    plot_meta_veto_case_studies,
    plot_v3_equity_and_drawdown,
)

_art_env = os.environ.get("ARTIFACT_DIR", "").strip()
ARTIFACT_DIR = Path(_art_env) if _art_env else None


def _row_from_hf(name: str, cid: str, inner_cv: float, hf: dict, veto_rate: float = None) -> dict:
    return {
        "model_name": name,
        "config_id": cid,
        "inner_cv_plateau": round(float(inner_cv), 4) if inner_cv is not None else None,
        "cagr_pct": round(hf["cagr"] * 100.0, 2),
        "ann_vol_pct": round(hf["ann_vol"] * 100.0, 2),
        "excess_sharpe_tbill": round(hf["sharpe"], 4),
        "raw_sharpe_rf0": round(hf["raw_sharpe_rf0"], 4),
        "excess_sortino_tbill": round(hf["sortino"], 4),
        "max_dd_pct": round(hf["max_dd"] * 100.0, 2),
        "calmar": round(hf["calmar"], 4),
        "rebalances_per_yr": hf["rebalances_per_year"],
        "pct_long": round(hf["pct_long"] * 100.0, 1),
        "pct_flat": round(hf["pct_flat"] * 100.0, 1),
        "pct_short": round(hf["pct_short"] * 100.0, 1),
        "eq_exp_sharpe_pct": hf.get("equal_exposure_mc", {}).get("sharpe_percentile"),
        "blend50_excess_sharpe": hf.get("portfolio_50_50_blend", {}).get("sharpe"),
        "blend50_calmar": hf.get("portfolio_50_50_blend", {}).get("calmar"),
        "crisis_uw10_excess_ann_pct": round(
            hf.get("crisis_alpha", {}).get("underwater10_excess_ann", 0.0) * 100.0, 2
        ),
        "m2_veto_rate_pct": round(veto_rate * 100.0, 1) if veto_rate is not None else None,
    }


def main() -> None:
    t0 = time.monotonic()
    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    cost_rate = 0.0003

    print("[1/6] Loading PIT SPY+Macro dataset & computing orthogonal V2 features...")
    raw_df = pd.read_csv(ROOT / "data" / "spy_macro_daily.csv")
    df, groups = compute_v2_features(raw_df)

    oos_mask = pd.to_datetime(df["Date"]).dt.year >= 2004
    oos_df = df.loc[oos_mask].copy().reset_index(drop=True)
    rf_oos = oos_df["rate3m_lag1"]

    bt_bh, tr_bh = run_backtest(
        oos_df["Date"], oos_df["Close"], pd.Series(1.0, index=oos_df.index), cost_rate=0.0, rf_annual_pct=rf_oos
    )
    hf_bh = compute_metrics(bt_bh, tr_bh)
    print(f"      SPY Buy & Hold (2004-2026): CAGR={hf_bh['cagr']*100:.2f}%, ExcessSharpe(TBill)={hf_bh['sharpe']:.3f}, RawSharpe={hf_bh['raw_sharpe_rf0']:.3f}, MaxDD={hf_bh['max_dd']*100:.2f}%")

    print("[2/6] Evaluating V1 (60-pt), Pure Human Rules, V2 Champion (80-pt), and V2.5 Single-Stage+HMM Control...")
    wf_v1 = WalkForwardTreeStrategy(groups["vibe"], first_oos_year=2004, cost_rate=cost_rate)
    v1_pos, _ = wf_v1.fit_predict_walk_forward(df)
    human_pos = human_rule_strategy(df)

    wf_v2 = WalkForwardEnsembleV2(groups["vibe"] + groups["credit"], groups, first_oos_year=2004, cost_rate=cost_rate)
    v2_pos, _ = wf_v2.fit_predict_walk_forward(df)

    hmm_cache = {}
    wf_v25 = WalkForwardV25SingleStageWithHMM(
        groups, drawers=["credit", "vix_atr"], first_oos_year=2004, cost_rate=cost_rate, hmm_cache=hmm_cache
    )
    v25_pos, _ = wf_v25.fit_predict_walk_forward(df)

    bt_hum, tr_hum = run_backtest(oos_df["Date"], oos_df["Close"], human_pos.loc[oos_mask].reset_index(drop=True), cost_rate=cost_rate, rf_annual_pct=rf_oos)
    bt_v1, tr_v1 = run_backtest(oos_df["Date"], oos_df["Close"], v1_pos.loc[oos_mask].reset_index(drop=True), cost_rate=cost_rate, rf_annual_pct=rf_oos)
    bt_v2, tr_v2 = run_backtest(oos_df["Date"], oos_df["Close"], v2_pos.loc[oos_mask].reset_index(drop=True), cost_rate=cost_rate, rf_annual_pct=rf_oos)
    bt_v25, tr_v25 = run_backtest(oos_df["Date"], oos_df["Close"], v25_pos.loc[oos_mask].reset_index(drop=True), cost_rate=cost_rate, rf_annual_pct=rf_oos)

    hf_hum = compute_hedge_fund_metrics(bt_hum, bt_bh, tr_hum)
    hf_v1 = compute_hedge_fund_metrics(bt_v1, bt_bh, tr_v1)
    hf_v2 = compute_hedge_fund_metrics(bt_v2, bt_bh, tr_v2)
    hf_v25 = compute_hedge_fund_metrics(bt_v25, bt_bh, tr_v25)

    for lbl, h in [("Human Rules", hf_hum), ("V1 (60-pt)", hf_v1), ("V2 (80-pt)", hf_v2), ("V2.5 Single+HMM", hf_v25)]:
        print(f"      {lbl:16s} | ExSharpe={h['sharpe']:.3f} (Raw={h['raw_sharpe_rf0']:.3f}) | CAGR={h['cagr']*100:.2f}% | MaxDD={h['max_dd']*100:.2f}% | Calmar={h['calmar']:.3f} | MC={h['equal_exposure_mc']['sharpe_percentile']}%")

    print("[3/6] Running Phase 2 Two-Stage Meta-Labeling + Causal 3-State HMM Variants...")
    v3_variants = [
        ("V3 Meta: HMM + Credit", "V3_Meta_HMM_Credit", ["credit"]),
        ("V3 Meta: HMM + Credit + VIX/ATR", "V3_Meta_HMM_Credit_VIX", ["credit", "vix_atr"]),
        ("V3 Meta: Full (HMM + Credit + VIX + Rates/USD)", "V3_Meta_Full", ["credit", "vix_atr", "rates_usd"]),
    ]

    v3_runs = {}
    comp_rows = [
        _row_from_hf("SPY Buy & Hold", "SPY_BH", None, hf_bh),
        _row_from_hf("Pure Human Rules", "Pure_Human", None, hf_hum),
        _row_from_hf("V1 Baseline (60-pt)", "V1_Baseline", float(np.mean([r["inner_cv_obj"] for r in wf_v1.yearly_logs])), hf_v1),
        _row_from_hf("V2 Champion (80-pt: Vibe+Credit)", "V2_Champion", wf_v2.avg_inner_cv_score_, hf_v2),
        _row_from_hf("V2.5 Control (Single-Stage+HMM+VIX)", "V25_Control", wf_v25.avg_inner_cv_score_, hf_v25),
    ]

    for vname, cid, drawers in v3_variants:
        t_v3 = time.monotonic()
        wf_c = WalkForwardMetaV3(
            groups, meta_drawers=drawers, first_oos_year=2004, cost_rate=cost_rate, hmm_cache=hmm_cache
        )
        out_c = wf_c.fit_predict_walk_forward(df)
        out_oos_c = out_c.loc[oos_mask].reset_index(drop=True)

        bt_c, tr_c = run_backtest(oos_df["Date"], oos_df["Close"], out_oos_c["v3_pos"], cost_rate=cost_rate, rf_annual_pct=rf_oos)
        hf_c = compute_hedge_fund_metrics(bt_c, bt_bh, tr_c)

        n_prop = int((out_oos_c["p1_side"] != 0.0).sum())
        n_veto = int(((out_oos_c["p1_side"] != 0.0) & (out_oos_c["v3_pos"] == 0.0)).sum())
        n_half = int(((out_oos_c["p1_side"] != 0.0) & (out_oos_c["v3_pos"].abs() == 0.5)).sum())
        veto_rate = n_veto / max(n_prop, 1)

        v3_runs[cid] = (vname, drawers, wf_c, out_c, out_oos_c, bt_c, tr_c, hf_c, n_prop, n_veto, n_half, veto_rate)
        comp_rows.append(_row_from_hf(vname, cid, wf_c.avg_inner_cv_score_, hf_c, veto_rate=veto_rate))
        print(
            f"      {cid:24s} ({time.monotonic()-t_v3:.1f}s) | InnerCV={wf_c.avg_inner_cv_score_:.4f} | "
            f"ExSharpe={hf_c['sharpe']:.3f} (Raw={hf_c['raw_sharpe_rf0']:.3f}) | CAGR={hf_c['cagr']*100:.2f}% | "
            f"MaxDD={hf_c['max_dd']*100:.2f}% | Calmar={hf_c['calmar']:.3f} | MC={hf_c['equal_exposure_mc']['sharpe_percentile']}% | "
            f"Veto={veto_rate*100:.1f}% ({n_veto}/{n_prop}d)"
        )

    # Select V3 Champion STRICTLY by highest Historical Inner-CV Plateau Score!
    best_v3_cid = max(v3_runs.keys(), key=lambda k: v3_runs[k][2].avg_inner_cv_score_)
    best_vname, best_drawers, wf_v3, v3_out, v3_oos, bt_v3, tr_v3, hf_v3, n_prop, n_veto, n_half, veto_rate = v3_runs[best_v3_cid]
    print(f"      -> Selected V3 Champion STRICTLY by Historical Inner-CV Score: {best_v3_cid}")

    print("[4/6] Running End-to-End V3 Physical Truncation (HMM+M1+M2) & Block Sign-Flip Permutation Audits...")
    audit_res = run_v3_truncation_and_permutation_audits(
        raw_df, df, groups, best_drawers, v3_out, real_v3_sharpe=hf_v3["sharpe"], first_oos_year=2004, cost_rate=cost_rate, hmm_cache=hmm_cache
    )
    print(
        f"      Pipeline Truncation (5 checkpoints): HMM diff={audit_res['pipeline_truncation']['max_hmm_diff']:.1e}, "
        f"M1 diff={audit_res['pipeline_truncation']['max_m1_diff']:.1e}, "
        f"M2 diff={audit_res['pipeline_truncation']['max_m2_diff']:.1e}, "
        f"Pos diff={audit_res['pipeline_truncation']['max_pos_diff']:.1e}"
    )
    print(
        f"      Permutation Test (5 seeds): Mean Shuffled Excess Sharpe={audit_res['label_permutation']['mean_shuffled_excess_sharpe']:.3f} "
        f"vs Real={hf_v3['sharpe']:.3f}"
    )

    print("[5/6] Exporting Phase 2 trades, daily HMM+Meta telemetry, comparison table & JSON...")
    tr_v3.to_csv(out_dir / "trades_v3_oos.csv", index=False)
    pd.DataFrame(comp_rows).to_csv(out_dir / "phase2_comparison_table.csv", index=False)
    pd.DataFrame(wf_v3.yearly_logs).to_csv(out_dir / "walk_forward_yearly_log_v3.csv", index=False)
    wf_v3.meta_feature_importances_.rename("importance").to_csv(out_dir / "meta_feature_importances_v3.csv")

    daily_v3 = pd.DataFrame(
        {
            "Date": oos_df["Date"],
            "SPY_Close": oos_df["Close"].round(4),
            "Rate_3M_TBill_Pct": oos_df["rate3m_lag1"].round(3),
            "HMM_Prob_Calm": v3_oos["hmm_prob_calm"].round(4),
            "HMM_Prob_Choppy": v3_oos["hmm_prob_choppy"].round(4),
            "HMM_Prob_Crisis": v3_oos["hmm_prob_crisis"].round(4),
            "M1_KLine_Score": v3_oos["p1_score"].round(4),
            "M1_Proposal_Side": v3_oos["p1_side"],
            "M2_Meta_Score": v3_oos["meta_score"].round(4),
            "V3_Target_Pos": bt_v3["pos"],
            "V3_Held_Pos": bt_v3["held_pos"],
            "V3_Net_Return": bt_v3["net_ret"].round(6),
            "V3_NAV": bt_v3["equity"].round(6),
            "V2_NAV": bt_v2["equity"].round(6),
            "V1_NAV": bt_v1["equity"].round(6),
            "SPY_BH_NAV": bt_bh["equity"].round(6),
        }
    )
    daily_v3.to_csv(out_dir / "daily_positions_and_hmm_v3_oos.csv", index=False)

    # Telemetry stats on Model 1 vs Model 2 decisions
    prop_mask = (v3_oos["p1_side"] != 0.0).values
    veto_mask = prop_mask & (v3_oos["v3_pos"].values == 0.0)
    full_mask = prop_mask & (v3_oos["v3_pos"].abs().values == 1.0)
    half_mask = prop_mask & (v3_oos["v3_pos"].abs().values == 0.5)
    spy_fwd_20d = (oos_df["Close"].shift(-20) / oos_df["Close"] - 1.0).values
    aligned_20d = v3_oos["p1_side"].values * spy_fwd_20d

    veto_telemetry = {
        "m1_proposal_days": n_prop,
        "m1_long_days": int((v3_oos["p1_side"] == 1.0).sum()),
        "m1_short_days": int((v3_oos["p1_side"] == -1.0).sum()),
        "m2_full_pass_days": int(full_mask.sum()),
        "m2_half_cut_days": int(half_mask.sum()),
        "m2_veto_days": int(veto_mask.sum()),
        "m2_veto_rate": round(float(veto_rate), 4),
        "m2_half_cut_rate": round(float(n_half / max(n_prop, 1)), 4),
        "avg_aligned_20d_ret_full_pass_pct": round(float(np.nanmean(aligned_20d[full_mask]) * 100.0), 3) if np.any(full_mask) else 0.0,
        "avg_aligned_20d_ret_half_cut_pct": round(float(np.nanmean(aligned_20d[half_mask]) * 100.0), 3) if np.any(half_mask) else 0.0,
        "avg_aligned_20d_ret_vetoed_pct": round(float(np.nanmean(aligned_20d[veto_mask]) * 100.0), 3) if np.any(veto_mask) else 0.0,
    }

    summary_v3 = {
        "oos_period": f"{oos_df['Date'].iloc[0]} to {oos_df['Date'].iloc[-1]}",
        "risk_free_rate_source": "FRED DGS3MO (13-Week US Treasury Bill, t-1 lagged)",
        "selected_v3_champion": best_v3_cid,
        "selected_v3_drawers": best_drawers,
        "position_counts_v3": {str(k): int(v) for k, v in bt_v3["pos"].value_counts().sort_index().items()},
        "veto_telemetry": veto_telemetry,
        "comparison_table": comp_rows,
        "v3_champion_metrics": hf_v3,
        "v2_champion_metrics": hf_v2,
        "v25_control_metrics": hf_v25,
        "v1_baseline_metrics": hf_v1,
        "spy_bh_metrics": hf_bh,
        "m1_top_12_features": {k: round(float(v), 5) for k, v in wf_v3.m1_feature_importances_.head(12).items()},
        "m2_top_15_features": {k: round(float(v), 5) for k, v in wf_v3.meta_feature_importances_.head(15).items()},
        "sanity_audits_v3": audit_res,
        "runtime_sec": round(time.monotonic() - t0, 2),
    }
    with open(out_dir / "summary_metrics_v3.json", "w", encoding="utf-8") as f:
        json.dump(summary_v3, f, indent=2, ensure_ascii=False)

    print("[6/6] Rendering Phase 2 HMM & Meta-Labeling charts...")
    figs = [
        ("v3_fig1_hmm_weather_regimes.png", lambda p: plot_hmm_weather_regimes(oos_df, v3_oos, p)),
        ("v3_fig2_equity_drawdown_v1_v2_v3.png", lambda p: plot_v3_equity_and_drawdown(oos_df, bt_v3, bt_v25, bt_v2, bt_v1, bt_bh, hf_v3, hf_v25, hf_v2, hf_v1, hf_bh, p)),
        ("v3_fig3_meta_veto_case_studies.png", lambda p: plot_meta_veto_case_studies(df, v3_out, p)),
        ("v3_fig4_meta_importances_and_audits.png", lambda p: plot_meta_importances_and_audits(wf_v3.meta_feature_importances_, groups, hf_v3, hf_v2, hf_v1, audit_res, p)),
    ]
    if ARTIFACT_DIR is not None:
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    for fname, fn in figs:
        fpath = out_dir / fname
        fn(fpath)
        if ARTIFACT_DIR is not None:
            shutil.copy2(fpath, ARTIFACT_DIR / fname)

    print(f"Phase 2 V3 pipeline completed cleanly in {time.monotonic() - t0:.1f}s!")


if __name__ == "__main__":
    main()

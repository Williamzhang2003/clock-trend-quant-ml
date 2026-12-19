"""
Master Phase 1 (60 -> 80) Execution & Verification Pipeline (`run_phase1_v2.py`):
  1. Compute V2 features across 4 orthogonal drawers (Vibe, Credit Spread, VIX/VRP/ATR, Yield Curve/USD)
  2. Run Stage 4 Module Ablation (`A0` -> `A1` -> `A2` -> `A3`) and select the V2 champion
     STRICTLY by Historical Inner-CV Plateau Score (zero OOS cherry-picking!)
  3. Compare V2 against V1 Baseline (60-pt), Pure Human Rules, and SPY Buy & Hold across
     all Hedge-Fund metrics (Sharpe, Calmar, Crisis Alpha, 50/50 Portfolio Marginal Value, Equal-Exposure MC)
  4. Execute Zero Look-Ahead Physical Truncation Tests (25 feature dates + 5 full-pipeline re-trainings)
     and 5-Seed Block Sign-Flip Permutation Test
  5. Export V2 trades, daily NAVs, feature funnel audit, ablation table, and 4 high-res charts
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
from metrics_hf import compute_hedge_fund_metrics, run_v2_truncation_and_permutation_audits
from strategies import WalkForwardTreeStrategy, human_rule_strategy
from strategies_v2 import WalkForwardEnsembleV2
from visualize_v2 import (
    plot_ablation_and_importances,
    plot_crisis_alpha_and_audits,
    plot_v2_case_studies,
    plot_v2_equity_and_drawdown,
)

_art_env = os.environ.get("ARTIFACT_DIR", "").strip()
ARTIFACT_DIR = Path(_art_env) if _art_env else None


def main() -> None:
    t0 = time.monotonic()
    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    cost_rate = 0.0003

    print("[1/6] Loading PIT SPY+Macro dataset & computing orthogonal V2 features...")
    raw_df = pd.read_csv(ROOT / "data" / "spy_macro_daily.csv")
    df, groups = compute_v2_features(raw_df)
    print("      Feature drawers:", {k: len(v) for k, v in groups.items()})

    oos_mask = pd.to_datetime(df["Date"]).dt.year >= 2004
    oos_df = df.loc[oos_mask].copy().reset_index(drop=True)
    bt_bh, tr_bh = run_backtest(oos_df["Date"], oos_df["Close"], pd.Series(1.0, index=oos_df.index), cost_rate=0.0)
    hf_bh = compute_metrics(bt_bh, tr_bh)

    print("[2/6] Evaluating V1 Baseline (60-pt Pure Vibe Tree) & Pure Human Rules...")
    wf_v1 = WalkForwardTreeStrategy(groups["vibe"], first_oos_year=2004, cost_rate=cost_rate)
    v1_pos, v1_score = wf_v1.fit_predict_walk_forward(df)
    human_pos = human_rule_strategy(df)

    bt_v1, tr_v1 = run_backtest(
        oos_df["Date"], oos_df["Close"], v1_pos.loc[oos_mask].reset_index(drop=True), cost_rate=cost_rate
    )
    bt_hum, tr_hum = run_backtest(
        oos_df["Date"], oos_df["Close"], human_pos.loc[oos_mask].reset_index(drop=True), cost_rate=cost_rate
    )
    hf_v1 = compute_hedge_fund_metrics(bt_v1, bt_bh, tr_v1)
    hf_hum = compute_hedge_fund_metrics(bt_hum, bt_bh, tr_hum)

    print("[3/6] Running Stage 4 Progressive Feature Module Ablation...")
    ablation_configs = [
        ("A0: Vibe Pruned\n+ Ensemble", "A0_Vibe_Pruned_Ensemble", groups["vibe"]),
        ("A1: +Credit\nSpreads", "A1_Plus_Credit", groups["vibe"] + groups["credit"]),
        ("A2: +Credit\n+VIX/ATR", "A2_Plus_Credit_VIX_ATR", groups["vibe"] + groups["credit"] + groups["vix_atr"]),
        ("A3: +Credit+VIX\n+Rates/USD", "A3_Full_All_Drawers", groups["vibe"] + groups["credit"] + groups["vix_atr"] + groups["rates_usd"]),
    ]

    ablation_rows = [
        {
            "short_name": "V1 Baseline\n(60-pt)",
            "config_id": "V1_Baseline",
            "inner_cv_plateau": round(float(np.mean([r["inner_cv_obj"] for r in wf_v1.yearly_logs])), 4),
            "sharpe": round(hf_v1["sharpe"], 4),
            "cagr": round(hf_v1["cagr"], 4),
            "max_dd": round(hf_v1["max_dd"], 4),
            "calmar": round(hf_v1["calmar"], 4),
            "eq_exp_sharpe_pct": hf_v1["equal_exposure_mc"]["sharpe_percentile"],
            "eq_exp_calmar_pct": hf_v1["equal_exposure_mc"]["calmar_percentile"],
        }
    ]

    ablation_runs = {}
    for short_lbl, cid, cols in ablation_configs:
        wf_cand = WalkForwardEnsembleV2(cols, groups, first_oos_year=2004, cost_rate=cost_rate)
        p_cand, s_cand = wf_cand.fit_predict_walk_forward(df)
        bt_c, tr_c = run_backtest(
            oos_df["Date"], oos_df["Close"], p_cand.loc[oos_mask].reset_index(drop=True), cost_rate=cost_rate
        )
        hf_c = compute_hedge_fund_metrics(bt_c, bt_bh, tr_c)
        ablation_runs[cid] = (cols, wf_cand, p_cand, s_cand, bt_c, tr_c, hf_c)
        ablation_rows.append(
            {
                "short_name": short_lbl,
                "config_id": cid,
                "inner_cv_plateau": round(wf_cand.avg_inner_cv_score_, 4),
                "sharpe": round(hf_c["sharpe"], 4),
                "cagr": round(hf_c["cagr"], 4),
                "max_dd": round(hf_c["max_dd"], 4),
                "calmar": round(hf_c["calmar"], 4),
                "eq_exp_sharpe_pct": hf_c["equal_exposure_mc"]["sharpe_percentile"],
                "eq_exp_calmar_pct": hf_c["equal_exposure_mc"]["calmar_percentile"],
            }
        )
        print(
            f"      {cid:25s} | InnerCV={wf_cand.avg_inner_cv_score_:.4f} | "
            f"OOS Sharpe={hf_c['sharpe']:.3f}, CAGR={hf_c['cagr']*100:.2f}%, MaxDD={hf_c['max_dd']*100:.2f}%, "
            f"MC_Sharpe_Pct={hf_c['equal_exposure_mc']['sharpe_percentile']}%"
        )

    # Select final V2 configuration strictly by highest Historical Inner-CV Plateau Score among external-enhanced models (or overall A0..A3)!
    ext_cids = ["A1_Plus_Credit", "A2_Plus_Credit_VIX_ATR", "A3_Full_All_Drawers"]
    best_cid = max(ext_cids, key=lambda k: ablation_runs[k][1].avg_inner_cv_score_)
    v2_cols, wf_v2, v2_pos, v2_score, bt_v2, tr_v2, hf_v2 = ablation_runs[best_cid]
    print(f"      -> Selected V2 Champion strictly by Inner-CV Plateau Score: {best_cid}")

    df["v1_pos"] = v1_pos
    df["v2_pos"] = v2_pos
    df["v2_score"] = v2_score
    oos_df["v2_pos"] = v2_pos.loc[oos_mask].values
    oos_df["v2_score"] = v2_score.loc[oos_mask].values

    print("[4/6] Running V2 Zero Look-Ahead Physical Truncation & Permutation Audits...")
    audit_res = run_v2_truncation_and_permutation_audits(
        raw_df, df, v2_cols, groups, v2_pos, v2_score, real_v2_sharpe=hf_v2["sharpe"], first_oos_year=2004, cost_rate=cost_rate
    )
    print(
        f"      Feature Truncation diff={audit_res['feature_truncation']['max_abs_feature_diff']:.1e} | "
        f"Pipeline Truncation diff={audit_res['pipeline_truncation']['max_pos_diff']:.1e} | "
        f"Perm Mean Sharpe={audit_res['label_permutation']['mean_shuffled_sharpe']:.3f} vs Real={hf_v2['sharpe']:.3f}"
    )

    print("[5/6] Exporting V2 trades, daily NAVs, funnel audit, ablation table & JSON...")
    tr_v2.to_csv(out_dir / "trades_v2_oos.csv", index=False)
    pd.DataFrame(ablation_rows).to_csv(out_dir / "ablation_results_v2.csv", index=False)
    pd.DataFrame(wf_v2.yearly_logs).to_csv(out_dir / "walk_forward_yearly_log_v2.csv", index=False)
    if wf_v2.last_funnel_audit_ is not None:
        wf_v2.last_funnel_audit_.to_csv(out_dir / "feature_funnel_audit_v2.csv", index=False)
    wf_v2.feature_importances_.rename("importance").to_csv(out_dir / "feature_importances_v2.csv")

    daily_v2 = pd.DataFrame(
        {
            "Date": oos_df["Date"],
            "SPY_Close": oos_df["Close"].round(4),
            "VIX_Close": oos_df["vix_close"].round(2),
            "Credit_BAA10Y_Lag1": oos_df["baa10y_lag1"].round(3),
            "YC_10Y_3M_Slope": oos_df.get("yc_10y_3m_slope", pd.Series(0.0, index=oos_df.index)).round(3),
            "V2_Kelly_Score": oos_df["v2_score"].round(4),
            "V2_Target_Pos": bt_v2["pos"],
            "V2_Held_Pos": bt_v2["held_pos"],
            "V2_Net_Return": bt_v2["net_ret"].round(6),
            "V2_NAV": bt_v2["equity"].round(6),
            "V1_NAV": bt_v1["equity"].round(6),
            "SPY_BH_NAV": bt_bh["equity"].round(6),
        }
    )
    daily_v2.to_csv(out_dir / "daily_positions_and_nav_v2_oos.csv", index=False)

    summary_v2 = {
        "oos_period": f"{oos_df['Date'].iloc[0]} to {oos_df['Date'].iloc[-1]}",
        "selected_v2_module": best_cid,
        "position_counts_v2": {str(k): int(v) for k, v in bt_v2["pos"].value_counts().sort_index().items()},
        "ablation_table": ablation_rows,
        "metrics_comparison_2004_2026": {
            "V2_Phase1_Ensemble": hf_v2,
            "V1_Baseline_60pt": hf_v1,
            "Pure_Human_Rules": hf_hum,
            "SPY_Buy_And_Hold": hf_bh,
        },
        "top_18_v2_features": {
            k: round(float(v), 5) for k, v in wf_v2.feature_importances_[wf_v2.feature_importances_ > 0].head(18).items()
        },
        "sanity_audits_v2": audit_res,
        "runtime_sec": round(time.monotonic() - t0, 2),
    }
    with open(out_dir / "summary_metrics_v2.json", "w", encoding="utf-8") as f:
        json.dump(summary_v2, f, indent=2, ensure_ascii=False)

    print("[6/6] Rendering Phase 1 V1-vs-V2 comparison charts...")
    figs = [
        ("v2_fig1_equity_drawdown_comparison.png", lambda p: plot_v2_equity_and_drawdown(oos_df, bt_v2, bt_v1, bt_bh, hf_v2, hf_v1, hf_bh, p)),
        ("v2_fig2_ablation_and_feature_importance.png", lambda p: plot_ablation_and_importances(ablation_rows, wf_v2.feature_importances_, groups, p)),
        ("v2_fig3_crisis_and_regime_audit.png", lambda p: plot_v2_case_studies(df, p)),
        ("v2_fig4_hf_metrics_and_sanity.png", lambda p: plot_crisis_alpha_and_audits(hf_v2, hf_v1, audit_res, p)),
    ]
    if ARTIFACT_DIR is not None:
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    for fname, fn in figs:
        fpath = out_dir / fname
        fn(fpath)
        if ARTIFACT_DIR is not None:
            shutil.copy2(fpath, ARTIFACT_DIR / fname)

    print(f"Phase 1 V2 pipeline completed in {time.monotonic() - t0:.1f}s!")


if __name__ == "__main__":
    main()

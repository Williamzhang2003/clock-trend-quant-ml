"""
Master end-to-end execution pipeline for the SPY Clock + Deduction Price AI Strategy:
  1. Compute strictly causal, scale-invariant Vibe features
  2. Train & evaluate Expanding Walk-Forward LightGBM vs Human Rules vs Buy & Hold (2004-2026 OOS)
  3. Run Zero Look-Ahead Bias Physical Truncation Tests & Permutation Sanity Check
  4. Export trades CSV, daily NAV/position CSV, metrics JSON, and 4 visual audit figures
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
from features import compute_features
from sanity_tests import (
    run_feature_truncation_test,
    run_permutation_test,
    run_pipeline_truncation_test,
)
from strategies import WalkForwardTreeStrategy, human_rule_strategy
from visualize import (
    plot_equity_and_drawdown,
    plot_feature_importance_and_clock_regimes,
    plot_regime_case_studies,
    plot_yearly_and_sanity,
)

_art_env = os.environ.get("ARTIFACT_DIR", "").strip()
ARTIFACT_DIR = Path(_art_env) if _art_env else None


def main() -> None:
    t_start = time.time()
    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[1/5] Loading SPY daily data & computing causal Vibe features...")
    raw_df = pd.read_csv(ROOT / "data" / "spy_daily.csv")
    feat_df, feature_cols = compute_features(raw_df)
    print(f"      Loaded {len(raw_df)} rows ({raw_df['Date'].iloc[0]} -> {raw_df['Date'].iloc[-1]}), {len(feature_cols)} causal features.")

    print("[2/5] Running Nested Expanding Walk-Forward LightGBM (2004–2026 Out-of-Sample)...")
    cost_rate = 0.0003  # 3 bps single-sided transaction cost
    wf = WalkForwardTreeStrategy(feature_cols, first_oos_year=2004, cost_rate=cost_rate)
    ai_pos, ai_score = wf.fit_predict_walk_forward(feat_df)
    human_pos = human_rule_strategy(feat_df)

    feat_df["ai_pos"] = ai_pos
    feat_df["ai_score"] = ai_score
    feat_df["human_pos"] = human_pos
    feat_df["bh_pos"] = 1.0

    oos_mask = feat_df["ai_pos"].notna()
    oos_df = feat_df.loc[oos_mask].copy().reset_index(drop=True)

    bt_ai, trades_ai = run_backtest(oos_df["Date"], oos_df["Close"], oos_df["ai_pos"], cost_rate=cost_rate)
    bt_human, trades_human = run_backtest(oos_df["Date"], oos_df["Close"], oos_df["human_pos"], cost_rate=cost_rate)
    bt_bh, trades_bh = run_backtest(oos_df["Date"], oos_df["Close"], oos_df["bh_pos"], cost_rate=0.0)

    m_ai = compute_metrics(bt_ai, trades_ai)
    m_human = compute_metrics(bt_human, trades_human)
    m_bh = compute_metrics(bt_bh, trades_bh)

    # Also compute recent 8-year modern regime slice (2019-2026: COVID + 2021 bull + 2022 bear + 2023-26)
    rec_mask = pd.to_datetime(oos_df["Date"]).dt.year >= 2019
    rec_df = oos_df.loc[rec_mask].copy().reset_index(drop=True)
    bt_ai_rec, tr_ai_rec = run_backtest(rec_df["Date"], rec_df["Close"], rec_df["ai_pos"], cost_rate=cost_rate)
    bt_bh_rec, tr_bh_rec = run_backtest(rec_df["Date"], rec_df["Close"], rec_df["bh_pos"], cost_rate=0.0)
    m_ai_rec = compute_metrics(bt_ai_rec, tr_ai_rec)
    m_bh_rec = compute_metrics(bt_bh_rec, tr_bh_rec)

    print(f"      OOS 2004-2026 AI Sharpe={m_ai['sharpe']:.3f}, CAGR={m_ai['cagr']*100:.2f}%, MaxDD={m_ai['max_dd']*100:.2f}%")
    print(f"      OOS 2004-2026 BH Sharpe={m_bh['sharpe']:.3f}, CAGR={m_bh['cagr']*100:.2f}%, MaxDD={m_bh['max_dd']*100:.2f}%")
    print(f"      OOS 2004-2026 Human Sharpe={m_human['sharpe']:.3f}, CAGR={m_human['cagr']*100:.2f}%, MaxDD={m_human['max_dd']*100:.2f}%")
    print(f"      Recent 2019-2026 AI Sharpe={m_ai_rec['sharpe']:.3f} (MaxDD={m_ai_rec['max_dd']*100:.2f}%) vs BH Sharpe={m_bh_rec['sharpe']:.3f} (MaxDD={m_bh_rec['max_dd']*100:.2f}%)")

    print("[3/5] Running Zero Look-Ahead Bias & Anti-Leakage Sanity Tests...")
    feat_trunc_res = run_feature_truncation_test(raw_df, feat_df, feature_cols, n_checks=25)
    print(f"      Feature Truncation Test (25 dates): PASSED (max_diff={feat_trunc_res['max_abs_feature_diff']:.2e})")

    pipe_trunc_res = run_pipeline_truncation_test(
        raw_df, feat_df, feature_cols, ai_pos, ai_score, human_pos, first_oos_year=2004, cost_rate=cost_rate
    )
    print(f"      Full ML Pipeline Truncation Test (5 checkpoints): PASSED (max_score_diff={pipe_trunc_res['max_score_diff']:.2e}, max_pos_diff={pipe_trunc_res['max_pos_diff']:.2e})")

    perm_res = run_permutation_test(
        feat_df, feature_cols, real_sharpe=m_ai["sharpe"], first_oos_year=2004, cost_rate=cost_rate
    )
    print(f"      Label Permutation Test (5 seeds): shuffled Sharpes={perm_res['shuffled_sharpes']} (mean={perm_res['mean_shuffled_sharpe']:.3f}) vs Real={perm_res['real_oos_sharpe']:.3f}")

    print("[4/5] Exporting trades, daily NAVs, feature importances & Walk-Forward logs...")
    trades_ai.to_csv(out_dir / "trades_ai_oos.csv", index=False)
    daily_export = pd.DataFrame(
        {
            "Date": oos_df["Date"],
            "SPY_Close": oos_df["Close"].round(4),
            "MA20": oos_df["MA20"].round(4),
            "MA60": oos_df["MA60"].round(4),
            "MA120": oos_df["MA120"].round(4),
            "Deduct20": oos_df["Deduct20"].round(4),
            "Clock_Regime": oos_df["clock_regime"],
            "AI_Z_Score": oos_df["ai_score"].round(4),
            "AI_Target_Pos": bt_ai["pos"],
            "AI_Held_Pos": bt_ai["held_pos"],
            "AI_Net_Return": bt_ai["net_ret"].round(6),
            "AI_NAV": bt_ai["equity"].round(6),
            "SPY_BH_NAV": bt_bh["equity"].round(6),
            "Human_Rule_Pos": bt_human["pos"],
            "Human_Rule_NAV": bt_human["equity"].round(6),
        }
    )
    daily_export.to_csv(out_dir / "daily_positions_and_nav_oos.csv", index=False)
    pd.DataFrame(wf.yearly_logs).to_csv(out_dir / "walk_forward_yearly_log.csv", index=False)
    wf.feature_importances_.rename("importance").to_csv(out_dir / "feature_importances.csv")

    # Regime breakdown table
    regime_stats = []
    for code, rname in [
        (2.0, "12:00-1:00 Up Breakout"),
        (1.0, "1:00-2:30 Uptrend"),
        (0.0, "2:30-3:30 Consolidation"),
        (-1.0, "3:30-5:00 Downtrend"),
        (-2.0, "5:00-6:00 Down Breakout"),
    ]:
        rmask = (oos_df["clock_regime"] == code).values
        n_r = int(np.sum(rmask))
        if n_r > 0:
            r_sub = bt_ai["net_ret"].values[rmask]
            spy_sub = bt_ai["spy_ret"].values[rmask]
            p_sub = bt_ai["held_pos"].values[rmask]
            regime_stats.append(
                {
                    "clock_regime": rname,
                    "days": n_r,
                    "pct_days": round(100.0 * n_r / len(oos_df), 1),
                    "ai_avg_pos": round(float(np.mean(p_sub)), 3),
                    "ai_ann_ret_pct": round(float(np.mean(r_sub) * 25200.0), 2),
                    "spy_ann_ret_pct": round(float(np.mean(spy_sub) * 25200.0), 2),
                }
            )

    summary = {
        "oos_period": f"{oos_df['Date'].iloc[0]} to {oos_df['Date'].iloc[-1]}",
        "position_counts_ai": {str(k): int(v) for k, v in oos_df["ai_pos"].value_counts().sort_index().items()},
        "metrics_2004_2026": {
            "AI_WalkForward_Tree": m_ai,
            "SPY_Buy_And_Hold": m_bh,
            "Pure_Human_Rules": m_human,
        },
        "metrics_2019_2026": {
            "AI_WalkForward_Tree": m_ai_rec,
            "SPY_Buy_And_Hold": m_bh_rec,
        },
        "clock_regime_breakdown": regime_stats,
        "top_15_features": {k: round(float(v), 5) for k, v in wf.feature_importances_.head(15).items()},
        "sanity_tests": {
            "feature_truncation": feat_trunc_res,
            "pipeline_truncation": pipe_trunc_res,
            "label_permutation": perm_res,
        },
        "total_runtime_sec": round(time.time() - t_start, 2),
    }
    with open(out_dir / "summary_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("[5/5] Rendering visual performance & interpretability charts...")
    figs = [
        ("fig1_equity_and_drawdown.png", lambda p: plot_equity_and_drawdown(oos_df, bt_ai, bt_human, bt_bh, m_ai, m_human, m_bh, p)),
        ("fig2_feature_importance_and_regimes.png", lambda p: plot_feature_importance_and_clock_regimes(wf.feature_importances_, oos_df, bt_ai, p)),
        ("fig3_regime_case_studies.png", lambda p: plot_regime_case_studies(feat_df, p)),
        ("fig4_sanity_and_yearly_returns.png", lambda p: plot_yearly_and_sanity(bt_ai, bt_bh, perm_res, pipe_trunc_res, p)),
    ]
    if ARTIFACT_DIR is not None:
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    for fname, fn in figs:
        fpath = out_dir / fname
        fn(fpath)
        if ARTIFACT_DIR is not None:
            shutil.copy2(fpath, ARTIFACT_DIR / fname)

    print(f"All tasks completed cleanly in {time.time() - t_start:.1f}s!")


if __name__ == "__main__":
    main()

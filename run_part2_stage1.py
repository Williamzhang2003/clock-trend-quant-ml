"""
Part 2 Stage 1 (40 -> 65 pts) Master Runner (`run_part2_stage1.py`):
  - Step 0: Golden `10+1` baseline anchor (`S0_Discrete_Rule`, ZERO ML) vs legacy `9+1`
  - Step 1: Pure-Math Signal Layer Refactoring Ablation Ladder (`S0 -> S5`):
      S0_Discrete_Rule         : Frozen human_rule_strategy {-1, -0.5, 0, +0.5, +1}
      S1_Cont_SingleH          : Single-horizon continuous clock-trend MA(20/60/120)
      S2_Cont_MultiH_Raw       : Multi-horizon (10/30/60, 20/60/120, 40/120/240)
      S3_Cont_MultiH_EMA5      : Multi-horizon + causal EMA(span=5)
      S4_Cont_MultiH_EMA10     : Multi-horizon + causal EMA(span=10)
      S5_Cont_MultiH_EMA5_Hyst : Multi-horizon + causal EMA(span=5) + hysteresis filter
  - Position sizer (`build_vol_parity_weights`) kept 100% IDENTICAL across Step 0 & Step 1
    so the ablation isolates pure signal-layer impact.
  - STRICT HOLDOUT VAULT ENFORCEMENT:
      Default `--end-date 2018-12-31` physically drops ALL rows > 2018-12-31 before ANY computation!
      Attempting `--end-date > 2018-12-31` without `--unlock-vault` raises ValueError immediately.
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

import numpy as np
import pandas as pd

from multi_asset_engine import (
    GOLDEN10_ASSETS,
    build_monthly_60_40_weights,
    build_vol_parity_weights,
    compute_all_asset_rule_signals_and_vols,
    compute_asset_attribution,
    compute_asset_excess_returns,
    compute_portfolio_metrics,
    run_multi_asset_backtest,
)
from multi_asset_signals import compute_stage1_signal_variants
from visualize_part2_stage1 import (
    plot_stage1_ablation_overview,
    plot_stage1_golden10_attribution,
)

DEFAULT_END_DATE = "2018-12-31"
OOS_START_DATE = "2004-01-01"
VAULT_BOUNDARY = "2018-12-31"

SIGNAL_ORDER = [
    "S0_Discrete_Rule",
    "S1_Cont_SingleH",
    "S2_Cont_MultiH_Raw",
    "S3_Cont_MultiH_EMA5",
    "S4_Cont_MultiH_EMA10",
    "S5_Cont_MultiH_EMA5_Hyst",
]

TARGET_VOL = 0.10
SINGLE_CAP = 0.35
DEADBAND = 0.02

_art_env = os.environ.get("ARTIFACT_DIR", "").strip()
ARTIFACT_DIR = Path(_art_env) if _art_env else None


def run_physical_truncation_audit(
    raw_panel_dev: pd.DataFrame,
    ref_weights_15_map: Dict[str, pd.DataFrame],
    assets: List[str],
) -> dict:
    """
    Physical Truncation Audit at 3 dev checkpoints (strictly <= 2018-12-31):
      Delete all rows after checkpoint date, recompute S0 + all 5 continuous variants,
      causal volatilities, and Vol-Parity target weights from scratch; assert 0.0 diff!
    """
    checkpoints = ["2008-10-15", "2011-08-09", "2018-12-24"]
    dt_s = pd.to_datetime(raw_panel_dev["Date"])
    max_diff_overall = 0.0
    per_variant_max: Dict[str, float] = {v: 0.0 for v in SIGNAL_ORDER}
    logs = []

    for td in checkpoints:
        idx = int(np.where(dt_s >= pd.to_datetime(td))[0][0])
        sub = raw_panel_dev.iloc[: idx + 1].copy().reset_index(drop=True)

        sig_s0_sub, vol_sub = compute_all_asset_rule_signals_and_vols(sub, assets=assets)
        cont_sub = compute_stage1_signal_variants(sub, assets=assets)
        all_sigs_sub = {"S0_Discrete_Rule": sig_s0_sub, **cont_sub}

        cp_diffs = {}
        for v in SIGNAL_ORDER:
            w_sub = build_vol_parity_weights(
                all_sigs_sub[v],
                vol_sub,
                target_vol=TARGET_VOL,
                single_asset_cap=SINGLE_CAP,
                gross_lev_cap=1.5,
                deadband=DEADBAND,
                assets=assets,
            )
            diff = float(np.max(np.abs(ref_weights_15_map[v].iloc[idx].values - w_sub.iloc[idx].values)))
            cp_diffs[v] = diff
            per_variant_max[v] = max(per_variant_max[v], diff)
            max_diff_overall = max(max_diff_overall, diff)
            if diff > 1e-12:
                raise AssertionError(f"Truncation mismatch for {v} at {td}: diff={diff}")

        logs.append({"date": str(raw_panel_dev.loc[idx, "Date"]), "diffs": cp_diffs})

    return {
        "passed": True,
        "max_diff_overall": max_diff_overall,
        "per_variant_max_diff": per_variant_max,
        "checkpoints": logs,
    }


def select_stage1_winner(
    ablation_rows: List[dict],
    cost_stress_10: Dict[str, Dict[str, dict]],
    cost_stress_15: Dict[str, Dict[str, dict]],
) -> Tuple[str, str]:
    """
    Transparent pre-committed Stage 1 selection among continuous candidates (S1..S5):
      1. Prefer candidates meeting Turnover <= 15x/yr on 1.5x cap (and ideally <= 12x).
      2. Rank by composite cost-resilient score on 1.5x cap:
         0.40 * ExSh(3bps) + 0.35 * ExSh(10bps) + 0.25 * Calmar(3bps),
         requiring positive 10 bps ExSh and positive 2008 Crisis Alpha.
      3. Simplicity tie-breaker: prefer earlier variant in ladder (fewer moving parts) if within 0.015.
    """
    simplicity_order = [
        "S1_Cont_SingleH",
        "S2_Cont_MultiH_Raw",
        "S3_Cont_MultiH_EMA5",
        "S4_Cont_MultiH_EMA10",
        "S5_Cont_MultiH_EMA5_Hyst",
    ]
    rows_15 = {r["signal"]: r for r in ablation_rows if r["lev_cap"] == "1.5x" and r["signal"] in simplicity_order}
    rows_10 = {r["signal"]: r for r in ablation_rows if r["lev_cap"] == "1.0x" and r["signal"] in simplicity_order}

    eligible = [
        v for v in simplicity_order
        if rows_15[v]["ann_turnover"] <= 15.0
        and cost_stress_15[v]["10bps"]["excess_sharpe"] > 0.0
        and (rows_15[v]["ret_2008_gfc"] or -999.0) > 0.0
    ]
    pool = eligible if eligible else simplicity_order

    scores = {}
    for v in pool:
        sh3 = cost_stress_15[v]["3bps"]["excess_sharpe"]
        sh10 = cost_stress_15[v]["10bps"]["excess_sharpe"]
        cal3 = rows_15[v]["calmar"]
        scores[v] = 0.40 * sh3 + 0.35 * sh10 + 0.25 * cal3

    best_score = max(scores.values())
    # Simplicity tie-breaker within 0.015 of top composite score
    for v in simplicity_order:
        if v in scores and scores[v] >= best_score - 0.015:
            reason = (
                f"Gate-eligible={len(eligible)}/{len(simplicity_order)}; "
                f"composite(0.40*Sh3+0.35*Sh10+0.25*Calmar)={scores[v]:.4f} "
                f"(top={best_score:.4f}, simplicity tie-break=0.015); "
                f"1.5x Turn={rows_15[v]['ann_turnover']:.2f}x, ExSh3={cost_stress_15[v]['3bps']['excess_sharpe']:.3f}, "
                f"ExSh10={cost_stress_15[v]['10bps']['excess_sharpe']:.3f}; "
                f"1.0x Turn={rows_10[v]['ann_turnover']:.2f}x, ExSh10={cost_stress_10[v]['10bps']['excess_sharpe']:.3f}"
            )
            return v, reason

    top_v = max(scores, key=scores.get)
    return top_v, f"Top composite score={scores[top_v]:.4f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Part 2 Stage 1 (40 -> 65 pts) Signal Refactoring")
    parser.add_argument("--end-date", type=str, default=DEFAULT_END_DATE)
    parser.add_argument("--unlock-vault", action="store_true")
    args = parser.parse_args()

    if args.end_date > VAULT_BOUNDARY and not args.unlock_vault:
        raise ValueError(
            f"Holdout Vault (>{VAULT_BOUNDARY}) is LOCKED! "
            "Pass --unlock-vault ONLY after Stage 4 final freeze."
        )

    t0 = time.monotonic()
    assets = GOLDEN10_ASSETS
    data_csv = ROOT / "data" / "multi_asset_panel_golden10_daily.csv"
    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/6] Loading Golden 10+1 panel & PHYSICALLY truncating to <= {args.end_date} (Vault LOCKED)...")
    panel_full = pd.read_csv(data_csv)
    panel = panel_full[panel_full["Date"] <= args.end_date].copy().reset_index(drop=True)
    del panel_full  # ensure post-2018 rows do not remain in memory
    print(f"      Active dev panel: {len(panel)} rows ({panel['Date'].iloc[0]} -> {panel['Date'].iloc[-1]})")

    print("[2/6] Computing excess returns, frozen S0 discrete rule, 5 continuous Stage 1 signals & vols...")
    ex_ret_df, rf_daily, raw_ret_df = compute_asset_excess_returns(panel, assets=assets)
    sig_s0, vol_df = compute_all_asset_rule_signals_and_vols(panel, assets=assets)
    cont_sigs = compute_stage1_signal_variants(panel, assets=assets)
    all_sigs: Dict[str, pd.DataFrame] = {"S0_Discrete_Rule": sig_s0, **cont_sigs}

    # Restrict strictly to OOS window (2004-01-01 -> args.end_date)
    oos_mask = panel["Date"] >= OOS_START_DATE
    oos_dates = panel.loc[oos_mask, "Date"].reset_index(drop=True)
    oos_ex = ex_ret_df.loc[oos_mask].reset_index(drop=True)
    oos_raw = raw_ret_df.loc[oos_mask].reset_index(drop=True)
    oos_rf = rf_daily.loc[oos_mask].reset_index(drop=True)

    print(f"[3/6] Running Stage 1 ablation backtests ({oos_dates.iloc[0]} -> {oos_dates.iloc[-1]}) at 1.0x & 1.5x...")
    w_map_10: Dict[str, pd.DataFrame] = {}
    w_map_15: Dict[str, pd.DataFrame] = {}
    bts_10: Dict[str, pd.DataFrame] = {}
    bts_15: Dict[str, pd.DataFrame] = {}
    metrics_10: Dict[str, dict] = {}
    metrics_15: Dict[str, dict] = {}
    cost_stress_10: Dict[str, Dict[str, dict]] = {}
    cost_stress_15: Dict[str, Dict[str, dict]] = {}
    ablation_rows: List[dict] = []

    for v in SIGNAL_ORDER:
        w10 = build_vol_parity_weights(
            all_sigs[v], vol_df, TARGET_VOL, SINGLE_CAP, 1.0, DEADBAND, assets=assets
        )
        w15 = build_vol_parity_weights(
            all_sigs[v], vol_df, TARGET_VOL, SINGLE_CAP, 1.5, DEADBAND, assets=assets
        )
        w_map_10[v] = w10
        w_map_15[v] = w15

        for lev_label, w_full, bts_d, met_d, cs_d in [
            ("1.0x", w10, bts_10, metrics_10, cost_stress_10),
            ("1.5x", w15, bts_15, metrics_15, cost_stress_15),
        ]:
            w_oos = w_full.loc[oos_mask].reset_index(drop=True)
            bt3 = run_multi_asset_backtest(oos_dates, oos_ex, oos_rf, w_oos, cost_rate=0.0003, assets=assets)
            m3 = compute_portfolio_metrics(bt3, cost_rate_bps=3.0)
            bts_d[v] = bt3
            met_d[v] = m3
            cs_d[v] = {}

            for bps in (3, 5, 10):
                bt_s = bt3 if bps == 3 else run_multi_asset_backtest(
                    oos_dates, oos_ex, oos_rf, w_oos, cost_rate=bps / 10000.0, assets=assets
                )
                ms = m3 if bps == 3 else compute_portfolio_metrics(bt_s, cost_rate_bps=float(bps))
                cs_d[v][f"{bps}bps"] = {
                    "cagr_pct": ms["cagr_pct"],
                    "excess_sharpe": ms["excess_sharpe"],
                    "max_dd_pct": ms["max_dd_pct"],
                    "calmar": ms["calmar"],
                    "ann_cost_drag_pct": ms["ann_cost_drag_pct"],
                }

            ablation_rows.append(
                {
                    "signal": v,
                    "lev_cap": lev_label,
                    "cagr_pct": m3["cagr_pct"],
                    "ann_vol_pct": m3["ann_vol_pct"],
                    "excess_sharpe_3bps": m3["excess_sharpe"],
                    "excess_sharpe_5bps": cs_d[v]["5bps"]["excess_sharpe"],
                    "excess_sharpe_10bps": cs_d[v]["10bps"]["excess_sharpe"],
                    "raw_sharpe_rf0": m3["raw_sharpe_rf0"],
                    "sortino": m3["sortino"],
                    "max_dd_pct": m3["max_dd_pct"],
                    "calmar": m3["calmar"],
                    "avg_gross_lev": m3["avg_gross_lev"],
                    "avg_net_exp": m3["avg_net_exp"],
                    "ann_turnover": m3["ann_turnover"],
                    "ann_cost_drag_3bps_pct": m3["ann_cost_drag_pct"],
                    "ann_cost_drag_10bps_pct": cs_d[v]["10bps"]["ann_cost_drag_pct"],
                    "ret_2008_gfc": m3["episodes_cum_ret_pct"].get("2008_GFC"),
                    "ret_2011_euro": m3["episodes_cum_ret_pct"].get("2011_EuroDebt"),
                    "ret_2014_2016_comm": m3["episodes_cum_ret_pct"].get("2014_2016_CommBear"),
                    "ret_2018_hike": m3["episodes_cum_ret_pct"].get("2018_RateHike"),
                }
            )
            print(
                f"  {v:25s} [{lev_label}] | Sh3={m3['excess_sharpe']:.3f} Sh5={cs_d[v]['5bps']['excess_sharpe']:.3f} "
                f"Sh10={cs_d[v]['10bps']['excess_sharpe']:.3f} | CAGR={m3['cagr_pct']:5.2f}% Vol={m3['ann_vol_pct']:4.2f}% "
                f"MaxDD={m3['max_dd_pct']:6.2f}% Cal={m3['calmar']:.3f} | Turn={m3['ann_turnover']:4.1f}x "
                f"Cost3={m3['ann_cost_drag_pct']:.3f}% | 08={m3['episodes_cum_ret_pct'].get('2008_GFC'):+6.2f}%"
            )

    # Benchmarks on Golden 10+1
    ones_sig = pd.DataFrame(1.0, index=panel.index, columns=assets)
    w_static_10 = build_vol_parity_weights(ones_sig, vol_df, TARGET_VOL, SINGLE_CAP, 1.0, DEADBAND, assets=assets)
    w_static_15 = build_vol_parity_weights(ones_sig, vol_df, TARGET_VOL, SINGLE_CAP, 1.5, DEADBAND, assets=assets)
    w_6040 = build_monthly_60_40_weights(panel["Date"], raw_ret_df, assets=assets)
    w_spy = pd.DataFrame(0.0, index=panel.index, columns=assets)
    w_spy["SPY"] = 1.0

    benchmarks_metrics = {}
    print("\n  [Benchmarks on Golden 10+1 (2004-2018, 3 bps)]")
    for cid, w_full, cr in [
        ("Benchmark_60_40", w_6040, 0.0003),
        ("Static_VolParity_1.0x", w_static_10, 0.0003),
        ("Static_VolParity_1.5x", w_static_15, 0.0003),
        ("SPY_Buy_Hold", w_spy, 0.0),
    ]:
        w_oos = w_full.loc[oos_mask].reset_index(drop=True)
        bt = run_multi_asset_backtest(oos_dates, oos_ex, oos_rf, w_oos, cost_rate=cr, assets=assets)
        m = compute_portfolio_metrics(bt, cost_rate_bps=cr * 10000.0)
        bts_15[cid] = bt
        metrics_15[cid] = m
        benchmarks_metrics[cid] = m
        print(
            f"  {cid:25s}        | Sh3={m['excess_sharpe']:.3f} | CAGR={m['cagr_pct']:5.2f}% "
            f"Vol={m['ann_vol_pct']:5.2f}% MaxDD={m['max_dd_pct']:6.2f}% Cal={m['calmar']:.3f} | "
            f"Turn={m['ann_turnover']:4.1f}x | 08={m['episodes_cum_ret_pct'].get('2008_GFC'):+6.2f}%"
        )

    # Load legacy 9+1 40-pt summary for apples-to-apples Step 0 comparison
    legacy_path = out_dir / "part2_60pt_dev_summary.json"
    legacy_9p1 = None
    if legacy_path.exists():
        with open(legacy_path, "r", encoding="utf-8") as f:
            leg = json.load(f)
        legacy_9p1 = {
            "window": leg.get("window"),
            "assets": leg.get("assets"),
            "comparison_table": leg.get("comparison_table"),
            "cost_stress_tests": leg.get("cost_stress_tests"),
        }

    # Select winning Stage 1 variant transparently
    winner_name, winner_reason = select_stage1_winner(ablation_rows, cost_stress_10, cost_stress_15)
    print(f"\n[4/6] Selected Stage 1 Winner: {winner_name}")
    print(f"      Reason: {winner_reason}")

    # 10-asset & 4-class attribution for S0 and Winner (at 1.0x and 1.5x)
    attr_s0_10, cls_s0_10 = compute_asset_attribution(
        w_map_10["S0_Discrete_Rule"].loc[oos_mask].reset_index(drop=True),
        oos_ex, oos_raw, all_sigs["S0_Discrete_Rule"].loc[oos_mask].reset_index(drop=True),
        oos_rf, cost_rate=0.0003, assets=assets,
    )
    attr_win_10, cls_win_10 = compute_asset_attribution(
        w_map_10[winner_name].loc[oos_mask].reset_index(drop=True),
        oos_ex, oos_raw, all_sigs[winner_name].loc[oos_mask].reset_index(drop=True),
        oos_rf, cost_rate=0.0003, assets=assets,
    )
    attr_win_15, cls_win_15 = compute_asset_attribution(
        w_map_15[winner_name].loc[oos_mask].reset_index(drop=True),
        oos_ex, oos_raw, all_sigs[winner_name].loc[oos_mask].reset_index(drop=True),
        oos_rf, cost_rate=0.0003, assets=assets,
    )

    print(f"\n  [10-Asset Attribution - {winner_name} (1.0x cap, 3 bps, 2004-2018)]")
    for r in attr_win_10:
        r0 = next(x for x in attr_s0_10 if x["asset"] == r["asset"])
        print(
            f"    {r['label']:17s} ({r['asset_class']:9s}) | M1_Sh={r0['m1_excess_sharpe']:+.3f}->{r['m1_excess_sharpe']:+.3f} | "
            f"M1_Turn={r0['m1_ann_turnover']:4.1f}->{r['m1_ann_turnover']:4.1f}x | "
            f"Gross={r['port_ann_gross_pnl_pct']:+.3f}% Cost={r['port_ann_cost_pct']:.3f}% Net={r['port_ann_excess_pnl_pct']:+.3f}% | "
            f"RiskSh={r['port_risk_share_pct']:5.1f}%"
        )
    print(f"  Class Net Excess PnL (%/yr): S0(1.0x)={cls_s0_10} | {winner_name}(1.0x)={cls_win_10} | {winner_name}(1.5x)={cls_win_15}")

    # Physical truncation audit across S0 + all 5 continuous variants
    print("\n[5/6] Running Physical Truncation Audit (2008-10-15, 2011-08-09, 2018-12-24) across ALL 6 variants...")
    trunc_res = run_physical_truncation_audit(panel, w_map_15, assets=assets)
    print(f"      PASSED! max_diff_overall={trunc_res['max_diff_overall']:.2e}")
    for v, d in trunc_res["per_variant_max_diff"].items():
        print(f"        {v:25s}: max_diff={d:.2e}")

    print("\n[6/6] Exporting CSVs, JSON summary & diagnostic charts (DEV ONLY <= 2018-12-31)...")
    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(out_dir / "part2_stage1_dev_ablation.csv", index=False)
    pd.DataFrame(attr_s0_10).to_csv(out_dir / "part2_stage1_dev_attribution_s0.csv", index=False)
    pd.DataFrame(attr_win_10).to_csv(out_dir / "part2_stage1_dev_attribution_winner.csv", index=False)

    summary = {
        "window": f"{oos_dates.iloc[0]} -> {oos_dates.iloc[-1]}",
        "panel_range": f"{panel['Date'].iloc[0]} -> {panel['Date'].iloc[-1]}",
        "vault_locked": not args.unlock_vault,
        "end_date_cap": args.end_date,
        "assets": assets,
        "params": {
            "target_vol": TARGET_VOL,
            "single_asset_cap": SINGLE_CAP,
            "deadband": DEADBAND,
            "base_cost_bps": 3.0,
            "horizons": [[10, 30, 60], [20, 60, 120], [40, 120, 240]],
            "horizon_weights": [0.25, 0.50, 0.25],
            "fdm_prior": 1.15,
            "tanh_scale": 1.5,
        },
        "winner": {
            "name": winner_name,
            "reason": winner_reason,
        },
        "ablation_table": ablation_rows,
        "cost_stress_1.0x": cost_stress_10,
        "cost_stress_1.5x": cost_stress_15,
        "benchmarks_golden10": benchmarks_metrics,
        "legacy_9plus1_40pt": legacy_9p1,
        "attribution_s0_1.0x": attr_s0_10,
        "attribution_winner_1.0x": attr_win_10,
        "attribution_winner_1.5x": attr_win_15,
        "class_excess_pnl_s0_1.0x": cls_s0_10,
        "class_excess_pnl_winner_1.0x": cls_win_10,
        "class_excess_pnl_winner_1.5x": cls_win_15,
        "truncation_audit": trunc_res,
        "runtime_sec": round(time.monotonic() - t0, 2),
    }
    with open(out_dir / "part2_stage1_dev_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    f1 = out_dir / "part2_stage1_fig1_ablation_turnover_cost_dev.png"
    f2 = out_dir / "part2_stage1_fig2_golden10_attribution_dev.png"
    plot_stage1_ablation_overview(ablation_df, cost_stress_15, bts_15, metrics_15, winner_name, f1)
    plot_stage1_golden10_attribution(attr_s0_10, attr_win_10, winner_name, f2)
    if ARTIFACT_DIR is not None:
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f1, ARTIFACT_DIR / f1.name)
        shutil.copy2(f2, ARTIFACT_DIR / f2.name)

    print(f"\nPart 2 Stage 1 completed cleanly in {time.monotonic() - t0:.1f}s!")


if __name__ == "__main__":
    main()

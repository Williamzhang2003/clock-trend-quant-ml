"""
Part 2 Stage 3 (75 -> 85+ pts) Master Runner (`run_part2_stage3.py`):
  - Frozen Model 1 Direction Engine: Stage 1 winner `S3_Cont_MultiH_EMA5`
  - Model 2 Pooled Shallow Meta-Sizing (ALL 10 assets pooled in ONE training set!):
      Stage2_Baseline  : No-ML anchor (m_{i,t} == 1.0)
      M1_Ridge_3A      : Ridge (L2) on Tier 3A (17 universal + HMM weather features)
      M2_Logistic_3A   : LogisticRegression (L2) on Tier 3A
      M3_LGBM_3A       : Shallow regularized LightGBM (max_depth<=3) on Tier 3A
      M4_Best_3A_Carry : Best 3A model family + Tier 3B native Carry (UST10Y & USDJPY)
  - Evaluated uniformly across 3 frozen Stage 2 bases at BOTH 1.0x and 1.5x caps:
      P1_AsymVol_VolParity | P4a_CostAware_L1_k2 | P3a_Hier4_EqualClass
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
from typing import Dict, List

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

import numpy as np
import pandas as pd

from multi_asset_engine import (
    GOLDEN10_ASSETS,
    build_cost_aware_l1_weights,
    build_cov_risk_budget_weights,
    build_monthly_60_40_weights,
    build_vol_parity_cov_brake_weights,
    build_vol_parity_weights,
    compute_asymmetric_vols,
    compute_asset_attribution,
    compute_asset_excess_returns,
    compute_portfolio_metrics,
    compute_timezone_corrected_covariance,
    run_multi_asset_backtest,
)
from multi_asset_meta import (
    build_stage3_feature_panel,
    compute_yearly_causal_hmm_weather,
    run_pooled_meta_sizing,
)
from visualize_part2_stage3 import (
    plot_stage3_ablation_overview,
    plot_stage3_symmetry_and_features,
)

DEFAULT_END_DATE = "2018-12-31"
OOS_START_DATE = "2004-01-01"
VAULT_BOUNDARY = "2018-12-31"

TARGET_VOL = 0.10
SINGLE_CAP = 0.35
DEADBAND = 0.02
VOL_BOOST_CAP = 1.35
L1_LAM = 2.0
L1_KAPPA = 2.0
BASE_COST = 0.0003

BASES = ["P1_AsymVol_VolParity", "P4a_CostAware_L1_k2", "P3a_Hier4_EqualClass"]

_art_env = os.environ.get("ARTIFACT_DIR", "").strip()
ARTIFACT_DIR = Path(_art_env) if _art_env else None


def _build_base_weights(
    sig_df: pd.DataFrame,
    avol_df: pd.DataFrame,
    cov_arr: np.ndarray,
    corr_arr: np.ndarray,
    base_name: str,
    lev_cap: float,
    assets: List[str],
) -> pd.DataFrame:
    if base_name == "P1_AsymVol_VolParity":
        return build_vol_parity_weights(
            sig_df, avol_df, TARGET_VOL, SINGLE_CAP, lev_cap, DEADBAND, assets=assets
        )
    elif base_name == "P4a_CostAware_L1_k2":
        raw_t = build_vol_parity_cov_brake_weights(
            sig_df, avol_df, cov_arr, assets=assets, target_vol=TARGET_VOL,
            single_asset_cap=SINGLE_CAP, gross_lev_cap=lev_cap, return_raw_targets=True,
        )
        return build_cost_aware_l1_weights(
            raw_t, cov_arr, assets=assets, lam=L1_LAM, kappa=L1_KAPPA,
            cost_rate=BASE_COST, single_asset_cap=SINGLE_CAP, gross_lev_cap=lev_cap,
        )
    elif base_name == "P3a_Hier4_EqualClass":
        return build_cov_risk_budget_weights(
            sig_df, cov_arr, corr_arr, assets=assets, scheme="hier4_equal",
            target_vol=TARGET_VOL, single_asset_cap=SINGLE_CAP,
            gross_lev_cap=lev_cap, vol_boost_cap=VOL_BOOST_CAP, deadband=DEADBAND,
        )
    else:
        raise ValueError(f"Unknown base_name: {base_name}")


def _compute_class_risk_shares(attr_rows: List[dict]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for r in attr_rows:
        c = r["asset_class"]
        out[c] = out.get(c, 0.0) + r["port_risk_share_pct"]
    return {k: round(v, 1) for k, v in out.items()}


def run_end_to_end_truncation_audit(
    raw_panel_dev: pd.DataFrame,
    ref_p4a_weights: Dict[str, pd.DataFrame],
    best_3a_family: str,
    assets: List[str],
) -> dict:
    """
    FULL End-to-End Physical Truncation Audit at 3 dev checkpoints (<= 2018-12-31):
      Physically delete all rows after checkpoint date, recompute:
        excess returns -> asym vol -> TZ covariance -> ALL Stage 3 features ->
        ALL 10 asset-local causal HMMs -> Purged Walk-Forward Inner-CV & model fit ->
        causal multiplier m_{i,t} -> final P4a_CostAware_L1_k2 (1.5x) weights!
      Assert max_diff <= 1e-12 across M1_Ridge_3A, M3_LGBM_3A, and M4_Best_3A_Carry.
    """
    checkpoints = ["2008-10-15", "2011-08-09", "2018-12-24"]
    dt_s = pd.to_datetime(raw_panel_dev["Date"])
    audit_models = [
        ("M1_Ridge_3A", "ridge", False),
        ("M3_LGBM_3A", "lgbm", False),
        ("M4_Best_3A_Carry", best_3a_family, True),
    ]
    per_model_max = {name: 0.0 for name, _, _ in audit_models}
    overall_max = 0.0
    logs = []

    for td in checkpoints:
        idx = int(np.where(dt_s >= pd.to_datetime(td))[0][0])
        sub = raw_panel_dev.iloc[: idx + 1].copy().reset_index(drop=True)
        ex_sub, _, _ = compute_asset_excess_returns(sub, assets=assets)
        avol_sub = compute_asymmetric_vols(sub, assets=assets)
        cov_sub, corr_sub = compute_timezone_corrected_covariance(ex_sub, avol_sub, assets=assets)
        bundle_sub = build_stage3_feature_panel(sub, ex_sub, corr_sub, avol_sub, assets=assets, horizon=20)
        yrs_sub = pd.to_datetime(sub["Date"]).dt.year.values
        oos_yrs_sub = sorted(int(y) for y in np.unique(yrs_sub) if y >= 2004)
        hmm_sub = compute_yearly_causal_hmm_weather(bundle_sub["hmm_obs_arr"], yrs_sub, oos_yrs_sub)

        cp_diffs = {}
        for name, fam, use_c in audit_models:
            res_sub = run_pooled_meta_sizing(
                sub["Date"], bundle_sub, hmm_sub, assets=assets,
                model_family=fam, use_carry=use_c, first_oos_year=2004,
            )
            w_sub = _build_base_weights(
                res_sub["sized_sig_df"], avol_sub, cov_sub, corr_sub,
                "P4a_CostAware_L1_k2", 1.5, assets=assets,
            )
            diff = float(np.max(np.abs(ref_p4a_weights[name].iloc[idx].values - w_sub.iloc[idx].values)))
            cp_diffs[name] = diff
            per_model_max[name] = max(per_model_max[name], diff)
            overall_max = max(overall_max, diff)
            if diff > 1e-12:
                raise AssertionError(f"E2E truncation mismatch for {name} at {td}: diff={diff:.3e}")

        logs.append({"date": str(raw_panel_dev.loc[idx, "Date"]), "diffs": cp_diffs})

    return {
        "passed": True,
        "max_diff_overall": overall_max,
        "per_model_max_diff": per_model_max,
        "checkpoints": logs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Part 2 Stage 3 (75 -> 85+ pts) Pooled Meta-Sizing + Causal HMM")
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
    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/6] Loading Golden 10+1 panel & PHYSICALLY truncating to <= {args.end_date} (Vault LOCKED)...")
    panel_full = pd.read_csv(ROOT / "data" / "multi_asset_panel_golden10_daily.csv")
    panel = panel_full[panel_full["Date"] <= args.end_date].copy().reset_index(drop=True)
    del panel_full
    print(f"      Active dev panel: {len(panel)} rows ({panel['Date'].iloc[0]} -> {panel['Date'].iloc[-1]})")

    print("[2/6] Building S3 signal, asym vol, TZ covariance, Tier 3A/3B features & yearly causal HMMs...")
    ex_ret_df, rf_daily, raw_ret_df = compute_asset_excess_returns(panel, assets=assets)
    avol_df = compute_asymmetric_vols(panel, assets=assets, fast_win=20, slow_win=120)
    cov_arr, corr_arr = compute_timezone_corrected_covariance(ex_ret_df, avol_df, assets=assets)
    bundle = build_stage3_feature_panel(panel, ex_ret_df, corr_arr, avol_df, assets=assets, horizon=20)
    years = pd.to_datetime(panel["Date"]).dt.year.values
    oos_years = sorted(int(y) for y in np.unique(years) if y >= 2004)
    hmm_cache = compute_yearly_causal_hmm_weather(bundle["hmm_obs_arr"], years, oos_years)
    print(f"      Fitted {len(oos_years) * len(assets)} asset-local causal 3-state HMMs in {time.monotonic() - t0:.1f}s.")

    print("[3/6] Running Purged & Embargoed Pooled Walk-Forward Meta-Sizing (M1_Ridge, M2_Logistic, M3_LGBM)...")
    meta_results: Dict[str, dict] = {}
    sig_map: Dict[str, pd.DataFrame] = {"Stage2_Baseline": bundle["s3_df"]}

    for mname, fam in [("M1_Ridge_3A", "ridge"), ("M2_Logistic_3A", "logistic"), ("M3_LGBM_3A", "lgbm")]:
        tm = time.monotonic()
        res = run_pooled_meta_sizing(
            panel["Date"], bundle, hmm_cache, assets=assets,
            model_family=fam, use_carry=False, first_oos_year=2004,
        )
        meta_results[mname] = res
        sig_map[mname] = res["sized_sig_df"]
        sa = res["symmetry_audit"]
        print(
            f"  {mname:18s} | InnerCV={res['avg_inner_cv']:+.4f} | "
            f"L={sa['long']['mean']:.3f} S={sa['short']['mean']:.3f} (diff={sa['long_minus_short_mean']:+.3f}) | "
            f"Cls(E/B/F/C)={sa['by_class']['Equity']['mean']:.2f}/{sa['by_class']['Bond']['mean']:.2f}/"
            f"{sa['by_class']['FX']['mean']:.2f}/{sa['by_class']['Commodity']['mean']:.2f} | {time.monotonic()-tm:.1f}s"
        )

    # Select best Tier 3A family strictly by average Inner-CV (zero OOS peeking!)
    fam_map = {"M1_Ridge_3A": "ridge", "M2_Logistic_3A": "logistic", "M3_LGBM_3A": "lgbm"}
    best_3a_name = max(fam_map.keys(), key=lambda k: meta_results[k]["avg_inner_cv"])
    best_3a_family = fam_map[best_3a_name]
    print(f"  -> Selected Best 3A Family (by strict Inner-CV): {best_3a_name} ({best_3a_family})")

    # Tier 3B independent native carry ablation
    tm = time.monotonic()
    res_m4 = run_pooled_meta_sizing(
        panel["Date"], bundle, hmm_cache, assets=assets,
        model_family=best_3a_family, use_carry=True, first_oos_year=2004,
    )
    meta_results["M4_Best_3A_Carry"] = res_m4
    sig_map["M4_Best_3A_Carry"] = res_m4["sized_sig_df"]
    sa4 = res_m4["symmetry_audit"]
    print(
        f"  {'M4_Best_3A_Carry':18s} | InnerCV={res_m4['avg_inner_cv']:+.4f} | "
        f"L={sa4['long']['mean']:.3f} S={sa4['short']['mean']:.3f} (diff={sa4['long_minus_short_mean']:+.3f}) | "
        f"Cls(E/B/F/C)={sa4['by_class']['Equity']['mean']:.2f}/{sa4['by_class']['Bond']['mean']:.2f}/"
        f"{sa4['by_class']['FX']['mean']:.2f}/{sa4['by_class']['Commodity']['mean']:.2f} | {time.monotonic()-tm:.1f}s"
    )

    model_order = ["Stage2_Baseline", "M1_Ridge_3A", "M2_Logistic_3A", "M3_LGBM_3A", "M4_Best_3A_Carry"]

    oos_mask = panel["Date"] >= OOS_START_DATE
    oos_dates = panel.loc[oos_mask, "Date"].reset_index(drop=True)
    oos_ex = ex_ret_df.loc[oos_mask].reset_index(drop=True)
    oos_raw = raw_ret_df.loc[oos_mask].reset_index(drop=True)
    oos_rf = rf_daily.loc[oos_mask].reset_index(drop=True)

    print(f"\n[4/6] Evaluating ALL 5 signals x 3 Stage 2 bases x 2 lev caps (2004-2018, 3/5/10 bps)...")
    ablation_rows: List[dict] = []
    bts_p4a_15: Dict[str, pd.DataFrame] = {}
    metrics_p4a_15: Dict[str, dict] = {}
    ref_p4a_w15: Dict[str, pd.DataFrame] = {}

    for bname in BASES:
        print(f"\n  --- Base: {bname} ---")
        for mname in model_order:
            for lev_label, lev_cap in [("1.0x", 1.0), ("1.5x", 1.5)]:
                w_full = _build_base_weights(
                    sig_map[mname], avol_df, cov_arr, corr_arr, bname, lev_cap, assets=assets
                )
                if bname == "P4a_CostAware_L1_k2" and lev_label == "1.5x":
                    ref_p4a_w15[mname] = w_full

                w_oos = w_full.loc[oos_mask].reset_index(drop=True)
                bt3 = run_multi_asset_backtest(oos_dates, oos_ex, oos_rf, w_oos, cost_rate=BASE_COST, assets=assets)
                bt5 = run_multi_asset_backtest(oos_dates, oos_ex, oos_rf, w_oos, cost_rate=0.0005, assets=assets)
                bt10 = run_multi_asset_backtest(oos_dates, oos_ex, oos_rf, w_oos, cost_rate=0.0010, assets=assets)
                m3 = compute_portfolio_metrics(bt3, 3.0)
                m5 = compute_portfolio_metrics(bt5, 5.0)
                m10 = compute_portfolio_metrics(bt10, 10.0)

                if bname == "P4a_CostAware_L1_k2" and lev_label == "1.5x":
                    bts_p4a_15[mname] = bt3
                    metrics_p4a_15[mname] = m3

                attr_v, _ = compute_asset_attribution(
                    w_oos, oos_ex, oos_raw, sig_map[mname].loc[oos_mask].reset_index(drop=True),
                    oos_rf, cost_rate=BASE_COST, assets=assets,
                )
                cls_r = _compute_class_risk_shares(attr_v)

                ablation_rows.append(
                    {
                        "base": bname,
                        "meta_model": mname,
                        "lev_cap": lev_label,
                        "inner_cv": meta_results[mname]["avg_inner_cv"] if mname in meta_results else None,
                        "cagr_pct": m3["cagr_pct"],
                        "ann_vol_pct": m3["ann_vol_pct"],
                        "excess_sharpe_3bps": m3["excess_sharpe"],
                        "excess_sharpe_5bps": m5["excess_sharpe"],
                        "excess_sharpe_10bps": m10["excess_sharpe"],
                        "raw_sharpe_rf0": m3["raw_sharpe_rf0"],
                        "sortino": m3["sortino"],
                        "max_dd_pct": m3["max_dd_pct"],
                        "calmar": m3["calmar"],
                        "avg_gross_lev": m3["avg_gross_lev"],
                        "avg_net_exp": m3["avg_net_exp"],
                        "ann_turnover": m3["ann_turnover"],
                        "ann_cost_drag_3bps_pct": m3["ann_cost_drag_pct"],
                        "ann_cost_drag_10bps_pct": m10["ann_cost_drag_pct"],
                        "risk_eq_pct": cls_r.get("Equity", 0.0),
                        "risk_bd_pct": cls_r.get("Bond", 0.0),
                        "risk_fx_pct": cls_r.get("FX", 0.0),
                        "risk_cm_pct": cls_r.get("Commodity", 0.0),
                        "ret_2008_gfc": m3["episodes_cum_ret_pct"].get("2008_GFC"),
                        "ret_2011_euro": m3["episodes_cum_ret_pct"].get("2011_EuroDebt"),
                        "ret_2014_2016_comm": m3["episodes_cum_ret_pct"].get("2014_2016_CommBear"),
                        "ret_2018_hike": m3["episodes_cum_ret_pct"].get("2018_RateHike"),
                    }
                )
                print(
                    f"    {mname:18s} [{lev_label}] | Sh3={m3['excess_sharpe']:.3f} Sh5={m5['excess_sharpe']:.3f} "
                    f"Sh10={m10['excess_sharpe']:.3f} | CAGR={m3['cagr_pct']:5.2f}% Vol={m3['ann_vol_pct']:4.2f}% "
                    f"DD={m3['max_dd_pct']:6.2f}% Cal={m3['calmar']:.3f} | Turn={m3['ann_turnover']:4.1f}x | "
                    f"08={m3['episodes_cum_ret_pct'].get('2008_GFC'):+6.2f}%"
                )

    # Benchmarks for equity curves
    ones_sig = pd.DataFrame(1.0, index=panel.index, columns=assets)
    w_static_15 = build_vol_parity_weights(ones_sig, avol_df, TARGET_VOL, SINGLE_CAP, 1.5, DEADBAND, assets=assets)
    w_6040 = build_monthly_60_40_weights(panel["Date"], raw_ret_df, assets=assets)
    for cid, w_full in [("Benchmark_60_40", w_6040), ("Static_VolParity_1.5x", w_static_15)]:
        bt = run_multi_asset_backtest(oos_dates, oos_ex, oos_rf, w_full.loc[oos_mask].reset_index(drop=True), BASE_COST, assets=assets)
        bts_p4a_15[cid] = bt
        metrics_p4a_15[cid] = compute_portfolio_metrics(bt, 3.0)

    # Pick best Stage 3 combination across (base, meta_model) on 1.5x by composite score
    ablation_df = pd.DataFrame(ablation_rows)
    sub15 = ablation_df[ablation_df["lev_cap"] == "1.5x"].copy()
    sub15["comp"] = 0.40 * sub15["excess_sharpe_3bps"] + 0.35 * sub15["excess_sharpe_10bps"] + 0.25 * sub15["calmar"]
    best_s2_row = sub15[sub15["meta_model"] == "Stage2_Baseline"].sort_values("comp", ascending=False).iloc[0]
    best_s3_row = sub15[sub15["meta_model"] != "Stage2_Baseline"].sort_values("comp", ascending=False).iloc[0]
    overall_best_row = sub15.sort_values("comp", ascending=False).iloc[0]

    print(
        f"\n  Best Stage 2 (No-ML, 1.5x): {best_s2_row['base']} | comp={best_s2_row['comp']:.4f} "
        f"(Sh3={best_s2_row['excess_sharpe_3bps']:.3f}, Sh10={best_s2_row['excess_sharpe_10bps']:.3f}, DD={best_s2_row['max_dd_pct']:.2f}%)"
    )
    print(
        f"  Best Stage 3 (ML+HMM, 1.5x): {best_s3_row['base']} + {best_s3_row['meta_model']} | comp={best_s3_row['comp']:.4f} "
        f"(Sh3={best_s3_row['excess_sharpe_3bps']:.3f}, Sh10={best_s3_row['excess_sharpe_10bps']:.3f}, DD={best_s3_row['max_dd_pct']:.2f}%)"
    )

    # Prepare winner bt for fig1
    w_s3_best = _build_base_weights(
        sig_map[best_s3_row["meta_model"]], avol_df, cov_arr, corr_arr,
        best_s3_row["base"], 1.5, assets=assets,
    )
    bt_s3_best = run_multi_asset_backtest(
        oos_dates, oos_ex, oos_rf, w_s3_best.loc[oos_mask].reset_index(drop=True), BASE_COST, assets=assets
    )
    m_s3_best = compute_portfolio_metrics(bt_s3_best, 3.0)

    # Symmetry table export
    sym_rows = []
    for mname in ["M1_Ridge_3A", "M2_Logistic_3A", "M3_LGBM_3A", "M4_Best_3A_Carry"]:
        sa = meta_results[mname]["symmetry_audit"]
        sym_rows.append(
            {
                "meta_model": mname,
                "inner_cv": meta_results[mname]["avg_inner_cv"],
                "long_mean": sa["long"]["mean"],
                "short_mean": sa["short"]["mean"],
                "long_minus_short": sa["long_minus_short_mean"],
                "eq_mean": sa["by_class"]["Equity"]["mean"],
                "bd_mean": sa["by_class"]["Bond"]["mean"],
                "fx_mean": sa["by_class"]["FX"]["mean"],
                "cm_mean": sa["by_class"]["Commodity"]["mean"],
            }
        )

    print("\n[5/6] Running FULL End-to-End Physical Truncation Audit (M1, M3, M4 @ 2008-10-15, 2011-08-09, 2018-12-24)...")
    trunc_res = run_end_to_end_truncation_audit(panel, ref_p4a_w15, best_3a_family=best_3a_family, assets=assets)
    print(f"      PASSED! max_diff_overall={trunc_res['max_diff_overall']:.2e}")
    for k, d in trunc_res["per_model_max_diff"].items():
        print(f"        {k:18s}: max_diff={d:.2e}")

    print("\n[6/6] Exporting Stage 3 CSVs, JSON summary & diagnostic charts...")
    ablation_df.to_csv(out_dir / "part2_stage3_dev_ablation.csv", index=False)
    pd.DataFrame(sym_rows).to_csv(out_dir / "part2_stage3_dev_symmetry.csv", index=False)

    summary = {
        "window": f"{oos_dates.iloc[0]} -> {oos_dates.iloc[-1]}",
        "vault_locked": not args.unlock_vault,
        "end_date_cap": args.end_date,
        "frozen_m1": "S3_Cont_MultiH_EMA5",
        "best_3a_by_inner_cv": {"name": best_3a_name, "family": best_3a_family},
        "best_stage2_1.5x": best_s2_row.to_dict(),
        "best_stage3_1.5x": best_s3_row.to_dict(),
        "overall_best_1.5x": overall_best_row.to_dict(),
        "ablation_table": ablation_rows,
        "symmetry_table": sym_rows,
        "meta_details": {
            k: {
                "avg_inner_cv": v["avg_inner_cv"],
                "feature_cols": v["feature_cols"],
                "feature_summary": v["feature_summary"],
                "symmetry_audit": v["symmetry_audit"],
                "yearly_logs": v["yearly_logs"],
            }
            for k, v in meta_results.items()
        },
        "truncation_audit": trunc_res,
        "runtime_sec": round(time.monotonic() - t0, 2),
    }
    with open(out_dir / "part2_stage3_dev_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    f1 = out_dir / "part2_stage3_fig1_ablation_and_equity_dev.png"
    f2 = out_dir / "part2_stage3_fig2_symmetry_hmm_and_features_dev.png"
    win_lbl = f"{best_s3_row['base'].split('_')[0]}+{best_s3_row['meta_model']}"
    plot_stage3_ablation_overview(model_order, ablation_df, bts_p4a_15, metrics_p4a_15, win_lbl, bt_s3_best, m_s3_best, f1)
    # Show symmetry & feature drivers for best_s3 meta model
    feat_model = str(best_s3_row["meta_model"])
    plot_stage3_symmetry_and_features(
        meta_results[feat_model]["symmetry_audit"],
        meta_results[feat_model]["feature_summary"],
        feat_model,
        f2,
    )
    if ARTIFACT_DIR is not None:
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f1, ARTIFACT_DIR / f1.name)
        shutil.copy2(f2, ARTIFACT_DIR / f2.name)

    print(f"\nPart 2 Stage 3 completed cleanly in {time.monotonic() - t0:.1f}s!")


if __name__ == "__main__":
    main()

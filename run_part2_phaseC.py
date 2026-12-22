"""
Part 2 Phase C Master Runner (`run_part2_phaseC.py`):
  - Blind-transfer frozen Multi-Alpha engines onto Global `28 + 1` CTA Universe!
      4 Equities (SPY, HSI, N225, GDAXI) + 2 US Treasury TR (UST2Y, UST10Y)
      + 5 G10 FX (USDJPY, GBPUSD, AUDUSD, CADUSD, CHFUSD) + 17 Commodities (6 sub-sectors)
  - ZERO re-tuning, ZERO ML, ZERO post-2018 peeking!
  - Evaluates BOTH execution layers (`P4a_L1` & `P3a_Hier4_L1`) at `1.5x` and `2.5x` gross caps
    across 4 frozen Alphas (`A0_Clock_S3`, `A5_Core_MultiStyle`, `B9_MultiAlpha_All`, `B10_MultiAlpha_Pruned`).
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

from multi_asset_alpha_v2 import compute_phaseA_trend_variants, compute_phaseB_alpha_variants
from multi_asset_engine import (
    GLOBAL28_ASSETS,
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
from visualize_part2_phaseC import (
    plot_phaseC_breadth_overview,
    plot_phaseC_class_and_top_assets,
)

DEFAULT_END_DATE = "2018-12-31"
OOS_START_DATE = "2004-01-01"
VAULT_BOUNDARY = "2018-12-31"

TARGET_VOL = 0.10
P4A_SINGLE_CAP = 0.25
P3A_SINGLE_CAP = 0.35
VOL_BOOST_CAP = 1.35
DEADBAND = 0.02
L1_LAM = 2.0
L1_KAPPA = 2.0
BASE_COST = 0.0003

ALPHAS = ["A0_Clock_S3", "A5_Core_MultiStyle", "B9_MultiAlpha_All", "B10_MultiAlpha_Pruned"]
EXEC_LAYERS = ["P4a_L1", "P3a_Hier4_L1"]

_art_env = os.environ.get("ARTIFACT_DIR", "").strip()
ARTIFACT_DIR = Path(_art_env) if _art_env else None


def _compute_frozen_4_alphas(panel: pd.DataFrame, ex_ret_df: pd.DataFrame, assets: List[str]) -> Dict[str, pd.DataFrame]:
    """Compute exact frozen Phase A/B Alpha formulas with ZERO re-selection on Global 28+1."""
    pa = compute_phaseA_trend_variants(panel, ex_ret_df, assets=assets)
    pb = compute_phaseB_alpha_variants(panel, ex_ret_df, assets=assets)
    a5 = pa["A5_Core_MultiStyle"].fillna(0.0)
    b2 = pb["B2_Native_Carry"].fillna(0.0)
    b3b = pb["B3b_CS_Value_5Y"].fillna(0.0)
    b4 = pb["B4_ST_Reversal"].fillna(0.0)
    # Exact frozen Phase B B10 formula: 1.10*(0.65*A5 + 0.175*B3b + 0.175*B4) + 0.40*B2
    b10 = (1.10 * (0.65 * a5 + (0.35 / 2.0) * b3b + (0.35 / 2.0) * b4) + 0.40 * b2).clip(-1.0, 1.0)
    return {
        "A0_Clock_S3": pa["A0_Clock_S3"],
        "A5_Core_MultiStyle": pa["A5_Core_MultiStyle"],
        "B9_MultiAlpha_All": pb["B9_MultiAlpha_All"],
        "B10_MultiAlpha_Pruned": b10,
    }


def _build_exec_weights(
    sig_df: pd.DataFrame,
    avol_df: pd.DataFrame,
    cov_arr: np.ndarray,
    corr_arr: np.ndarray,
    exec_layer: str,
    lev_cap: float,
    assets: List[str],
) -> pd.DataFrame:
    if exec_layer == "P4a_L1":
        raw_t = build_vol_parity_cov_brake_weights(
            sig_df, avol_df, cov_arr, assets=assets, target_vol=TARGET_VOL,
            single_asset_cap=P4A_SINGLE_CAP, gross_lev_cap=lev_cap, return_raw_targets=True,
        )
        return build_cost_aware_l1_weights(
            raw_t, cov_arr, assets=assets, lam=L1_LAM, kappa=L1_KAPPA,
            cost_rate=BASE_COST, single_asset_cap=P4A_SINGLE_CAP, gross_lev_cap=lev_cap,
        )
    elif exec_layer == "P3a_Hier4_L1":
        raw_t = build_cov_risk_budget_weights(
            sig_df, cov_arr, corr_arr, assets=assets, scheme="hier4_equal",
            target_vol=TARGET_VOL, single_asset_cap=P3A_SINGLE_CAP,
            gross_lev_cap=lev_cap, vol_boost_cap=VOL_BOOST_CAP, return_raw_targets=True,
        )
        return build_cost_aware_l1_weights(
            raw_t, cov_arr, assets=assets, lam=L1_LAM, kappa=L1_KAPPA,
            cost_rate=BASE_COST, single_asset_cap=P3A_SINGLE_CAP, gross_lev_cap=lev_cap,
        )
    else:
        raise ValueError(f"Unknown exec_layer: {exec_layer}")


def _ols_alpha_beta(y_ex: np.ndarray, x_ex: np.ndarray) -> dict:
    n = len(y_ex)
    X = np.column_stack([np.ones(n), x_ex])
    coef, _, _, _ = np.linalg.lstsq(X, y_ex, rcond=None)
    alpha_d, beta = float(coef[0]), float(coef[1])
    resid = y_ex - X @ coef
    s2 = float(np.sum(resid ** 2) / max(n - 2, 1))
    cov_coef = s2 * np.linalg.inv(X.T @ X)
    se_alpha = float(np.sqrt(max(cov_coef[0, 0], 1e-20)))
    t_stat = alpha_d / se_alpha if se_alpha > 1e-12 else 0.0
    ss_tot = float(np.sum((y_ex - np.mean(y_ex)) ** 2))
    r2 = 1.0 - float(np.sum(resid ** 2)) / max(ss_tot, 1e-20)
    return {
        "alpha_ann_pct": round(alpha_d * 252.0 * 100.0, 2),
        "t_stat": round(t_stat, 2),
        "beta": round(beta, 3),
        "r2": round(r2, 3),
    }


def _weekly_pr_and_mineig(dates: pd.Series, ex_df: pd.DataFrame) -> dict:
    tmp = ex_df.copy()
    tmp["Date"] = pd.to_datetime(dates.values)
    w_ret = (1.0 + tmp.set_index("Date")).resample("W-FRI").prod() - 1.0
    corr = w_ret.corr().values
    eigs = np.maximum(np.linalg.eigvalsh(corr), 0.0)
    pr = float((np.sum(eigs) ** 2) / np.sum(eigs ** 2))
    return {"weekly_pr": round(pr, 2), "weekly_min_eig": round(float(np.min(eigs)), 4)}


def run_physical_truncation_audit(
    raw_panel_dev: pd.DataFrame,
    ref_w25_map: Dict[str, pd.DataFrame],
    assets: List[str],
) -> dict:
    checkpoints = ["2008-10-15", "2011-08-09", "2018-12-24"]
    dt_s = pd.to_datetime(raw_panel_dev["Date"])
    audit_keys = [
        ("P4a_L1", "B9_MultiAlpha_All"),
        ("P4a_L1", "B10_MultiAlpha_Pruned"),
        ("P3a_Hier4_L1", "B9_MultiAlpha_All"),
        ("P3a_Hier4_L1", "B10_MultiAlpha_Pruned"),
    ]
    per_max = {f"{e}|{a}|2.5x": 0.0 for e, a in audit_keys}
    overall_max = 0.0
    logs = []
    for td in checkpoints:
        idx = int(np.where(dt_s >= pd.to_datetime(td))[0][0])
        sub = raw_panel_dev.iloc[: idx + 1].copy().reset_index(drop=True)
        ex_sub, _, _ = compute_asset_excess_returns(sub, assets=assets)
        avol_sub = compute_asymmetric_vols(sub, assets=assets)
        cov_sub, corr_sub = compute_timezone_corrected_covariance(ex_sub, avol_sub, assets=assets)
        sigs_sub = _compute_frozen_4_alphas(sub, ex_sub, assets=assets)
        cp_diffs = {}
        for el, al in audit_keys:
            key = f"{el}|{al}|2.5x"
            w_sub = _build_exec_weights(sigs_sub[al], avol_sub, cov_sub, corr_sub, el, 2.5, assets=assets)
            diff = float(np.max(np.abs(ref_w25_map[key].iloc[idx].values - w_sub.iloc[idx].values)))
            cp_diffs[key] = diff
            per_max[key] = max(per_max[key], diff)
            overall_max = max(overall_max, diff)
            if diff > 1e-12:
                raise AssertionError(f"Truncation mismatch {key} at {td}: diff={diff:.3e}")
        logs.append({"date": str(raw_panel_dev.loc[idx, "Date"]), "diffs": cp_diffs})
    return {"passed": True, "max_diff_overall": overall_max, "per_key_max_diff": per_max, "checkpoints": logs}


def main() -> None:
    parser = argparse.ArgumentParser(description="Part 2 Phase C Global 28+1 Institutional CTA Universe")
    parser.add_argument("--end-date", type=str, default=DEFAULT_END_DATE)
    parser.add_argument("--unlock-vault", action="store_true")
    args = parser.parse_args()

    if args.end_date > VAULT_BOUNDARY and not args.unlock_vault:
        raise ValueError(
            f"Holdout Vault (>{VAULT_BOUNDARY}) is LOCKED! "
            "Pass --unlock-vault ONLY after final Phase D freeze."
        )

    t0 = time.monotonic()
    assets = GLOBAL28_ASSETS
    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/6] Loading Global 28+1 panel & PHYSICALLY truncating to <= {args.end_date} (Vault LOCKED)...")
    panel_full = pd.read_csv(ROOT / "data" / "multi_asset_panel_global28_daily.csv")
    panel = panel_full[panel_full["Date"] <= args.end_date].copy().reset_index(drop=True)
    del panel_full
    print(f"      Active dev panel: {len(panel)} rows ({panel['Date'].iloc[0]} -> {panel['Date'].iloc[-1]}), N={len(assets)} assets")

    print("[2/6] Computing excess returns, weekly PR audit, asym vol, TZ covariance & 4 frozen Alphas...")
    ex_ret_df, rf_daily, raw_ret_df = compute_asset_excess_returns(panel, assets=assets)
    avol_df = compute_asymmetric_vols(panel, assets=assets, fast_win=20, slow_win=120)
    cov_arr, corr_arr = compute_timezone_corrected_covariance(ex_ret_df, avol_df, assets=assets)
    sig_map = _compute_frozen_4_alphas(panel, ex_ret_df, assets=assets)

    oos_mask = panel["Date"] >= OOS_START_DATE
    oos_dates = panel.loc[oos_mask, "Date"].reset_index(drop=True)
    oos_ex = ex_ret_df.loc[oos_mask].reset_index(drop=True)
    oos_raw = raw_ret_df.loc[oos_mask].reset_index(drop=True)
    oos_rf = rf_daily.loc[oos_mask].reset_index(drop=True)

    pr_info = _weekly_pr_and_mineig(oos_dates, oos_ex)
    print(f"      Global 28+1 Weekly (W-FRI) Effective Independent Bets PR = {pr_info['weekly_pr']} (vs Golden 10+1 PR = 6.80!), min_eig = {pr_info['weekly_min_eig']}")

    # Benchmarks
    ones = pd.DataFrame(1.0, index=panel.index, columns=assets)
    w_6040 = build_monthly_60_40_weights(panel["Date"], raw_ret_df, assets=assets)
    w_st15 = build_vol_parity_weights(ones, avol_df, TARGET_VOL, P4A_SINGLE_CAP, 1.5, DEADBAND, assets=assets)
    w_st25 = build_vol_parity_weights(ones, avol_df, TARGET_VOL, P4A_SINGLE_CAP, 2.5, DEADBAND, assets=assets)

    bts_dev: Dict[str, pd.DataFrame] = {}
    metrics_dev: Dict[str, dict] = {}
    print("\n  [Benchmarks (2004-2018, 3 bps)]")
    for cid, wf in [("Benchmark_60_40", w_6040), ("Static_VP28_1.5x", w_st15), ("Static_VP28_2.5x", w_st25)]:
        bt = run_multi_asset_backtest(oos_dates, oos_ex, oos_rf, wf.loc[oos_mask].reset_index(drop=True), BASE_COST, assets=assets)
        m = compute_portfolio_metrics(bt, 3.0)
        bts_dev[cid] = bt
        metrics_dev[cid] = m
        print(f"    {cid:22s} | Sh3={m['excess_sharpe']:+.3f} | CAGR={m['cagr_pct']:5.2f}% Vol={m['ann_vol_pct']:4.2f}% DD={m['max_dd_pct']:6.2f}% Cal={m['calmar']:.3f} | 08={m['episodes_cum_ret_pct'].get('2008_GFC'):+6.2f}%")

    print("\n[3/6] Evaluating frozen Alphas on Global 28+1 (P4a_L1 & P3a_Hier4_L1 @ 1.5x & 2.5x)...")
    ablation_rows: List[dict] = []
    ref_w25_map: Dict[str, pd.DataFrame] = {}
    attr_map: Dict[str, List[dict]] = {}

    for el in EXEC_LAYERS:
        print(f"\n  --- Execution Layer: {el} ---")
        for al in ALPHAS:
            for lbl, cap in [("1.5x", 1.5), ("2.5x", 2.5)]:
                key = f"{el}|{al}|{lbl}"
                wf = _build_exec_weights(sig_map[al], avol_df, cov_arr, corr_arr, el, cap, assets=assets)
                if lbl == "2.5x":
                    ref_w25_map[key] = wf
                w_oos = wf.loc[oos_mask].reset_index(drop=True)
                bt3 = run_multi_asset_backtest(oos_dates, oos_ex, oos_rf, w_oos, BASE_COST, assets=assets)
                bt5 = run_multi_asset_backtest(oos_dates, oos_ex, oos_rf, w_oos, 0.0005, assets=assets)
                bt10 = run_multi_asset_backtest(oos_dates, oos_ex, oos_rf, w_oos, 0.0010, assets=assets)
                m3 = compute_portfolio_metrics(bt3, 3.0)
                m5 = compute_portfolio_metrics(bt5, 5.0)
                m10 = compute_portfolio_metrics(bt10, 10.0)
                bts_dev[key] = bt3
                metrics_dev[key] = m3

                attr_v, _ = compute_asset_attribution(
                    w_oos, oos_ex, oos_raw, sig_map[al].loc[oos_mask].reset_index(drop=True),
                    oos_rf, BASE_COST, assets=assets,
                )
                attr_map[key] = attr_v
                cls_r = {}
                for r in attr_v:
                    cls_r[r["asset_class"]] = cls_r.get(r["asset_class"], 0.0) + r["port_risk_share_pct"]

                ablation_rows.append(
                    {
                        "exec_layer": el,
                        "alpha": al,
                        "lev_cap": lbl,
                        "cagr_pct": m3["cagr_pct"],
                        "ann_vol_pct": m3["ann_vol_pct"],
                        "excess_sharpe_3bps": m3["excess_sharpe"],
                        "excess_sharpe_5bps": m5["excess_sharpe"],
                        "excess_sharpe_10bps": m10["excess_sharpe"],
                        "sortino": m3["sortino"],
                        "max_dd_pct": m3["max_dd_pct"],
                        "calmar": m3["calmar"],
                        "avg_gross_lev": m3["avg_gross_lev"],
                        "ann_turnover": m3["ann_turnover"],
                        "ann_cost_drag_3bps_pct": m3["ann_cost_drag_pct"],
                        "risk_eq_pct": round(cls_r.get("Equity", 0.0), 1),
                        "risk_bd_pct": round(cls_r.get("Bond", 0.0), 1),
                        "risk_fx_pct": round(cls_r.get("FX", 0.0), 1),
                        "risk_cm_pct": round(cls_r.get("Commodity", 0.0), 1),
                        "ret_2008_gfc": m3["episodes_cum_ret_pct"].get("2008_GFC"),
                        "ret_2011_euro": m3["episodes_cum_ret_pct"].get("2011_EuroDebt"),
                        "ret_2014_2016_comm": m3["episodes_cum_ret_pct"].get("2014_2016_CommBear"),
                        "ret_2018_hike": m3["episodes_cum_ret_pct"].get("2018_RateHike"),
                    }
                )
                print(
                    f"    {al:22s} [{lbl}] | Sh3={m3['excess_sharpe']:+.3f} Sh5={m5['excess_sharpe']:+.3f} "
                    f"Sh10={m10['excess_sharpe']:+.3f} | CAGR={m3['cagr_pct']:5.2f}% Vol={m3['ann_vol_pct']:4.2f}% "
                    f"DD={m3['max_dd_pct']:6.2f}% Cal={m3['calmar']:+.3f} | Turn={m3['ann_turnover']:4.1f}x | "
                    f"R={cls_r.get('Equity',0):4.1f}/{cls_r.get('Bond',0):4.1f}/{cls_r.get('FX',0):4.1f}/{cls_r.get('Commodity',0):4.1f}% | "
                    f"08={m3['episodes_cum_ret_pct'].get('2008_GFC'):+6.2f}%"
                )

    ablation_df = pd.DataFrame(ablation_rows)

    # OLS True Alpha regression
    print("\n[4/6] Running OLS True Alpha Stripping Regression (2004-2018)...")
    reg_rows = []
    for el in EXEC_LAYERS:
        for al in ("A5_Core_MultiStyle", "B9_MultiAlpha_All", "B10_MultiAlpha_Pruned"):
            for lbl in ("1.5x", "2.5x"):
                key = f"{el}|{al}|{lbl}"
                y_ex = bts_dev[key]["net_excess"].values
                for bm in ("Benchmark_60_40", "Static_VP28_2.5x"):
                    res = _ols_alpha_beta(y_ex, bts_dev[bm]["net_excess"].values)
                    reg_rows.append({"exec_layer": el, "alpha": al, "lev_cap": lbl, "benchmark": bm, **res})
                    if lbl == "2.5x":
                        print(f"    {key:36s} vs {bm:16s} | Alpha={res['alpha_ann_pct']:+.2f}%/yr (t={res['t_stat']:+.2f}) Beta={res['beta']:+.3f} R2={res['r2']:.3f}")
    alpha_reg_df = pd.DataFrame(reg_rows)

    # Pick winner among B9/B10 across P4a/P3a at 2.5x (or 1.5x) by composite score
    ablation_df["comp"] = 0.40 * ablation_df["excess_sharpe_3bps"] + 0.35 * ablation_df["excess_sharpe_10bps"] + 0.25 * ablation_df["calmar"]
    cand_df = ablation_df[ablation_df["alpha"].isin(["B9_MultiAlpha_All", "B10_MultiAlpha_Pruned"])].sort_values("comp", ascending=False)
    w_row = cand_df.iloc[0]
    winner_key = f"{w_row['exec_layer']}|{w_row['alpha']}|{w_row['lev_cap']}"
    winner_label = f"28+1 {w_row['exec_layer']} {w_row['alpha'].split('_')[0]} {w_row['lev_cap']}"
    print(f"\n  ==> Phase C Winner: {winner_key} | comp={w_row['comp']:.4f} | Sh3={w_row['excess_sharpe_3bps']:.3f}, Sh10={w_row['excess_sharpe_10bps']:.3f}, DD={w_row['max_dd_pct']:.2f}%, Cal={w_row['calmar']:.3f}")

    # Golden 10+1 reference (from earlier verified Phase A/B JSONs) for breadth-jump chart
    golden10_ref = {
        "A0_Clock_S3": {"sh3": 0.621, "sh10": 0.539},
        "A5_Core_MultiStyle": {"sh3": 0.677, "sh10": 0.577},
        "B9_MultiAlpha_All": {"sh3": 0.769, "sh10": 0.685},
        "B10_MultiAlpha_Pruned": {"sh3": 0.819, "sh10": 0.733},
    }

    print("\n[5/6] Running Physical Truncation Audit (B9 & B10 x P4a & P3a @ 2008-10-15, 2011-08-09, 2018-12-24)...")
    trunc_res = run_physical_truncation_audit(panel, ref_w25_map, assets=assets)
    print(f"      PASSED! max_diff_overall={trunc_res['max_diff_overall']:.2e}")

    print("\n[6/6] Exporting Phase C CSVs, JSON summary & diagnostic charts...")
    ablation_df.to_csv(out_dir / "part2_phaseC_dev_ablation.csv", index=False)
    alpha_reg_df.to_csv(out_dir / "part2_phaseC_dev_alpha_regression.csv", index=False)
    pd.DataFrame(attr_map[winner_key]).to_csv(out_dir / "part2_phaseC_dev_attribution.csv", index=False)

    summary = {
        "window": f"{oos_dates.iloc[0]} -> {oos_dates.iloc[-1]}",
        "vault_locked": not args.unlock_vault,
        "end_date_cap": args.end_date,
        "n_assets": len(assets),
        "assets": assets,
        "diversification_audit": pr_info,
        "golden10_ref_p4a_1.5x": golden10_ref,
        "winner": {"key": winner_key, "label": winner_label, "row": w_row.to_dict()},
        "benchmarks": {k: metrics_dev[k] for k in ("Benchmark_60_40", "Static_VP28_1.5x", "Static_VP28_2.5x")},
        "ablation_table": ablation_rows,
        "alpha_regression": reg_rows,
        "winner_attribution": attr_map[winner_key],
        "truncation_audit": trunc_res,
        "runtime_sec": round(time.monotonic() - t0, 2),
    }
    with open(out_dir / "part2_phaseC_dev_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    f1 = out_dir / "part2_phaseC_fig1_global28_overview_dev.png"
    f2 = out_dir / "part2_phaseC_fig2_global28_attribution_dev.png"
    plot_phaseC_breadth_overview(ablation_df, alpha_reg_df, golden10_ref, bts_dev, metrics_dev, winner_key, winner_label, f1)
    p4_key = f"P4a_L1|{w_row['alpha']}|2.5x"
    p3_key = f"P3a_Hier4_L1|{w_row['alpha']}|2.5x"
    plot_phaseC_class_and_top_assets(attr_map[p4_key], attr_map[p3_key], attr_map[winner_key], winner_label, f2)
    if ARTIFACT_DIR is not None:
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f1, ARTIFACT_DIR / f1.name)
        shutil.copy2(f2, ARTIFACT_DIR / f2.name)

    print(f"\nPart 2 Phase C completed cleanly in {time.monotonic() - t0:.1f}s!")


if __name__ == "__main__":
    main()

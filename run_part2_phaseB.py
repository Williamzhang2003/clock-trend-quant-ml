"""
Part 2 Phase B Master Runner (`run_part2_phaseB.py`):
  - Model 1 Refactoring (Part 2): Orthogonal Non-Trend Alpha Families (ZERO ML, ZERO fitting)
      A5_Core_MultiStyle     : Frozen Phase A Trend Winner
      B1_CS_Mom_RV           : Cross-Sectional Relative-Value Momentum (skip last 5d)
      B2_Native_Carry        : Native US Treasury Curve Slope & USD/JPY Carry (0 for others)
      B3a_TS_Value_5Y        : Time-Series 5Y Value (skip recent 1Y)
      B3b_CS_Value_5Y        : Cross-Sectional 5Y Value (skip recent 1Y)
      B4_ST_Reversal         : Extreme-Only Short-Term Reversion (|z| > 1.25)
      B5..B9                 : Fixed-prior signal-level netted blends
      B10_MultiAlpha_Pruned  : Equal-weight blend of A5 + ONLY families whose 1-on-1 blend beat A5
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

from multi_asset_alpha_v2 import compute_phaseB_alpha_variants
from multi_asset_engine import (
    GOLDEN10_ASSETS,
    build_cost_aware_l1_weights,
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
from visualize_part2_phaseB import (
    plot_phaseB_ablation_overview,
    plot_phaseB_corr_and_attribution,
)

DEFAULT_END_DATE = "2018-12-31"
OOS_START_DATE = "2004-01-01"
VAULT_BOUNDARY = "2018-12-31"

TARGET_VOL = 0.10
SINGLE_CAP = 0.35
DEADBAND = 0.02
L1_LAM = 2.0
L1_KAPPA = 2.0
BASE_COST = 0.0003

STANDALONE_FAMILIES = [
    "A5_Core_MultiStyle",
    "B1_CS_Mom_RV",
    "B2_Native_Carry",
    "B3a_TS_Value_5Y",
    "B3b_CS_Value_5Y",
    "B4_ST_Reversal",
]
BLEND_VARIANTS = [
    "B5_Trend_Plus_CSMom",
    "B6_Trend_Plus_Carry",
    "B7_Trend_Plus_CSVal",
    "B8_Trend_Plus_STRev",
    "B9_MultiAlpha_All",
]

_art_env = os.environ.get("ARTIFACT_DIR", "").strip()
ARTIFACT_DIR = Path(_art_env) if _art_env else None


def _build_weights(
    sig_df: pd.DataFrame,
    avol_df: pd.DataFrame,
    cov_arr: np.ndarray,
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
    else:
        raise ValueError(f"Unknown base_name: {base_name}")


def _ols_alpha_beta(y_ex: np.ndarray, x_ex: np.ndarray) -> dict:
    """Exact OLS regression y_ex = alpha + beta * x_ex + eps with Newey-West-free homoskedastic t-stat."""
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


def run_physical_truncation_audit(
    raw_panel_dev: pd.DataFrame,
    ref_p4a_w15: Dict[str, pd.DataFrame],
    assets: List[str],
) -> dict:
    checkpoints = ["2008-10-15", "2011-08-09", "2018-12-24"]
    dt_s = pd.to_datetime(raw_panel_dev["Date"])
    audit_vars = ["B1_CS_Mom_RV", "B2_Native_Carry", "B3a_TS_Value_5Y", "B3b_CS_Value_5Y", "B4_ST_Reversal", "B9_MultiAlpha_All"]
    per_var_max = {v: 0.0 for v in audit_vars}
    overall_max = 0.0
    logs = []

    for td in checkpoints:
        idx = int(np.where(dt_s >= pd.to_datetime(td))[0][0])
        sub = raw_panel_dev.iloc[: idx + 1].copy().reset_index(drop=True)
        ex_sub, _, _ = compute_asset_excess_returns(sub, assets=assets)
        avol_sub = compute_asymmetric_vols(sub, assets=assets)
        cov_sub, _ = compute_timezone_corrected_covariance(ex_sub, avol_sub, assets=assets)
        sigs_sub = compute_phaseB_alpha_variants(sub, ex_sub, assets=assets)

        cp_diffs = {}
        for v in audit_vars:
            w_sub = _build_weights(sigs_sub[v], avol_sub, cov_sub, "P4a_CostAware_L1_k2", 1.5, assets=assets)
            diff = float(np.max(np.abs(ref_p4a_w15[v].iloc[idx].values - w_sub.iloc[idx].values)))
            cp_diffs[v] = diff
            per_var_max[v] = max(per_var_max[v], diff)
            overall_max = max(overall_max, diff)
            if diff > 1e-12:
                raise AssertionError(f"Truncation mismatch for {v} at {td}: diff={diff:.3e}")
        logs.append({"date": str(raw_panel_dev.loc[idx, "Date"]), "diffs": cp_diffs})

    return {
        "passed": True,
        "max_diff_overall": overall_max,
        "per_variant_max_diff": per_var_max,
        "checkpoints": logs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Part 2 Phase B Orthogonal Non-Trend Alpha Families")
    parser.add_argument("--end-date", type=str, default=DEFAULT_END_DATE)
    parser.add_argument("--unlock-vault", action="store_true")
    args = parser.parse_args()

    if args.end_date > VAULT_BOUNDARY and not args.unlock_vault:
        raise ValueError(
            f"Holdout Vault (>{VAULT_BOUNDARY}) is LOCKED! "
            "Pass --unlock-vault ONLY after final Phase D freeze."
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

    print("[2/6] Computing ER indices, asym vol, TZ covariance & all Phase B Alpha families...")
    ex_ret_df, rf_daily, raw_ret_df = compute_asset_excess_returns(panel, assets=assets)
    avol_df = compute_asymmetric_vols(panel, assets=assets, fast_win=20, slow_win=120)
    cov_arr, _ = compute_timezone_corrected_covariance(ex_ret_df, avol_df, assets=assets)
    sig_map = compute_phaseB_alpha_variants(panel, ex_ret_df, assets=assets)

    oos_mask = panel["Date"] >= OOS_START_DATE
    oos_dates = panel.loc[oos_mask, "Date"].reset_index(drop=True)
    oos_ex = ex_ret_df.loc[oos_mask].reset_index(drop=True)
    oos_raw = raw_ret_df.loc[oos_mask].reset_index(drop=True)
    oos_rf = rf_daily.loc[oos_mask].reset_index(drop=True)

    # Benchmarks first (for OLS regression)
    ones = pd.DataFrame(1.0, index=panel.index, columns=assets)
    w_static_15 = build_vol_parity_weights(ones, avol_df, TARGET_VOL, SINGLE_CAP, 1.5, DEADBAND, assets=assets)
    w_6040 = build_monthly_60_40_weights(panel["Date"], raw_ret_df, assets=assets)
    bt_6040 = run_multi_asset_backtest(oos_dates, oos_ex, oos_rf, w_6040.loc[oos_mask].reset_index(drop=True), BASE_COST, assets=assets)
    bt_stat = run_multi_asset_backtest(oos_dates, oos_ex, oos_rf, w_static_15.loc[oos_mask].reset_index(drop=True), BASE_COST, assets=assets)

    ablation_rows: List[dict] = []
    bts_p4a_15: Dict[str, pd.DataFrame] = {"Benchmark_60_40": bt_6040, "Static_VolParity_1.5x": bt_stat}
    metrics_p4a_15: Dict[str, dict] = {
        "Benchmark_60_40": compute_portfolio_metrics(bt_6040, 3.0),
        "Static_VolParity_1.5x": compute_portfolio_metrics(bt_stat, 3.0),
    }
    ref_p4a_w15: Dict[str, pd.DataFrame] = {}
    fam_ex_rets: Dict[str, np.ndarray] = {}

    def _eval_and_log(v: str, bname: str, lev_label: str, lev_cap: float) -> dict:
        w_full = _build_weights(sig_map[v], avol_df, cov_arr, bname, lev_cap, assets=assets)
        w_oos = w_full.loc[oos_mask].reset_index(drop=True)
        bt3 = run_multi_asset_backtest(oos_dates, oos_ex, oos_rf, w_oos, BASE_COST, assets=assets)
        bt5 = run_multi_asset_backtest(oos_dates, oos_ex, oos_rf, w_oos, 0.0005, assets=assets)
        bt10 = run_multi_asset_backtest(oos_dates, oos_ex, oos_rf, w_oos, 0.0010, assets=assets)
        m3 = compute_portfolio_metrics(bt3, 3.0)
        m5 = compute_portfolio_metrics(bt5, 5.0)
        m10 = compute_portfolio_metrics(bt10, 10.0)
        if bname == "P4a_CostAware_L1_k2" and lev_label == "1.5x":
            ref_p4a_w15[v] = w_full
            bts_p4a_15[v] = bt3
            metrics_p4a_15[v] = m3
            if v in STANDALONE_FAMILIES:
                fam_ex_rets[v] = bt3["net_excess"].values
        row = {
            "base": bname,
            "variant": v,
            "lev_cap": lev_label,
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
            "ret_2008_gfc": m3["episodes_cum_ret_pct"].get("2008_GFC"),
            "ret_2011_euro": m3["episodes_cum_ret_pct"].get("2011_EuroDebt"),
            "ret_2014_2016_comm": m3["episodes_cum_ret_pct"].get("2014_2016_CommBear"),
            "ret_2018_hike": m3["episodes_cum_ret_pct"].get("2018_RateHike"),
        }
        ablation_rows.append(row)
        print(
            f"    {v:22s} [{lev_label}] | Sh3={m3['excess_sharpe']:+.3f} Sh5={m5['excess_sharpe']:+.3f} "
            f"Sh10={m10['excess_sharpe']:+.3f} | CAGR={m3['cagr_pct']:5.2f}% Vol={m3['ann_vol_pct']:4.2f}% "
            f"DD={m3['max_dd_pct']:6.2f}% Cal={m3['calmar']:+.3f} | Turn={m3['ann_turnover']:4.1f}x | "
            f"08={m3['episodes_cum_ret_pct'].get('2008_GFC'):+6.2f}%"
        )
        return row

    print("\n[3/6] Evaluating Phase B standalone & blended Alpha families (P4a primary + P1 cross-check)...")
    print("\n  --- Base: P4a_CostAware_L1_k2 (Standalone & Blends) ---")
    for v in STANDALONE_FAMILIES + BLEND_VARIANTS:
        for lbl, cap in [("1.0x", 1.0), ("1.5x", 1.5)]:
            _eval_and_log(v, "P4a_CostAware_L1_k2", lbl, cap)

    # Build rule-based B10_MultiAlpha_Pruned: keep ONLY families whose 1-on-1 blend beat A5 on P4a 1.5x composite
    def _comp(r: dict) -> float:
        return 0.40 * r["excess_sharpe_3bps"] + 0.35 * r["excess_sharpe_10bps"] + 0.25 * r["calmar"]

    p4a15_rows = {r["variant"]: r for r in ablation_rows if r["base"] == "P4a_CostAware_L1_k2" and r["lev_cap"] == "1.5x"}
    a5_comp = _comp(p4a15_rows["A5_Core_MultiStyle"])
    pair_map = [
        ("B5_Trend_Plus_CSMom", "B1_CS_Mom_RV", 0.25),
        ("B6_Trend_Plus_Carry", "B2_Native_Carry", 0.45),
        ("B7_Trend_Plus_CSVal", "B3b_CS_Value_5Y", 0.25),
        ("B8_Trend_Plus_STRev", "B4_ST_Reversal", 0.20),
    ]
    kept_non_carry = []
    kept_carry = False
    kept_names = []
    for blend_n, fam_n, _ in pair_map:
        c_val = _comp(p4a15_rows[blend_n])
        status = "KEEP" if c_val > a5_comp else "DROP"
        print(f"    Prune check {blend_n:21s}: comp={c_val:.4f} vs A5={a5_comp:.4f} -> {status}")
        if c_val > a5_comp:
            kept_names.append(fam_n)
            if fam_n == "B2_Native_Carry":
                kept_carry = True
            else:
                kept_non_carry.append(fam_n)

    if kept_non_carry or kept_carry:
        acc = 0.65 * sig_map["A5_Core_MultiStyle"].fillna(0.0) if kept_non_carry else sig_map["A5_Core_MultiStyle"].fillna(0.0).copy()
        if kept_non_carry:
            w_each = 0.35 / float(len(kept_non_carry))
            for fn in kept_non_carry:
                acc = acc + w_each * sig_map[fn].fillna(0.0)
            acc = 1.10 * acc
        if kept_carry:
            acc = acc + 0.40 * sig_map["B2_Native_Carry"].fillna(0.0)
        sig_map["B10_MultiAlpha_Pruned"] = acc.clip(-1.0, 1.0)
    else:
        sig_map["B10_MultiAlpha_Pruned"] = sig_map["A5_Core_MultiStyle"].copy()

    print(f"  -> B10_MultiAlpha_Pruned kept families: ['A5_Core_MultiStyle'] + {kept_names}")
    for lbl, cap in [("1.0x", 1.0), ("1.5x", 1.5)]:
        _eval_and_log("B10_MultiAlpha_Pruned", "P4a_CostAware_L1_k2", lbl, cap)

    # Cross-check blends on P1_AsymVol_VolParity
    print("\n  --- Base: P1_AsymVol_VolParity (Cross-Check Blends) ---")
    for v in ["A5_Core_MultiStyle"] + BLEND_VARIANTS + ["B10_MultiAlpha_Pruned"]:
        _eval_and_log(v, "P1_AsymVol_VolParity", "1.5x", 1.5)

    variant_order = STANDALONE_FAMILIES + BLEND_VARIANTS + ["B10_MultiAlpha_Pruned"]
    ablation_df = pd.DataFrame(ablation_rows)

    # OLS Factor Stripping Regression against 60/40 and Static_VolParity_1.5x
    print("\n[4/6] Running OLS True Alpha Stripping Regression (P4a 1.5x, 2004-2018)...")
    reg_rows = []
    for v in ["A5_Core_MultiStyle"] + BLEND_VARIANTS + ["B10_MultiAlpha_Pruned"]:
        y_ex = bts_p4a_15[v]["net_excess"].values
        for bm_name, bm_bt in [("Benchmark_60_40", bt_6040), ("Static_VolParity_1.5x", bt_stat)]:
            res = _ols_alpha_beta(y_ex, bm_bt["net_excess"].values)
            reg_rows.append({"variant": v, "benchmark": bm_name, **res})
            if bm_name == "Static_VolParity_1.5x":
                print(
                    f"    {v:22s} vs StaticRP | Alpha={res['alpha_ann_pct']:+.2f}%/yr (t={res['t_stat']:+.2f}) | "
                    f"Beta={res['beta']:+.3f} | R2={res['r2']:.3f}"
                )
    alpha_reg_df = pd.DataFrame(reg_rows)

    # Select overall Phase B winner on P4a 1.5x composite
    sub_p4a15 = ablation_df[(ablation_df["base"] == "P4a_CostAware_L1_k2") & (ablation_df["lev_cap"] == "1.5x")].copy()
    sub_p4a15["comp"] = 0.40 * sub_p4a15["excess_sharpe_3bps"] + 0.35 * sub_p4a15["excess_sharpe_10bps"] + 0.25 * sub_p4a15["calmar"]
    win_candidates = ["A5_Core_MultiStyle"] + BLEND_VARIANTS + ["B10_MultiAlpha_Pruned"]
    comp_map = {r["variant"]: float(r["comp"]) for _, r in sub_p4a15.iterrows() if r["variant"] in win_candidates}
    winner_name = max(comp_map, key=comp_map.get)
    print(f"\n  ==> Phase B Winner (P4a 1.5x): {winner_name} | comp={comp_map[winner_name]:.4f} (A5={comp_map['A5_Core_MultiStyle']:.4f})")

    # Orthogonal family correlation matrix
    corr_df = pd.DataFrame(fam_ex_rets).corr()
    print("\n  [Orthogonal Alpha Family Daily Return Correlation (P4a 1.5x, 2004-2018)]")
    print(corr_df.round(3).to_string())

    # 10-asset attribution comparison: A5 vs Winner
    attr_a5, _ = compute_asset_attribution(
        ref_p4a_w15["A5_Core_MultiStyle"].loc[oos_mask].reset_index(drop=True),
        oos_ex, oos_raw, sig_map["A5_Core_MultiStyle"].loc[oos_mask].reset_index(drop=True),
        oos_rf, BASE_COST, assets=assets,
    )
    attr_win, _ = compute_asset_attribution(
        ref_p4a_w15[winner_name].loc[oos_mask].reset_index(drop=True),
        oos_ex, oos_raw, sig_map[winner_name].loc[oos_mask].reset_index(drop=True),
        oos_rf, BASE_COST, assets=assets,
    )
    attr_rows = []
    for r5, rw in zip(attr_a5, attr_win):
        attr_rows.append(
            {
                "asset": r5["asset"],
                "asset_class": r5["asset_class"],
                "a5_port_net_pnl_pct": r5["port_ann_excess_pnl_pct"],
                "winner_port_net_pnl_pct": rw["port_ann_excess_pnl_pct"],
                "delta_net_pnl_pct": round(rw["port_ann_excess_pnl_pct"] - r5["port_ann_excess_pnl_pct"], 3),
                "a5_risk_share_pct": r5["port_risk_share_pct"],
                "winner_risk_share_pct": rw["port_risk_share_pct"],
            }
        )
    attr_df = pd.DataFrame(attr_rows)

    print("\n[5/6] Running Physical Truncation Audit (B1, B2, B3a, B3b, B4, B9 @ 2008-10-15, 2011-08-09, 2018-12-24)...")
    trunc_res = run_physical_truncation_audit(panel, ref_p4a_w15, assets=assets)
    print(f"      PASSED! max_diff_overall={trunc_res['max_diff_overall']:.2e}")

    print("\n[6/6] Exporting Phase B CSVs, JSON summary & diagnostic charts...")
    ablation_df.to_csv(out_dir / "part2_phaseB_dev_ablation.csv", index=False)
    alpha_reg_df.to_csv(out_dir / "part2_phaseB_dev_alpha_regression.csv", index=False)
    attr_df.to_csv(out_dir / "part2_phaseB_dev_attribution.csv", index=False)

    summary = {
        "window": f"{oos_dates.iloc[0]} -> {oos_dates.iloc[-1]}",
        "vault_locked": not args.unlock_vault,
        "end_date_cap": args.end_date,
        "pruned_kept_families": ["A5_Core_MultiStyle"] + kept_names,
        "winner": {"name": winner_name, "composite_scores_p4a_1.5x": {k: round(v, 4) for k, v in comp_map.items()}},
        "ablation_table": ablation_rows,
        "alpha_regression": reg_rows,
        "family_corr": corr_df.round(4).to_dict(),
        "asset_attribution_a5_vs_winner": attr_rows,
        "truncation_audit": trunc_res,
        "runtime_sec": round(time.monotonic() - t0, 2),
    }
    with open(out_dir / "part2_phaseB_dev_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    f1 = out_dir / "part2_phaseB_fig1_multialpha_ablation_dev.png"
    f2 = out_dir / "part2_phaseB_fig2_ortho_corr_and_revival_dev.png"
    plot_phaseB_ablation_overview(variant_order, ablation_df, alpha_reg_df, bts_p4a_15, metrics_p4a_15, winner_name, f1)
    plot_phaseB_corr_and_attribution(corr_df, attr_df, winner_name, f2)
    if ARTIFACT_DIR is not None:
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f1, ARTIFACT_DIR / f1.name)
        shutil.copy2(f2, ARTIFACT_DIR / f2.name)

    print(f"\nPart 2 Phase B completed cleanly in {time.monotonic() - t0:.1f}s!")


if __name__ == "__main__":
    main()

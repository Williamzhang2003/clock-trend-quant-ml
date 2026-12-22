"""
Part 2 Phase A Master Runner (`run_part2_phaseA.py`):
  - Model 1 Refactoring (Part 1): Multi-Style Trend Alpha Engine (ZERO ML, ZERO per-asset tuning)
  - Frozen Stage 2 execution layers: `P1_AsymVol_VolParity` & `P4a_CostAware_L1_k2`
    (uniform single_asset_cap=0.35, target_vol=0.10, 1.0x & 1.5x caps)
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

from multi_asset_alpha_v2 import compute_phaseA_trend_variants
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
from visualize_part2_phaseA import (
    plot_phaseA_ablation_overview,
    plot_phaseA_revival_and_corr,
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

VARIANT_ORDER = [
    "A0_Clock_S3",
    "A1_Breakout_MultiH",
    "A2_TSMOM_WideSpec",
    "A3_AntiOverext_EWMAC",
    "A4_Trend_Accel",
    "A5_Core_MultiStyle",
    "A6_Pure_Inst_Trend",
    "A7_MultiStyle_Plus_Accel",
]
SUB_ENGINES = VARIANT_ORDER[:5]
BASES = ["P1_AsymVol_VolParity", "P4a_CostAware_L1_k2"]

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


def run_physical_truncation_audit(
    raw_panel_dev: pd.DataFrame,
    ref_p4a_w15: Dict[str, pd.DataFrame],
    assets: List[str],
) -> dict:
    checkpoints = ["2008-10-15", "2011-08-09", "2018-12-24"]
    dt_s = pd.to_datetime(raw_panel_dev["Date"])
    audit_vars = VARIANT_ORDER[1:]  # A1..A7 (A0 already audited in Stage 1 & 2)
    per_var_max = {v: 0.0 for v in audit_vars}
    overall_max = 0.0
    logs = []

    for td in checkpoints:
        idx = int(np.where(dt_s >= pd.to_datetime(td))[0][0])
        sub = raw_panel_dev.iloc[: idx + 1].copy().reset_index(drop=True)
        ex_sub, _, _ = compute_asset_excess_returns(sub, assets=assets)
        avol_sub = compute_asymmetric_vols(sub, assets=assets)
        cov_sub, _ = compute_timezone_corrected_covariance(ex_sub, avol_sub, assets=assets)
        sigs_sub = compute_phaseA_trend_variants(sub, ex_sub, assets=assets)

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
    parser = argparse.ArgumentParser(description="Part 2 Phase A Multi-Style Trend Alpha Engine")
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

    print(f"[1/5] Loading Golden 10+1 panel & PHYSICALLY truncating to <= {args.end_date} (Vault LOCKED)...")
    panel_full = pd.read_csv(ROOT / "data" / "multi_asset_panel_golden10_daily.csv")
    panel = panel_full[panel_full["Date"] <= args.end_date].copy().reset_index(drop=True)
    del panel_full
    print(f"      Active dev panel: {len(panel)} rows ({panel['Date'].iloc[0]} -> {panel['Date'].iloc[-1]})")

    print("[2/5] Computing ER price indices, asymmetric vol, TZ covariance & all 8 Phase A trend signals...")
    ex_ret_df, rf_daily, raw_ret_df = compute_asset_excess_returns(panel, assets=assets)
    avol_df = compute_asymmetric_vols(panel, assets=assets, fast_win=20, slow_win=120)
    cov_arr, _ = compute_timezone_corrected_covariance(ex_ret_df, avol_df, assets=assets)
    sig_map = compute_phaseA_trend_variants(panel, ex_ret_df, assets=assets)

    oos_mask = panel["Date"] >= OOS_START_DATE
    oos_dates = panel.loc[oos_mask, "Date"].reset_index(drop=True)
    oos_ex = ex_ret_df.loc[oos_mask].reset_index(drop=True)
    oos_raw = raw_ret_df.loc[oos_mask].reset_index(drop=True)
    oos_rf = rf_daily.loc[oos_mask].reset_index(drop=True)

    print(f"[3/5] Running Phase A ablation (8 signals x 2 bases x 2 lev caps, 3/5/10 bps)...")
    ablation_rows: List[dict] = []
    bts_p4a_15: Dict[str, pd.DataFrame] = {}
    metrics_p4a_15: Dict[str, dict] = {}
    ref_p4a_w15: Dict[str, pd.DataFrame] = {}
    sub_ex_rets: Dict[str, np.ndarray] = {}

    for bname in BASES:
        print(f"\n  --- Base: {bname} ---")
        for v in VARIANT_ORDER:
            for lev_label, lev_cap in [("1.0x", 1.0), ("1.5x", 1.5)]:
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
                    if v in SUB_ENGINES:
                        sub_ex_rets[v] = bt3["net_excess"].values

                ablation_rows.append(
                    {
                        "base": bname,
                        "variant": v,
                        "lev_cap": lev_label,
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
                        "ann_turnover": m3["ann_turnover"],
                        "ann_cost_drag_3bps_pct": m3["ann_cost_drag_pct"],
                        "ret_2008_gfc": m3["episodes_cum_ret_pct"].get("2008_GFC"),
                        "ret_2011_euro": m3["episodes_cum_ret_pct"].get("2011_EuroDebt"),
                        "ret_2014_2016_comm": m3["episodes_cum_ret_pct"].get("2014_2016_CommBear"),
                        "ret_2018_hike": m3["episodes_cum_ret_pct"].get("2018_RateHike"),
                    }
                )
                print(
                    f"    {v:25s} [{lev_label}] | Sh3={m3['excess_sharpe']:+.3f} Sh5={m5['excess_sharpe']:+.3f} "
                    f"Sh10={m10['excess_sharpe']:+.3f} | CAGR={m3['cagr_pct']:5.2f}% Vol={m3['ann_vol_pct']:4.2f}% "
                    f"DD={m3['max_dd_pct']:6.2f}% Cal={m3['calmar']:+.3f} | Turn={m3['ann_turnover']:4.1f}x | "
                    f"08={m3['episodes_cum_ret_pct'].get('2008_GFC'):+6.2f}%"
                )

    # Benchmarks
    ones = pd.DataFrame(1.0, index=panel.index, columns=assets)
    w_static_15 = build_vol_parity_weights(ones, avol_df, TARGET_VOL, SINGLE_CAP, 1.5, DEADBAND, assets=assets)
    w_6040 = build_monthly_60_40_weights(panel["Date"], raw_ret_df, assets=assets)
    bench_metrics = {}
    for cid, w_full in [("Benchmark_60_40", w_6040), ("Static_VolParity_1.5x", w_static_15)]:
        bt = run_multi_asset_backtest(oos_dates, oos_ex, oos_rf, w_full.loc[oos_mask].reset_index(drop=True), BASE_COST, assets=assets)
        bts_p4a_15[cid] = bt
        m = compute_portfolio_metrics(bt, 3.0)
        metrics_p4a_15[cid] = m
        bench_metrics[cid] = m
    print(
        f"\n  [Benchmark] Static_VolParity_1.5x | Sh3={bench_metrics['Static_VolParity_1.5x']['excess_sharpe']:.3f} "
        f"| DD={bench_metrics['Static_VolParity_1.5x']['max_dd_pct']:.2f}% | Cal={bench_metrics['Static_VolParity_1.5x']['calmar']:.3f}"
    )

    # Select Phase A winner on P4a 1.5x (simplicity tie-break 0.005)
    ablation_df = pd.DataFrame(ablation_rows)
    sub_p4a15 = ablation_df[(ablation_df["base"] == "P4a_CostAware_L1_k2") & (ablation_df["lev_cap"] == "1.5x")].copy()
    sub_p4a15["comp"] = 0.40 * sub_p4a15["excess_sharpe_3bps"] + 0.35 * sub_p4a15["excess_sharpe_10bps"] + 0.25 * sub_p4a15["calmar"]
    comp_map = dict(zip(sub_p4a15["variant"], sub_p4a15["comp"]))
    top_comp = max(comp_map.values())
    winner_name = next(v for v in VARIANT_ORDER if comp_map[v] >= top_comp - 0.005)
    print(f"\n  ==> Phase A Winner (P4a 1.5x): {winner_name} | comp={comp_map[winner_name]:.4f} (top={top_comp:.4f}, A0={comp_map['A0_Clock_S3']:.4f})")

    # Correlation matrix of sub-engines A0..A4
    corr_df = pd.DataFrame(sub_ex_rets).corr()
    print("\n  [Sub-Engine Daily Return Correlation Matrix (P4a 1.5x, 2004-2018)]")
    print(corr_df.round(3).to_string())

    # 10-asset standalone revival comparison: A0 vs Winner
    attr_a0, _ = compute_asset_attribution(
        ref_p4a_w15["A0_Clock_S3"].loc[oos_mask].reset_index(drop=True),
        oos_ex, oos_raw, sig_map["A0_Clock_S3"].loc[oos_mask].reset_index(drop=True),
        oos_rf, cost_rate=BASE_COST, assets=assets,
    )
    attr_win, _ = compute_asset_attribution(
        ref_p4a_w15[winner_name].loc[oos_mask].reset_index(drop=True),
        oos_ex, oos_raw, sig_map[winner_name].loc[oos_mask].reset_index(drop=True),
        oos_rf, cost_rate=BASE_COST, assets=assets,
    )
    revival_rows = []
    print(f"\n  [10-Asset Standalone Revival: A0_Clock_S3 -> {winner_name} (P4a 1.5x, 3 bps)]")
    for r0, rw in zip(attr_a0, attr_win):
        revival_rows.append(
            {
                "asset": r0["asset"],
                "asset_class": r0["asset_class"],
                "a0_m1_sharpe": r0["m1_excess_sharpe"],
                "winner_m1_sharpe": rw["m1_excess_sharpe"],
                "delta_m1_sharpe": round(rw["m1_excess_sharpe"] - r0["m1_excess_sharpe"], 3),
                "a0_port_net_pnl_pct": r0["port_ann_excess_pnl_pct"],
                "winner_port_net_pnl_pct": rw["port_ann_excess_pnl_pct"],
                "a0_m1_turn": r0["m1_ann_turnover"],
                "winner_m1_turn": rw["m1_ann_turnover"],
            }
        )
        print(
            f"    {r0['asset']:6s} ({r0['asset_class']:9s}) | M1_Sh: {r0['m1_excess_sharpe']:+.3f} -> {rw['m1_excess_sharpe']:+.3f} "
            f"(d={rw['m1_excess_sharpe']-r0['m1_excess_sharpe']:+.3f}) | PortNet: {r0['port_ann_excess_pnl_pct']:+.3f}% -> {rw['port_ann_excess_pnl_pct']:+.3f}%"
        )
    revival_df = pd.DataFrame(revival_rows)

    print("\n[4/5] Running Physical Truncation Audit (A1..A7 @ 2008-10-15, 2011-08-09, 2018-12-24)...")
    trunc_res = run_physical_truncation_audit(panel, ref_p4a_w15, assets=assets)
    print(f"      PASSED! max_diff_overall={trunc_res['max_diff_overall']:.2e}")

    print("\n[5/5] Exporting Phase A CSVs, JSON summary & diagnostic charts...")
    ablation_df.to_csv(out_dir / "part2_phaseA_dev_ablation.csv", index=False)
    revival_df.to_csv(out_dir / "part2_phaseA_dev_asset_revival.csv", index=False)
    summary = {
        "window": f"{oos_dates.iloc[0]} -> {oos_dates.iloc[-1]}",
        "vault_locked": not args.unlock_vault,
        "end_date_cap": args.end_date,
        "winner": {"name": winner_name, "composite_scores_p4a_1.5x": {k: round(float(v), 4) for k, v in comp_map.items()}},
        "ablation_table": ablation_rows,
        "asset_revival": revival_rows,
        "sub_engine_corr": corr_df.round(4).to_dict(),
        "benchmarks": bench_metrics,
        "truncation_audit": trunc_res,
        "runtime_sec": round(time.monotonic() - t0, 2),
    }
    with open(out_dir / "part2_phaseA_dev_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    f1 = out_dir / "part2_phaseA_fig1_multistyle_ablation_dev.png"
    f2 = out_dir / "part2_phaseA_fig2_asset_revival_and_corr_dev.png"
    plot_phaseA_ablation_overview(VARIANT_ORDER, ablation_df, bts_p4a_15, metrics_p4a_15, winner_name, f1)
    plot_phaseA_revival_and_corr(revival_df, corr_df, winner_name, f2)
    if ARTIFACT_DIR is not None:
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f1, ARTIFACT_DIR / f1.name)
        shutil.copy2(f2, ARTIFACT_DIR / f2.name)

    print(f"\nPart 2 Phase A completed cleanly in {time.monotonic() - t0:.1f}s!")


if __name__ == "__main__":
    main()

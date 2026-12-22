"""
Part 2 Phase 1 (60-Point Baseline) Master Runner (`run_part2_60pt.py`):
  - Pure Math Multi-Asset Trend-Following (ZERO Machine Learning!)
  - 9 Risk Assets (3 Equities + 2 US Treasury TR + 4 Bloomberg Commodity ER) + 1 T-Bill Cash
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

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

import numpy as np
import pandas as pd

from multi_asset_engine import (
    ASSETS,
    build_monthly_60_40_weights,
    build_vol_parity_weights,
    compute_all_asset_rule_signals_and_vols,
    compute_asset_excess_returns,
    compute_asset_attribution,
    compute_portfolio_metrics,
    run_multi_asset_backtest,
)
from visualize_part2_60pt import plot_part2_asset_attribution, plot_part2_equity_and_drawdown

DEFAULT_END_DATE = "2018-12-31"
OOS_START_DATE = "2004-01-01"
VAULT_BOUNDARY = "2018-12-31"

_art_env = os.environ.get("ARTIFACT_DIR", "").strip()
ARTIFACT_DIR = Path(_art_env) if _art_env else None


def run_physical_truncation_audit(
    raw_panel_dev: pd.DataFrame,
    ref_weights_10: pd.DataFrame,
    ref_weights_15: pd.DataFrame,
    target_vol: float = 0.10,
    single_asset_cap: float = 0.35,
    deadband: float = 0.02,
) -> dict:
    """
    Physical Truncation Audit at 3 dev checkpoints (strictly <= 2018-12-31):
      Delete all rows after `date`, recompute ALL 9 assets' features, Rule-M1 signals,
      causal volatilities, and Vol-Parity target weights from scratch; assert 0.0 diff!
    """
    checkpoints = ["2008-10-15", "2011-08-09", "2018-12-24"]
    dt_s = pd.to_datetime(raw_panel_dev["Date"])
    max_d10 = 0.0
    max_d15 = 0.0
    logs = []
    for td in checkpoints:
        idx = int(np.where(dt_s >= pd.to_datetime(td))[0][0])
        sub = raw_panel_dev.iloc[: idx + 1].copy().reset_index(drop=True)
        sig_sub, vol_sub = compute_all_asset_rule_signals_and_vols(sub)
        w10_sub = build_vol_parity_weights(
            sig_sub, vol_sub, target_vol=target_vol, single_asset_cap=single_asset_cap,
            gross_lev_cap=1.0, deadband=deadband,
        )
        w15_sub = build_vol_parity_weights(
            sig_sub, vol_sub, target_vol=target_vol, single_asset_cap=single_asset_cap,
            gross_lev_cap=1.5, deadband=deadband,
        )
        d10 = float(np.max(np.abs(ref_weights_10.iloc[idx].values - w10_sub.iloc[idx].values)))
        d15 = float(np.max(np.abs(ref_weights_15.iloc[idx].values - w15_sub.iloc[idx].values)))
        max_d10 = max(max_d10, d10)
        max_d15 = max(max_d15, d15)
        logs.append({"date": str(raw_panel_dev.loc[idx, "Date"]), "w10_diff": d10, "w15_diff": d15})
        if d10 > 1e-12 or d15 > 1e-12:
            raise AssertionError(f"Truncation mismatch at {td}: d10={d10}, d15={d15}")
    return {"passed": True, "max_w10_diff": max_d10, "max_w15_diff": max_d15, "checkpoints": logs}


def main() -> None:
    parser = argparse.ArgumentParser(description="Part 2 60-pt Pure Math Multi-Asset Baseline")
    parser.add_argument("--end-date", type=str, default=DEFAULT_END_DATE)
    parser.add_argument("--unlock-vault", action="store_true")
    args = parser.parse_args()

    if args.end_date > VAULT_BOUNDARY and not args.unlock_vault:
        raise ValueError(
            f"Holdout Vault (>{VAULT_BOUNDARY}) is LOCKED! "
            "Pass --unlock-vault ONLY after Phase 2 freeze."
        )

    t0 = time.monotonic()
    data_csv = ROOT / "data" / "multi_asset_panel_daily.csv"
    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/5] Loading panel & PHYSICALLY truncating to <= {args.end_date} (Holdout Vault LOCKED)...")
    panel_full = pd.read_csv(data_csv)
    panel = panel_full[panel_full["Date"] <= args.end_date].copy().reset_index(drop=True)
    del panel_full  # ensure post-2018 rows do not even remain in memory!
    print(f"      Active dev panel: {len(panel)} rows ({panel['Date'].iloc[0]} -> {panel['Date'].iloc[-1]})")

    print("[2/5] Computing excess returns, frozen Rule-M1 signals & causal blended vols for 9 assets...")
    ex_ret_df, rf_daily, raw_ret_df = compute_asset_excess_returns(panel)
    sig_df, vol_df = compute_all_asset_rule_signals_and_vols(panel)

    target_vol = 0.10
    single_cap = 0.35
    deadband = 0.02

    w_trend_10 = build_vol_parity_weights(sig_df, vol_df, target_vol, single_cap, 1.0, deadband)
    w_trend_15 = build_vol_parity_weights(sig_df, vol_df, target_vol, single_cap, 1.5, deadband)

    ones_sig = pd.DataFrame(1.0, index=panel.index, columns=ASSETS)
    w_static_10 = build_vol_parity_weights(ones_sig, vol_df, target_vol, single_cap, 1.0, deadband)
    w_static_15 = build_vol_parity_weights(ones_sig, vol_df, target_vol, single_cap, 1.5, deadband)

    w_6040 = build_monthly_60_40_weights(panel["Date"], raw_ret_df)
    w_spy = pd.DataFrame(0.0, index=panel.index, columns=ASSETS)
    w_spy["SPY"] = 1.0

    # Restrict strictly to OOS window (2004-01-01 -> args.end_date)
    oos_mask = panel["Date"] >= OOS_START_DATE
    oos_dates = panel.loc[oos_mask, "Date"].reset_index(drop=True)
    oos_ex = ex_ret_df.loc[oos_mask].reset_index(drop=True)
    oos_raw = raw_ret_df.loc[oos_mask].reset_index(drop=True)
    oos_rf = rf_daily.loc[oos_mask].reset_index(drop=True)
    oos_sig = sig_df.loc[oos_mask].reset_index(drop=True)

    print(f"[3/5] Running multi-asset backtests ({oos_dates.iloc[0]} -> {oos_dates.iloc[-1]}) & cost stress tests...")
    strategies = [
        ("Trend_VolParity_1.0x", w_trend_10, 0.0003),
        ("Trend_VolParity_1.5x", w_trend_15, 0.0003),
        ("Benchmark_60_40", w_6040, 0.0003),
        ("Static_VolParity_1.0x", w_static_10, 0.0003),
        ("Static_VolParity_1.5x", w_static_15, 0.0003),
        ("SPY_Buy_Hold", w_spy, 0.0),
    ]

    bts = {}
    metrics = {}
    comp_rows = []
    for cid, w_full, cr in strategies:
        w_oos = w_full.loc[oos_mask].reset_index(drop=True)
        bt = run_multi_asset_backtest(oos_dates, oos_ex, oos_rf, w_oos, cost_rate=cr)
        m = compute_portfolio_metrics(bt, cost_rate_bps=cr * 10000.0)
        bts[cid] = bt
        metrics[cid] = m
        row = {
            "strategy": cid,
            "cagr_pct": m["cagr_pct"],
            "ann_vol_pct": m["ann_vol_pct"],
            "excess_sharpe": m["excess_sharpe"],
            "raw_sharpe_rf0": m["raw_sharpe_rf0"],
            "sortino": m["sortino"],
            "max_dd_pct": m["max_dd_pct"],
            "calmar": m["calmar"],
            "avg_gross_lev": m["avg_gross_lev"],
            "avg_net_exp": m["avg_net_exp"],
            "ann_turnover": m["ann_turnover"],
            "ann_cost_drag_pct": m["ann_cost_drag_pct"],
            "ret_2008_gfc": m["episodes_cum_ret_pct"].get("2008_GFC"),
            "ret_2011_euro": m["episodes_cum_ret_pct"].get("2011_EuroDebt"),
            "ret_2014_2016_comm": m["episodes_cum_ret_pct"].get("2014_2016_CommBear"),
            "ret_2018_hike": m["episodes_cum_ret_pct"].get("2018_RateHike"),
        }
        comp_rows.append(row)
        print(
            f"  {cid:23s} | ExSh={m['excess_sharpe']:.3f} (Raw={m['raw_sharpe_rf0']:.3f}) | "
            f"CAGR={m['cagr_pct']:5.2f}% | Vol={m['ann_vol_pct']:5.2f}% | MaxDD={m['max_dd_pct']:6.2f}% | "
            f"Calmar={m['calmar']:.3f} | Lev={m['avg_gross_lev']:.2f} | Turn={m['ann_turnover']:4.1f}x | "
            f"Cost={m['ann_cost_drag_pct']:.3f}%"
        )

    # Transaction cost stress tests (3 / 5 / 10 bps) on Trend 1.0x and 1.5x
    cost_stress = {}
    for cid, w_full in [("Trend_VolParity_1.0x", w_trend_10), ("Trend_VolParity_1.5x", w_trend_15)]:
        w_oos = w_full.loc[oos_mask].reset_index(drop=True)
        cost_stress[cid] = {}
        for bps in (3, 5, 10):
            bt_s = run_multi_asset_backtest(oos_dates, oos_ex, oos_rf, w_oos, cost_rate=bps / 10000.0)
            ms = compute_portfolio_metrics(bt_s, cost_rate_bps=float(bps))
            cost_stress[cid][f"{bps}bps"] = {
                "cagr_pct": ms["cagr_pct"],
                "excess_sharpe": ms["excess_sharpe"],
                "max_dd_pct": ms["max_dd_pct"],
                "calmar": ms["calmar"],
                "ann_cost_drag_pct": ms["ann_cost_drag_pct"],
            }

    # 9-asset attribution for Trend 1.0x (primary) and 1.5x
    attr_10, cls_pnl_10 = compute_asset_attribution(
        w_trend_10.loc[oos_mask].reset_index(drop=True), oos_ex, oos_raw, oos_sig, oos_rf, cost_rate=0.0003
    )
    attr_15, cls_pnl_15 = compute_asset_attribution(
        w_trend_15.loc[oos_mask].reset_index(drop=True), oos_ex, oos_raw, oos_sig, oos_rf, cost_rate=0.0003
    )
    print("\n  [9-Asset Attribution - Trend_VolParity_1.0x (2004-2018)]")
    for r in attr_10:
        print(
            f"    {r['label']:13s} ({r['asset_class']:9s}) | BH_ExSh={r['bh_excess_sharpe']:+.3f} vs M1_ExSh={r['m1_excess_sharpe']:+.3f} | "
            f"Avg|W|={r['port_avg_abs_w_pct']:5.2f}% | ExPnL={r['port_ann_excess_pnl_pct']:+.3f}%/yr | RiskSh={r['port_risk_share_pct']:5.1f}%"
        )
    print(f"  Class Excess PnL (%/yr, 1.0x): {cls_pnl_10} | (1.5x): {cls_pnl_15}")

    print("\n[4/5] Running Physical Truncation Audit (2008-10-15, 2011-08-09, 2018-12-24)...")
    trunc_res = run_physical_truncation_audit(
        panel, w_trend_10, w_trend_15, target_vol=target_vol, single_asset_cap=single_cap, deadband=deadband
    )
    print(f"      PASSED! max_w10_diff={trunc_res['max_w10_diff']:.1e}, max_w15_diff={trunc_res['max_w15_diff']:.1e}")

    print("[5/5] Exporting CSVs, JSON summary & diagnostic charts (DEV ONLY <= 2018-12-31)...")
    pd.DataFrame(comp_rows).to_csv(out_dir / "part2_60pt_dev_comparison.csv", index=False)
    pd.DataFrame(attr_10).to_csv(out_dir / "part2_60pt_dev_asset_attribution.csv", index=False)

    summary = {
        "window": f"{oos_dates.iloc[0]} -> {oos_dates.iloc[-1]}",
        "vault_locked": not args.unlock_vault,
        "end_date_cap": args.end_date,
        "assets": ASSETS,
        "params": {
            "target_vol": target_vol,
            "single_asset_cap": single_cap,
            "deadband": deadband,
            "base_cost_bps": 3.0,
        },
        "comparison_table": comp_rows,
        "cost_stress_tests": cost_stress,
        "attribution_1.0x": attr_10,
        "attribution_1.5x": attr_15,
        "asset_class_excess_pnl_1.0x": cls_pnl_10,
        "asset_class_excess_pnl_1.5x": cls_pnl_15,
        "truncation_audit": trunc_res,
        "runtime_sec": round(time.monotonic() - t0, 2),
    }
    with open(out_dir / "part2_60pt_dev_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    f1 = out_dir / "part2_60pt_fig1_equity_dd_dev.png"
    f2 = out_dir / "part2_60pt_fig2_asset_attribution_dev.png"
    plot_part2_equity_and_drawdown(bts, metrics, f1)
    plot_part2_asset_attribution(attr_10, metrics, f2)
    if ARTIFACT_DIR is not None:
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f1, ARTIFACT_DIR / f1.name)
        shutil.copy2(f2, ARTIFACT_DIR / f2.name)

    print(f"\nPart 2 60-pt Baseline completed cleanly in {time.monotonic() - t0:.1f}s!")


if __name__ == "__main__":
    main()

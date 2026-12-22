"""
Part 2 Stage 2 (65 -> 75 pts) Master Runner (`run_part2_stage2.py`):
  - Pure Math Portfolio Construction & Risk Layer Ablation (ZERO Machine Learning!)
  - Frozen Stage 1 Signal: `S3_Cont_MultiH_EMA5` on Golden `10+1` Asset Pool
  - Ablation Ladder (each step isolates 1 module):
      P0_Stage1_VolParity   : Stage 1 frozen anchor (blended RV20/60, naive Vol-Parity, cap=0.35, db=0.02)
      P1_AsymVol_VolParity  : Replace vol with asymmetric max(RV20, RV120)
      P2_ERC_VolTarget      : Add TZ-corrected shrunk 5d cov + ERC + bounded 10% vol target (cap=0.60)
      P3a_Hier4_EqualClass  : Replace ERC with 4-Class Hierarchical Equal Risk Budgeting (25% each class)
      P3b_Hier4_EffBets     : Replace with 4-Class sqrt(Participation Ratio) Risk Budgeting
      P3c_HRP_VolTarget     : Replace with Lopez de Prado Hierarchical Risk Parity (HRP)
      P4a_CostAware_L1_k2   : Replace deadband on best RB skeleton with Garleanu-Pedersen L1 (kappa=2.0)
      P4b_CostAware_L1_k5   : Replace deadband on best RB skeleton with Garleanu-Pedersen L1 (kappa=5.0)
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

import cvxpy as cp
import numpy as np
import pandas as pd

from multi_asset_engine import (
    ASSETS,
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
    solve_cost_aware_l1_step,
)
from multi_asset_signals import compute_stage1_signal_variants
from visualize_part2_stage2 import (
    plot_stage2_ablation_overview,
    plot_stage2_risk_balance_and_cost,
)

DEFAULT_END_DATE = "2018-12-31"
OOS_START_DATE = "2004-01-01"
VAULT_BOUNDARY = "2018-12-31"

TARGET_VOL = 0.10
P0_SINGLE_CAP = 0.35
S2_SINGLE_CAP = 0.35
DEADBAND = 0.02
VOL_BOOST_CAP = 1.35
L1_LAM = 2.0
BASE_COST = 0.0003

_art_env = os.environ.get("ARTIFACT_DIR", "").strip()
ARTIFACT_DIR = Path(_art_env) if _art_env else None


def _compute_s3_and_blended_vols(panel: pd.DataFrame, assets: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute frozen Stage 1 signal S3_Cont_MultiH_EMA5 and blended 0.5*RV20+0.5*RV60 vols."""
    s3_df = compute_stage1_signal_variants(panel, assets=assets)["S3_Cont_MultiH_EMA5"]
    vol_dict = {}
    for a in assets:
        c = panel[f"{a}_Close"].astype(float)
        lr = np.log(c).diff(1)
        rv20 = lr.rolling(20, min_periods=20).std() * np.sqrt(252.0)
        rv60 = lr.rolling(60, min_periods=60).std() * np.sqrt(252.0)
        vol_dict[a] = (0.50 * rv20 + 0.50 * rv60).clip(lower=0.04, upper=0.90).values
    return s3_df, pd.DataFrame(vol_dict, index=panel.index, columns=assets)


def _compute_class_risk_shares(attr_rows: List[dict]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for r in attr_rows:
        c = r["asset_class"]
        out[c] = out.get(c, 0.0) + r["port_risk_share_pct"]
    return {k: round(v, 1) for k, v in out.items()}


def run_admm_vs_cvxpy_audit(
    cov_arr: np.ndarray,
    raw_tgt_df: pd.DataFrame,
    dates: pd.Series,
    assets: List[str],
    kappa: float = 2.0,
) -> dict:
    """Verify exact ADMM optimality against cvxpy.CLARABEL on 5 dev-period dates."""
    check_dates = ["2004-06-15", "2008-10-15", "2011-08-09", "2015-08-24", "2018-12-24"]
    dt_s = pd.to_datetime(dates)
    N = len(assets)
    max_diff = 0.0
    details = []
    for cd in check_dates:
        idx = int(np.where(dt_s >= pd.to_datetime(cd))[0][0])
        cov_t = cov_arr[idx]
        w_tgt = raw_tgt_df.iloc[idx].values.astype(float)
        w_prev = raw_tgt_df.iloc[max(0, idx - 5)].values.astype(float) * 0.85

        w_admm = solve_cost_aware_l1_step(
            cov=cov_t, w_tgt=w_tgt, w_prev=w_prev,
            lam=L1_LAM, kappa=kappa, cost_rate=BASE_COST,
            single_asset_cap=S2_SINGLE_CAP, gross_lev_cap=1.5,
        )

        w_cp = cp.Variable(N)
        obj = cp.Minimize(
            0.5 * L1_LAM * cp.quad_form(w_cp - w_tgt, cp.psd_wrap(cov_t))
            + kappa * BASE_COST * cp.norm1(w_cp - w_prev)
        )
        prob = cp.Problem(obj, [cp.abs(w_cp) <= S2_SINGLE_CAP, cp.norm1(w_cp) <= 1.5])
        prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-12, tol_gap_rel=1e-12, tol_feas=1e-12)
        if w_cp.value is None:
            raise RuntimeError(f"cvxpy failed on {cd}: status={prob.status}")
        diff = float(np.max(np.abs(w_admm - w_cp.value)))
        max_diff = max(max_diff, diff)
        details.append({"date": str(dates.iloc[idx]), "max_diff": diff, "status": str(prob.status)})

    if max_diff > 1e-4:
        raise AssertionError(f"ADMM vs cvxpy mismatch: max_diff={max_diff:.3e}")
    return {"passed": True, "max_diff": max_diff, "checks": details}


def run_physical_truncation_audit(
    raw_panel_dev: pd.DataFrame,
    ref_w15_map: Dict[str, pd.DataFrame],
    best_pre_l1_name: str,
    rb_scheme_map: Dict[str, str],
    assets: List[str],
) -> dict:
    """
    Physical Truncation Audit at 3 dev checkpoints (strictly <= 2018-12-31):
      Physically delete all rows after checkpoint date, recompute S3, asymmetric vol,
      timezone-corrected covariance, ALL Stage 2 variants, and L1 optimizer from scratch.
    """
    checkpoints = ["2008-10-15", "2011-08-09", "2018-12-24"]
    dt_s = pd.to_datetime(raw_panel_dev["Date"])
    variants = [
        "P1_AsymVol_VolParity",
        "P1b_AsymVol_CovBrake",
        "P2_ERC_VolTarget",
        "P3a_Hier4_EqualClass",
        "P3b_Hier4_EffBets",
        "P3c_HRP_VolTarget",
        "P4a_CostAware_L1_k2",
        "P4b_CostAware_L1_k5",
    ]
    per_var_max = {v: 0.0 for v in variants}
    overall_max = 0.0
    logs = []

    for td in checkpoints:
        idx = int(np.where(dt_s >= pd.to_datetime(td))[0][0])
        sub = raw_panel_dev.iloc[: idx + 1].copy().reset_index(drop=True)
        ex_sub, _, _ = compute_asset_excess_returns(sub, assets=assets)
        s3_sub = compute_stage1_signal_variants(sub, assets=assets)["S3_Cont_MultiH_EMA5"]
        avol_sub = compute_asymmetric_vols(sub, assets=assets)
        cov_sub, corr_sub = compute_timezone_corrected_covariance(ex_sub, avol_sub, assets=assets)

        w_sub_map = {
            "P1_AsymVol_VolParity": build_vol_parity_weights(
                s3_sub, avol_sub, TARGET_VOL, P0_SINGLE_CAP, 1.5, DEADBAND, assets=assets
            ),
            "P1b_AsymVol_CovBrake": build_vol_parity_cov_brake_weights(
                s3_sub, avol_sub, cov_sub, assets=assets, target_vol=TARGET_VOL,
                single_asset_cap=S2_SINGLE_CAP, gross_lev_cap=1.5, deadband=DEADBAND,
            ),
            "P2_ERC_VolTarget": build_cov_risk_budget_weights(
                s3_sub, cov_sub, corr_sub, assets=assets, scheme="erc",
                target_vol=TARGET_VOL, single_asset_cap=S2_SINGLE_CAP,
                gross_lev_cap=1.5, vol_boost_cap=VOL_BOOST_CAP, deadband=DEADBAND,
            ),
            "P3a_Hier4_EqualClass": build_cov_risk_budget_weights(
                s3_sub, cov_sub, corr_sub, assets=assets, scheme="hier4_equal",
                target_vol=TARGET_VOL, single_asset_cap=S2_SINGLE_CAP,
                gross_lev_cap=1.5, vol_boost_cap=VOL_BOOST_CAP, deadband=DEADBAND,
            ),
            "P3b_Hier4_EffBets": build_cov_risk_budget_weights(
                s3_sub, cov_sub, corr_sub, assets=assets, scheme="hier4_eff_bets",
                target_vol=TARGET_VOL, single_asset_cap=S2_SINGLE_CAP,
                gross_lev_cap=1.5, vol_boost_cap=VOL_BOOST_CAP, deadband=DEADBAND,
            ),
            "P3c_HRP_VolTarget": build_cov_risk_budget_weights(
                s3_sub, cov_sub, corr_sub, assets=assets, scheme="hrp",
                target_vol=TARGET_VOL, single_asset_cap=S2_SINGLE_CAP,
                gross_lev_cap=1.5, vol_boost_cap=VOL_BOOST_CAP, deadband=DEADBAND,
            ),
        }
        if best_pre_l1_name == "P1b_AsymVol_CovBrake":
            raw_tgt_sub = build_vol_parity_cov_brake_weights(
                s3_sub, avol_sub, cov_sub, assets=assets, target_vol=TARGET_VOL,
                single_asset_cap=S2_SINGLE_CAP, gross_lev_cap=1.5, return_raw_targets=True,
            )
        else:
            raw_tgt_sub = build_cov_risk_budget_weights(
                s3_sub, cov_sub, corr_sub, assets=assets, scheme=rb_scheme_map[best_pre_l1_name],
                target_vol=TARGET_VOL, single_asset_cap=S2_SINGLE_CAP,
                gross_lev_cap=1.5, vol_boost_cap=VOL_BOOST_CAP, return_raw_targets=True,
            )
        w_sub_map["P4a_CostAware_L1_k2"] = build_cost_aware_l1_weights(
            raw_tgt_sub, cov_sub, assets=assets, lam=L1_LAM, kappa=2.0,
            cost_rate=BASE_COST, single_asset_cap=S2_SINGLE_CAP, gross_lev_cap=1.5,
        )
        w_sub_map["P4b_CostAware_L1_k5"] = build_cost_aware_l1_weights(
            raw_tgt_sub, cov_sub, assets=assets, lam=L1_LAM, kappa=5.0,
            cost_rate=BASE_COST, single_asset_cap=S2_SINGLE_CAP, gross_lev_cap=1.5,
        )

        cp_diffs = {}
        for v in variants:
            diff = float(np.max(np.abs(ref_w15_map[v].iloc[idx].values - w_sub_map[v].iloc[idx].values)))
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
    parser = argparse.ArgumentParser(description="Part 2 Stage 2 (65 -> 75 pts) Portfolio & Risk Layer")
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

    print(f"[1/7] Loading Golden 10+1 panel & PHYSICALLY truncating to <= {args.end_date} (Vault LOCKED)...")
    panel_full = pd.read_csv(ROOT / "data" / "multi_asset_panel_golden10_daily.csv")
    panel = panel_full[panel_full["Date"] <= args.end_date].copy().reset_index(drop=True)
    del panel_full
    print(f"      Active dev panel: {len(panel)} rows ({panel['Date'].iloc[0]} -> {panel['Date'].iloc[-1]})")

    print("[2/7] Computing frozen S3 signal, blended & asymmetric vols, and TZ-corrected 5d shrunk covariance...")
    ex_ret_df, rf_daily, raw_ret_df = compute_asset_excess_returns(panel, assets=assets)
    s3_df, bvol_df = _compute_s3_and_blended_vols(panel, assets=assets)
    avol_df = compute_asymmetric_vols(panel, assets=assets, fast_win=20, slow_win=120)
    cov_arr, corr_arr = compute_timezone_corrected_covariance(
        ex_ret_df, avol_df, assets=assets, overlap_days=5, half_life=180.0, shrink_delta=0.25, min_eig=0.05
    )

    oos_mask = panel["Date"] >= OOS_START_DATE
    oos_idx = np.where(oos_mask.values)[0]
    oos_dates = panel.loc[oos_mask, "Date"].reset_index(drop=True)
    oos_ex = ex_ret_df.loc[oos_mask].reset_index(drop=True)
    oos_raw = raw_ret_df.loc[oos_mask].reset_index(drop=True)
    oos_rf = rf_daily.loc[oos_mask].reset_index(drop=True)
    oos_s3 = s3_df.loc[oos_mask].reset_index(drop=True)

    # Timezone-lag correlation diagnostic (strictly 2004-2018 dev period)
    pairs = [("SPY", "HSI"), ("SPY", "USDJPY"), ("SPY", "UST10Y"), ("CO1", "HG1")]
    raw_daily_corr = oos_ex.corr()
    tz_diag = []
    print("\n  [Timezone-Lag Correlation Diagnostic (2004-2018 Dev Window)]")
    for a1, a2 in pairs:
        i1, i2 = assets.index(a1), assets.index(a2)
        c_raw = float(raw_daily_corr.loc[a1, a2])
        c_5d = float(np.mean(corr_arr[oos_idx, i1, i2]))
        tz_diag.append({"pair": f"{a1}-{a2}", "raw_daily_corr": round(c_raw, 4), "tz_5d_shrunk_corr": round(c_5d, 4)})
        print(f"    {a1:6s} vs {a2:6s} | raw_daily={c_raw:+.4f}  -->  5d_shrunk_EWMA={c_5d:+.4f}")

    # Build weights for P0, P1, P2, P3a, P3b, P3c
    print("\n[3/7] Running Stage 2 risk-budgeting ablation (P0 -> P3c) at 1.0x & 1.5x...")
    rb_scheme_map = {
        "P2_ERC_VolTarget": "erc",
        "P3a_Hier4_EqualClass": "hier4_equal",
        "P3b_Hier4_EffBets": "hier4_eff_bets",
        "P3c_HRP_VolTarget": "hrp",
    }

    w_map_10: Dict[str, pd.DataFrame] = {}
    w_map_15: Dict[str, pd.DataFrame] = {}
    w_map_10["P0_Stage1_VolParity"] = build_vol_parity_weights(
        s3_df, bvol_df, TARGET_VOL, P0_SINGLE_CAP, 1.0, DEADBAND, assets=assets
    )
    w_map_15["P0_Stage1_VolParity"] = build_vol_parity_weights(
        s3_df, bvol_df, TARGET_VOL, P0_SINGLE_CAP, 1.5, DEADBAND, assets=assets
    )
    w_map_10["P1_AsymVol_VolParity"] = build_vol_parity_weights(
        s3_df, avol_df, TARGET_VOL, P0_SINGLE_CAP, 1.0, DEADBAND, assets=assets
    )
    w_map_15["P1_AsymVol_VolParity"] = build_vol_parity_weights(
        s3_df, avol_df, TARGET_VOL, P0_SINGLE_CAP, 1.5, DEADBAND, assets=assets
    )
    w_map_10["P1b_AsymVol_CovBrake"] = build_vol_parity_cov_brake_weights(
        s3_df, avol_df, cov_arr, assets=assets, target_vol=TARGET_VOL,
        single_asset_cap=S2_SINGLE_CAP, gross_lev_cap=1.0, deadband=DEADBAND,
    )
    w_map_15["P1b_AsymVol_CovBrake"] = build_vol_parity_cov_brake_weights(
        s3_df, avol_df, cov_arr, assets=assets, target_vol=TARGET_VOL,
        single_asset_cap=S2_SINGLE_CAP, gross_lev_cap=1.5, deadband=DEADBAND,
    )
    for name, sch in rb_scheme_map.items():
        w_map_10[name] = build_cov_risk_budget_weights(
            s3_df, cov_arr, corr_arr, assets=assets, scheme=sch,
            target_vol=TARGET_VOL, single_asset_cap=S2_SINGLE_CAP,
            gross_lev_cap=1.0, vol_boost_cap=VOL_BOOST_CAP, deadband=DEADBAND,
        )
        w_map_15[name] = build_cov_risk_budget_weights(
            s3_df, cov_arr, corr_arr, assets=assets, scheme=sch,
            target_vol=TARGET_VOL, single_asset_cap=S2_SINGLE_CAP,
            gross_lev_cap=1.5, vol_boost_cap=VOL_BOOST_CAP, deadband=DEADBAND,
        )

    bts_10: Dict[str, pd.DataFrame] = {}
    bts_15: Dict[str, pd.DataFrame] = {}
    metrics_10: Dict[str, dict] = {}
    metrics_15: Dict[str, dict] = {}
    cost_stress_10: Dict[str, Dict[str, dict]] = {}
    cost_stress_15: Dict[str, Dict[str, dict]] = {}
    cls_risk_15_map: Dict[str, Dict[str, float]] = {}
    attr_15_map: Dict[str, List[dict]] = {}
    ablation_rows: List[dict] = []

    def evaluate_variant(v: str) -> None:
        for lev_label, w_full, bts_d, met_d, cs_d in [
            ("1.0x", w_map_10[v], bts_10, metrics_10, cost_stress_10),
            ("1.5x", w_map_15[v], bts_15, metrics_15, cost_stress_15),
        ]:
            w_oos = w_full.loc[oos_mask].reset_index(drop=True)
            bt3 = run_multi_asset_backtest(oos_dates, oos_ex, oos_rf, w_oos, cost_rate=BASE_COST, assets=assets)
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

            attr_v, _ = compute_asset_attribution(
                w_oos, oos_ex, oos_raw, oos_s3, oos_rf, cost_rate=BASE_COST, assets=assets
            )
            cls_r = _compute_class_risk_shares(attr_v)
            if lev_label == "1.5x":
                cls_risk_15_map[v] = cls_r
                attr_15_map[v] = attr_v

            ablation_rows.append(
                {
                    "variant": v,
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
                f"  {v:22s} [{lev_label}] | Sh3={m3['excess_sharpe']:.3f} Sh5={cs_d[v]['5bps']['excess_sharpe']:.3f} "
                f"Sh10={cs_d[v]['10bps']['excess_sharpe']:.3f} | CAGR={m3['cagr_pct']:5.2f}% Vol={m3['ann_vol_pct']:4.2f}% "
                f"DD={m3['max_dd_pct']:6.2f}% Cal={m3['calmar']:.3f} | Turn={m3['ann_turnover']:4.1f}x | "
                f"R(E/B/F/C)={cls_r.get('Equity',0):4.1f}/{cls_r.get('Bond',0):4.1f}/{cls_r.get('FX',0):4.1f}/{cls_r.get('Commodity',0):4.1f}% | "
                f"08={m3['episodes_cum_ret_pct'].get('2008_GFC'):+6.2f}%"
            )

    pre_l1_order = [
        "P0_Stage1_VolParity",
        "P1_AsymVol_VolParity",
        "P1b_AsymVol_CovBrake",
        "P2_ERC_VolTarget",
        "P3a_Hier4_EqualClass",
        "P3b_Hier4_EffBets",
        "P3c_HRP_VolTarget",
    ]
    for v in pre_l1_order:
        evaluate_variant(v)

    # Select best pre-L1 covariance-aware skeleton (unconfounded cap=0.35, boost=1.35)
    # Composite: 0.40 * ExSh3 + 0.35 * ExSh10 + 0.25 * Calmar on 1.5x cap
    def _comp_score(name: str) -> float:
        return (
            0.40 * cost_stress_15[name]["3bps"]["excess_sharpe"]
            + 0.35 * cost_stress_15[name]["10bps"]["excess_sharpe"]
            + 0.25 * metrics_15[name]["calmar"]
        )

    pre_l1_cov_candidates = ["P1b_AsymVol_CovBrake", "P2_ERC_VolTarget", "P3a_Hier4_EqualClass", "P3b_Hier4_EffBets", "P3c_HRP_VolTarget"]
    p0_dd = metrics_15["P0_Stage1_VolParity"]["max_dd_pct"]
    eligible_pre = [k for k in pre_l1_cov_candidates if metrics_15[k]["max_dd_pct"] >= p0_dd - 3.0]
    pool_pre = eligible_pre if eligible_pre else pre_l1_cov_candidates
    rb_scores = {k: _comp_score(k) for k in pre_l1_cov_candidates}
    best_pre_l1_name = max(pool_pre, key=lambda k: rb_scores[k])
    best_rb_scheme = rb_scheme_map.get(best_pre_l1_name, "erc")
    print(f"\n  -> Best Pre-L1 Cov-Aware Skeleton: {best_pre_l1_name} (score={rb_scores[best_pre_l1_name]:.4f})")
    print("     All Pre-L1 scores: " + ", ".join(f"{k}={val:.4f}" for k, val in rb_scores.items()))

    # Stage 2.4: Cost-Aware L1 Convex Rebalancing on best_pre_l1_name
    print(f"\n[4/7] Running Cost-Aware L1 Convex Rebalancer (P4a k=2, P4b k=5) on {best_pre_l1_name}...")
    if best_pre_l1_name == "P1b_AsymVol_CovBrake":
        raw_tgt_10 = build_vol_parity_cov_brake_weights(
            s3_df, avol_df, cov_arr, assets=assets, target_vol=TARGET_VOL,
            single_asset_cap=S2_SINGLE_CAP, gross_lev_cap=1.0, return_raw_targets=True,
        )
        raw_tgt_15 = build_vol_parity_cov_brake_weights(
            s3_df, avol_df, cov_arr, assets=assets, target_vol=TARGET_VOL,
            single_asset_cap=S2_SINGLE_CAP, gross_lev_cap=1.5, return_raw_targets=True,
        )
    else:
        raw_tgt_10 = build_cov_risk_budget_weights(
            s3_df, cov_arr, corr_arr, assets=assets, scheme=best_rb_scheme,
            target_vol=TARGET_VOL, single_asset_cap=S2_SINGLE_CAP,
            gross_lev_cap=1.0, vol_boost_cap=VOL_BOOST_CAP, return_raw_targets=True,
        )
        raw_tgt_15 = build_cov_risk_budget_weights(
            s3_df, cov_arr, corr_arr, assets=assets, scheme=best_rb_scheme,
            target_vol=TARGET_VOL, single_asset_cap=S2_SINGLE_CAP,
            gross_lev_cap=1.5, vol_boost_cap=VOL_BOOST_CAP, return_raw_targets=True,
        )
    for name, kap in [("P4a_CostAware_L1_k2", 2.0), ("P4b_CostAware_L1_k5", 5.0)]:
        w_map_10[name] = build_cost_aware_l1_weights(
            raw_tgt_10, cov_arr, assets=assets, lam=L1_LAM, kappa=kap,
            cost_rate=BASE_COST, single_asset_cap=S2_SINGLE_CAP, gross_lev_cap=1.0,
        )
        w_map_15[name] = build_cost_aware_l1_weights(
            raw_tgt_15, cov_arr, assets=assets, lam=L1_LAM, kappa=kap,
            cost_rate=BASE_COST, single_asset_cap=S2_SINGLE_CAP, gross_lev_cap=1.5,
        )
        evaluate_variant(name)

    ladder_order = pre_l1_order + ["P4a_CostAware_L1_k2", "P4b_CostAware_L1_k5"]

    # Overall Stage 2 winner selection (prefer simplicity if within 0.005 composite score)
    simplicity_order = [
        "P1_AsymVol_VolParity",
        "P1b_AsymVol_CovBrake",
        "P2_ERC_VolTarget",
        "P3a_Hier4_EqualClass",
        "P3b_Hier4_EffBets",
        "P3c_HRP_VolTarget",
        "P4a_CostAware_L1_k2",
        "P4b_CostAware_L1_k5",
    ]
    overall_scores = {v: _comp_score(v) for v in simplicity_order}
    overall_scores["P0_Stage1_VolParity"] = _comp_score("P0_Stage1_VolParity")
    top_s2_score = max(overall_scores[v] for v in simplicity_order)
    winner_name = next(v for v in simplicity_order if overall_scores[v] >= top_s2_score - 0.005)
    winner_reason = (
        f"Composite(0.40*Sh3+0.35*Sh10+0.25*Calmar)={overall_scores[winner_name]:.4f} "
        f"(top_s2={top_s2_score:.4f}, P0_Stage1={overall_scores['P0_Stage1_VolParity']:.4f}, "
        f"simplicity tie-break=0.005); 1.5x Sh3={cost_stress_15[winner_name]['3bps']['excess_sharpe']:.3f}, "
        f"Sh10={cost_stress_15[winner_name]['10bps']['excess_sharpe']:.3f}, "
        f"DD={metrics_15[winner_name]['max_dd_pct']:.2f}%, Turn={metrics_15[winner_name]['ann_turnover']:.1f}x."
    )
    print(f"\n  ==> Stage 2 Winner: {winner_name}")
    print(f"      {winner_reason}")

    # Benchmarks on Golden 10+1
    ones_sig = pd.DataFrame(1.0, index=panel.index, columns=assets)
    w_static_15 = build_vol_parity_weights(ones_sig, bvol_df, TARGET_VOL, P0_SINGLE_CAP, 1.5, DEADBAND, assets=assets)
    w_6040 = build_monthly_60_40_weights(panel["Date"], raw_ret_df, assets=assets)
    benchmarks_metrics = {}
    for cid, w_full, cr in [("Benchmark_60_40", w_6040, BASE_COST), ("Static_VolParity_1.5x", w_static_15, BASE_COST)]:
        bt = run_multi_asset_backtest(oos_dates, oos_ex, oos_rf, w_full.loc[oos_mask].reset_index(drop=True), cost_rate=cr, assets=assets)
        m = compute_portfolio_metrics(bt, cost_rate_bps=cr * 10000.0)
        bts_15[cid] = bt
        metrics_15[cid] = m
        benchmarks_metrics[cid] = m

    # Legacy 9+1 comparison with SAME S3 signal & Stage 2 Winner architecture
    print("\n[5/7] Running legacy 9+1 pool comparison (S3 + Stage 2 Winner config)...")
    leg_full = pd.read_csv(ROOT / "data" / "multi_asset_panel_daily.csv")
    leg_panel = leg_full[leg_full["Date"] <= args.end_date].copy().reset_index(drop=True)
    del leg_full
    leg_ex, leg_rf, _ = compute_asset_excess_returns(leg_panel, assets=ASSETS)
    leg_s3, leg_bvol = _compute_s3_and_blended_vols(leg_panel, assets=ASSETS)
    leg_avol = compute_asymmetric_vols(leg_panel, assets=ASSETS)
    leg_cov, leg_corr = compute_timezone_corrected_covariance(leg_ex, leg_avol, assets=ASSETS)
    leg_mask = leg_panel["Date"] >= OOS_START_DATE
    leg_dates = leg_panel.loc[leg_mask, "Date"].reset_index(drop=True)

    # Note: legacy 9+1 has 3 classes (Equity, Bond, Commodity); run matching P0 and ERC/Hier/HRP
    leg_w15_p0 = build_vol_parity_weights(leg_s3, leg_bvol, TARGET_VOL, P0_SINGLE_CAP, 1.5, DEADBAND, assets=ASSETS)
    leg_w15_s2 = build_cov_risk_budget_weights(
        leg_s3, leg_cov, leg_corr, assets=ASSETS, scheme=best_rb_scheme,
        target_vol=TARGET_VOL, single_asset_cap=S2_SINGLE_CAP,
        gross_lev_cap=1.5, vol_boost_cap=VOL_BOOST_CAP, deadband=DEADBAND,
    )
    leg_comp = {}
    for lbl, lw in [("Legacy9p1_S3_VolParity_1.5x", leg_w15_p0), (f"Legacy9p1_S3_{best_rb_scheme}_1.5x", leg_w15_s2)]:
        lbt3 = run_multi_asset_backtest(
            leg_dates, leg_ex.loc[leg_mask].reset_index(drop=True),
            leg_rf.loc[leg_mask].reset_index(drop=True), lw.loc[leg_mask].reset_index(drop=True),
            cost_rate=BASE_COST, assets=ASSETS,
        )
        lbt10 = run_multi_asset_backtest(
            leg_dates, leg_ex.loc[leg_mask].reset_index(drop=True),
            leg_rf.loc[leg_mask].reset_index(drop=True), lw.loc[leg_mask].reset_index(drop=True),
            cost_rate=0.0010, assets=ASSETS,
        )
        lm3 = compute_portfolio_metrics(lbt3, cost_rate_bps=3.0)
        lm10 = compute_portfolio_metrics(lbt10, cost_rate_bps=10.0)
        leg_comp[lbl] = {"3bps": lm3, "10bps_ex_sharpe": lm10["excess_sharpe"]}
        print(
            f"  {lbl:36s} | Sh3={lm3['excess_sharpe']:.3f} Sh10={lm10['excess_sharpe']:.3f} | "
            f"CAGR={lm3['cagr_pct']:5.2f}% Vol={lm3['ann_vol_pct']:4.2f}% DD={lm3['max_dd_pct']:6.2f}% Cal={lm3['calmar']:.3f} | Turn={lm3['ann_turnover']:4.1f}x"
        )

    # Audits
    print("\n[6/7] Running ADMM vs cvxpy.CLARABEL Audit & Physical Truncation Audit (<= 2018-12-31)...")
    solver_audit = run_admm_vs_cvxpy_audit(cov_arr, raw_tgt_15, panel["Date"], assets=assets, kappa=2.0)
    print(f"      ADMM vs cvxpy PASSED! max_diff={solver_audit['max_diff']:.2e}")

    trunc_audit = run_physical_truncation_audit(
        panel, w_map_15, best_pre_l1_name=best_pre_l1_name, rb_scheme_map=rb_scheme_map, assets=assets
    )
    print(f"      Physical Truncation PASSED! max_diff_overall={trunc_audit['max_diff_overall']:.2e}")
    for v, d in trunc_audit["per_variant_max_diff"].items():
        print(f"        {v:22s}: max_diff={d:.2e}")

    print("\n[7/7] Exporting Stage 2 CSVs, JSON summary & diagnostic charts...")
    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(out_dir / "part2_stage2_dev_ablation.csv", index=False)
    pd.DataFrame(attr_15_map[winner_name]).to_csv(out_dir / "part2_stage2_dev_attribution_winner_1.5x.csv", index=False)
    pd.DataFrame(attr_15_map["P0_Stage1_VolParity"]).to_csv(out_dir / "part2_stage2_dev_attribution_p0_1.5x.csv", index=False)

    summary = {
        "window": f"{oos_dates.iloc[0]} -> {oos_dates.iloc[-1]}",
        "vault_locked": not args.unlock_vault,
        "end_date_cap": args.end_date,
        "frozen_signal": "S3_Cont_MultiH_EMA5",
        "assets": assets,
        "params": {
            "target_vol": TARGET_VOL,
            "p0_single_cap": P0_SINGLE_CAP,
            "s2_single_cap": S2_SINGLE_CAP,
            "vol_boost_cap": VOL_BOOST_CAP,
            "deadband": DEADBAND,
            "cov_overlap_days": 5,
            "cov_half_life": 180.0,
            "cov_shrink_delta": 0.25,
            "cov_min_eig": 0.05,
            "asym_vol_fast": 20,
            "asym_vol_slow": 120,
            "l1_lam": L1_LAM,
            "l1_kappas": [2.0, 5.0],
        },
        "timezone_corr_diagnostic": tz_diag,
        "rb_selection": {"best_pre_l1_name": best_pre_l1_name, "best_rb_scheme": best_rb_scheme, "scores": rb_scores},
        "winner": {"name": winner_name, "reason": winner_reason, "overall_scores": overall_scores},
        "ablation_table": ablation_rows,
        "cost_stress_1.0x": cost_stress_10,
        "cost_stress_1.5x": cost_stress_15,
        "benchmarks_golden10": benchmarks_metrics,
        "legacy_9plus1_comparison": leg_comp,
        "attribution_p0_1.5x": attr_15_map["P0_Stage1_VolParity"],
        "attribution_winner_1.5x": attr_15_map[winner_name],
        "class_risk_shares_1.5x": cls_risk_15_map,
        "solver_audit_admm_vs_cvxpy": solver_audit,
        "truncation_audit": trunc_audit,
        "runtime_sec": round(time.monotonic() - t0, 2),
    }
    with open(out_dir / "part2_stage2_dev_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    f1 = out_dir / "part2_stage2_fig1_ablation_and_vol_dev.png"
    f2 = out_dir / "part2_stage2_fig2_risk_balance_and_cost_dev.png"
    plot_stage2_ablation_overview(ladder_order, cost_stress_15, bts_15, metrics_15, winner_name, f1)
    plot_stage2_risk_balance_and_cost(attr_15_map["P0_Stage1_VolParity"], attr_15_map[winner_name], winner_name, f2)
    if ARTIFACT_DIR is not None:
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f1, ARTIFACT_DIR / f1.name)
        shutil.copy2(f2, ARTIFACT_DIR / f2.name)

    print(f"\nPart 2 Stage 2 completed cleanly in {time.monotonic() - t0:.1f}s!")


if __name__ == "__main__":
    main()

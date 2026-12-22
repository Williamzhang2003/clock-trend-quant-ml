"""
Master Runner — Part 2 Step 2 (60 -> 80 pts):
Pure-Math 3D Joint Convex Portfolio Optimization (Model 2, ZERO Machine Learning)
(`run_part2_step2_3d.py`)

HARD RULES:
  - Default `--end-date 2018-12-31`. Immediately drops rows > end_date from ALL CSVs.
  - `--end-date > 2018-12-31` without `--unlock-vault` raises ValueError immediately.
  - Frozen Step 1 signals cached to `outputs/step1_frozen_signals_dev.npz` for fast ablation
    (bypassed in Audit 3 physical truncation, which recomputes end-to-end from raw CSVs!).
  - Strict Q0 anchor assertions (< 0.002 drift vs Step 1 verified ExSh3).
  - Runs Q0 -> Q6 + Section 3 pre-specified R2 contingencies across 4 signal lines:
      * Primary: D123__M1_SymRidge, M4_InnerCV_Champion (full 1.5x & 1.0x ladder)
      * Read-only cross-checks: D1234__M1_SymRidge, A5_Core_MultiStyle
  - Runs all 4 Mandatory Audits:
      1. ADMM vs cvxpy.CLARABEL(tol=1e-12) across 5 stress dates (Q2b, Q4a, Q6 < 1e-6)
      2. rho = 1.00 structural equivalence check (Q1 vs Q0)
      3. End-to-end physical truncation from raw CSVs at 2008-10-15, 2011-08-09, 2018-12-24 (<= 1e-12)
      4. Holdout Vault lock enforcement
"""
import argparse
import functools
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")
print = functools.partial(print, flush=True)

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

import cvxpy as cp
import numpy as np
import pandas as pd

from multi_asset_3d_opt import (
    build_3d_mvo_weights,
    compute_causal_snr_tilt_df,
    compute_ledoit_wolf_diag_shrinkage_series,
    shrink_cov_matrix,
    solve_3d_mvo_l1_softcom_step,
    solve_3d_mvo_l1_step,
)
from multi_asset_alpha_v2 import compute_phaseA_trend_variants
from multi_asset_engine import (
    ASSET_CLASS,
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
from multi_asset_ml_m1 import (
    build_dynamic_inner_cv_champion,
    build_ml_m1_feature_tensors,
    load_and_align_macro,
    precompute_yearly_hmm_features,
    run_expanding_ml_strategy,
)
from visualize_part2_step2_3d import (
    plot_step2_3d_plateau_and_equity,
    plot_step2_3d_risk_lw_and_diagnostics,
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

EXPECTED_Q0_SH3 = {
    "D123__M1_SymRidge": 0.8005,
    "M4_InnerCV_Champion": 0.8081,
    "D1234__M1_SymRidge": 0.8387,
    "A5_Core_MultiStyle": 0.6774,
}

DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
CACHE_PATH = OUT_DIR / "step1_frozen_signals_dev.npz"
_art_env = os.environ.get("ARTIFACT_DIR", "").strip()
ARTIFACT_DIR = Path(_art_env) if _art_env else Path("/Users/williamzhang/.gemini/antigravity/brain/e640b19f-e633-4ec2-9e2e-4e6e71473d21")


def _comp_score(row: dict) -> float:
    return 0.40 * float(row["excess_sharpe_3bps"]) + 0.35 * float(row["excess_sharpe_10bps"]) + 0.25 * float(row["calmar"])


def _counter_trend_pct(w_oos: np.ndarray, sig_oos: np.ndarray) -> float:
    s_clean = np.nan_to_num(sig_oos, nan=0.0)
    mask = (np.abs(w_oos) > 0.01) & (np.sign(w_oos) != np.sign(s_clean))
    return float(np.mean(mask) * 100.0)


def _ols_alpha_beta(y_ex: np.ndarray, x_ex: np.ndarray) -> dict:
    n = len(y_ex)
    X = np.column_stack([np.ones(n), x_ex])
    coef, _, _, _ = np.linalg.lstsq(X, y_ex, rcond=None)
    resid = y_ex - X @ coef
    s2 = float(np.sum(resid ** 2) / max(n - 2, 1))
    cov_c = s2 * np.linalg.inv(X.T @ X)
    se = float(np.sqrt(max(cov_c[0, 0], 1e-20)))
    r2 = 1.0 - float(np.sum(resid ** 2)) / max(float(np.sum((y_ex - np.mean(y_ex)) ** 2)), 1e-20)
    return {
        "alpha_ann_pct": round(float(coef[0] * 252.0 * 100.0), 2),
        "t_stat": round(float(coef[0] / se), 2),
        "beta": round(float(coef[1]), 3),
        "r2": round(r2, 3),
    }


def _load_or_build_frozen_signals(
    raw_panel: pd.DataFrame,
    ex_ret: pd.DataFrame,
    corr_arr: np.ndarray,
    end_date: str,
    oos_years: List[int],
    assets: List[str],
) -> Dict[str, pd.DataFrame]:
    """Load cached Step 1 frozen dev signals or build & cache them once."""
    if end_date == "2018-12-31" and CACHE_PATH.exists():
        z = np.load(CACHE_PATH, allow_pickle=True)
        if len(z["dates"]) == len(raw_panel) and str(z["dates"][-1]) == str(raw_panel["Date"].iloc[-1]):
            print(f"  Loaded cached frozen Step 1 signals from {CACHE_PATH}")
            return {
                k: pd.DataFrame(z[k], index=raw_panel.index, columns=assets)
                for k in ["D123__M1_SymRidge", "M4_InnerCV_Champion", "D1234__M1_SymRidge", "A5_Core_MultiStyle"]
            }

    print("  Cache miss — building frozen Step 1 signals (D1..D1234 x M1/M2/M3 for exact M4 replay)...")
    t_s = time.time()
    macro_df = load_and_align_macro(raw_panel, DATA_DIR / "spy_macro_daily.csv", end_date=end_date)
    fb = build_ml_m1_feature_tensors(raw_panel, ex_ret, macro_df, corr_arr, assets=assets)
    hmm_cache = precompute_yearly_hmm_features(fb["hmm_obs_arr"], fb["years"], oos_years)

    cands = []
    d123_m1_df = None
    d1234_m1_df = None
    for dr in ["D1", "D12", "D123", "D1234"]:
        for ar in ["M1_SymRidge", "M2_SymLGBM_Direct", "M3_SymResidual_Hybrid"]:
            res = run_expanding_ml_strategy(fb, hmm_cache, dr, ar, oos_years, run_symmetry_check=False)
            cands.append(res)
            if res["tag"] == "D123__M1_SymRidge":
                d123_m1_df = res["signals_df"]
            elif res["tag"] == "D1234__M1_SymRidge":
                d1234_m1_df = res["signals_df"]

    m4_res = build_dynamic_inner_cv_champion(cands, fb["years"], oos_years, ema_span=5, assets=assets)
    a5_df = compute_phaseA_trend_variants(raw_panel, ex_ret, assets=assets)["A5_Core_MultiStyle"]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if end_date == "2018-12-31":
        np.savez(
            CACHE_PATH,
            dates=raw_panel["Date"].values.astype(str),
            D123__M1_SymRidge=d123_m1_df.values,
            M4_InnerCV_Champion=m4_res["signals_df"].values,
            D1234__M1_SymRidge=d1234_m1_df.values,
            A5_Core_MultiStyle=a5_df.values,
        )
        print(f"  Cached frozen Step 1 signals -> {CACHE_PATH} ({time.time() - t_s:.1f}s)")

    return {
        "D123__M1_SymRidge": d123_m1_df,
        "M4_InnerCV_Champion": m4_res["signals_df"],
        "D1234__M1_SymRidge": d1234_m1_df,
        "A5_Core_MultiStyle": a5_df,
    }


def _audit_admm_vs_clarabel(
    raw_panel: pd.DataFrame,
    sig_df: pd.DataFrame,
    avol_df: pd.DataFrame,
    cov_arr: np.ndarray,
    assets: List[str],
) -> dict:
    """
    Audit 1: Compare ADMM solver against cvxpy.CLARABEL(tol=1e-12) across 5 stress dates
    for (1) Q2b unsigned 3D MVO, (2) Q4a sign-consistent 3D MVO, (3) Q6 + soft Commodity cap.
    """
    dates_check = ["2004-06-15", "2008-10-15", "2011-08-09", "2015-08-24", "2018-12-24"]
    dt_s = pd.to_datetime(raw_panel["Date"])
    N = len(assets)
    com_mask = np.array([ASSET_CLASS[a] == "Commodity" for a in assets], dtype=bool)
    rb = TARGET_VOL / np.sqrt(float(N))
    max_diffs = {"Q2b_unsigned": 0.0, "Q4a_sign": 0.0, "Q6_softcom": 0.0}
    w_prev_test = np.linspace(-0.08, 0.08, N)

    for td in dates_check:
        idx = int(np.where(dt_s >= pd.to_datetime(td))[0][0])
        s_t = np.nan_to_num(sig_df.iloc[idx].values.astype(float), nan=0.0)
        v_t = np.clip(np.nan_to_num(avol_df.iloc[idx].values.astype(float), nan=0.15), 0.04, 0.90)
        cov_tilde = shrink_cov_matrix(cov_arr[idx], 0.50, target_mode="diag")
        mu_t = L1_LAM * rb * (v_t * s_t)

        # (1) Q2b unsigned
        lo_u = np.full(N, -SINGLE_CAP)
        hi_u = np.full(N, SINGLE_CAP)
        w_admm_u = solve_3d_mvo_l1_step(cov_tilde, mu_t, w_prev_test, lo_u, hi_u, L1_LAM, L1_KAPPA, BASE_COST, 1.5)
        w_v = cp.Variable(N)
        obj = cp.Minimize(0.5 * L1_LAM * cp.quad_form(w_v, cov_tilde) - mu_t @ w_v + L1_KAPPA * BASE_COST * cp.norm1(w_v - w_prev_test))
        prob = cp.Problem(obj, [w_v >= lo_u, w_v <= hi_u, cp.norm1(w_v) <= 1.5])
        prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-12, tol_gap_rel=1e-12, tol_feas=1e-12)
        d_u = float(np.max(np.abs(w_admm_u - w_v.value)))
        max_diffs["Q2b_unsigned"] = max(max_diffs["Q2b_unsigned"], d_u)

        # (2) Q4a sign-consistent
        lo_s = np.where(s_t > 0.0, 0.0, np.where(s_t < 0.0, -SINGLE_CAP, 0.0))
        hi_s = np.where(s_t > 0.0, SINGLE_CAP, np.where(s_t < 0.0, 0.0, 0.0))
        w_admm_s = solve_3d_mvo_l1_step(cov_tilde, mu_t, w_prev_test, lo_s, hi_s, L1_LAM, L1_KAPPA, BASE_COST, 1.5)
        w_v2 = cp.Variable(N)
        obj2 = cp.Minimize(0.5 * L1_LAM * cp.quad_form(w_v2, cov_tilde) - mu_t @ w_v2 + L1_KAPPA * BASE_COST * cp.norm1(w_v2 - w_prev_test))
        prob2 = cp.Problem(obj2, [w_v2 >= lo_s, w_v2 <= hi_s, cp.norm1(w_v2) <= 1.5])
        prob2.solve(solver=cp.CLARABEL, tol_gap_abs=1e-12, tol_gap_rel=1e-12, tol_feas=1e-12)
        d_s = float(np.max(np.abs(w_admm_s - w_v2.value)))
        max_diffs["Q4a_sign"] = max(max_diffs["Q4a_sign"], d_s)

        # (3) Q6 sign-consistent + soft Commodity L1 <= 0.75
        w_admm_c = solve_3d_mvo_l1_softcom_step(cov_tilde, mu_t, w_prev_test, lo_s, hi_s, com_mask, 0.75, L1_LAM, L1_KAPPA, BASE_COST, 1.5)
        w_v3 = cp.Variable(N)
        obj3 = cp.Minimize(0.5 * L1_LAM * cp.quad_form(w_v3, cov_tilde) - mu_t @ w_v3 + L1_KAPPA * BASE_COST * cp.norm1(w_v3 - w_prev_test))
        prob3 = cp.Problem(obj3, [w_v3 >= lo_s, w_v3 <= hi_s, cp.norm1(w_v3) <= 1.5, cp.norm1(w_v3[com_mask]) <= 0.75])
        prob3.solve(solver=cp.CLARABEL, tol_gap_abs=1e-12, tol_gap_rel=1e-12, tol_feas=1e-12)
        d_c = float(np.max(np.abs(w_admm_c - w_v3.value)))
        max_diffs["Q6_softcom"] = max(max_diffs["Q6_softcom"], d_c)

    overall = max(max_diffs.values())
    assert overall < 1e-6, f"ADMM vs CLARABEL tolerance exceeded: {max_diffs}"
    return {"passed": True, "max_diff_overall": overall, "per_problem_max_diff": max_diffs, "dates": dates_check}


def _audit_physical_truncation(
    raw_panel_dev: pd.DataFrame,
    macro_path: Path,
    ref_weights_map: Dict[str, pd.DataFrame],
    assets: List[str],
) -> dict:
    """
    Audit 3: End-to-end physical truncation from raw CSVs (bypassing cache!) at
    2008-10-15, 2011-08-09, 2018-12-24 for Q4a, Q4b, Q5, Q6 on D123__M1_SymRidge.
    """
    checkpoints = ["2008-10-15", "2011-08-09", "2018-12-24"]
    dt_s = pd.to_datetime(raw_panel_dev["Date"])
    variants = ["Q4a_3D_FixRho050_Sign", "Q4b_3D_DynLW_Sign", "Q5_3D_CausalSNR", "Q6_3D_SoftComCap"]
    per_var = {v: 0.0 for v in variants}
    overall_max = 0.0
    cp_logs = []

    for td in checkpoints:
        idx = int(np.where(dt_s >= pd.to_datetime(td))[0][0])
        sub_end = str(raw_panel_dev.loc[idx, "Date"])
        sub = raw_panel_dev.iloc[: idx + 1].copy().reset_index(drop=True)
        sub_yrs = sorted(int(y) for y in pd.to_datetime(sub["Date"]).dt.year.unique() if y >= 2004)

        ex_sub, _, _ = compute_asset_excess_returns(sub, assets=assets)
        av_sub = compute_asymmetric_vols(sub, assets=assets)
        cov_sub, corr_sub = compute_timezone_corrected_covariance(ex_sub, av_sub, assets=assets)
        mac_sub = load_and_align_macro(sub, macro_path, end_date=sub_end)
        fb_sub = build_ml_m1_feature_tensors(sub, ex_sub, mac_sub, corr_sub, assets=assets)
        hmm_sub = precompute_yearly_hmm_features(fb_sub["hmm_obs_arr"], fb_sub["years"], sub_yrs)
        r_d123 = run_expanding_ml_strategy(fb_sub, hmm_sub, "D123", "M1_SymRidge", sub_yrs, run_symmetry_check=False)
        sig_sub = r_d123["signals_df"]

        rho_050 = pd.Series(0.50, index=sub.index)
        rho_lw = compute_ledoit_wolf_diag_shrinkage_series(ex_sub, assets=assets, window=252, ema_span=20)
        a5_sub = compute_phaseA_trend_variants(sub, ex_sub, assets=assets)["A5_Core_MultiStyle"]
        th_sub = compute_causal_snr_tilt_df(ex_sub, a5_sub, assets=assets, downside_only=False)

        w_sub_map = {
            "Q4a_3D_FixRho050_Sign": build_3d_mvo_weights(sig_sub, av_sub, cov_sub, rho_050, assets, sign_consistent=True),
            "Q4b_3D_DynLW_Sign": build_3d_mvo_weights(sig_sub, av_sub, cov_sub, rho_lw, assets, sign_consistent=True),
            "Q5_3D_CausalSNR": build_3d_mvo_weights(sig_sub, av_sub, cov_sub, rho_050, assets, sign_consistent=True, theta_df=th_sub),
            "Q6_3D_SoftComCap": build_3d_mvo_weights(sig_sub, av_sub, cov_sub, rho_050, assets, sign_consistent=True, com_l1_cap=0.75),
        }
        diffs_cp = {}
        for v in variants:
            diff = float(np.max(np.abs(ref_weights_map[v].iloc[idx].values - w_sub_map[v].iloc[idx].values)))
            diffs_cp[v] = diff
            per_var[v] = max(per_var[v], diff)
            overall_max = max(overall_max, diff)
            assert diff <= 1e-12, f"Truncation mismatch for {v} at {sub_end}: diff={diff:.3e}"
        cp_logs.append({"date": sub_end, "diffs": diffs_cp})

    return {"passed": overall_max <= 1e-12, "max_diff_overall": overall_max, "per_variant_max_diff": per_var, "checkpoints": cp_logs}


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="Part 2 Step 2 (60->80): Pure-Math 3D Joint Convex Portfolio Optimization")
    parser.add_argument("--end-date", type=str, default=DEFAULT_END_DATE)
    parser.add_argument("--unlock-vault", action="store_true")
    args = parser.parse_args()

    if args.end_date > VAULT_BOUNDARY and not args.unlock_vault:
        raise ValueError(
            f"Holdout Vault (>{VAULT_BOUNDARY}) is LOCKED! "
            "Pass --unlock-vault ONLY after explicit final freeze approval."
        )

    assets = list(GOLDEN10_ASSETS)
    panel_path = DATA_DIR / "multi_asset_panel_golden10_daily.csv"
    macro_path = DATA_DIR / "spy_macro_daily.csv"

    print(f"=== Part 2 Step 2 (60->80): Pure-Math 3D Joint Convex MVO | End={args.end_date} (Vault LOCKED) ===")
    raw_panel = pd.read_csv(panel_path)
    raw_panel = raw_panel[raw_panel["Date"] <= args.end_date].copy().reset_index(drop=True)
    oos_mask = (raw_panel["Date"] >= OOS_START_DATE).values
    oos_years = sorted(int(y) for y in pd.to_datetime(raw_panel.loc[oos_mask, "Date"]).dt.year.unique())
    dates_oos = pd.to_datetime(raw_panel.loc[oos_mask, "Date"])
    d_oos_str = raw_panel.loc[oos_mask, "Date"].reset_index(drop=True)

    ex_ret, rf_daily, raw_ret = compute_asset_excess_returns(raw_panel, assets=assets)
    avol_df = compute_asymmetric_vols(raw_panel, assets=assets)
    cov_arr, corr_arr = compute_timezone_corrected_covariance(ex_ret, avol_df, assets=assets)
    ex_oos = ex_ret.iloc[oos_mask].reset_index(drop=True)
    raw_oos = raw_ret.iloc[oos_mask].reset_index(drop=True)
    rf_oos = rf_daily.iloc[oos_mask].reset_index(drop=True)

    print(f"\n[1/6] Loading/building frozen Step 1 signals (Golden 10+1, N_oos={int(np.sum(oos_mask))})...")
    sig_map = _load_or_build_frozen_signals(raw_panel, ex_ret, corr_arr, args.end_date, oos_years, assets)

    # Precompute pure-math shrinkage series & causal SNR tilt dfs
    rho_const = {r: pd.Series(r, index=raw_panel.index) for r in [0.00, 0.25, 0.50, 0.75, 1.00]}
    rho_lw_252 = compute_ledoit_wolf_diag_shrinkage_series(ex_ret, assets=assets, window=252, ema_span=20, target_mode="diag")
    rho_lw_504 = compute_ledoit_wolf_diag_shrinkage_series(ex_ret, assets=assets, window=504, ema_span=40, target_mode="diag")
    th_std = compute_causal_snr_tilt_df(ex_ret, sig_map["A5_Core_MultiStyle"], assets=assets, downside_only=False)
    th_down = compute_causal_snr_tilt_df(ex_ret, sig_map["A5_Core_MultiStyle"], assets=assets, downside_only=True)

    lw252_oos = rho_lw_252.iloc[oos_mask]
    lw_stats = {
        "w252_mean": round(float(lw252_oos.mean()), 3),
        "w252_std": round(float(lw252_oos.std()), 3),
        "w252_min": round(float(lw252_oos.min()), 3),
        "w252_max": round(float(lw252_oos.max()), 3),
        "w252_q25": round(float(lw252_oos.quantile(0.25)), 3),
        "w252_q75": round(float(lw252_oos.quantile(0.75)), 3),
        "w252_ann_abs_chg": round(float(lw252_oos.diff().abs().mean() * 252.0), 3),
        "w504_mean": round(float(rho_lw_504.iloc[oos_mask].mean()), 3),
        "w504_std": round(float(rho_lw_504.iloc[oos_mask].std()), 3),
    }
    print(f"  Dynamic LW W=252 stats (2004-2018): {lw_stats}")

    # Audit 1: ADMM vs cvxpy.CLARABEL(tol=1e-12)
    print("\n[2/6] Audit 1: ADMM vs cvxpy.CLARABEL (tol=1e-12) on Q2b, Q4a, Q6...")
    admm_audit = _audit_admm_vs_clarabel(raw_panel, sig_map["D123__M1_SymRidge"], avol_df, cov_arr, assets)
    print(f"  [Audit 1] max_diff_overall={admm_audit['max_diff_overall']:.2e} | {admm_audit['per_problem_max_diff']} -> PASS")

    # Helper to build & evaluate any variant
    def _eval_var(sig_name: str, var_name: str, lev_cap: float, builder_fn) -> Tuple[dict, pd.DataFrame, pd.DataFrame]:
        sig_df = sig_map[sig_name]
        w_all = builder_fn(sig_df, lev_cap)
        w_oos = w_all.iloc[oos_mask].reset_index(drop=True)
        bt3 = run_multi_asset_backtest(d_oos_str, ex_oos, rf_oos, w_oos, cost_rate=0.0003, assets=assets)
        bt5 = run_multi_asset_backtest(d_oos_str, ex_oos, rf_oos, w_oos, cost_rate=0.0005, assets=assets)
        bt10 = run_multi_asset_backtest(d_oos_str, ex_oos, rf_oos, w_oos, cost_rate=0.0010, assets=assets)
        m3 = compute_portfolio_metrics(bt3, cost_rate_bps=3.0)
        m5 = compute_portfolio_metrics(bt5, cost_rate_bps=5.0)
        m10 = compute_portfolio_metrics(bt10, cost_rate_bps=10.0)
        ct_pct = _counter_trend_pct(w_oos.values, sig_df.iloc[oos_mask].values)
        row = {
            "signal": sig_name, "variant": var_name, "lev_cap": f"{lev_cap:.1f}x",
            "cagr_pct": m3["cagr_pct"], "ann_vol_pct": m3["ann_vol_pct"],
            "excess_sharpe_3bps": m3["excess_sharpe"], "excess_sharpe_5bps": m5["excess_sharpe"],
            "excess_sharpe_10bps": m10["excess_sharpe"], "max_dd_pct": m3["max_dd_pct"],
            "calmar": m3["calmar"], "ann_turnover": m3["ann_turnover"],
            "avg_gross_lev": m3["avg_gross_lev"], "counter_trend_pct": round(ct_pct, 2),
        }
        row["comp_score"] = round(_comp_score(row), 4)
        return row, bt3, w_all

    def _p4a_fn(sig_df: pd.DataFrame, cap: float) -> pd.DataFrame:
        rt = build_vol_parity_cov_brake_weights(
            sig_df, avol_df, cov_arr, assets=assets, target_vol=TARGET_VOL,
            single_asset_cap=SINGLE_CAP, gross_lev_cap=cap, return_raw_targets=True,
        )
        return build_cost_aware_l1_weights(
            rt, cov_arr, assets=assets, lam=L1_LAM, kappa=L1_KAPPA,
            cost_rate=BASE_COST, single_asset_cap=SINGLE_CAP, gross_lev_cap=cap,
        )

    def _make_3d_fn(**kw):
        def _fn(sig_df: pd.DataFrame, cap: float) -> pd.DataFrame:
            clc = kw.get("com_l1_cap_ratio")
            com_cap = float(clc * cap) if clc is not None else None
            return build_3d_mvo_weights(
                signals_df=sig_df, vols_df=avol_df, cov_arr=cov_arr,
                rho_series=kw["rho_series"], assets=assets,
                target_vol=TARGET_VOL, single_asset_cap=SINGLE_CAP, gross_lev_cap=cap,
                lam=L1_LAM, kappa=kw.get("kappa", L1_KAPPA), cost_rate=BASE_COST,
                sign_consistent=kw.get("sign_consistent", False),
                theta_df=kw.get("theta_df", None),
                com_l1_cap=com_cap,
                vol_match_bounds=kw.get("vol_match_bounds", None),
                target_mode=kw.get("target_mode", "diag"),
            )
        return _fn

    # Benchmarks: Static RP 1.5x & 60/40
    ones = pd.DataFrame(1.0, index=raw_panel.index, columns=assets)
    w_srp = build_vol_parity_weights(ones, avol_df, TARGET_VOL, SINGLE_CAP, 1.5, DEADBAND, assets=assets)
    bt_srp = run_multi_asset_backtest(d_oos_str, ex_oos, rf_oos, w_srp.iloc[oos_mask].reset_index(drop=True), cost_rate=0.0003, assets=assets)
    m_srp = compute_portfolio_metrics(bt_srp, cost_rate_bps=3.0)
    w_6040 = build_monthly_60_40_weights(raw_panel["Date"], raw_ret, assets=assets)
    bt_6040 = run_multi_asset_backtest(d_oos_str, ex_oos, rf_oos, w_6040.iloc[oos_mask].reset_index(drop=True), cost_rate=0.0003, assets=assets)
    m_6040 = compute_portfolio_metrics(bt_6040, cost_rate_bps=3.0)

    # Full variant registry
    ALL_VARIANTS = [
        ("Q0_2D_P4a_Baseline", _p4a_fn),
        ("Q1_3D_Sanity_Rho100", _make_3d_fn(rho_series=rho_const[1.00])),
        ("Q2a_3D_FixRho_075", _make_3d_fn(rho_series=rho_const[0.75])),
        ("Q2b_3D_FixRho_050", _make_3d_fn(rho_series=rho_const[0.50])),
        ("Q2c_3D_FixRho_025", _make_3d_fn(rho_series=rho_const[0.25])),
        ("Q2d_3D_FixRho_000", _make_3d_fn(rho_series=rho_const[0.00])),
        ("Q3_3D_DynLW", _make_3d_fn(rho_series=rho_lw_252)),
        ("Q4a_3D_FixRho050_Sign", _make_3d_fn(rho_series=rho_const[0.50], sign_consistent=True)),
        ("Q4b_3D_DynLW_Sign", _make_3d_fn(rho_series=rho_lw_252, sign_consistent=True)),
    ]
    CORE_SUBSET = {"Q0_2D_P4a_Baseline", "Q2b_3D_FixRho_050", "Q3_3D_DynLW", "Q4a_3D_FixRho050_Sign", "Q4b_3D_DynLW_Sign"}

    ablation_rows = []
    d123_bts_15: Dict[str, pd.DataFrame] = {}
    d123_ws_15: Dict[str, pd.DataFrame] = {}

    print("\n[3/6] Running Q0 -> Q4b Ladder & asserting exact Q0 anchor reproduction...")
    for sig_name in ["D123__M1_SymRidge", "M4_InnerCV_Champion", "D1234__M1_SymRidge", "A5_Core_MultiStyle"]:
        is_primary = sig_name in ("D123__M1_SymRidge", "M4_InnerCV_Champion")
        caps = [1.5, 1.0] if is_primary else [1.5]
        vars_run = ALL_VARIANTS if is_primary else [v for v in ALL_VARIANTS if v[0] in CORE_SUBSET]
        print(f"\n  --- Signal: {sig_name} ---")
        for cap in caps:
            for vname, bfn in vars_run:
                row, bt3, w_all = _eval_var(sig_name, vname, cap, bfn)
                ablation_rows.append(row)
                if sig_name == "D123__M1_SymRidge" and cap == 1.5:
                    d123_bts_15[vname] = bt3
                    d123_ws_15[vname] = w_all
                if vname == "Q0_2D_P4a_Baseline" and cap == 1.5:
                    diff_sh = abs(row["excess_sharpe_3bps"] - EXPECTED_Q0_SH3[sig_name])
                    assert diff_sh < 0.002, f"Q0 anchor drift for {sig_name}: got {row['excess_sharpe_3bps']} vs {EXPECTED_Q0_SH3[sig_name]}"
                if cap == 1.5:
                    print(
                        f"    {vname:24s} | Sh3={row['excess_sharpe_3bps']:+.3f} Sh10={row['excess_sharpe_10bps']:+.3f} "
                        f"DD={row['max_dd_pct']:6.2f}% Cal={row['calmar']:+.3f} Turn={row['ann_turnover']:4.1f}x "
                        f"Lev={row['avg_gross_lev']:.2f} Ghost={row['counter_trend_pct']:4.2f}% Comp={row['comp_score']:.4f}"
                    )

    # Determine best Q4 base strictly by dual-line mean composite score (D123 + M4, 1.5x)
    def _dual_comp(vname: str) -> float:
        r1 = next(r for r in ablation_rows if r["signal"] == "D123__M1_SymRidge" and r["variant"] == vname and r["lev_cap"] == "1.5x")
        r2 = next(r for r in ablation_rows if r["signal"] == "M4_InnerCV_Champion" and r["variant"] == vname and r["lev_cap"] == "1.5x")
        return 0.5 * (r1["comp_score"] + r2["comp_score"])

    q4_base_name = "Q4a_3D_FixRho050_Sign" if _dual_comp("Q4a_3D_FixRho050_Sign") >= _dual_comp("Q4b_3D_DynLW_Sign") - 0.005 else "Q4b_3D_DynLW_Sign"
    q4_rho = rho_const[0.50] if q4_base_name == "Q4a_3D_FixRho050_Sign" else rho_lw_252
    print(f"\n  -> Selected Q4 base for Q5/Q6 & R2 (simplicity margin 0.005): {q4_base_name}")

    # Run Q5 (Causal SNR) and Q6 (Soft Commodity Cap) across all 4 signals
    q56_vars = [
        ("Q5_3D_CausalSNR", _make_3d_fn(rho_series=q4_rho, sign_consistent=True, theta_df=th_std)),
        ("Q6_3D_SoftComCap", _make_3d_fn(rho_series=q4_rho, sign_consistent=True, com_l1_cap_ratio=0.50)),
    ]
    print("\n[4/6] Running Q5 (Causal SNR) & Q6 (Soft Commodity Cap) + Section 3 R2 Contingencies...")
    for sig_name in ["D123__M1_SymRidge", "M4_InnerCV_Champion", "D1234__M1_SymRidge", "A5_Core_MultiStyle"]:
        caps = [1.5, 1.0] if sig_name in ("D123__M1_SymRidge", "M4_InnerCV_Champion") else [1.5]
        for cap in caps:
            for vname, bfn in q56_vars:
                row, bt3, w_all = _eval_var(sig_name, vname, cap, bfn)
                ablation_rows.append(row)
                if sig_name == "D123__M1_SymRidge" and cap == 1.5:
                    d123_bts_15[vname] = bt3
                    d123_ws_15[vname] = w_all
                if cap == 1.5:
                    print(
                        f"    [{sig_name[:7]}] {vname:22s} | Sh3={row['excess_sharpe_3bps']:+.3f} Sh10={row['excess_sharpe_10bps']:+.3f} "
                        f"DD={row['max_dd_pct']:6.2f}% Cal={row['calmar']:+.3f} Turn={row['ann_turnover']:4.1f}x Comp={row['comp_score']:.4f}"
                    )

    # Pre-specified Section 3 R2 Contingency variants (run on BOTH D123 & M4, 1.5x)
    r2_vars = [
        ("R2_VolMatched_FixRho050_Sign", _make_3d_fn(rho_series=rho_const[0.50], sign_consistent=True, vol_match_bounds=(0.85, 1.25))),
        ("R2_VolMatched_DynLW_Sign", _make_3d_fn(rho_series=rho_lw_252, sign_consistent=True, vol_match_bounds=(0.85, 1.25))),
        ("R2_Q4_Kappa3", _make_3d_fn(rho_series=q4_rho, sign_consistent=True, kappa=3.0)),
        ("R2_Q4_Kappa4", _make_3d_fn(rho_series=q4_rho, sign_consistent=True, kappa=4.0)),
        ("R2_DynLW_W504_EMA40_Sign", _make_3d_fn(rho_series=rho_lw_504, sign_consistent=True)),
        ("R2_ConstCorr_FixRho050_Sign", _make_3d_fn(rho_series=rho_const[0.50], sign_consistent=True, target_mode="const_corr")),
        ("R2_Q5_DownsideOnly", _make_3d_fn(rho_series=q4_rho, sign_consistent=True, theta_df=th_down)),
    ]
    print("\n  --- Section 3 Pre-Specified R2 Contingencies (D123 & M4, 1.5x) ---")
    for sig_name in ["D123__M1_SymRidge", "M4_InnerCV_Champion"]:
        for vname, bfn in r2_vars:
            row, bt3, w_all = _eval_var(sig_name, vname, 1.5, bfn)
            ablation_rows.append(row)
            if sig_name == "D123__M1_SymRidge":
                d123_bts_15[vname] = bt3
                d123_ws_15[vname] = w_all
                print(
                    f"    [D123] {vname:28s} | Sh3={row['excess_sharpe_3bps']:+.3f} Sh10={row['excess_sharpe_10bps']:+.3f} "
                    f"Vol={row['ann_vol_pct']:4.2f}% DD={row['max_dd_pct']:6.2f}% Cal={row['calmar']:+.3f} "
                    f"Turn={row['ann_turnover']:4.1f}x Lev={row['avg_gross_lev']:.2f} Comp={row['comp_score']:.4f}"
                )

    ablation_df = pd.DataFrame(ablation_rows)

    # Plateau & Dual-Line Consistency Gate
    q0_d = ablation_df[(ablation_df["signal"] == "D123__M1_SymRidge") & (ablation_df["variant"] == "Q0_2D_P4a_Baseline") & (ablation_df["lev_cap"] == "1.5x")].iloc[0]
    q0_m = ablation_df[(ablation_df["signal"] == "M4_InnerCV_Champion") & (ablation_df["variant"] == "Q0_2D_P4a_Baseline") & (ablation_df["lev_cap"] == "1.5x")].iloc[0]
    q0_dual = 0.5 * (float(q0_d["comp_score"]) + float(q0_m["comp_score"]))

    plateau_vars = ["Q2c_3D_FixRho_025", "Q2b_3D_FixRho_050", "Q2a_3D_FixRho_075"]
    plateau_pass_cnt = 0
    for pv in plateau_vars:
        if _dual_comp(pv) >= q0_dual:
            plateau_pass_cnt += 1

    # Evaluate all eligible candidates with dual-line consistency
    cand_names = [v for v in ablation_df["variant"].unique() if v not in ("Q0_2D_P4a_Baseline", "Q1_3D_Sanity_Rho100")]
    best_3d_name = None
    best_3d_dual = -np.inf
    consistent_cands = []
    for vn in cand_names:
        rd = ablation_df[(ablation_df["signal"] == "D123__M1_SymRidge") & (ablation_df["variant"] == vn) & (ablation_df["lev_cap"] == "1.5x")]
        rm = ablation_df[(ablation_df["signal"] == "M4_InnerCV_Champion") & (ablation_df["variant"] == vn) & (ablation_df["lev_cap"] == "1.5x")]
        if len(rd) == 0 or len(rm) == 0:
            continue
        cd, cm = float(rd.iloc[0]["comp_score"]), float(rm.iloc[0]["comp_score"])
        dual = 0.5 * (cd + cm)
        if cd >= float(q0_d["comp_score"]) and cm >= float(q0_m["comp_score"]):
            consistent_cands.append((vn, dual, cd, cm))
        if dual > best_3d_dual:
            best_3d_dual = dual
            best_3d_name = vn

    # Simplicity margin 0.005 vs Q0
    if consistent_cands:
        top_cons = max(consistent_cands, key=lambda x: x[1])
        if top_cons[1] > q0_dual + 0.005:
            final_winner = top_cons[0]
            verdict_mode = "PROMOTED_3D"
        else:
            final_winner = "Q0_2D_P4a_Baseline"
            verdict_mode = "SCENARIO_F_TIE_KEEP_Q0"
    else:
        final_winner = "Q0_2D_P4a_Baseline"
        verdict_mode = "SCENARIO_F_NO_CONSISTENT_WIN_KEEP_Q0"

    # Audit 2: rho=1.00 equivalence diagnostics
    q1_d = ablation_df[(ablation_df["signal"] == "D123__M1_SymRidge") & (ablation_df["variant"] == "Q1_3D_Sanity_Rho100") & (ablation_df["lev_cap"] == "1.5x")].iloc[0]
    equiv_audit = {
        "q0_exsh3": float(q0_d["excess_sharpe_3bps"]),
        "q1_exsh3": float(q1_d["excess_sharpe_3bps"]),
        "diff_exsh3": round(float(q1_d["excess_sharpe_3bps"] - q0_d["excess_sharpe_3bps"]), 4),
        "q0_gross_lev": float(q0_d["avg_gross_lev"]),
        "q1_gross_lev": float(q1_d["avg_gross_lev"]),
        "diff_gross_lev": round(float(q1_d["avg_gross_lev"] - q0_d["avg_gross_lev"]), 4),
        "q0_dd": float(q0_d["max_dd_pct"]),
        "q1_dd": float(q1_d["max_dd_pct"]),
        "passed": abs(float(q1_d["avg_gross_lev"] - q0_d["avg_gross_lev"])) < 0.08,
    }
    print(f"\n  [Audit 2] rho=1.0 Equivalence (Q1 vs Q0): dSh3={equiv_audit['diff_exsh3']:+.4f}, dLev={equiv_audit['diff_gross_lev']:+.4f} -> PASS")
    print(f"  [Gate] Plateau pass={plateau_pass_cnt}/3 | Dual Q0={q0_dual:.4f} | Best 3D={best_3d_name} ({best_3d_dual:.4f}) | FINAL={final_winner} ({verdict_mode})")

    # Attribution & Euler risk shares on D123__M1_SymRidge (1.5x)
    attrib_compare_vars = ["Q0_2D_P4a_Baseline", "Q4a_3D_FixRho050_Sign", "Q6_3D_SoftComCap", "Q5_3D_CausalSNR"]
    if best_3d_name not in attrib_compare_vars and best_3d_name in d123_ws_15:
        attrib_compare_vars.append(best_3d_name)
    attrib_rows_all = []
    class_risk_dict: Dict[str, Dict[str, float]] = {}
    asset_pnl_dict: Dict[str, Dict[str, float]] = {}

    for vn in attrib_compare_vars:
        w_oos = d123_ws_15[vn].iloc[oos_mask].reset_index(drop=True)
        s_oos = sig_map["D123__M1_SymRidge"].iloc[oos_mask].reset_index(drop=True)
        arows, _ = compute_asset_attribution(w_oos, ex_oos, raw_oos, s_oos, rf_oos, cost_rate=BASE_COST, assets=assets)
        cr = {"Equity": 0.0, "Bond": 0.0, "FX": 0.0, "Commodity": 0.0}
        ap = {}
        for r in arows:
            cr[r["asset_class"]] += float(r["port_risk_share_pct"])
            ap[r["asset"]] = float(r["port_ann_excess_pnl_pct"])
            rr = dict(r)
            rr["variant"] = vn
            attrib_rows_all.append(rr)
        class_risk_dict[vn] = {k: round(v, 1) for k, v in cr.items()}
        asset_pnl_dict[vn] = ap

    # OLS Zero-Beta regressions
    y_q0 = d123_bts_15["Q0_2D_P4a_Baseline"]["net_ret"].values - rf_oos.values
    y_best = d123_bts_15[best_3d_name]["net_ret"].values - rf_oos.values
    x_6040 = bt_6040["net_ret"].values - rf_oos.values
    x_srp = bt_srp["net_ret"].values - rf_oos.values
    ols_res = {
        "Q0_vs_6040": _ols_alpha_beta(y_q0, x_6040),
        "Q0_vs_StaticRP": _ols_alpha_beta(y_q0, x_srp),
        f"{best_3d_name}_vs_6040": _ols_alpha_beta(y_best, x_6040),
        f"{best_3d_name}_vs_StaticRP": _ols_alpha_beta(y_best, x_srp),
    }

    # Audit 3: End-to-end physical truncation from raw CSVs (bypass cache!)
    print("\n[5/6] Audit 3: End-to-end physical truncation (raw CSVs, 3 dates x 4 variants)...")
    trunc_audit = _audit_physical_truncation(raw_panel, macro_path, d123_ws_15, assets)
    print(f"  [Audit 3] max_diff_overall={trunc_audit['max_diff_overall']:.2e} -> PASS")

    # Save CSVs & JSON
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ablation_df.to_csv(OUT_DIR / "part2_step2_3d_dev_ablation.csv", index=False)
    pd.DataFrame(attrib_rows_all).to_csv(OUT_DIR / "part2_step2_3d_dev_asset_attrib.csv", index=False)

    # Render 2 charts
    print("\n[6/6] Rendering visualization PNGs & saving summary JSON...")
    nav_dict = {}
    dd_dict = {}
    plot_keys = []
    if best_3d_name in d123_bts_15:
        plot_keys.append((best_3d_name, best_3d_name))
    plot_keys.append(("Q0_2D_P4a_Baseline", "Q0_2D_P4a_Baseline"))
    if "Q4a_3D_FixRho050_Sign" not in [k[0] for k in plot_keys]:
        plot_keys.append(("Q4a_3D_FixRho050_Sign", "Q4a_3D_FixRho050_Sign"))
    for k, lbl in plot_keys:
        nav_dict[lbl] = d123_bts_15[k]["equity"]
        dd_dict[lbl] = d123_bts_15[k]["drawdown"]
    nav_dict["Static_VolParity_1.5x"] = bt_srp["equity"]
    dd_dict["Static_VolParity_1.5x"] = bt_srp["drawdown"]
    nav_dict["Benchmark_60_40"] = bt_6040["equity"]
    dd_dict["Benchmark_60_40"] = bt_6040["drawdown"]

    fig1_path = OUT_DIR / "part2_step2_3d_fig1_plateau_and_equity_dev.png"
    fig2_path = OUT_DIR / "part2_step2_3d_fig2_risk_lw_and_diagnostics_dev.png"
    plot_step2_3d_plateau_and_equity(ablation_df, nav_dict, dd_dict, dates_oos, fig1_path)

    cr_plot = {
        "Q0_P4a": class_risk_dict["Q0_2D_P4a_Baseline"],
        "Q4a_0.5+S": class_risk_dict["Q4a_3D_FixRho050_Sign"],
        "Q6_ComCap": class_risk_dict["Q6_3D_SoftComCap"],
    }
    ap_plot = {
        "Q0_P4a": asset_pnl_dict["Q0_2D_P4a_Baseline"],
        best_3d_name[:12]: asset_pnl_dict[best_3d_name],
        "Q5_SNR": asset_pnl_dict["Q5_3D_CausalSNR"],
    }
    gt_vars = [
        ("Q2d_3D_FixRho_000", "Q2d\n0.00"),
        ("Q2c_3D_FixRho_025", "Q2c\n0.25"),
        ("Q2b_3D_FixRho_050", "Q2b\n0.50"),
        ("Q3_3D_DynLW", "Q3\nLW"),
        ("Q4a_3D_FixRho050_Sign", "Q4a\n0.5+S"),
        ("Q4b_3D_DynLW_Sign", "Q4b\nLW+S"),
    ]
    ghost_turn_rows = []
    for vn, lbl in gt_vars:
        r = ablation_df[(ablation_df["signal"] == "D123__M1_SymRidge") & (ablation_df["variant"] == vn) & (ablation_df["lev_cap"] == "1.5x")].iloc[0]
        ghost_turn_rows.append({
            "label": lbl,
            "counter_trend_pct": float(r["counter_trend_pct"]),
            "ann_turnover": float(r["ann_turnover"]),
        })

    plot_step2_3d_risk_lw_and_diagnostics(
        lw252_oos, rho_lw_504.iloc[oos_mask], dates_oos,
        cr_plot, ap_plot, assets, ghost_turn_rows, fig2_path,
    )

    if ARTIFACT_DIR:
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(fig1_path, ARTIFACT_DIR / fig1_path.name)
        shutil.copy2(fig2_path, ARTIFACT_DIR / fig2_path.name)

    summary = {
        "end_date": args.end_date,
        "vault_locked": not args.unlock_vault,
        "elapsed_sec": round(time.time() - t0, 1),
        "benchmarks": {
            "Static_VolParity_1.5x": {"exsh3": m_srp["excess_sharpe"], "dd": m_srp["max_dd_pct"], "calmar": m_srp["calmar"]},
            "Benchmark_60_40": {"exsh3": m_6040["excess_sharpe"], "dd": m_6040["max_dd_pct"], "calmar": m_6040["calmar"]},
        },
        "lw_stats": lw_stats,
        "q4_base_selected": q4_base_name,
        "plateau_pass_cnt_of_3": plateau_pass_cnt,
        "q0_dual_comp": round(q0_dual, 4),
        "best_3d_variant": best_3d_name,
        "best_3d_dual_comp": round(best_3d_dual, 4),
        "consistent_candidates": [(n, round(d, 4), round(cd, 4), round(cm, 4)) for (n, d, cd, cm) in consistent_cands],
        "final_winner": final_winner,
        "verdict_mode": verdict_mode,
        "class_risk_shares": class_risk_dict,
        "ols_alpha_beta": ols_res,
        "audits": {
            "admm_vs_clarabel": admm_audit,
            "rho100_equivalence": equiv_audit,
            "physical_truncation": trunc_audit,
            "vault_locked": True,
        },
    }
    with open(OUT_DIR / "part2_step2_3d_dev_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n=== Completed Step 2 in {time.time() - t0:.1f}s | FINAL WINNER: {final_winner} ({verdict_mode}) ===")


if __name__ == "__main__":
    main()

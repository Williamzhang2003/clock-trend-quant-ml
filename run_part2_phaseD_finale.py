"""
Part 2 Phase D Finale Runner (`run_part2_phaseD_finale.py`):
ONE-SHOT Holdout Vault Unlock (`2019-01-02 -> 2026-05-18`) & Full `2004-2026` Archive.

LOCKED PRE-UNLOCK BALLOT (NO C5, ZERO post-unlock retuning!):
  - C1_Champ_D123_Q2a   : D123__M1_SymRidge + Q2a_3D_FixRho_075 (1.5x primary; 1.0x control)
  - C2_DynM4_Q2a        : M4_InnerCV_Champion + Q2a_3D_FixRho_075 (1.5x read-only)
  - C3_2D_D123_Q0       : D123__M1_SymRidge + Q0_2D_P4a_Baseline (1.5x read-only)
  - C4_Formula_A5_Q0    : A5_Core_MultiStyle + Q0_2D_P4a_Baseline (1.5x read-only)
  - Passive Benchmarks  : Benchmark_60_40, Static_VolParity_1.5x, SPY_Buy_Hold

Outputs all 5 Institutional Audit Tables across Dev / Holdout / Full + Holdout Truncation Audit.
"""
import argparse
import functools
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")
print = functools.partial(print, flush=True)

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

import numpy as np
import pandas as pd

from multi_asset_3d_opt import build_3d_mvo_weights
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
from visualize_part2_phaseD import (
    plot_phaseD_crisis_smile_and_fof,
    plot_phaseD_equity_and_holdout,
)

VAULT_BOUNDARY = "2018-12-31"
OOS_START_DATE = "2004-01-01"
HOLDOUT_START_DATE = "2019-01-01"

TARGET_VOL = 0.10
SINGLE_CAP = 0.35
DEADBAND = 0.02
L1_LAM = 2.0
L1_KAPPA = 2.0
BASE_COST = 0.0003

EXPECTED_DEV_SH3 = {
    "C1_Champ_D123_Q2a": 0.8175,
    "C2_DynM4_Q2a": 0.8236,
    "C3_2D_D123_Q0": 0.8005,
    "C4_Formula_A5_Q0": 0.6774,
}

EPISODES = [
    ("2008_GFC", "08 GFC", "2008-01-01", "2009-03-09"),
    ("2011_Euro", "11 Euro", "2011-05-01", "2011-10-03"),
    ("2014_16_Comm", "14-16\nComm", "2014-07-01", "2016-02-11"),
    ("2018_Hike", "18 Hike", "2018-01-26", "2018-12-24"),
    ("2020_CovidCrash", "20 Covid\nCrash", "2020-02-19", "2020-03-23"),
    ("2020_Year", "2020\nFull", "2020-01-02", "2020-12-31"),
    ("2022_InflBear", "22 Infl\nBear", "2022-01-03", "2022-10-12"),
    ("2022_Year", "2022\nFull", "2022-01-03", "2022-12-30"),
    ("2023_26_NewCycle", "23-26\nNewCyc", "2023-01-03", "2026-05-18"),
]

DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
CACHE_PATH = OUT_DIR / "phaseD_unlocked_signals_2004_2026.npz"
_art_env = os.environ.get("ARTIFACT_DIR", "").strip()
ARTIFACT_DIR = Path(_art_env) if _art_env else Path("/Users/williamzhang/.gemini/antigravity/brain/e640b19f-e633-4ec2-9e2e-4e6e71473d21")


def _max_underwater_days(equity: np.ndarray) -> int:
    peak = np.maximum.accumulate(equity)
    uw = equity < peak
    max_streak = 0
    curr = 0
    for flag in uw:
        if flag:
            curr += 1
            if curr > max_streak:
                max_streak = curr
        else:
            curr = 0
    return int(max_streak)


def _compute_period_metrics(bt: pd.DataFrame, mask: np.ndarray, cost_bps: float = 3.0) -> dict:
    sub = bt.iloc[mask].copy().reset_index(drop=True)
    # Rebase equity to 1.0 cleanly for period MaxDD / CAGR
    eq = np.cumprod(1.0 + sub["net_ret"].values)
    sub["equity"] = eq
    sub["drawdown"] = eq / np.maximum.accumulate(eq) - 1.0
    m = compute_portfolio_metrics(sub, cost_rate_bps=cost_bps)
    m["max_underwater_days"] = _max_underwater_days(eq)
    m["cum_ret_pct"] = round(float((eq[-1] - 1.0) * 100.0), 2)
    return m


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


def _episode_cum_ret_pct(bt: pd.DataFrame, start_s: str, end_s: str) -> float:
    d = bt["Date"].values
    mk = (d >= start_s) & (d <= end_s)
    if np.sum(mk) == 0:
        return 0.0
    r = bt["net_ret"].values[mk]
    return round(float((np.prod(1.0 + r) - 1.0) * 100.0), 2)


def _long_short_attribution(
    w_all: pd.DataFrame,
    ex_ret: pd.DataFrame,
    mask: np.ndarray,
    cost_rate: float = 0.0003,
) -> dict:
    w_sub = w_all.iloc[mask].reset_index(drop=True)
    ex_sub = ex_ret.iloc[mask].reset_index(drop=True)
    held = w_sub.shift(1).fillna(0.0)
    w_l, h_l = w_sub.clip(lower=0.0), held.clip(lower=0.0)
    w_s, h_s = w_sub.clip(upper=0.0), held.clip(upper=0.0)

    dw_l = (w_l - h_l).abs()
    dw_s = (w_s - h_s).abs()
    r_l = (h_l * ex_sub).sum(axis=1) - dw_l.sum(axis=1) * cost_rate
    r_s = (h_s * ex_sub).sum(axis=1) - dw_s.sum(axis=1) * cost_rate
    yrs = len(w_sub) / 252.0

    return {
        "Long_ann_pct": round(float(r_l.sum() / yrs * 100.0), 2),
        "Short_ann_pct": round(float(r_s.sum() / yrs * 100.0), 2),
        "Long_cum_pct": round(float((np.prod(1.0 + r_l.values) - 1.0) * 100.0), 2),
        "Short_cum_pct": round(float((np.prod(1.0 + r_s.values) - 1.0) * 100.0), 2),
        "Long_avg_exp": round(float(h_l.sum(axis=1).mean()), 3),
        "Short_avg_exp": round(float(h_s.abs().sum(axis=1).mean()), 3),
    }


def _make_bt_from_ret(dates: pd.Series, net_ret: np.ndarray, rf_daily: np.ndarray) -> pd.DataFrame:
    eq = np.cumprod(1.0 + net_ret)
    dd = eq / np.maximum.accumulate(eq) - 1.0
    return pd.DataFrame({
        "Date": dates.values,
        "rf_daily": rf_daily,
        "gross_excess": net_ret - rf_daily,
        "net_excess": net_ret - rf_daily,
        "net_ret": net_ret,
        "equity": eq,
        "drawdown": dd,
        "turnover": np.zeros(len(dates)),
        "cost": np.zeros(len(dates)),
        "gross_lev": np.ones(len(dates)),
        "net_exp": np.ones(len(dates)),
    })


def _load_or_build_unlocked_signals(
    raw_panel: pd.DataFrame,
    ex_ret: pd.DataFrame,
    corr_arr: np.ndarray,
    end_date: str,
    oos_years: List[int],
    assets: List[str],
) -> Dict[str, pd.DataFrame]:
    if CACHE_PATH.exists():
        z = np.load(CACHE_PATH, allow_pickle=True)
        if len(z["dates"]) == len(raw_panel) and str(z["dates"][-1]) == str(raw_panel["Date"].iloc[-1]):
            print(f"  Loaded cached full 2004-2026 signals from {CACHE_PATH}")
            return {
                k: pd.DataFrame(z[k], index=raw_panel.index, columns=assets)
                for k in ["D123__M1_SymRidge", "M4_InnerCV_Champion", "A5_Core_MultiStyle"]
            }

    print(f"  Building frozen C1-C4 signals across all {len(oos_years)} expanding years (2004..{oos_years[-1]})...")
    t_s = time.time()
    macro_df = load_and_align_macro(raw_panel, DATA_DIR / "spy_macro_daily.csv", end_date=end_date)
    fb = build_ml_m1_feature_tensors(raw_panel, ex_ret, macro_df, corr_arr, assets=assets)
    hmm_cache = precompute_yearly_hmm_features(fb["hmm_obs_arr"], fb["years"], oos_years)

    cands = []
    d123_df = None
    for dr in ["D1", "D12", "D123", "D1234"]:
        for ar in ["M1_SymRidge", "M2_SymLGBM_Direct", "M3_SymResidual_Hybrid"]:
            res = run_expanding_ml_strategy(fb, hmm_cache, dr, ar, oos_years, run_symmetry_check=False)
            cands.append(res)
            print(f"    built {res['tag']:28s} | mean_inner_cv={res['mean_inner_cv']:+.4f}")
            if res["tag"] == "D123__M1_SymRidge":
                d123_df = res["signals_df"]

    m4_res = build_dynamic_inner_cv_champion(cands, fb["years"], oos_years, ema_span=5, assets=assets)
    a5_df = compute_phaseA_trend_variants(raw_panel, ex_ret, assets=assets)["A5_Core_MultiStyle"]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(
        CACHE_PATH,
        dates=raw_panel["Date"].values.astype(str),
        D123__M1_SymRidge=d123_df.values,
        M4_InnerCV_Champion=m4_res["signals_df"].values,
        A5_Core_MultiStyle=a5_df.values,
    )
    print(f"  Cached full signals -> {CACHE_PATH} ({time.time() - t_s:.1f}s)")
    return {
        "D123__M1_SymRidge": d123_df,
        "M4_InnerCV_Champion": m4_res["signals_df"],
        "A5_Core_MultiStyle": a5_df,
    }


def _audit_holdout_truncation(
    raw_panel: pd.DataFrame,
    macro_path: Path,
    ref_c1_weights: pd.DataFrame,
    assets: List[str],
) -> dict:
    """
    End-to-end physical truncation audit across Dev + Holdout crisis checkpoints:
    2008-10-15, 2020-03-23, 2022-06-16 (bypassing cache, recomputing everything from raw CSVs).
    """
    checkpoints = ["2008-10-15", "2020-03-23", "2022-06-16"]
    dt_s = pd.to_datetime(raw_panel["Date"])
    overall_max = 0.0
    cp_logs = []

    for td in checkpoints:
        idx = int(np.where(dt_s >= pd.to_datetime(td))[0][0])
        sub_end = str(raw_panel.loc[idx, "Date"])
        sub = raw_panel.iloc[: idx + 1].copy().reset_index(drop=True)
        sub_yrs = sorted(int(y) for y in pd.to_datetime(sub["Date"]).dt.year.unique() if y >= 2004)

        ex_sub, _, _ = compute_asset_excess_returns(sub, assets=assets)
        av_sub = compute_asymmetric_vols(sub, assets=assets)
        cov_sub, corr_sub = compute_timezone_corrected_covariance(ex_sub, av_sub, assets=assets)
        mac_sub = load_and_align_macro(sub, macro_path, end_date=sub_end)
        fb_sub = build_ml_m1_feature_tensors(sub, ex_sub, mac_sub, corr_sub, assets=assets)
        hmm_sub = precompute_yearly_hmm_features(fb_sub["hmm_obs_arr"], fb_sub["years"], sub_yrs)
        r_d123 = run_expanding_ml_strategy(fb_sub, hmm_sub, "D123", "M1_SymRidge", sub_yrs, run_symmetry_check=False)

        rho_075 = pd.Series(0.75, index=sub.index)
        w_sub = build_3d_mvo_weights(
            r_d123["signals_df"], av_sub, cov_sub, rho_075, assets,
            target_vol=TARGET_VOL, single_asset_cap=SINGLE_CAP, gross_lev_cap=1.5,
            lam=L1_LAM, kappa=L1_KAPPA, cost_rate=BASE_COST, sign_consistent=False,
        )
        diff = float(np.max(np.abs(ref_c1_weights.iloc[idx].values - w_sub.iloc[idx].values)))
        overall_max = max(overall_max, diff)
        assert diff <= 1e-12, f"Holdout truncation mismatch at {sub_end}: {diff:.3e}"
        cp_logs.append({"date": sub_end, "max_diff": diff})
        print(f"    Trunc checkpoint {sub_end}: max_diff = {diff:.2e}")

    return {"passed": overall_max <= 1e-12, "max_diff_overall": overall_max, "checkpoints": cp_logs}


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="Part 2 Phase D Finale: One-Shot Holdout Unlock")
    parser.add_argument("--end-date", type=str, default="2026-05-18")
    parser.add_argument("--unlock-vault", action="store_true")
    args = parser.parse_args()

    if args.end_date > VAULT_BOUNDARY and not args.unlock_vault:
        raise ValueError(
            f"Holdout Vault (>{VAULT_BOUNDARY}) is LOCKED! Pass --unlock-vault explicitly."
        )

    assets = list(GOLDEN10_ASSETS)
    panel_path = DATA_DIR / "multi_asset_panel_golden10_daily.csv"
    macro_path = DATA_DIR / "spy_macro_daily.csv"

    print(f"=== PART 2 PHASE D FINALE: ONE-SHOT UNLOCK ({OOS_START_DATE} -> {args.end_date}) ===")
    raw_panel = pd.read_csv(panel_path)
    raw_panel = raw_panel[raw_panel["Date"] <= args.end_date].copy().reset_index(drop=True)
    oos_mask = (raw_panel["Date"] >= OOS_START_DATE).values
    oos_years = sorted(int(y) for y in pd.to_datetime(raw_panel.loc[oos_mask, "Date"]).dt.year.unique())
    print(f"[1/6] Loaded Golden 10+1: {len(raw_panel)} rows ({raw_panel['Date'].min()} -> {raw_panel['Date'].max()}), OOS N={int(np.sum(oos_mask))}")

    ex_ret, rf_daily, raw_ret = compute_asset_excess_returns(raw_panel, assets=assets)
    avol_df = compute_asymmetric_vols(raw_panel, assets=assets)
    cov_arr, corr_arr = compute_timezone_corrected_covariance(ex_ret, avol_df, assets=assets)

    sig_map = _load_or_build_unlocked_signals(raw_panel, ex_ret, corr_arr, args.end_date, oos_years, assets)

    # Build exact held weights for C1-C4 + 3 passive benchmarks
    print("\n[2/6] Building frozen weights for C1-C4 & 3 passive benchmarks...")
    rho_075 = pd.Series(0.75, index=raw_panel.index)

    def _q2a(sig_df, cap=1.5):
        return build_3d_mvo_weights(
            sig_df, avol_df, cov_arr, rho_075, assets,
            target_vol=TARGET_VOL, single_asset_cap=SINGLE_CAP, gross_lev_cap=cap,
            lam=L1_LAM, kappa=L1_KAPPA, cost_rate=BASE_COST, sign_consistent=False,
        )

    def _q0(sig_df, cap=1.5):
        rt = build_vol_parity_cov_brake_weights(
            sig_df, avol_df, cov_arr, assets=assets, target_vol=TARGET_VOL,
            single_asset_cap=SINGLE_CAP, gross_lev_cap=cap, return_raw_targets=True,
        )
        return build_cost_aware_l1_weights(
            rt, cov_arr, assets=assets, lam=L1_LAM, kappa=L1_KAPPA,
            cost_rate=BASE_COST, single_asset_cap=SINGLE_CAP, gross_lev_cap=cap,
        )

    ones = pd.DataFrame(1.0, index=raw_panel.index, columns=assets)
    w_spy = pd.DataFrame(0.0, index=raw_panel.index, columns=assets)
    w_spy["SPY"] = 1.0

    w_map = {
        "C1_Champ_D123_Q2a": _q2a(sig_map["D123__M1_SymRidge"], 1.5),
        "C1_Champ_D123_Q2a_1.0x": _q2a(sig_map["D123__M1_SymRidge"], 1.0),
        "C2_DynM4_Q2a": _q2a(sig_map["M4_InnerCV_Champion"], 1.5),
        "C3_2D_D123_Q0": _q0(sig_map["D123__M1_SymRidge"], 1.5),
        "C4_Formula_A5_Q0": _q0(sig_map["A5_Core_MultiStyle"], 1.5),
        "Static_VolParity_1.5x": build_vol_parity_weights(ones, avol_df, TARGET_VOL, SINGLE_CAP, 1.5, DEADBAND, assets=assets),
        "Benchmark_60_40": build_monthly_60_40_weights(raw_panel["Date"], raw_ret, assets=assets),
        "SPY_Buy_Hold": w_spy,
    }

    # Slice OOS (2004-01-02 -> 2026-05-18)
    d_oos = raw_panel.loc[oos_mask, "Date"].reset_index(drop=True)
    ex_oos = ex_ret.iloc[oos_mask].reset_index(drop=True)
    raw_oos = raw_ret.iloc[oos_mask].reset_index(drop=True)
    rf_oos = rf_daily.iloc[oos_mask].reset_index(drop=True)

    dev_mk = (d_oos <= VAULT_BOUNDARY).values
    ho_mk = (d_oos >= HOLDOUT_START_DATE).values
    full_mk = np.ones(len(d_oos), dtype=bool)
    period_masks = {"Dev": dev_mk, "Holdout": ho_mk, "Full": full_mk}

    # Run backtests at 3 / 5 / 10 bps
    bt3_map, bt5_map, bt10_map = {}, {}, {}
    for name, w_all in w_map.items():
        w_o = w_all.iloc[oos_mask].reset_index(drop=True)
        bt3_map[name] = run_multi_asset_backtest(d_oos, ex_oos, rf_oos, w_o, cost_rate=0.0003, assets=assets)
        bt5_map[name] = run_multi_asset_backtest(d_oos, ex_oos, rf_oos, w_o, cost_rate=0.0005, assets=assets)
        bt10_map[name] = run_multi_asset_backtest(d_oos, ex_oos, rf_oos, w_o, cost_rate=0.0010, assets=assets)

    # Pre-check Dev integrity against locked 2004-2018 Vault!
    print("\n[3/6] Verifying exact Dev-period integrity (2004-2018) before reporting Holdout...")
    for sname, expected in EXPECTED_DEV_SH3.items():
        got = _compute_period_metrics(bt3_map[sname], dev_mk, 3.0)["excess_sharpe"]
        diff = abs(got - expected)
        assert diff < 0.001, f"Dev integrity mismatch for {sname}: got {got} vs {expected}"
        print(f"    Dev check {sname:22s}: {got:+.4f} (expected {expected:+.4f}) -> EXACT MATCH")

    # =========================================================================
    # TABLE 1: Core Performance, Cost Sensitivity & Holdout/Dev Retention
    # =========================================================================
    print("\n[4/6] Computing all 5 Institutional Finale Tables (Dev / Holdout / Full)...")
    metric_rows = []
    retention = {}
    for name in w_map:
        d_sh3 = None
        h_sh3 = None
        for per, mk in period_masks.items():
            m3 = _compute_period_metrics(bt3_map[name], mk, 3.0)
            m5 = _compute_period_metrics(bt5_map[name], mk, 5.0)
            m10 = _compute_period_metrics(bt10_map[name], mk, 10.0)
            metric_rows.append({
                "strategy": name, "period": per,
                "cum_ret_pct": m3["cum_ret_pct"], "cagr_pct": m3["cagr_pct"],
                "ann_vol_pct": m3["ann_vol_pct"],
                "exsh_3bps": m3["excess_sharpe"], "exsh_5bps": m5["excess_sharpe"], "exsh_10bps": m10["excess_sharpe"],
                "sortino": m3["sortino"], "max_dd_pct": m3["max_dd_pct"], "calmar": m3["calmar"],
                "max_underwater_days": m3["max_underwater_days"],
                "ann_turnover": m3["ann_turnover"], "avg_gross_lev": m3["avg_gross_lev"], "avg_net_exp": m3["avg_net_exp"],
            })
            if per == "Dev":
                d_sh3 = m3["excess_sharpe"]
            elif per == "Holdout":
                h_sh3 = m3["excess_sharpe"]
        retention[name] = round(h_sh3 / d_sh3, 3) if d_sh3 and abs(d_sh3) > 1e-6 else None

    metrics_df = pd.DataFrame(metric_rows)
    print("\n  === TABLE 1: CORE METRICS (HOLDOUT 2019-2026 & FULL 2004-2026) ===")
    for per in ["Dev", "Holdout", "Full"]:
        print(f"  --- Period: {per} ---")
        for _, r in metrics_df[metrics_df["period"] == per].iterrows():
            print(
                f"    {r['strategy']:24s} | CAGR={r['cagr_pct']:5.2f}% Vol={r['ann_vol_pct']:5.2f}% | "
                f"Sh3={r['exsh_3bps']:+.3f} Sh5={r['exsh_5bps']:+.3f} Sh10={r['exsh_10bps']:+.3f} | "
                f"DD={r['max_dd_pct']:6.2f}% Cal={r['calmar']:+.3f} Turn={r['ann_turnover']:4.1f}x"
            )
    print("  Holdout/Dev Sharpe Retention:", retention)

    # =========================================================================
    # TABLE 2: OLS True Alpha Factor Stripping
    # =========================================================================
    ols_table = {}
    for sname in ["C1_Champ_D123_Q2a", "C2_DynM4_Q2a", "C3_2D_D123_Q0", "C4_Formula_A5_Q0"]:
        ols_table[sname] = {}
        for per, mk in period_masks.items():
            y_ex = bt3_map[sname]["net_ret"].values[mk] - rf_oos.values[mk]
            x_60 = bt3_map["Benchmark_60_40"]["net_ret"].values[mk] - rf_oos.values[mk]
            x_rp = bt3_map["Static_VolParity_1.5x"]["net_ret"].values[mk] - rf_oos.values[mk]
            ols_table[sname][per] = {
                "vs_6040": _ols_alpha_beta(y_ex, x_60),
                "vs_StaticRP": _ols_alpha_beta(y_ex, x_rp),
            }

    # =========================================================================
    # TABLE 3: Crisis Smile & Worst 10% SPY Months
    # =========================================================================
    crisis_table = []
    for ep_id, short_lbl, s_dt, e_dt in EPISODES:
        row = {"episode": ep_id, "short_label": short_lbl, "start": s_dt, "end": e_dt}
        for sname, k in [
            ("C1_Champ_D123_Q2a", "C1_pct"),
            ("C2_DynM4_Q2a", "C2_pct"),
            ("C3_2D_D123_Q0", "C3_pct"),
            ("C4_Formula_A5_Q0", "C4_pct"),
            ("Static_VolParity_1.5x", "StaticRP_pct"),
            ("Benchmark_60_40", "B6040_pct"),
            ("SPY_Buy_Hold", "SPY_pct"),
        ]:
            row[k] = _episode_cum_ret_pct(bt3_map[sname], s_dt, e_dt)
        crisis_table.append(row)

    # Monthly compounded returns for worst 10% SPY months
    m_df = pd.DataFrame({
        "Date": pd.to_datetime(d_oos),
        "C1": bt3_map["C1_Champ_D123_Q2a"]["net_ret"].values,
        "C2": bt3_map["C2_DynM4_Q2a"]["net_ret"].values,
        "C3": bt3_map["C3_2D_D123_Q0"]["net_ret"].values,
        "C4": bt3_map["C4_Formula_A5_Q0"]["net_ret"].values,
        "B6040": bt3_map["Benchmark_60_40"]["net_ret"].values,
        "SPY": bt3_map["SPY_Buy_Hold"]["net_ret"].values,
    })
    m_df["YM"] = m_df["Date"].dt.to_period("M")
    m_ret = m_df.groupby("YM")[["C1", "C2", "C3", "C4", "B6040", "SPY"]].apply(lambda g: (1.0 + g).prod() - 1.0)

    def _worst_spy_stats(df_m: pd.DataFrame) -> Tuple[dict, List[dict]]:
        q10 = float(df_m["SPY"].quantile(0.10))
        sub = df_m[df_m["SPY"] <= q10].sort_values("SPY")
        stats = {
            "n_months": int(len(sub)),
            "SPY_mean_pct": round(float(sub["SPY"].mean() * 100.0), 2),
            "B6040_mean_pct": round(float(sub["B6040"].mean() * 100.0), 2),
            "C1_mean_pct": round(float(sub["C1"].mean() * 100.0), 2),
            "C2_mean_pct": round(float(sub["C2"].mean() * 100.0), 2),
            "C3_mean_pct": round(float(sub["C3"].mean() * 100.0), 2),
            "C4_mean_pct": round(float(sub["C4"].mean() * 100.0), 2),
            "C1_win_rate_pct": round(float((sub["C1"] > 0.0).mean() * 100.0), 1),
        }
        rows = [
            {
                "month": str(idx),
                "SPY_pct": round(float(r["SPY"] * 100.0), 2),
                "B6040_pct": round(float(r["B6040"] * 100.0), 2),
                "C1_pct": round(float(r["C1"] * 100.0), 2),
            }
            for idx, r in sub.iterrows()
        ]
        return stats, rows

    worst_full_stats, worst_full_rows = _worst_spy_stats(m_ret)
    worst_ho_stats, _ = _worst_spy_stats(m_ret[m_ret.index >= pd.Period("2019-01", freq="M")])

    # =========================================================================
    # TABLE 4: 4-Class, 10-Asset & Long/Short Bidirectional Attribution
    # =========================================================================
    attrib_all_rows = []
    class_pnl_summary = {}
    class_risk_summary = {}
    for sname, sig_key in [("C1_Champ_D123_Q2a", "D123__M1_SymRidge"), ("C4_Formula_A5_Q0", "A5_Core_MultiStyle")]:
        class_pnl_summary[sname] = {}
        class_risk_summary[sname] = {}
        for per, mk in period_masks.items():
            arows, cpnl = compute_asset_attribution(
                w_map[sname].iloc[oos_mask].iloc[mk].reset_index(drop=True),
                ex_oos.iloc[mk].reset_index(drop=True),
                raw_oos.iloc[mk].reset_index(drop=True),
                sig_map[sig_key].iloc[oos_mask].iloc[mk].reset_index(drop=True),
                rf_oos.iloc[mk].reset_index(drop=True),
                cost_rate=BASE_COST, assets=assets,
            )
            cr = {"Equity": 0.0, "Bond": 0.0, "FX": 0.0, "Commodity": 0.0}
            for r in arows:
                cr[r["asset_class"]] += float(r["port_risk_share_pct"])
                rr = dict(r)
                rr["strategy"] = sname
                rr["period"] = per
                attrib_all_rows.append(rr)
            class_pnl_summary[sname][per] = cpnl
            class_risk_summary[sname][per] = {k: round(v, 1) for k, v in cr.items()}

    ls_summary = {}
    mk_2022_bear = ((d_oos >= "2022-01-03") & (d_oos <= "2022-10-12")).values
    for sname in ["C1_Champ_D123_Q2a", "C3_2D_D123_Q0", "C4_Formula_A5_Q0"]:
        w_oos_df = w_map[sname].iloc[oos_mask].reset_index(drop=True)
        ls_summary[sname] = {
            "Dev": _long_short_attribution(w_oos_df, ex_oos, dev_mk, BASE_COST),
            "Holdout": _long_short_attribution(w_oos_df, ex_oos, ho_mk, BASE_COST),
            "Full": _long_short_attribution(w_oos_df, ex_oos, full_mk, BASE_COST),
            "2022_InflBear": _long_short_attribution(w_oos_df, ex_oos, mk_2022_bear, BASE_COST),
        }

    # =========================================================================
    # TABLE 5: FOF Portfolio Enhancement Test (strictly causal Dev vol-match!)
    # =========================================================================
    r_6040 = bt3_map["Benchmark_60_40"]["net_ret"].values
    r_c1 = bt3_map["C1_Champ_D123_Q2a"]["net_ret"].values
    rf_v = rf_oos.values
    # Strictly Dev-period vol ratio (ZERO Holdout peeking!)
    vol_ratio_dev = float(np.std(r_6040[dev_mk]) / np.std(r_c1[dev_mk]))
    r_c1_vm = rf_v + vol_ratio_dev * (r_c1 - rf_v)

    fof_bts = {
        "FOF_100_60_40": _make_bt_from_ret(d_oos, r_6040, rf_v),
        "FOF_75_25_C1_Raw": _make_bt_from_ret(d_oos, 0.75 * r_6040 + 0.25 * r_c1, rf_v),
        "FOF_75_25_C1_VM": _make_bt_from_ret(d_oos, 0.75 * r_6040 + 0.25 * r_c1_vm, rf_v),
    }
    fof_table = {}
    for fname, fbt in fof_bts.items():
        fof_table[fname] = {}
        for per, mk in period_masks.items():
            m = _compute_period_metrics(fbt, mk, 3.0)
            fof_table[fname][per] = {
                "cagr_pct": m["cagr_pct"], "ann_vol_pct": m["ann_vol_pct"],
                "exsh_3bps": m["excess_sharpe"], "max_dd_pct": m["max_dd_pct"],
                "calmar": m["calmar"], "max_underwater_days": m["max_underwater_days"],
            }

    # End-to-End Physical Truncation Audit across Holdout crisis dates!
    print("\n[5/6] Executing Holdout Physical Truncation Audit (2008-10-15, 2020-03-23, 2022-06-16)...")
    trunc_audit = _audit_holdout_truncation(raw_panel, macro_path, w_map["C1_Champ_D123_Q2a"], assets)
    print(f"  [Audit] Holdout Physical Truncation max_diff_overall = {trunc_audit['max_diff_overall']:.2e} -> PASS")

    # Save CSVs & JSON
    print("\n[6/6] Rendering finale charts & saving archive JSON/CSVs...")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(OUT_DIR / "part2_phaseD_finale_metrics.csv", index=False)
    pd.DataFrame(attrib_all_rows).to_csv(OUT_DIR / "part2_phaseD_finale_attribution.csv", index=False)

    fig1_path = OUT_DIR / "part2_phaseD_fig1_finale_equity_and_holdout.png"
    fig2_path = OUT_DIR / "part2_phaseD_fig2_crisis_smile_and_fof.png"
    plot_phaseD_equity_and_holdout(bt3_map, metrics_df, fig1_path)

    # Holdout FOF rebased to 1.0 on 2019-01-02
    fof_bts_ho = {}
    for fname, fbt in fof_bts.items():
        sub = fbt.iloc[ho_mk].copy().reset_index(drop=True)
        sub["equity"] = np.cumprod(1.0 + sub["net_ret"].values)
        fof_bts_ho[fname] = sub
    plot_phaseD_crisis_smile_and_fof(
        [r for r in crisis_table if r["episode"] in ("2008_GFC", "2011_Euro", "2014_16_Comm", "2018_Hike", "2020_CovidCrash", "2022_InflBear", "2023_26_NewCycle")],
        worst_full_rows,
        class_pnl_summary["C1_Champ_D123_Q2a"]["Holdout"],
        {
            "Long": ls_summary["C1_Champ_D123_Q2a"]["Holdout"]["Long_ann_pct"],
            "Short": ls_summary["C1_Champ_D123_Q2a"]["Holdout"]["Short_ann_pct"],
        },
        fof_bts_ho,
        fig2_path,
    )
    if ARTIFACT_DIR:
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(fig1_path, ARTIFACT_DIR / fig1_path.name)
        shutil.copy2(fig2_path, ARTIFACT_DIR / fig2_path.name)

    summary = {
        "unlocked_end_date": args.end_date,
        "holdout_range": f"{d_oos.iloc[ho_mk].iloc[0]} -> {d_oos.iloc[ho_mk].iloc[-1]}",
        "holdout_n_days": int(np.sum(ho_mk)),
        "dev_n_days": int(np.sum(dev_mk)),
        "full_n_days": int(len(d_oos)),
        "elapsed_sec": round(time.time() - t0, 1),
        "fof_dev_vol_ratio": round(vol_ratio_dev, 3),
        "holdout_dev_sharpe_retention": retention,
        "ols_alpha_beta": ols_table,
        "crisis_episodes": crisis_table,
        "worst_10pct_spy_months_full": worst_full_stats,
        "worst_10pct_spy_months_holdout": worst_ho_stats,
        "class_pnl_summary": class_pnl_summary,
        "class_risk_summary": class_risk_summary,
        "long_short_attribution": ls_summary,
        "fof_enhancement": fof_table,
        "holdout_truncation_audit": trunc_audit,
    }
    with open(OUT_DIR / "part2_phaseD_finale_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n=== PART 2 PHASE D FINALE COMPLETE in {time.time() - t0:.1f}s! ===")


if __name__ == "__main__":
    main()

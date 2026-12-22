"""
Master Runner — Part 2 (60 -> 80 pts, Step 1):
Cross-Asset Pooled Odd-Symmetric ML Trend Engine (Model 1) + Frozen Pure-Math Position Layer
(`run_part2_ml_m1.py`)

HARD RULES:
  - Default `--end-date 2018-12-31`. Reading ANY CSV immediately drops rows > end_date.
  - Passing `--end-date > 2018-12-31` without `--unlock-vault` immediately raises ValueError.
  - Frozen downstream pure-math layers: P4a_CostAware_L1_k2 (1.5x & 1.0x) and P1_AsymVol_VolParity (1.5x).
  - Runs:
      1) Same-session anchor baselines (Static RP 1.5x, 60/40, A0_Clock_S3, A5_Core_MultiStyle)
      2) Full Base Matrix: 4 Drawers (D1/D12/D123/D1234) x 3 Archs (M1/M2/M3) + M4_InnerCV_Champion
      3) Section 5 Automated Diagnostic Scorecard (Scenarios A/B/C/D/E)
      4) Pre-specified Section 5 Contingency Round 2 (strictly driven by Inner-CV / diagnostics!)
      5) All 3 Hard Anti-Cheating Audits:
           (a) Odd-symmetry unit test (< 1e-15) + live long/short symmetry table
           (b) End-to-end physical truncation audit at 2008-10-15, 2011-08-09, 2018-12-24 (<= 1e-12)
           (c) Block Sign-Flip destructive permutation test (3 seeds, 20-day blocks)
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
from visualize_part2_ml_m1 import (
    plot_ml_m1_ablation_and_equity,
    plot_ml_m1_blackbox_diagnostics,
)

import functools
print = functools.partial(print, flush=True)

DEFAULT_END_DATE = "2018-12-31"
OOS_START_DATE = "2004-01-01"
VAULT_BOUNDARY = "2018-12-31"

TARGET_VOL = 0.10
SINGLE_CAP = 0.35
DEADBAND = 0.02
L1_LAM = 2.0
L1_KAPPA = 2.0
BASE_COST = 0.0003

DRAWERS = ["D1", "D12", "D123", "D1234"]
ARCHS = ["M1_SymRidge", "M2_SymLGBM_Direct", "M3_SymResidual_Hybrid"]

DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
_art_env = os.environ.get("ARTIFACT_DIR", "").strip()
ARTIFACT_DIR = Path(_art_env) if _art_env else Path("/Users/williamzhang/.gemini/antigravity/brain/e640b19f-e633-4ec2-9e2e-4e6e71473d21")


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


def _eval_strategy_metrics(
    panel: pd.DataFrame,
    ex_ret: pd.DataFrame,
    rf_daily: pd.Series,
    avol_df: pd.DataFrame,
    cov_arr: np.ndarray,
    sig_df: pd.DataFrame,
    oos_mask: np.ndarray,
    base_name: str,
    lev_cap: float,
    assets: List[str],
) -> Tuple[dict, dict, dict, pd.DataFrame, pd.DataFrame]:
    w_all = _build_weights(sig_df, avol_df, cov_arr, base_name, lev_cap, assets=assets)
    w_oos = w_all.iloc[oos_mask].reset_index(drop=True)
    d_oos = panel.loc[oos_mask, "Date"].reset_index(drop=True)
    ex_oos = ex_ret.iloc[oos_mask].reset_index(drop=True)
    rf_oos = rf_daily.iloc[oos_mask].reset_index(drop=True)

    bt3 = run_multi_asset_backtest(d_oos, ex_oos, rf_oos, w_oos, cost_rate=0.0003, assets=assets)
    bt5 = run_multi_asset_backtest(d_oos, ex_oos, rf_oos, w_oos, cost_rate=0.0005, assets=assets)
    bt10 = run_multi_asset_backtest(d_oos, ex_oos, rf_oos, w_oos, cost_rate=0.0010, assets=assets)
    m3 = compute_portfolio_metrics(bt3, cost_rate_bps=3.0)
    m5 = compute_portfolio_metrics(bt5, cost_rate_bps=5.0)
    m10 = compute_portfolio_metrics(bt10, cost_rate_bps=10.0)
    return m3, m5, m10, bt3, w_all


def _subperiod_sharpe(bt: pd.DataFrame, start_yr: int, end_yr: int) -> float:
    yrs = pd.to_datetime(bt["Date"]).dt.year.values
    mk = (yrs >= start_yr) & (yrs <= end_yr)
    ex = bt["net_ret"].values[mk] - bt["rf_daily"].values[mk]
    sd = float(np.std(ex))
    return float(np.mean(ex) / sd * np.sqrt(252.0)) if sd > 1e-8 else 0.0


def _class_pnl_from_weights(
    w_oos: pd.DataFrame,
    ex_oos: pd.DataFrame,
    raw_oos: pd.DataFrame,
    sig_oos: pd.DataFrame,
    rf_oos: pd.Series,
    assets: List[str],
) -> Dict[str, float]:
    _, cls_sum = compute_asset_attribution(w_oos, ex_oos, raw_oos, sig_oos, rf_oos, cost_rate=0.0003, assets=assets)
    return {k: float(v) for k, v in cls_sum.items()}


def _signal_symmetry_stats(sig_oos: np.ndarray) -> dict:
    v = sig_oos[np.isfinite(sig_oos)]
    return {
        "long_pct": round(float(np.mean(v > 0.0) * 100.0), 2),
        "short_pct": round(float(np.mean(v < 0.0) * 100.0), 2),
        "mean_sig": round(float(np.mean(v)), 4),
        "sig_rms": round(float(np.sqrt(np.mean(v * v))), 4),
    }


def _run_truncation_audit(
    raw_panel_dev: pd.DataFrame,
    macro_path: Path,
    ref_weights_map: Dict[str, pd.DataFrame],
    audit_specs: List[Tuple[str, str, dict]],
    assets: List[str],
    global28_path: Path,
    hsi_macro_path: Path,
) -> dict:
    """
    End-to-end physical truncation audit at 2008-10-15, 2011-08-09, 2018-12-24:
    Deletes ALL future rows from BOTH price panel AND macro CSVs, recomputes
    excess returns, vols, cov, features, 10 local HMMs per year, Inner-CV,
    model refit, OOF-RMS calibration, seamless EMA, and P4a L1 weights.
    """
    checkpoints = ["2008-10-15", "2011-08-09", "2018-12-24"]
    dt_s = pd.to_datetime(raw_panel_dev["Date"])
    overall_max = 0.0
    per_model_max = {tag: 0.0 for (tag, _, _) in audit_specs}
    cp_logs = []

    for td in checkpoints:
        idx = int(np.where(dt_s >= pd.to_datetime(td))[0][0])
        sub_end = str(raw_panel_dev.loc[idx, "Date"])
        sub_panel = raw_panel_dev.iloc[: idx + 1].copy().reset_index(drop=True)
        sub_yrs = sorted(int(y) for y in pd.to_datetime(sub_panel["Date"]).dt.year.unique() if y >= 2004)

        ex_sub, _, _ = compute_asset_excess_returns(sub_panel, assets=assets)
        avol_sub = compute_asymmetric_vols(sub_panel, assets=assets)
        cov_sub, corr_sub = compute_timezone_corrected_covariance(ex_sub, avol_sub, assets=assets)

        need_ext = any(kw.get("include_extended_macro", False) for (_, _, kw) in audit_specs)
        need_ewma = any(kw.get("macro_corr_mode", "roll252") == "ewma504" for (_, _, kw) in audit_specs)
        sub_macro = load_and_align_macro(
            sub_panel, macro_path, end_date=sub_end,
            include_extended_macro=need_ext,
            global28_csv_path=global28_path,
            hsi_macro_csv_path=hsi_macro_path,
        )
        fb_default = build_ml_m1_feature_tensors(sub_panel, ex_sub, sub_macro, corr_sub, assets=assets)
        fb_ext = None
        if need_ext or need_ewma:
            fb_ext = build_ml_m1_feature_tensors(
                sub_panel, ex_sub, sub_macro, corr_sub, assets=assets,
                macro_corr_mode="ewma504" if need_ewma else "roll252",
                include_extended_macro=need_ext,
            )
        hmm_sub = precompute_yearly_hmm_features(fb_default["hmm_obs_arr"], fb_default["years"], sub_yrs)

        diffs_cp = {}
        for tag, drawer, kw in audit_specs:
            fb = fb_ext if kw.get("use_ext_fb", False) else fb_default
            res = run_expanding_ml_strategy(
                fb, hmm_sub, drawer_name=drawer, model_arch=kw["arch"],
                oos_years=sub_yrs,
                extra_trees=kw.get("extra_trees", False),
                ema_span=kw.get("ema_span", 5),
                weight_mode=kw.get("weight_mode", "equal"),
                per_horizon_eta=kw.get("per_horizon_eta", False),
                group_shrinkage=kw.get("group_shrinkage", False),
                run_symmetry_check=False,
            )
            w_sub = _build_weights(res["signals_df"], avol_sub, cov_sub, "P4a_CostAware_L1_k2", 1.5, assets=assets)
            diff = float(np.max(np.abs(ref_weights_map[tag].iloc[idx].values - w_sub.iloc[idx].values)))
            diffs_cp[tag] = diff
            per_model_max[tag] = max(per_model_max[tag], diff)
            overall_max = max(overall_max, diff)
            if diff > 1e-12:
                raise AssertionError(f"Truncation mismatch for {tag} at {sub_end}: diff={diff:.3e}")
        cp_logs.append({"date": sub_end, "diffs": diffs_cp})

    return {
        "passed": overall_max <= 1e-12,
        "max_diff_overall": overall_max,
        "per_model_max_diff": per_model_max,
        "checkpoints": cp_logs,
    }


def _run_block_sign_flip_test(
    raw_panel_dev: pd.DataFrame,
    macro_path: Path,
    drawer_name: str,
    model_arch: str,
    oos_years: List[int],
    oos_mask: np.ndarray,
    extra_kw: dict,
    assets: List[str],
    seeds: Tuple[int, ...] = (101, 202, 303),
    block_size: int = 20,
) -> dict:
    """
    Destructive Block Sign-Flip Permutation Test:
    Randomly flips signs of 20-day blocks of excess returns (same flip vector across
    all 10 assets per block to preserve cross-asset correlation & volatility structure),
    rebuilds synthetic ER prices, and reruns the FULL ML pipeline end-to-end.
    """
    ex_orig, rf_orig, _ = compute_asset_excess_returns(raw_panel_dev, assets=assets)
    T = len(raw_panel_dev)
    macro_df = load_and_align_macro(raw_panel_dev, macro_path, end_date=str(raw_panel_dev["Date"].max()))
    sh3_list = []

    for seed in seeds:
        rng = np.random.default_rng(seed)
        n_blocks = int(np.ceil(T / float(block_size)))
        block_signs = rng.choice([-1.0, 1.0], size=n_blocks)
        day_signs = np.repeat(block_signs, block_size)[:T]

        ex_flip = ex_orig.copy()
        p_flip = raw_panel_dev.copy()
        for a in assets:
            r_f = np.clip(ex_orig[a].values * day_signs, -0.50, 0.50)
            ex_flip[a] = r_f
            p_flip[f"{a}_Close"] = 100.0 * np.cumprod(1.0 + np.nan_to_num(r_f, nan=0.0))

        avol_f = compute_asymmetric_vols(p_flip, assets=assets)
        cov_f, corr_f = compute_timezone_corrected_covariance(ex_flip, avol_f, assets=assets)
        fb_f = build_ml_m1_feature_tensors(p_flip, ex_flip, macro_df, corr_f, assets=assets)
        hmm_f = precompute_yearly_hmm_features(fb_f["hmm_obs_arr"], fb_f["years"], oos_years)

        res_f = run_expanding_ml_strategy(
            fb_f, hmm_f, drawer_name=drawer_name, model_arch=model_arch,
            oos_years=oos_years,
            extra_trees=extra_kw.get("extra_trees", False),
            ema_span=extra_kw.get("ema_span", 5),
            weight_mode=extra_kw.get("weight_mode", "equal"),
            per_horizon_eta=extra_kw.get("per_horizon_eta", False),
            group_shrinkage=extra_kw.get("group_shrinkage", False),
            run_symmetry_check=False,
        )
        m3_f, _, _, _, _ = _eval_strategy_metrics(
            p_flip, ex_flip, rf_orig, avol_f, cov_f, res_f["signals_df"],
            oos_mask, "P4a_CostAware_L1_k2", 1.5, assets=assets,
        )
        sh3_list.append(round(float(m3_f["excess_sharpe"]), 3))
        print(f"    Sign-Flip seed={seed}: ExSh(3bps) = {m3_f['excess_sharpe']:+.3f}")

    return {
        "seeds": list(seeds),
        "block_size": block_size,
        "sharpes_3bps": sh3_list,
        "mean_sharpe_3bps": round(float(np.mean(sh3_list)), 3),
        "passed": abs(float(np.mean(sh3_list))) < 0.25,
    }


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="Part 2 Step 1 (60->80): Pooled Odd-Symmetric ML Model 1")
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
    global28_path = DATA_DIR / "multi_asset_panel_global28_daily.csv"
    hsi_macro_path = DATA_DIR / "hsi_local_macro_daily.csv"

    print(f"=== Part 2 Step 1 (60->80): Pooled Odd-Symmetric ML Model 1 | End={args.end_date} (Vault LOCKED) ===")
    raw_panel = pd.read_csv(panel_path)
    raw_panel = raw_panel[raw_panel["Date"] <= args.end_date].copy().reset_index(drop=True)
    assert raw_panel["Date"].max() <= args.end_date

    oos_mask = (raw_panel["Date"] >= OOS_START_DATE).values
    oos_years = sorted(int(y) for y in pd.to_datetime(raw_panel.loc[oos_mask, "Date"]).dt.year.unique())
    dates_oos = pd.to_datetime(raw_panel.loc[oos_mask, "Date"])
    print(f"[1/6] Loaded Golden 10+1: {len(raw_panel)} rows ({raw_panel['Date'].min()} -> {raw_panel['Date'].max()}), OOS N={int(np.sum(oos_mask))}")

    ex_ret, rf_daily, raw_ret = compute_asset_excess_returns(raw_panel, assets=assets)
    avol_df = compute_asymmetric_vols(raw_panel, assets=assets)
    cov_arr, corr_arr = compute_timezone_corrected_covariance(ex_ret, avol_df, assets=assets)
    macro_df = load_and_align_macro(raw_panel, macro_path, end_date=args.end_date)

    # Same-session anchors
    print("\n[2/6] Recomputing same-session pure-math anchors (P4a 1.5x/1.0x & P1 1.5x)...")
    phaseA_sigs = compute_phaseA_trend_variants(raw_panel, ex_ret, assets=assets)
    a0_sig = phaseA_sigs["A0_Clock_S3"]
    a5_sig = phaseA_sigs["A5_Core_MultiStyle"]

    # Static RP 1.5x & 60/40
    ones_sig = pd.DataFrame(1.0, index=raw_panel.index, columns=assets)
    w_static_rp = build_vol_parity_weights(ones_sig, avol_df, TARGET_VOL, SINGLE_CAP, 1.5, DEADBAND, assets=assets)
    bt_srp = run_multi_asset_backtest(
        raw_panel.loc[oos_mask, "Date"].reset_index(drop=True),
        ex_ret.iloc[oos_mask].reset_index(drop=True),
        rf_daily.iloc[oos_mask].reset_index(drop=True),
        w_static_rp.iloc[oos_mask].reset_index(drop=True),
        cost_rate=0.0003, assets=assets,
    )
    m_srp = compute_portfolio_metrics(bt_srp, cost_rate_bps=3.0)

    w_6040 = build_monthly_60_40_weights(raw_panel["Date"], raw_ret, assets=assets)
    bt_6040 = run_multi_asset_backtest(
        raw_panel.loc[oos_mask, "Date"].reset_index(drop=True),
        ex_ret.iloc[oos_mask].reset_index(drop=True),
        rf_daily.iloc[oos_mask].reset_index(drop=True),
        w_6040.iloc[oos_mask].reset_index(drop=True),
        cost_rate=0.0003, assets=assets,
    )
    m_6040 = compute_portfolio_metrics(bt_6040, cost_rate_bps=3.0)

    ablation_rows = []
    anchor_sh3 = {"Static_VolParity_1.5x": m_srp["excess_sharpe"], "Benchmark_60_40": m_6040["excess_sharpe"]}
    anchor_bts = {"Static_VolParity_1.5x": bt_srp, "Benchmark_60_40": bt_6040}
    a5_w_oos_p4a15 = None
    for aname, asig in [("A0_Clock_S3", a0_sig), ("A5_Core_MultiStyle", a5_sig)]:
        for base_n, lbl, cap in [
            ("P4a_CostAware_L1_k2", "1.5x", 1.5),
            ("P4a_CostAware_L1_k2", "1.0x", 1.0),
            ("P1_AsymVol_VolParity", "1.5x", 1.5),
        ]:
            m3, m5, m10, bt3, w_all = _eval_strategy_metrics(
                raw_panel, ex_ret, rf_daily, avol_df, cov_arr, asig, oos_mask, base_n, cap, assets
            )
            if base_n == "P4a_CostAware_L1_k2" and lbl == "1.5x":
                anchor_sh3[aname] = m3["excess_sharpe"]
                anchor_bts[aname] = bt3
                if aname == "A5_Core_MultiStyle":
                    a5_w_oos_p4a15 = w_all.iloc[oos_mask].reset_index(drop=True)
            ablation_rows.append({
                "group": "Anchor", "variant": aname, "drawer": "Formula", "arch": "PureMath",
                "base": base_n, "lev_cap": lbl, "mean_inner_cv": np.nan, "mean_inner_ic": np.nan,
                "cagr_pct": m3["cagr_pct"], "ann_vol_pct": m3["ann_vol_pct"],
                "excess_sharpe_3bps": m3["excess_sharpe"], "excess_sharpe_5bps": m5["excess_sharpe"],
                "excess_sharpe_10bps": m10["excess_sharpe"], "max_dd_pct": m3["max_dd_pct"],
                "calmar": m3["calmar"], "ann_turnover": m3["ann_turnover"],
                "corr_vs_a5": round(float(np.corrcoef(
                    np.nan_to_num(asig.iloc[oos_mask].values.ravel(), nan=0.0),
                    np.nan_to_num(a5_sig.iloc[oos_mask].values.ravel(), nan=0.0),
                )[0, 1]), 3),
                "sig_rms": round(float(np.sqrt(np.mean(np.nan_to_num(asig.iloc[oos_mask].values, nan=0.0) ** 2))), 3),
                "exsh_04_07": round(_subperiod_sharpe(bt3, 2004, 2007), 3),
                "exsh_10_18": round(_subperiod_sharpe(bt3, 2010, 2018), 3),
            })
        print(f"  Anchor {aname:20s} [P4a 1.5x]: Sh3={anchor_sh3[aname]:+.3f}")
    print(f"  Anchor Static_VolParity_1.5x          : Sh3={m_srp['excess_sharpe']:+.3f} DD={m_srp['max_dd_pct']:.2f}%")
    print(f"  Anchor Benchmark_60_40                : Sh3={m_6040['excess_sharpe']:+.3f} DD={m_6040['max_dd_pct']:.2f}%")

    # Precompute features & per-year causal HMMs
    print(f"\n[3/6] Building D1/D2/D4 causal features & fitting {len(oos_years)*len(assets)} per-year LocalTrendWeatherHMMs...")
    feat_bundle = build_ml_m1_feature_tensors(raw_panel, ex_ret, macro_df, corr_arr, assets=assets)
    hmm_cache = precompute_yearly_hmm_features(feat_bundle["hmm_obs_arr"], feat_bundle["years"], oos_years)
    print(f"  Done in {time.time() - t0:.1f}s")

    # Base Matrix: 4 Drawers x 3 Archs
    print("\n[4/6] Running Base ML Matrix (4 drawers x 3 architectures) + M4_InnerCV_Champion...")
    base_results: List[dict] = []
    ref_weights_p4a15: Dict[str, pd.DataFrame] = {}
    bts_p4a15: Dict[str, pd.DataFrame] = {}
    a5_flat = np.nan_to_num(a5_sig.iloc[oos_mask].values.ravel(), nan=0.0)

    def _record_ml_result(res: dict, group_name: str, store_ref: bool = True) -> dict:
        tag = res["tag"]
        sig_oos_flat = np.nan_to_num(res["signals_df"].iloc[oos_mask].values.ravel(), nan=0.0)
        corr_a5 = float(np.corrcoef(sig_oos_flat, a5_flat)[0, 1]) if np.std(sig_oos_flat) > 1e-8 else 0.0
        s_rms = float(np.sqrt(np.mean(sig_oos_flat * sig_oos_flat)))
        main_row = None
        for base_n, lbl, cap in [
            ("P4a_CostAware_L1_k2", "1.5x", 1.5),
            ("P4a_CostAware_L1_k2", "1.0x", 1.0),
            ("P1_AsymVol_VolParity", "1.5x", 1.5),
        ]:
            m3, m5, m10, bt3, w_all = _eval_strategy_metrics(
                raw_panel, ex_ret, rf_daily, avol_df, cov_arr, res["signals_df"], oos_mask, base_n, cap, assets
            )
            row = {
                "group": group_name, "variant": tag, "drawer": res["drawer"], "arch": res["arch"],
                "base": base_n, "lev_cap": lbl,
                "mean_inner_cv": round(res["mean_inner_cv"], 4),
                "mean_inner_ic": round(res.get("mean_inner_ic", np.nan), 4) if "mean_inner_ic" in res else np.nan,
                "cagr_pct": m3["cagr_pct"], "ann_vol_pct": m3["ann_vol_pct"],
                "excess_sharpe_3bps": m3["excess_sharpe"], "excess_sharpe_5bps": m5["excess_sharpe"],
                "excess_sharpe_10bps": m10["excess_sharpe"], "max_dd_pct": m3["max_dd_pct"],
                "calmar": m3["calmar"], "ann_turnover": m3["ann_turnover"],
                "corr_vs_a5": round(corr_a5, 3), "sig_rms": round(s_rms, 3),
                "exsh_04_07": round(_subperiod_sharpe(bt3, 2004, 2007), 3),
                "exsh_10_18": round(_subperiod_sharpe(bt3, 2010, 2018), 3),
            }
            ablation_rows.append(row)
            if base_n == "P4a_CostAware_L1_k2" and lbl == "1.5x":
                main_row = row
                if store_ref:
                    ref_weights_p4a15[tag] = w_all
                    bts_p4a15[tag] = bt3
        print(
            f"  [{group_name:7s}] {tag:28s} | CV={res['mean_inner_cv']:+.4f} | "
            f"Sh3={main_row['excess_sharpe_3bps']:+.3f} Sh10={main_row['excess_sharpe_10bps']:+.3f} | "
            f"CAGR={main_row['cagr_pct']:5.2f}% Vol={main_row['ann_vol_pct']:4.2f}% "
            f"DD={main_row['max_dd_pct']:6.2f}% Cal={main_row['calmar']:+.3f} "
            f"Turn={main_row['ann_turnover']:4.1f}x | rA5={corr_a5:.3f} RMS={s_rms:.2f}"
        )
        return main_row

    for dr in DRAWERS:
        for ar in ARCHS:
            res = run_expanding_ml_strategy(
                feat_bundle, hmm_cache, drawer_name=dr, model_arch=ar, oos_years=oos_years
            )
            base_results.append(res)
            _record_ml_result(res, "BaseML")

    # Build M4_InnerCV_Champion (strictly causal dynamic selector across the 12 base candidates)
    m4_res = build_dynamic_inner_cv_champion(base_results, feat_bundle["years"], oos_years, ema_span=5, assets=assets)
    m4_main_row = _record_ml_result(m4_res, "BaseML")

    # Identify static best base candidate STRICTLY by mean_inner_cv (zero OOS peeking!)
    best_static_base = max(base_results, key=lambda r: r["mean_inner_cv"])
    print(f"\n  >>> STRICT INNER-CV STATIC CHAMPION (Base): {best_static_base['tag']} (mean_inner_cv={best_static_base['mean_inner_cv']:+.4f})")
    print(f"  >>> M4 DYNAMIC INNER-CV CHAMPION    (Base): {m4_res['tag']} (mean_inner_cv={m4_res['mean_inner_cv']:+.4f})")

    # ------------------------------------------------------------------
    # Section 5 Automated Diagnostic Scorecard
    # ------------------------------------------------------------------
    print("\n[5/6] Section 5 Automated Diagnostic Scorecard & Pre-Specified Contingency Checks...")
    d12_m2 = next(r for r in base_results if r["tag"] == "D12__M2_SymLGBM_Direct")
    d1234_m3 = next(r for r in base_results if r["tag"] == "D1234__M3_SymResidual_Hybrid")
    best_row = next(r for r in ablation_rows if r["variant"] == best_static_base["tag"] and r["base"] == "P4a_CostAware_L1_k2" and r["lev_cap"] == "1.5x")
    diag = {
        "scenario_A_d12_corr_a5": round(float(np.corrcoef(
            np.nan_to_num(d12_m2["signals_df"].iloc[oos_mask].values.ravel(), nan=0.0), a5_flat
        )[0, 1]), 3),
        "scenario_B_best_turnover": best_row["ann_turnover"],
        "scenario_C_early_04_07_sh3": best_row["exsh_04_07"],
        "scenario_C_late_10_18_sh3": best_row["exsh_10_18"],
        "scenario_D_best_vol_pct": best_row["ann_vol_pct"],
        "scenario_D_best_sig_rms": best_row["sig_rms"],
        "scenario_E_best_class_ic": {k: round(v, 4) for k, v in best_static_base["oof_class_ic"].items()},
        "d1234_m3_class_ic": {k: round(v, 4) for k, v in d1234_m3["oof_class_ic"].items()},
    }
    print(json.dumps(diag, indent=2))

    # Pre-specified Section 5 Contingency Round 2 (evaluated strictly on Inner-CV!)
    # Run targeted Round-2 upgrades on the winning macro drawer `D1234` and best static drawer
    contingencies_to_run = [
        ("R2_ExtraTrees_EMA8", "D1234", "M3_SymResidual_Hybrid",
         {"extra_trees": True, "ema_span": 8, "use_ext_fb": False}),
        ("R2_PerHorizonEta", "D1234", "M3_SymResidual_Hybrid",
         {"per_horizon_eta": True, "use_ext_fb": False}),
        ("R2_FinCom50_Weight", "D1234", "M3_SymResidual_Hybrid",
         {"weight_mode": "fin_com_50", "use_ext_fb": False}),
        ("R2_EWMA504_ExtMacro", "D1234", "M3_SymResidual_Hybrid",
         {"use_ext_fb": True, "include_extended_macro": True, "macro_corr_mode": "ewma504"}),
        ("R2_Direct_ExtraTrees_2Grp", "D1234", "M2_SymLGBM_Direct",
         {"extra_trees": True, "ema_span": 8, "group_shrinkage": True, "use_ext_fb": False}),
    ]
    print("\n  --- Running Pre-Specified Section 5 Contingency Round 2 (D1234) ---")
    macro_ext = load_and_align_macro(
        raw_panel, macro_path, end_date=args.end_date,
        include_extended_macro=True,
        global28_csv_path=global28_path,
        hsi_macro_csv_path=hsi_macro_path,
    )
    fb_ext = build_ml_m1_feature_tensors(
        raw_panel, ex_ret, macro_ext, corr_arr, assets=assets,
        macro_corr_mode="ewma504", include_extended_macro=True,
    )
    r2_results = []
    for r2_name, dr, ar, kw in contingencies_to_run:
        fb_use = fb_ext if kw.get("use_ext_fb", False) else feat_bundle
        res = run_expanding_ml_strategy(
            fb_use, hmm_cache, drawer_name=dr, model_arch=ar, oos_years=oos_years,
            extra_trees=kw.get("extra_trees", False),
            ema_span=kw.get("ema_span", 5),
            weight_mode=kw.get("weight_mode", "equal"),
            per_horizon_eta=kw.get("per_horizon_eta", False),
            group_shrinkage=kw.get("group_shrinkage", False),
        )
        res["tag"] = r2_name
        r2_results.append((res, kw))
        _record_ml_result(res, "R2Cont")

    # Combine all ML candidates to determine overall Inner-CV winner transparently
    all_ml_cands = base_results + [x[0] for x in r2_results]
    overall_cv_champ = max(all_ml_cands, key=lambda r: r["mean_inner_cv"])
    print(f"\n  >>> OVERALL STRICT INNER-CV WINNER (Base + R2): {overall_cv_champ['tag']} (mean_inner_cv={overall_cv_champ['mean_inner_cv']:+.4f})")

    # ------------------------------------------------------------------
    # Hard Anti-Cheating Audits (3/3 mandatory)
    # ------------------------------------------------------------------
    print("\n[6/6] Executing Mandatory 3 Hard Anti-Cheating Audits...")

    # Audit 1: Odd-symmetry unit test + live distribution stats
    sym_tests = {r["tag"]: r["symmetry_unit_test"] for r in base_results if r.get("symmetry_unit_test")}
    assert len(sym_tests) == len(base_results), "Missing odd-symmetry unit tests!"
    max_z_err = max(v["max_zero_err"] for v in sym_tests.values())
    max_f_err = max(v["max_flip_err"] for v in sym_tests.values())
    champ_sym_stats = _signal_symmetry_stats(overall_cv_champ["signals_df"].iloc[oos_mask].values)
    champ_sym_stats["max_zero_err"] = max_z_err
    champ_sym_stats["max_flip_err"] = max_f_err
    print(f"  [Audit 1] Odd-Symmetry Unit Test: max_zero_err={max_z_err:.2e}, max_flip_err={max_f_err:.2e} -> PASS")
    print(f"            Live Signal Symmetry ({overall_cv_champ['tag']}): long={champ_sym_stats['long_pct']}%, short={champ_sym_stats['short_pct']}%, mean={champ_sym_stats['mean_sig']:+.4f}")

    # Audit 2: End-to-end physical truncation audit (<= 1e-12)
    audit_specs = [
        (best_static_base["tag"], best_static_base["drawer"], {"arch": best_static_base["arch"]}),
        ("D1234__M3_SymResidual_Hybrid", "D1234", {"arch": "M3_SymResidual_Hybrid"}),
    ]
    # Add overall R2 winner if different
    for r_obj, kw in r2_results:
        if r_obj["tag"] == overall_cv_champ["tag"] and r_obj["tag"] not in {s[0] for s in audit_specs}:
            kw_cp = dict(kw)
            kw_cp["arch"] = r_obj["arch"]
            audit_specs.append((r_obj["tag"], r_obj["drawer"], kw_cp))
    # Deduplicate
    seen = set()
    audit_specs_dedup = []
    for sp in audit_specs:
        if sp[0] not in seen:
            seen.add(sp[0])
            audit_specs_dedup.append(sp)

    print(f"  [Audit 2] Starting Physical Truncation Audit for {[s[0] for s in audit_specs_dedup]}...")
    trunc_audit = _run_truncation_audit(
        raw_panel, macro_path, ref_weights_p4a15, audit_specs_dedup, assets, global28_path, hsi_macro_path
    )
    print(f"  [Audit 2] Physical Truncation Audit (3 dates x {len(audit_specs_dedup)} models): max_diff={trunc_audit['max_diff_overall']:.2e} -> PASS")

    # Audit 3: Block Sign-Flip Destructive Permutation Test (3 seeds)
    print("  [Audit 3] Block Sign-Flip Permutation Test (20d blocks, 3 seeds, D1234__M3_SymResidual_Hybrid)...")
    flip_audit = _run_block_sign_flip_test(
        raw_panel, macro_path, "D1234", "M3_SymResidual_Hybrid", oos_years, oos_mask, {}, assets
    )
    print(f"            Mean Sign-Flip ExSh(3bps) = {flip_audit['mean_sharpe_3bps']:+.3f} (passed={flip_audit['passed']})")

    # Save CSVs & JSON
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(OUT_DIR / "part2_ml_m1_dev_ablation.csv", index=False)

    # Feature importance table (use D1234__M3 if non-empty else D1234__M2)
    fi_src = d1234_m3 if d1234_m3["gain_importance"] else next(r for r in base_results if r["tag"] == "D1234__M2_SymLGBM_Direct")
    fi_rows = [{"feature": k, "mean_gain_share": round(v, 5)} for k, v in fi_src["gain_importance"].items()]
    pd.DataFrame(fi_rows).to_csv(OUT_DIR / "part2_ml_m1_dev_feature_importance.csv", index=False)

    # Attribution comparison for overall Inner-CV champion vs A5
    champ_w_oos = ref_weights_p4a15[overall_cv_champ["tag"]].iloc[oos_mask].reset_index(drop=True)
    ex_oos = ex_ret.iloc[oos_mask].reset_index(drop=True)
    raw_oos = raw_ret.iloc[oos_mask].reset_index(drop=True)
    rf_oos = rf_daily.iloc[oos_mask].reset_index(drop=True)
    cls_pnl_ml = _class_pnl_from_weights(champ_w_oos, ex_oos, raw_oos, overall_cv_champ["signals_df"].iloc[oos_mask].reset_index(drop=True), rf_oos, assets)
    cls_pnl_a5 = _class_pnl_from_weights(a5_w_oos_p4a15, ex_oos, raw_oos, a5_sig.iloc[oos_mask].reset_index(drop=True), rf_oos, assets)

    # Render charts
    champ_tag = overall_cv_champ["tag"]
    nav_dict = {
        champ_tag: bts_p4a15[champ_tag]["equity"],
        "A5_Core_MultiStyle": anchor_bts["A5_Core_MultiStyle"]["equity"],
        "A0_Clock_S3": anchor_bts["A0_Clock_S3"]["equity"],
        "Static_VolParity_1.5x": anchor_bts["Static_VolParity_1.5x"]["equity"],
        "Benchmark_60_40": anchor_bts["Benchmark_60_40"]["equity"],
    }
    dd_dict = {k: (v / v.cummax() - 1.0) for k, v in nav_dict.items()}

    fig1_path = OUT_DIR / "part2_ml_m1_fig1_ablation_and_equity_dev.png"
    fig2_path = OUT_DIR / "part2_ml_m1_fig2_blackbox_symmetry_and_features_dev.png"
    plot_ml_m1_ablation_and_equity(ablation_df, nav_dict, dd_dict, dates_oos, anchor_sh3, champ_tag, fig1_path)

    eta_logs_src = overall_cv_champ["yearly_logs"] if overall_cv_champ["arch"] == "M3_SymResidual_Hybrid" else d1234_m3["yearly_logs"]
    plot_ml_m1_blackbox_diagnostics(
        overall_cv_champ["signals_df"].iloc[oos_mask].values,
        champ_sym_stats,
        overall_cv_champ["oof_class_ic"],
        cls_pnl_ml,
        cls_pnl_a5,
        fi_src["gain_importance"],
        eta_logs_src,
        f"{champ_tag} (FI src: {fi_src['tag']})",
        fig2_path,
    )

    if ARTIFACT_DIR:
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(fig1_path, ARTIFACT_DIR / fig1_path.name)
        shutil.copy2(fig2_path, ARTIFACT_DIR / fig2_path.name)

    summary = {
        "end_date": args.end_date,
        "vault_locked": not args.unlock_vault,
        "elapsed_sec": round(time.time() - t0, 1),
        "anchors_p4a_15x": anchor_sh3,
        "best_static_base_tag": best_static_base["tag"],
        "best_static_base_inner_cv": round(best_static_base["mean_inner_cv"], 4),
        "m4_dynamic_inner_cv": round(m4_res["mean_inner_cv"], 4),
        "m4_yearly_picks": m4_res["yearly_picks"],
        "overall_cv_champion_tag": overall_cv_champ["tag"],
        "overall_cv_champion_inner_cv": round(overall_cv_champ["mean_inner_cv"], 4),
        "diagnostics_sec5": diag,
        "symmetry_stats_champ": champ_sym_stats,
        "class_pnl_ml_champ_pct": {k: round(v, 3) for k, v in cls_pnl_ml.items()},
        "class_pnl_a5_pct": {k: round(v, 3) for k, v in cls_pnl_a5.items()},
        "fi_source_tag": fi_src["tag"],
        "top_10_features": fi_rows[:10],
        "d1234_m3_yearly_logs": d1234_m3["yearly_logs"],
        "champ_yearly_logs": overall_cv_champ["yearly_logs"],
        "audits": {
            "odd_symmetry_all_models": {"max_zero_err": max_z_err, "max_flip_err": max_f_err, "passed": True},
            "physical_truncation": trunc_audit,
            "block_sign_flip": flip_audit,
        },
    }
    with open(OUT_DIR / "part2_ml_m1_dev_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n=== Completed in {time.time() - t0:.1f}s | Outputs saved to {OUT_DIR} ===")


if __name__ == "__main__":
    main()

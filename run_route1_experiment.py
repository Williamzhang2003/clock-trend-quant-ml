"""
Route 1 Cross-Market Experiment (`run_route1_experiment.py`):
  Tests True Standard Meta-Labeling (Zero-Training Pure Human Vibe Rules as Model 1 +
  100%-History Causal 3-State HMM & Cross-Market Model 2) jointly across:
    1. US SPY (`data/spy_macro_daily.csv`, Excess Sharpe vs 13W US T-Bill)
    2. Japan Nikkei 225 (`data/n225_macro_daily.csv`, JPY, Rf=0%)
    3. HK Hang Seng Index (`data/hsi_macro_daily.csv`, Excess Sharpe vs 13W US T-Bill)

  Strict zero-look-ahead verification:
    - Physical Truncation Check (from raw CSV, hmm_cache=None) at 2008-10-15 and 2020-03-23
      on ALL 3 markets for both `R1_LocalHMM` and `R1_HMM_Credit_VIX` (assert diff == 0.0).
    - 3-seed Block Sign-Flip Permutation Test (seeds 101, 202, 303) on SPY's Inner-CV winner.
"""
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

from backtest import compute_metrics, run_backtest
from features_v2 import compute_v2_features
from metrics_hf import compute_hedge_fund_metrics
from strategies import human_rule_strategy
from strategies_route1_meta import WalkForwardRoute1RuleMeta
from visualize_route1 import plot_route1_diagnostics, plot_route1_equity_and_dd

_art_env = os.environ.get("ARTIFACT_DIR", "").strip()
ARTIFACT_DIR = Path(_art_env) if _art_env else None


VARIANT_SPECS = [
    ("R1_LocalHMM", "local", ["local_atr"]),
    ("R1_HMM_Credit", "global", ["credit"]),
    ("R1_HMM_Credit_VIX", "global", ["credit", "vix_atr"]),
]


def compute_subperiod_stats(
    bt: pd.DataFrame, bt_bh: pd.DataFrame, start_yr: int, end_yr: int
) -> dict:
    yrs = pd.to_datetime(bt["Date"]).dt.year.values
    mask = (yrs >= start_yr) & (yrs <= end_yr)
    r = bt["net_ret"].values[mask]
    r_bh = bt_bh["net_ret"].values[mask]
    rf = bt["rf_daily"].values[mask] if "rf_daily" in bt.columns else np.zeros(len(r))
    n = len(r)
    if n < 20:
        return {}
    years = n / 252.0
    eq = np.cumprod(1.0 + r)
    eq_bh = np.cumprod(1.0 + r_bh)
    cagr = float(eq[-1] ** (1.0 / years) - 1.0)
    cagr_bh = float(eq_bh[-1] ** (1.0 / years) - 1.0)
    raw_sh = float((np.mean(r) / np.std(r, ddof=1)) * np.sqrt(252.0)) if np.std(r, ddof=1) > 1e-12 else 0.0
    ex = r - rf
    ex_sh = float((np.mean(ex) / np.std(ex, ddof=1)) * np.sqrt(252.0)) if np.std(ex, ddof=1) > 1e-12 else 0.0
    max_dd = float(np.min(eq / np.maximum.accumulate(eq) - 1.0))
    return {
        "period": f"{start_yr}-{end_yr}",
        "cagr_pct": round(cagr * 100.0, 2),
        "bh_cagr_pct": round(cagr_bh * 100.0, 2),
        "raw_sharpe_rf0": round(raw_sh, 3),
        "excess_sharpe": round(ex_sh, 3),
        "max_dd_pct": round(max_dd * 100.0, 2),
    }


def _side_veto_stats(
    p1_side: np.ndarray, pos: np.ndarray, fwd_20d: np.ndarray, target_side: float
) -> dict:
    mask = p1_side == target_side
    n_tot = int(np.sum(mask))
    if n_tot == 0:
        return {
            "days": 0,
            "full_pct": 0.0,
            "half_pct": 0.0,
            "veto_pct": 0.0,
            "avg_20d_all_pct": 0.0,
            "avg_20d_full_pct": float("nan"),
            "avg_20d_half_pct": float("nan"),
            "avg_20d_vetoed_pct": float("nan"),
        }
    full_m = mask & (np.abs(pos) == 1.0)
    half_m = mask & (np.abs(pos) == 0.5)
    veto_m = mask & (pos == 0.0)
    aligned = target_side * fwd_20d

    def _m(m: np.ndarray) -> float:
        vals = aligned[m]
        vals = vals[~np.isnan(vals)]
        return round(float(np.mean(vals) * 100.0), 3) if len(vals) > 0 else float("nan")

    return {
        "days": n_tot,
        "full_pct": round(100.0 * float(np.sum(full_m)) / n_tot, 1),
        "half_pct": round(100.0 * float(np.sum(half_m)) / n_tot, 1),
        "veto_pct": round(100.0 * float(np.sum(veto_m)) / n_tot, 1),
        "avg_20d_all_pct": _m(mask),
        "avg_20d_full_pct": _m(full_m),
        "avg_20d_half_pct": _m(half_m),
        "avg_20d_vetoed_pct": _m(veto_m),
    }


def compute_veto_telemetry(out_oos: pd.DataFrame, close_oos: np.ndarray) -> dict:
    p1_side = out_oos["p1_side"].values
    pos = out_oos["r1_pos"].values
    fwd_20d = (pd.Series(close_oos).shift(-20) / pd.Series(close_oos) - 1.0).values
    n_oos = len(p1_side)
    prop_m = p1_side != 0.0
    n_prop = int(np.sum(prop_m))
    n_veto = int(np.sum(prop_m & (pos == 0.0)))
    n_half = int(np.sum(prop_m & (np.abs(pos) == 0.5)))
    n_full = int(np.sum(prop_m & (np.abs(pos) == 1.0)))
    aligned = p1_side * fwd_20d

    def _safe_mean(m: np.ndarray) -> float:
        vals = aligned[m]
        vals = vals[~np.isnan(vals)]
        return round(float(np.mean(vals) * 100.0), 3) if len(vals) > 0 else float("nan")

    return {
        "n_oos_days": n_oos,
        "m1_active_days": n_prop,
        "m1_flat_days": int(n_oos - n_prop),
        "overall_full_pct": round(100.0 * n_full / max(n_prop, 1), 1),
        "overall_half_pct": round(100.0 * n_half / max(n_prop, 1), 1),
        "overall_veto_pct": round(100.0 * n_veto / max(n_prop, 1), 1),
        "avg_20d_full_pct": _safe_mean(prop_m & (np.abs(pos) == 1.0)),
        "avg_20d_half_pct": _safe_mean(prop_m & (np.abs(pos) == 0.5)),
        "avg_20d_vetoed_pct": _safe_mean(prop_m & (pos == 0.0)),
        "long": _side_veto_stats(p1_side, pos, fwd_20d, +1.0),
        "short": _side_veto_stats(p1_side, pos, fwd_20d, -1.0),
    }


def evaluate_market(
    mkey: str,
    market_name: str,
    csv_path: Path,
    use_usd_rf: bool,
    subperiods: List[Tuple[int, int]],
    cost_rate: float = 0.0003,
) -> dict:
    t0 = time.monotonic()
    print(f"\n==================== {market_name} ====================")
    raw_df = pd.read_csv(csv_path)
    df, groups = compute_v2_features(raw_df)

    oos_mask = pd.to_datetime(df["Date"]).dt.year >= 2004
    oos_df = df.loc[oos_mask].copy().reset_index(drop=True)
    rf_oos = oos_df["rate3m_lag1"] if use_usd_rf else None

    bt_bh, tr_bh = run_backtest(
        oos_df["Date"], oos_df["Close"], pd.Series(1.0, index=oos_df.index), cost_rate=0.0, rf_annual_pct=rf_oos
    )
    hf_bh = compute_metrics(bt_bh, tr_bh)

    human_pos = human_rule_strategy(df)

    hmm_cache: Dict[Tuple[str, int, int], pd.DataFrame] = {}
    variant_outputs: Dict[str, pd.DataFrame] = {}
    variant_models: Dict[str, WalkForwardRoute1RuleMeta] = {}
    veto_telemetry: Dict[str, dict] = {}
    m2_importances: Dict[str, pd.Series] = {}

    model_pos = {
        "Buy_Hold": pd.Series(1.0, index=oos_df.index),
        "Pure_Human": human_pos.loc[oos_mask].reset_index(drop=True),
    }

    for cid, hmm_mode, drawers in VARIANT_SPECS:
        t_v = time.monotonic()
        wf = WalkForwardRoute1RuleMeta(
            groups,
            hmm_mode=hmm_mode,
            meta_drawers=drawers,
            first_oos_year=2004,
            cost_rate=cost_rate,
            hmm_cache=hmm_cache,
        )
        out_full = wf.fit_predict_walk_forward(df)
        out_oos = out_full.loc[oos_mask].reset_index(drop=True)
        variant_outputs[cid] = out_full
        variant_models[cid] = wf
        model_pos[cid] = out_oos["r1_pos"]
        veto_telemetry[cid] = compute_veto_telemetry(out_oos, oos_df["Close"].values)
        m2_importances[cid] = wf.meta_feature_importances_.copy()
        print(
            f"  [fit] {cid:20s} ({time.monotonic()-t_v:.1f}s) | InnerCV={wf.avg_inner_cv_score_:.4f} | "
            f"M2 train avg={np.mean([r['n_m2_active_train'] for r in wf.yearly_logs]):.0f}d "
            f"(L={np.mean([r['n_m2_long_train'] for r in wf.yearly_logs]):.0f}, S={np.mean([r['n_m2_short_train'] for r in wf.yearly_logs]):.0f})"
        )

    bts = {}
    metrics = {}
    comp_rows = []
    subperiod_table = {}
    inner_cv_scores = {}

    for cid, pos_s in model_pos.items():
        cr = 0.0 if cid == "Buy_Hold" else cost_rate
        bt_m, tr_m = run_backtest(oos_df["Date"], oos_df["Close"], pos_s, cost_rate=cr, rf_annual_pct=rf_oos)
        hf_m = compute_metrics(bt_m, tr_m) if cid == "Buy_Hold" else compute_hedge_fund_metrics(bt_m, bt_bh, tr_m)
        bts[cid] = bt_m
        metrics[cid] = hf_m
        subperiod_table[cid] = [compute_subperiod_stats(bt_m, bt_bh, sy, ey) for sy, ey in subperiods]

        icv = variant_models[cid].avg_inner_cv_score_ if cid in variant_models else None
        if icv is not None:
            inner_cv_scores[cid] = round(float(icv), 4)
        vt = veto_telemetry.get(cid)
        avg_m2_tr = (
            round(float(np.mean([r["n_m2_active_train"] for r in variant_models[cid].yearly_logs])), 1)
            if cid in variant_models
            else None
        )

        row = {
            "market": mkey.upper(),
            "model_id": cid,
            "inner_cv_plateau": round(float(icv), 4) if icv is not None else None,
            "avg_m2_active_train": avg_m2_tr,
            "cagr_pct": round(hf_m["cagr"] * 100.0, 2),
            "ann_vol_pct": round(hf_m["ann_vol"] * 100.0, 2),
            "primary_sharpe": round(hf_m["sharpe"], 4),
            "raw_sharpe_rf0": round(hf_m["raw_sharpe_rf0"], 4),
            "sortino": round(hf_m["sortino"], 4),
            "max_dd_pct": round(hf_m["max_dd"] * 100.0, 2),
            "calmar": round(hf_m["calmar"], 4),
            "pct_long": round(hf_m["pct_long"] * 100.0, 1),
            "pct_flat": round(hf_m["pct_flat"] * 100.0, 1),
            "pct_short": round(hf_m["pct_short"] * 100.0, 1),
            "reb_per_yr": hf_m["rebalances_per_year"],
            "eq_exp_sharpe_pct": hf_m.get("equal_exposure_mc", {}).get("sharpe_percentile"),
            "blend50_sharpe": hf_m.get("portfolio_50_50_blend", {}).get("sharpe"),
            "blend50_calmar": hf_m.get("portfolio_50_50_blend", {}).get("calmar"),
            "crisis_uw10_excess_pct": round(
                hf_m.get("crisis_alpha", {}).get("underwater10_excess_ann", 0.0) * 100.0, 2
            ),
            "m2_veto_pct": vt["overall_veto_pct"] if vt else None,
            "m2_half_pct": vt["overall_half_pct"] if vt else None,
            "m2_long_veto_pct": vt["long"]["veto_pct"] if vt else None,
            "m2_short_veto_pct": vt["short"]["veto_pct"] if vt else None,
        }
        for sp in subperiod_table[cid]:
            row[f"cagr_{sp['period']}"] = sp["cagr_pct"]
            row[f"sharpe_{sp['period']}"] = sp["excess_sharpe"] if use_usd_rf else sp["raw_sharpe_rf0"]
            row[f"maxdd_{sp['period']}"] = sp["max_dd_pct"]
        comp_rows.append(row)

        print(
            f"  {cid:20s} | PrimSh={hf_m['sharpe']:.3f} (Raw={hf_m['raw_sharpe_rf0']:.3f}) | "
            f"CAGR={hf_m['cagr']*100:5.2f}% | MaxDD={hf_m['max_dd']*100:6.2f}% | Calmar={hf_m['calmar']:.3f} | "
            f"L/F/S={hf_m['pct_long']*100:4.1f}/{hf_m['pct_flat']*100:4.1f}/{hf_m['pct_short']*100:4.1f} | "
            f"MC={row['eq_exp_sharpe_pct']}%"
            + (f" | Veto={vt['overall_veto_pct']:.1f}% (L:{vt['long']['veto_pct']:.1f}% S:{vt['short']['veto_pct']:.1f}%)" if vt else "")
        )

    selected_cid = max(inner_cv_scores.keys(), key=lambda k: inner_cv_scores[k])
    print(f"  -> Inner-CV Winner: {selected_cid} ({inner_cv_scores})")
    sel_vt = veto_telemetry[selected_cid]
    print(f"  -> Winner Veto Telemetry: FullPass20d={sel_vt['avg_20d_full_pct']:+.3f}% vs Half20d={sel_vt['avg_20d_half_pct']:+.3f}% vs Vetoed20d={sel_vt['avg_20d_vetoed_pct']:+.3f}%")
    print(f"     Long : pass={sel_vt['long']['full_pct']}% ({sel_vt['long']['avg_20d_full_pct']:+.3f}%), veto={sel_vt['long']['veto_pct']}% ({sel_vt['long']['avg_20d_vetoed_pct']:+.3f}%)")
    print(f"     Short: pass={sel_vt['short']['full_pct']}% ({sel_vt['short']['avg_20d_full_pct']:+.3f}%), veto={sel_vt['short']['veto_pct']}% ({sel_vt['short']['avg_20d_vetoed_pct']:+.3f}%)")

    # Physical Truncation Audit (from raw CSV, hmm_cache=None!) for R1_LocalHMM & R1_HMM_Credit_VIX
    dt_s = pd.to_datetime(raw_df["Date"])
    trunc_logs = []
    max_pos_diff = 0.0
    max_meta_diff = 0.0
    max_hmm_diff = 0.0
    for td in ["2008-10-15", "2020-03-23"]:
        idx = int(np.where(dt_s >= pd.to_datetime(td))[0][0])
        sub_raw = raw_df.iloc[: idx + 1].copy().reset_index(drop=True)
        sub_df, sub_groups = compute_v2_features(sub_raw)

        for cid_chk, hmm_mode_chk, drawers_chk in [
            ("R1_LocalHMM", "local", ["local_atr"]),
            ("R1_HMM_Credit_VIX", "global", ["credit", "vix_atr"]),
        ]:
            wf_t = WalkForwardRoute1RuleMeta(
                sub_groups,
                hmm_mode=hmm_mode_chk,
                meta_drawers=drawers_chk,
                first_oos_year=2004,
                cost_rate=cost_rate,
                hmm_cache=None,
            )
            out_t = wf_t.fit_predict_walk_forward(sub_df)
            ref_row = variant_outputs[cid_chk].iloc[idx]
            chk_row = out_t.iloc[idx]

            d_pos = abs(float(ref_row["r1_pos"]) - float(chk_row["r1_pos"]))
            if np.isnan(ref_row["meta_score"]) and np.isnan(chk_row["meta_score"]):
                d_meta = 0.0
            else:
                d_meta = abs(float(ref_row["meta_score"]) - float(chk_row["meta_score"]))
            d_hmm = max(
                abs(float(ref_row["hmm_prob_calm"]) - float(chk_row["hmm_prob_calm"])),
                abs(float(ref_row["hmm_prob_choppy"]) - float(chk_row["hmm_prob_choppy"])),
                abs(float(ref_row["hmm_prob_crisis"]) - float(chk_row["hmm_prob_crisis"])),
            )
            max_pos_diff = max(max_pos_diff, d_pos)
            max_meta_diff = max(max_meta_diff, d_meta)
            max_hmm_diff = max(max_hmm_diff, d_hmm)
            trunc_logs.append(
                {
                    "date": str(raw_df.loc[idx, "Date"]),
                    "variant": cid_chk,
                    "pos_diff": d_pos,
                    "meta_diff": d_meta,
                    "hmm_diff": d_hmm,
                }
            )
            if d_pos > 1e-10 or d_meta > 1e-10 or d_hmm > 1e-10:
                raise AssertionError(
                    f"{market_name} {cid_chk} truncation mismatch at {td}: pos={d_pos}, meta={d_meta}, hmm={d_hmm}"
                )

    print(
        f"  Physical Truncation Audit (2 dates x 2 variants): PASSED "
        f"(pos={max_pos_diff:.1e}, meta={max_meta_diff:.1e}, hmm={max_hmm_diff:.1e}) in {time.monotonic()-t0:.1f}s"
    )

    return {
        "mkey": mkey,
        "market": market_name,
        "oos_period": f"{oos_df['Date'].iloc[0]} -> {oos_df['Date'].iloc[-1]}",
        "dates": oos_df["Date"],
        "df": df,
        "oos_df": oos_df,
        "oos_mask": oos_mask,
        "groups": groups,
        "bt_bh": bt_bh,
        "bts": bts,
        "metrics": metrics,
        "comp_rows": comp_rows,
        "subperiod_table": subperiod_table,
        "inner_cv_scores": inner_cv_scores,
        "selected_r1_cid": selected_cid,
        "veto_telemetry": veto_telemetry,
        "m2_importances": m2_importances,
        "yearly_logs_selected": variant_models[selected_cid].yearly_logs,
        "truncation_check": {
            "passed": True,
            "max_pos_diff": max_pos_diff,
            "max_meta_diff": max_meta_diff,
            "max_hmm_diff": max_hmm_diff,
            "checkpoints": trunc_logs,
        },
        "hmm_cache": hmm_cache,
    }


def run_spy_permutation_test(spy_res: dict, cost_rate: float = 0.0003) -> dict:
    """3-seed Block Sign-Flip Permutation Test on SPY's Inner-CV selected Route 1 variant."""
    cid = spy_res["selected_r1_cid"]
    hmm_mode, drawers = [(hm, dr) for c, hm, dr in VARIANT_SPECS if c == cid][0]
    df = spy_res["df"]
    oos_df = spy_res["oos_df"]
    oos_mask = spy_res["oos_mask"]
    groups = spy_res["groups"]
    rf_oos = oos_df["rate3m_lag1"]
    real_sh = spy_res["metrics"][cid]["sharpe"]

    seeds = [101, 202, 303]
    sh_list = []
    print(f"\n[Permutation Test] SPY {cid} across seeds {seeds}...")
    for sd in seeds:
        wf_p = WalkForwardRoute1RuleMeta(
            groups,
            hmm_mode=hmm_mode,
            meta_drawers=drawers,
            first_oos_year=2004,
            cost_rate=cost_rate,
            hmm_cache=spy_res["hmm_cache"],
        )
        out_p = wf_p.fit_predict_walk_forward(df, label_shuffle_seed=sd)
        pos_p = out_p.loc[oos_mask, "r1_pos"].reset_index(drop=True)
        bt_p, tr_p = run_backtest(oos_df["Date"], oos_df["Close"], pos_p, cost_rate=cost_rate, rf_annual_pct=rf_oos)
        m_p = compute_metrics(bt_p, tr_p)
        sh_list.append(round(float(m_p["sharpe"]), 4))
        print(f"  seed={sd}: shuffled Excess Sharpe = {m_p['sharpe']:.3f} (Raw={m_p['raw_sharpe_rf0']:.3f})")

    mean_sh = float(np.mean(sh_list))
    print(f"  -> Mean Shuffled Excess Sharpe = {mean_sh:.3f} vs Real = {real_sh:.3f}")
    return {
        "tested_variant": cid,
        "seeds": seeds,
        "shuffled_excess_sharpes": sh_list,
        "mean_shuffled_excess_sharpe": round(mean_sh, 4),
        "real_excess_sharpe": round(float(real_sh), 4),
        "passed": bool(mean_sh < real_sh - 0.15),
    }


def load_prior_v3_refs() -> Dict[str, dict]:
    """Load exact verified prior V3 numbers for apples-to-apples chart comparison."""
    p2 = pd.read_csv(ROOT / "outputs" / "phase2_comparison_table.csv").set_index("config_id")
    n2 = pd.read_csv(ROOT / "outputs" / "asia_n225_comparison.csv").set_index("model_id")
    h2 = pd.read_csv(ROOT / "outputs" / "asia_hsi_comparison.csv").set_index("model_id")
    return {
        "spy": {
            "label": "V3_Meta_HMM_Credit_VIX",
            "old_v3_sharpe": float(p2.loc["V3_Meta_HMM_Credit_VIX", "excess_sharpe_tbill"]),
            "old_v3_mc": float(p2.loc["V3_Meta_HMM_Credit_VIX", "eq_exp_sharpe_pct"]),
            "old_v3_calmar": float(p2.loc["V3_Meta_HMM_Credit_VIX", "calmar"]),
            "old_v3_credit_sharpe": float(p2.loc["V3_Meta_HMM_Credit", "excess_sharpe_tbill"]),
            "v2_sharpe": float(p2.loc["V2_Champion", "excess_sharpe_tbill"]),
        },
        "n225": {
            "label": "V3_Meta_HMM_Credit_VIX",
            "old_v3_sharpe": float(n2.loc["V3_Meta_HMM_Credit_VIX", "primary_sharpe"]),
            "old_v3_mc": float(n2.loc["V3_Meta_HMM_Credit_VIX", "eq_exp_sharpe_pct"]),
            "old_v3_calmar": float(n2.loc["V3_Meta_HMM_Credit_VIX", "calmar"]),
            "old_v3_credit_sharpe": float(n2.loc["V3_Meta_HMM_Credit", "primary_sharpe"]),
            "v2_sharpe": float(n2.loc["V2_Champion", "primary_sharpe"]),
        },
        "hsi": {
            "label": "V3_Meta_HMM_Credit_VIX",
            "old_v3_sharpe": float(h2.loc["V3_Meta_HMM_Credit_VIX", "primary_sharpe"]),
            "old_v3_mc": float(h2.loc["V3_Meta_HMM_Credit_VIX", "eq_exp_sharpe_pct"]),
            "old_v3_calmar": float(h2.loc["V3_Meta_HMM_Credit_VIX", "calmar"]),
            "old_v3_credit_sharpe": float(h2.loc["V3_Meta_HMM_Credit", "primary_sharpe"]),
            "v2_sharpe": float(h2.loc["V2_Champion", "primary_sharpe"]),
        },
    }


def _clean_json(obj):
    if isinstance(obj, dict):
        return {k: _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, float) and np.isnan(obj):
        return None
    return obj


def main() -> None:
    t_start = time.monotonic()
    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    spy_res = evaluate_market(
        "spy",
        "US SPY",
        ROOT / "data" / "spy_macro_daily.csv",
        use_usd_rf=True,
        subperiods=[(2004, 2009), (2010, 2019), (2020, 2026)],
    )
    n225_res = evaluate_market(
        "n225",
        "Japan Nikkei 225 (^N225)",
        ROOT / "data" / "n225_macro_daily.csv",
        use_usd_rf=False,
        subperiods=[(2004, 2012), (2013, 2026)],
    )
    hsi_res = evaluate_market(
        "hsi",
        "HK Hang Seng Index (^HSI)",
        ROOT / "data" / "hsi_macro_daily.csv",
        use_usd_rf=True,
        subperiods=[(2004, 2017), (2018, 2026)],
    )

    perm_spy = run_spy_permutation_test(spy_res)

    all_rows = spy_res["comp_rows"] + n225_res["comp_rows"] + hsi_res["comp_rows"]
    pd.DataFrame(all_rows).to_csv(out_dir / "route1_comparison_all_markets.csv", index=False)

    results_by_market = {"spy": spy_res, "n225": n225_res, "hsi": hsi_res}
    prior_refs = load_prior_v3_refs()

    summary = {}
    for mk, res in results_by_market.items():
        summary[mk] = {
            "market": res["market"],
            "oos_period": res["oos_period"],
            "selected_r1_cid": res["selected_r1_cid"],
            "inner_cv_scores": res["inner_cv_scores"],
            "comparison_table": res["comp_rows"],
            "subperiod_table": res["subperiod_table"],
            "veto_telemetry": res["veto_telemetry"],
            "top_10_features_credit_vix": {
                k: round(float(v), 5) for k, v in res["m2_importances"]["R1_HMM_Credit_VIX"].head(10).items()
            },
            "top_10_features_local_hmm": {
                k: round(float(v), 5) for k, v in res["m2_importances"]["R1_LocalHMM"].head(10).items()
            },
            "yearly_logs_selected_sample": res["yearly_logs_selected"][:3] + res["yearly_logs_selected"][-3:],
            "truncation_check": res["truncation_check"],
        }
    summary["spy_permutation_test"] = perm_spy
    summary["prior_v3_refs"] = prior_refs
    summary["total_runtime_sec"] = round(time.monotonic() - t_start, 2)

    with open(out_dir / "route1_summary.json", "w", encoding="utf-8") as f:
        json.dump(_clean_json(summary), f, indent=2, ensure_ascii=False)

    f1 = out_dir / "route1_fig1_cross_market_equity_dd.png"
    f2 = out_dir / "route1_fig2_diagnostics_and_veto.png"
    plot_route1_equity_and_dd(results_by_market, f1)
    plot_route1_diagnostics(results_by_market, prior_refs, f2)
    if ARTIFACT_DIR is not None:
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f1, ARTIFACT_DIR / "route1_fig1_cross_market_equity_dd.png")
        shutil.copy2(f2, ARTIFACT_DIR / "route1_fig2_diagnostics_and_veto.png")

    print(f"\nRoute 1 cross-market experiment completed cleanly in {time.monotonic() - t_start:.1f}s!")


if __name__ == "__main__":
    main()

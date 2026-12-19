"""
Controlled Cross-Market Ablation for the 3 Route 1 Upgrades (`run_r1_three_upgrades.py`):
  1. Local Country Macro for Japan (USD/JPY + MOF JGB + US-JP spread) & HK (USD/CNY + USD/HKD +
     Shanghai Composite + optional HKMA HIBOR/Aggregate Balance)
  2. Idle cash earns 13-week US T-Bill (`cash_earns_rf=True`), evaluated under Excess Sharpe
     over 13-week US T-Bill across SPY, N225, and HSI (note USD-collateral/FX-hedged convention for N225)
  3. Full Override Authority Model 2 over Zero-Training Pure Human Rules ONLY
     (Confirm / Veto / Reverse L<->S / Solo-Enter Flat->L/S)

Strict zero-look-ahead verification:
  - Physical Truncation Audits (2008-10-15 & 2020-03-23, from raw CSV, hmm_cache=None)
    on ALL 3 markets for `R1_FullAuth_CountryMacro_TBill` (assert diff == 0.0)
  - 3-seed Block Sign-Flip Permutation Test (seeds 101, 202, 303) on SPY FullAuth CountryMacro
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
from features_local_macro import compute_local_macro_features
from metrics_hf import compute_hedge_fund_metrics
from strategies import human_rule_strategy
from strategies_route1_fullauth import WalkForwardRuleM1FlexibleMeta
from strategies_v2 import WalkForwardEnsembleV2
from visualize_r1_upgrades import plot_r1_upgrades_ablation, plot_r1_upgrades_equity_dd

_art_env = os.environ.get("ARTIFACT_DIR", "").strip()
ARTIFACT_DIR = Path(_art_env) if _art_env else None


def compute_subperiod_stats(
    bt: pd.DataFrame, start_yr: int, end_yr: int
) -> dict:
    yrs = pd.to_datetime(bt["Date"]).dt.year.values
    mask = (yrs >= start_yr) & (yrs <= end_yr)
    r = bt["net_ret"].values[mask]
    rf = bt["rf_daily"].values[mask]
    n = len(r)
    if n < 20:
        return {}
    years = n / 252.0
    eq = np.cumprod(1.0 + r)
    cagr = float(eq[-1] ** (1.0 / years) - 1.0)
    raw_sh = float((np.mean(r) / np.std(r, ddof=1)) * np.sqrt(252.0)) if np.std(r, ddof=1) > 1e-12 else 0.0
    ex = r - rf
    ex_sh = float((np.mean(ex) / np.std(ex, ddof=1)) * np.sqrt(252.0)) if np.std(ex, ddof=1) > 1e-12 else 0.0
    max_dd = float(np.min(eq / np.maximum.accumulate(eq) - 1.0))
    return {
        "period": f"{start_yr}-{end_yr}",
        "cagr_pct": round(cagr * 100.0, 2),
        "raw_sharpe_rf0": round(raw_sh, 3),
        "excess_sharpe": round(ex_sh, 3),
        "max_dd_pct": round(max_dd * 100.0, 2),
    }


def compute_override_telemetry(p1_pos: np.ndarray, m2_pos: np.ndarray, close_oos: np.ndarray) -> dict:
    """Complete 3x3 (M1_side x M2_side) action matrix + forward 20d return telemetry."""
    s1 = np.sign(p1_pos)
    s2 = np.sign(m2_pos)
    fwd_20d = (pd.Series(close_oos).shift(-20) / pd.Series(close_oos) - 1.0).values
    n = len(s1)

    labels = {1.0: "Long", 0.0: "Flat", -1.0: "Short"}
    matrix_3x3 = {}
    for v1 in (1.0, 0.0, -1.0):
        for v2 in (1.0, 0.0, -1.0):
            key = f"M1_{labels[v1]}__M2_{labels[v2]}"
            mask = (s1 == v1) & (s2 == v2)
            cnt = int(np.sum(mask))
            if cnt > 0 and v2 != 0.0:
                vals = (v2 * fwd_20d)[mask]
                vals = vals[~np.isnan(vals)]
                avg_r = round(float(np.mean(vals) * 100.0), 3) if len(vals) > 0 else None
            elif cnt > 0 and v2 == 0.0:
                # For Flat, show raw market 20d return so user sees what M2 dodged/missed
                vals = fwd_20d[mask]
                vals = vals[~np.isnan(vals)]
                avg_r = round(float(np.mean(vals) * 100.0), 3) if len(vals) > 0 else None
            else:
                avg_r = None
            matrix_3x3[key] = {
                "days": cnt,
                "pct": round(100.0 * cnt / max(n, 1), 2),
                "avg_20d_aligned_or_mkt_pct": avg_r,
            }

    def _agg(mask: np.ndarray, use_m2_sign: bool = True) -> dict:
        cnt = int(np.sum(mask))
        if cnt == 0:
            return {"days": 0, "pct": 0.0, "avg_20d_pct": None}
        rets = ((s2 * fwd_20d) if use_m2_sign else (s1 * fwd_20d))[mask]
        rets = rets[~np.isnan(rets)]
        return {
            "days": cnt,
            "pct": round(100.0 * cnt / max(n, 1), 2),
            "avg_20d_pct": round(float(np.mean(rets) * 100.0), 3) if len(rets) > 0 else None,
        }

    confirm_m = (s1 != 0.0) & (s2 == s1)
    veto_m = (s1 != 0.0) & (s2 == 0.0)
    rev_l2s_m = (s1 > 0.0) & (s2 < 0.0)
    rev_s2l_m = (s1 < 0.0) & (s2 > 0.0)
    reverse_m = rev_l2s_m | rev_s2l_m
    solo_f2l_m = (s1 == 0.0) & (s2 > 0.0)
    solo_f2s_m = (s1 == 0.0) & (s2 < 0.0)
    solo_m = solo_f2l_m | solo_f2s_m
    stay_flat_m = (s1 == 0.0) & (s2 == 0.0)

    return {
        "n_oos_days": n,
        "matrix_3x3": matrix_3x3,
        "action_summary": {
            "confirm": _agg(confirm_m, use_m2_sign=True),
            "veto": _agg(veto_m, use_m2_sign=False),  # M1's avoided 20d return
            "reverse": _agg(reverse_m, use_m2_sign=True),
            "reverse_L2S": _agg(rev_l2s_m, use_m2_sign=True),
            "reverse_S2L": _agg(rev_s2l_m, use_m2_sign=True),
            "solo_entry": _agg(solo_m, use_m2_sign=True),
            "solo_Flat2L": _agg(solo_f2l_m, use_m2_sign=True),
            "solo_Flat2S": _agg(solo_f2s_m, use_m2_sign=True),
            "stay_flat": {"days": int(np.sum(stay_flat_m)), "pct": round(100.0 * float(np.sum(stay_flat_m)) / max(n, 1), 2)},
        },
    }


def evaluate_market(
    mkey: str,
    market_name: str,
    csv_path: Path,
    subperiods: List[Tuple[int, int]],
    cost_rate: float = 0.0003,
) -> dict:
    t0 = time.monotonic()
    print(f"\n==================== {market_name} ====================")
    raw_df = pd.read_csv(csv_path)
    df, groups = compute_local_macro_features(raw_df, market=mkey)
    print(f"  Country macro drawer ({len(groups['country_macro'])} cols): {groups['country_macro']}")
    if groups["optional_nan_cols"]:
        print(f"  Optional HKMA cols (NaN-tolerant): {groups['optional_nan_cols']}")

    oos_mask = pd.to_datetime(df["Date"]).dt.year >= 2004
    oos_df = df.loc[oos_mask].copy().reset_index(drop=True)
    rf_oos = oos_df["rate3m_lag1"]

    bt_bh, tr_bh = run_backtest(
        oos_df["Date"], oos_df["Close"], pd.Series(1.0, index=oos_df.index),
        cost_rate=0.0, rf_annual_pct=rf_oos, cash_earns_rf=False,
    )
    human_pos = human_rule_strategy(df)
    human_oos = human_pos.loc[oos_mask].reset_index(drop=True)

    hmm_cache: Dict[Tuple[str, int, int], pd.DataFrame] = {}

    model_specs = [
        ("R1_Veto_LocalHMM_Cash0", "veto_only", "local", False),
        ("R1_Veto_LocalHMM_TBill", "veto_only", "local", True),
        ("R1_Veto_CountryMacro_TBill", "veto_only", "country_macro", True),
        ("R1_FullAuth_LocalHMM_TBill", "full_override", "local", True),
        ("R1_FullAuth_CountryMacro_TBill", "full_override", "country_macro", True),
    ]

    model_outputs = {}
    model_models = {}
    run_configs = [
        ("Buy_Hold", pd.Series(1.0, index=oos_df.index), 0.0, False),
        ("Pure_Human_Cash0", human_oos, cost_rate, False),
        ("Pure_Human_TBill", human_oos, cost_rate, True),
    ]

    for cid, auth, hmode, cash_rf in model_specs:
        t_m = time.monotonic()
        wf = WalkForwardRuleM1FlexibleMeta(
            market=mkey,
            feature_groups=groups,
            authority=auth,
            hmm_mode=hmode,
            cash_earns_rf=cash_rf,
            first_oos_year=2004,
            cost_rate=cost_rate,
            hmm_cache=hmm_cache,
        )
        out_full = wf.fit_predict_walk_forward(df)
        out_oos = out_full.loc[oos_mask].reset_index(drop=True)
        model_outputs[cid] = out_full
        model_models[cid] = wf
        run_configs.append((cid, out_oos["pos"], cost_rate, cash_rf))
        print(
            f"  [fit] {cid:32s} ({time.monotonic()-t_m:.1f}s) | InnerCV={wf.avg_inner_cv_score_:.4f} | "
            f"train_avg={np.mean([r['n_train'] for r in wf.yearly_logs]):.0f}d"
        )

    if mkey == "spy":
        t_v2 = time.monotonic()
        wf_v2 = WalkForwardEnsembleV2(groups["vibe"] + groups["credit"], groups, first_oos_year=2004, cost_rate=cost_rate)
        v2_pos, _ = wf_v2.fit_predict_walk_forward(df)
        run_configs.append(("V2_Champion_TBill", v2_pos.loc[oos_mask].reset_index(drop=True), cost_rate, True))
        print(f"  [fit] {'V2_Champion_TBill':32s} ({time.monotonic()-t_v2:.1f}s) | InnerCV={wf_v2.avg_inner_cv_score_:.4f}")

    bts = {}
    metrics = {}
    comp_rows = []
    subperiod_table = {}
    override_telemetry = {}
    m2_importances = {}

    for cid, pos_s, cr, cash_rf in run_configs:
        bt_m, tr_m = run_backtest(
            oos_df["Date"], oos_df["Close"], pos_s,
            cost_rate=cr, rf_annual_pct=rf_oos, cash_earns_rf=cash_rf,
        )
        hf_m = (
            compute_metrics(bt_m, tr_m)
            if cid == "Buy_Hold"
            else compute_hedge_fund_metrics(bt_m, bt_bh, tr_m, cash_earns_rf=cash_rf)
        )
        bts[cid] = bt_m
        metrics[cid] = hf_m
        subperiod_table[cid] = [compute_subperiod_stats(bt_m, sy, ey) for sy, ey in subperiods]

        icv = model_models[cid].avg_inner_cv_score_ if cid in model_models else None
        if cid in model_models:
            m2_importances[cid] = model_models[cid].meta_feature_importances_.copy()
            if model_models[cid].authority == "full_override":
                override_telemetry[cid] = compute_override_telemetry(
                    human_oos.values, pos_s.values, oos_df["Close"].values
                )

        row = {
            "market": mkey.upper(),
            "model_id": cid,
            "cash_earns_rf": cash_rf,
            "inner_cv": round(float(icv), 4) if icv is not None else None,
            "cagr_pct": round(hf_m["cagr"] * 100.0, 2),
            "ann_vol_pct": round(hf_m["ann_vol"] * 100.0, 2),
            "excess_sharpe": round(hf_m["sharpe"], 4),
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
        }
        for sp in subperiod_table[cid]:
            row[f"cagr_{sp['period']}"] = sp["cagr_pct"]
            row[f"exsh_{sp['period']}"] = sp["excess_sharpe"]
            row[f"maxdd_{sp['period']}"] = sp["max_dd_pct"]
        comp_rows.append(row)

        print(
            f"  {cid:32s} | ExSh={hf_m['sharpe']:.3f} (Raw={hf_m['raw_sharpe_rf0']:.3f}) | "
            f"CAGR={hf_m['cagr']*100:5.2f}% | MaxDD={hf_m['max_dd']*100:6.2f}% | Calmar={hf_m['calmar']:.3f} | "
            f"L/F/S={hf_m['pct_long']*100:4.1f}/{hf_m['pct_flat']*100:4.1f}/{hf_m['pct_short']*100:4.1f} | "
            f"MC={row['eq_exp_sharpe_pct']}%"
        )

    ov_main = override_telemetry["R1_FullAuth_CountryMacro_TBill"]["action_summary"]
    print(
        "  -> FullAuth CountryMacro 3x3 Summary: "
        f"Confirm={ov_main['confirm']['pct']}% ({ov_main['confirm']['avg_20d_pct']}%) | "
        f"Veto={ov_main['veto']['pct']}% (avoided {ov_main['veto']['avg_20d_pct']}%) | "
        f"Rev={ov_main['reverse']['pct']}% (L2S:{ov_main['reverse_L2S']['pct']}%, S2L:{ov_main['reverse_S2L']['pct']}%) | "
        f"Solo={ov_main['solo_entry']['pct']}% (F2L:{ov_main['solo_Flat2L']['pct']}%, F2S:{ov_main['solo_Flat2S']['pct']}%)"
    )

    # Physical Truncation Audit (from raw CSV, hmm_cache=None!) for R1_FullAuth_CountryMacro_TBill
    dt_s = pd.to_datetime(raw_df["Date"])
    trunc_logs = []
    max_pos_d = max_sc_d = max_hmm_d = 0.0
    ref_out = model_outputs["R1_FullAuth_CountryMacro_TBill"]
    for td in ["2008-10-15", "2020-03-23"]:
        idx = int(np.where(dt_s >= pd.to_datetime(td))[0][0])
        sub_raw = raw_df.iloc[: idx + 1].copy().reset_index(drop=True)
        sub_df, sub_groups = compute_local_macro_features(sub_raw, market=mkey)
        wf_t = WalkForwardRuleM1FlexibleMeta(
            market=mkey,
            feature_groups=sub_groups,
            authority="full_override",
            hmm_mode="country_macro",
            cash_earns_rf=True,
            first_oos_year=2004,
            cost_rate=cost_rate,
            hmm_cache=None,
        )
        out_t = wf_t.fit_predict_walk_forward(sub_df)
        d_pos = abs(float(ref_out.iloc[idx]["pos"]) - float(out_t.iloc[idx]["pos"]))
        d_sc = abs(float(ref_out.iloc[idx]["score"]) - float(out_t.iloc[idx]["score"]))
        d_hmm = max(
            abs(float(ref_out.iloc[idx]["hmm_prob_calm"]) - float(out_t.iloc[idx]["hmm_prob_calm"])),
            abs(float(ref_out.iloc[idx]["hmm_prob_choppy"]) - float(out_t.iloc[idx]["hmm_prob_choppy"])),
            abs(float(ref_out.iloc[idx]["hmm_prob_crisis"]) - float(out_t.iloc[idx]["hmm_prob_crisis"])),
        )
        max_pos_d = max(max_pos_d, d_pos)
        max_sc_d = max(max_sc_d, d_sc)
        max_hmm_d = max(max_hmm_d, d_hmm)
        trunc_logs.append({"date": str(raw_df.loc[idx, "Date"]), "pos_diff": d_pos, "score_diff": d_sc, "hmm_diff": d_hmm})
        if d_pos > 1e-10 or d_sc > 1e-10 or d_hmm > 1e-10:
            raise AssertionError(f"{market_name} truncation mismatch at {td}: pos={d_pos}, sc={d_sc}, hmm={d_hmm}")

    print(
        f"  Physical Truncation Audit (FullAuth CountryMacro, 2 dates): PASSED "
        f"(pos={max_pos_d:.1e}, score={max_sc_d:.1e}, hmm={max_hmm_d:.1e}) in {time.monotonic()-t0:.1f}s"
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
        "bts": bts,
        "metrics": metrics,
        "comp_rows": comp_rows,
        "subperiod_table": subperiod_table,
        "override_telemetry": override_telemetry,
        "m2_importances": m2_importances,
        "country_macro_cols": groups["country_macro"],
        "optional_nan_cols": groups["optional_nan_cols"],
        "truncation_check": {
            "passed": True,
            "max_pos_diff": max_pos_d,
            "max_score_diff": max_sc_d,
            "max_hmm_diff": max_hmm_d,
            "checkpoints": trunc_logs,
        },
        "hmm_cache": hmm_cache,
    }


def run_spy_permutation_test(spy_res: dict, cost_rate: float = 0.0003) -> dict:
    df = spy_res["df"]
    oos_df = spy_res["oos_df"]
    oos_mask = spy_res["oos_mask"]
    groups = spy_res["groups"]
    rf_oos = oos_df["rate3m_lag1"]
    cid = "R1_FullAuth_CountryMacro_TBill"
    real_sh = spy_res["metrics"][cid]["sharpe"]
    seeds = [101, 202, 303]
    sh_list = []
    print(f"\n[Permutation Test] SPY {cid} across seeds {seeds}...")
    for sd in seeds:
        wf_p = WalkForwardRuleM1FlexibleMeta(
            market="spy",
            feature_groups=groups,
            authority="full_override",
            hmm_mode="country_macro",
            cash_earns_rf=True,
            first_oos_year=2004,
            cost_rate=cost_rate,
            hmm_cache=spy_res["hmm_cache"],
        )
        out_p = wf_p.fit_predict_walk_forward(df, label_shuffle_seed=sd)
        pos_p = out_p.loc[oos_mask, "pos"].reset_index(drop=True)
        bt_p, tr_p = run_backtest(
            oos_df["Date"], oos_df["Close"], pos_p,
            cost_rate=cost_rate, rf_annual_pct=rf_oos, cash_earns_rf=True,
        )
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


def main() -> None:
    t_start = time.monotonic()
    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    spy_res = evaluate_market(
        "spy", "US SPY", ROOT / "data" / "spy_macro_daily.csv", [(2004, 2009), (2010, 2019), (2020, 2026)]
    )
    n225_res = evaluate_market(
        "n225", "Japan Nikkei 225 (^N225)", ROOT / "data" / "n225_local_macro_daily.csv", [(2004, 2012), (2013, 2026)]
    )
    hsi_res = evaluate_market(
        "hsi", "HK Hang Seng Index (^HSI)", ROOT / "data" / "hsi_local_macro_daily.csv", [(2004, 2017), (2018, 2026)]
    )

    perm_spy = run_spy_permutation_test(spy_res)

    all_rows = spy_res["comp_rows"] + n225_res["comp_rows"] + hsi_res["comp_rows"]
    pd.DataFrame(all_rows).to_csv(out_dir / "r1_upgrades_comparison.csv", index=False)

    results_by_market = {"spy": spy_res, "n225": n225_res, "hsi": hsi_res}
    summary = {}
    for mk, res in results_by_market.items():
        summary[mk] = {
            "market": res["market"],
            "oos_period": res["oos_period"],
            "country_macro_cols": res["country_macro_cols"],
            "optional_nan_cols": res["optional_nan_cols"],
            "comparison_table": res["comp_rows"],
            "subperiod_table": res["subperiod_table"],
            "override_telemetry": res["override_telemetry"],
            "top_10_features_fullauth_country": {
                k: round(float(v), 5)
                for k, v in res["m2_importances"]["R1_FullAuth_CountryMacro_TBill"].head(10).items()
            },
            "top_10_features_fullauth_local": {
                k: round(float(v), 5)
                for k, v in res["m2_importances"]["R1_FullAuth_LocalHMM_TBill"].head(10).items()
            },
            "truncation_check": res["truncation_check"],
        }
    summary["spy_permutation_test"] = perm_spy
    summary["total_runtime_sec"] = round(time.monotonic() - t_start, 2)

    with open(out_dir / "r1_upgrades_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    f1 = out_dir / "r1_upgrades_fig1_equity_dd.png"
    f2 = out_dir / "r1_upgrades_fig2_ablation_and_override.png"
    plot_r1_upgrades_equity_dd(results_by_market, f1)
    plot_r1_upgrades_ablation(results_by_market, f2)
    if ARTIFACT_DIR is not None:
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f1, ARTIFACT_DIR / "r1_upgrades_fig1_equity_dd.png")
        shutil.copy2(f2, ARTIFACT_DIR / "r1_upgrades_fig2_ablation_and_override.png")

    print(f"\nAll 3 Route 1 Upgrades completed cleanly in {time.monotonic() - t_start:.1f}s!")


if __name__ == "__main__":
    main()

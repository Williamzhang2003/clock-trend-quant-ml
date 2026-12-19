"""
Zero-Tuning Cross-Market Blind Transfer Test on Nikkei 225 (^N225) & Hang Seng Index (^HSI):
  - Uses EXACT frozen Phase 1 & Phase 2 code/hyperparameters (NO market-specific tuning!)
  - Currency-consistent risk-free rate:
      * ^N225 (JPY): Rf = 0% (ZIRP/NIRP)
      * ^HSI  (HKD pegged to USD): Excess Sharpe over 13-week T-Bill + Raw Sharpe (Rf=0)
  - Runs 6 frozen models per market + sub-period breakdown + Model 1 proposal telemetry +
    2-checkpoint physical truncation sanity check (`0.0` look-ahead bias under Asian t-1 alignment).
"""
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

from backtest import compute_metrics, run_backtest
from features_v2 import compute_v2_features
from metrics_hf import compute_hedge_fund_metrics
from strategies import human_rule_strategy
from strategies_v2 import WalkForwardEnsembleV2
from strategies_v3_meta import WalkForwardMetaV3
from visualize_asia import plot_asia_equity_and_drawdown, plot_cross_market_diagnosis

_art_env = os.environ.get("ARTIFACT_DIR", "").strip()
ARTIFACT_DIR = Path(_art_env) if _art_env else None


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
    max_dd_bh = float(np.min(eq_bh / np.maximum.accumulate(eq_bh) - 1.0))
    return {
        "period": f"{start_yr}-{end_yr}",
        "cagr_pct": round(cagr * 100.0, 2),
        "bh_cagr_pct": round(cagr_bh * 100.0, 2),
        "raw_sharpe_rf0": round(raw_sh, 3),
        "excess_sharpe": round(ex_sh, 3),
        "max_dd_pct": round(max_dd * 100.0, 2),
        "bh_max_dd_pct": round(max_dd_bh * 100.0, 2),
    }


def evaluate_market(
    market_name: str,
    csv_path: Path,
    use_usd_rf: bool,
    subperiods: list,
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
    wf_a0 = WalkForwardEnsembleV2(groups["vibe"], groups, first_oos_year=2004, cost_rate=cost_rate)
    a0_pos, _ = wf_a0.fit_predict_walk_forward(df)

    wf_v2 = WalkForwardEnsembleV2(groups["vibe"] + groups["credit"], groups, first_oos_year=2004, cost_rate=cost_rate)
    v2_pos, _ = wf_v2.fit_predict_walk_forward(df)

    hmm_cache = {}
    wf_v3_cred = WalkForwardMetaV3(groups, meta_drawers=["credit"], first_oos_year=2004, cost_rate=cost_rate, hmm_cache=hmm_cache)
    v3_cred_out = wf_v3_cred.fit_predict_walk_forward(df)

    wf_v3_vix = WalkForwardMetaV3(groups, meta_drawers=["credit", "vix_atr"], first_oos_year=2004, cost_rate=cost_rate, hmm_cache=hmm_cache)
    v3_vix_out = wf_v3_vix.fit_predict_walk_forward(df)

    model_pos = {
        "Buy_Hold": pd.Series(1.0, index=oos_df.index),
        "Pure_Human": human_pos.loc[oos_mask].reset_index(drop=True),
        "A0_Pure_Vibe": a0_pos.loc[oos_mask].reset_index(drop=True),
        "V2_Champion": v2_pos.loc[oos_mask].reset_index(drop=True),
        "V3_Meta_HMM_Credit": v3_cred_out.loc[oos_mask, "v3_pos"].reset_index(drop=True),
        "V3_Meta_HMM_Credit_VIX": v3_vix_out.loc[oos_mask, "v3_pos"].reset_index(drop=True),
    }

    bts = {}
    metrics = {}
    comp_rows = []
    subperiod_table = {}

    for cid, pos_s in model_pos.items():
        cr = 0.0 if cid == "Buy_Hold" else cost_rate
        bt_m, tr_m = run_backtest(oos_df["Date"], oos_df["Close"], pos_s, cost_rate=cr, rf_annual_pct=rf_oos)
        hf_m = compute_metrics(bt_m, tr_m) if cid == "Buy_Hold" else compute_hedge_fund_metrics(bt_m, bt_bh, tr_m)
        bts[cid] = bt_m
        metrics[cid] = hf_m

        subperiod_table[cid] = [compute_subperiod_stats(bt_m, bt_bh, s_y, e_y) for s_y, e_y in subperiods]
        row = {
            "model_id": cid,
            "cagr_pct": round(hf_m["cagr"] * 100.0, 2),
            "ann_vol_pct": round(hf_m["ann_vol"] * 100.0, 2),
            "raw_sharpe_rf0": round(hf_m["raw_sharpe_rf0"], 4),
            "primary_sharpe": round(hf_m["sharpe"], 4),
            "max_dd_pct": round(hf_m["max_dd"] * 100.0, 2),
            "calmar": round(hf_m["calmar"], 4),
            "pct_long": round(hf_m["pct_long"] * 100.0, 1),
            "pct_flat": round(hf_m["pct_flat"] * 100.0, 1),
            "pct_short": round(hf_m["pct_short"] * 100.0, 1),
            "reb_per_yr": hf_m["rebalances_per_year"],
            "eq_exp_sharpe_pct": hf_m.get("equal_exposure_mc", {}).get("sharpe_percentile"),
            "crisis_uw10_excess_pct": round(
                hf_m.get("crisis_alpha", {}).get("underwater10_excess_ann", 0.0) * 100.0, 2
            ),
        }
        for sp in subperiod_table[cid]:
            row[f"cagr_{sp['period']}"] = sp["cagr_pct"]
            row[f"sharpe_{sp['period']}"] = sp["raw_sharpe_rf0"]
            row[f"maxdd_{sp['period']}"] = sp["max_dd_pct"]
        comp_rows.append(row)
        print(
            f"  {cid:23s} | RawSh={hf_m['raw_sharpe_rf0']:.3f} | PrimSh={hf_m['sharpe']:.3f} | "
            f"CAGR={hf_m['cagr']*100:5.2f}% | MaxDD={hf_m['max_dd']*100:6.2f}% | Calmar={hf_m['calmar']:.3f} | "
            f"L/F/S={hf_m['pct_long']*100:4.1f}/{hf_m['pct_flat']*100:4.1f}/{hf_m['pct_short']*100:4.1f} | "
            f"MC={row['eq_exp_sharpe_pct']}%"
        )

    # Model 1 Proposal Telemetry & Model 2 Veto Telemetry on V3_Meta_HMM_Credit
    v3_oos = v3_cred_out.loc[oos_mask].reset_index(drop=True)
    n_oos = len(v3_oos)
    m1_long = int((v3_oos["p1_side"] == 1.0).sum())
    m1_flat = int((v3_oos["p1_side"] == 0.0).sum())
    m1_short = int((v3_oos["p1_side"] == -1.0).sum())
    n_prop = m1_long + m1_short
    n_veto = int(((v3_oos["p1_side"] != 0.0) & (v3_oos["v3_pos"] == 0.0)).sum())
    n_half = int(((v3_oos["p1_side"] != 0.0) & (v3_oos["v3_pos"].abs() == 0.5)).sum())
    m1_telemetry = {
        "n_oos_days": n_oos,
        "m1_long_days": m1_long,
        "m1_flat_days": m1_flat,
        "m1_short_days": m1_short,
        "long_pct": round(100.0 * m1_long / n_oos, 2),
        "flat_pct": round(100.0 * m1_flat / n_oos, 2),
        "short_pct": round(100.0 * m1_short / n_oos, 2),
        "m2_veto_rate_pct": round(100.0 * n_veto / max(n_prop, 1), 2),
        "m2_half_cut_rate_pct": round(100.0 * n_half / max(n_prop, 1), 2),
    }
    print("  M1 Telemetry:", m1_telemetry)

    # 2-Checkpoint Physical Truncation Check (V2 + V3_Meta_HMM_Credit, hmm_cache=None!)
    dt_s = pd.to_datetime(raw_df["Date"])
    trunc_logs = []
    max_trunc_diff = 0.0
    for td in ["2008-10-15", "2020-03-23"]:
        idx = int(np.where(dt_s >= pd.to_datetime(td))[0][0])
        sub_raw = raw_df.iloc[: idx + 1].copy().reset_index(drop=True)
        sub_df, sub_groups = compute_v2_features(sub_raw)

        wf_v2_t = WalkForwardEnsembleV2(sub_groups["vibe"] + sub_groups["credit"], sub_groups, first_oos_year=2004, cost_rate=cost_rate)
        p_v2_t, _ = wf_v2_t.fit_predict_walk_forward(sub_df)
        d_v2 = abs(float(v2_pos.iloc[idx]) - float(p_v2_t.iloc[idx]))

        wf_v3_t = WalkForwardMetaV3(sub_groups, meta_drawers=["credit"], first_oos_year=2004, cost_rate=cost_rate, hmm_cache=None)
        out_v3_t = wf_v3_t.fit_predict_walk_forward(sub_df)
        d_v3 = abs(float(v3_cred_out.iloc[idx]["v3_pos"]) - float(out_v3_t.iloc[idx]["v3_pos"]))

        max_trunc_diff = max(max_trunc_diff, d_v2, d_v3)
        trunc_logs.append({"date": str(raw_df.loc[idx, "Date"]), "v2_pos_diff": d_v2, "v3_pos_diff": d_v3})
        if d_v2 > 1e-10 or d_v3 > 1e-10:
            raise AssertionError(f"{market_name} truncation mismatch at {td}: v2={d_v2}, v3={d_v3}")

    print(f"  Physical Truncation Check (2008-10-15 & 2020-03-23): PASSED (max_diff={max_trunc_diff:.1e}) in {time.monotonic()-t0:.1f}s")

    return {
        "market": market_name,
        "oos_period": f"{oos_df['Date'].iloc[0]} -> {oos_df['Date'].iloc[-1]}",
        "dates": oos_df["Date"],
        "bts": bts,
        "metrics": metrics,
        "comp_rows": comp_rows,
        "subperiod_table": subperiod_table,
        "m1_telemetry": m1_telemetry,
        "truncation_check": {"passed": True, "max_diff": max_trunc_diff, "checkpoints": trunc_logs},
    }


def main() -> None:
    t_start = time.monotonic()
    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    n225_res = evaluate_market(
        "Nikkei 225 (^N225)",
        ROOT / "data" / "n225_macro_daily.csv",
        use_usd_rf=False,
        subperiods=[(2004, 2012), (2013, 2026)],
    )
    hsi_res = evaluate_market(
        "Hang Seng Index (^HSI)",
        ROOT / "data" / "hsi_macro_daily.csv",
        use_usd_rf=True,
        subperiods=[(2004, 2017), (2018, 2026)],
    )

    pd.DataFrame(n225_res["comp_rows"]).to_csv(out_dir / "asia_n225_comparison.csv", index=False)
    pd.DataFrame(hsi_res["comp_rows"]).to_csv(out_dir / "asia_hsi_comparison.csv", index=False)

    summary = {
        "n225": {
            "oos_period": n225_res["oos_period"],
            "comparison_table": n225_res["comp_rows"],
            "subperiod_table": n225_res["subperiod_table"],
            "m1_telemetry": n225_res["m1_telemetry"],
            "truncation_check": n225_res["truncation_check"],
        },
        "hsi": {
            "oos_period": hsi_res["oos_period"],
            "comparison_table": hsi_res["comp_rows"],
            "subperiod_table": hsi_res["subperiod_table"],
            "m1_telemetry": hsi_res["m1_telemetry"],
            "truncation_check": hsi_res["truncation_check"],
        },
        "total_runtime_sec": round(time.monotonic() - t_start, 2),
    }
    with open(out_dir / "asia_blind_test_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    with open(out_dir / "summary_metrics_v3.json", "r", encoding="utf-8") as f:
        spy_summary = json.load(f)

    f1 = out_dir / "asia_fig1_equity_and_drawdown.png"
    f2 = out_dir / "asia_fig2_cross_market_diagnosis.png"
    plot_asia_equity_and_drawdown(n225_res, hsi_res, f1)
    plot_cross_market_diagnosis(spy_summary, n225_res, hsi_res, f2)
    if ARTIFACT_DIR is not None:
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f1, ARTIFACT_DIR / "asia_fig1_equity_and_drawdown.png")
        shutil.copy2(f2, ARTIFACT_DIR / "asia_fig2_cross_market_diagnosis.png")

    print(f"\nAll Asia blind transfer tests finished cleanly in {time.monotonic() - t_start:.1f}s!")


if __name__ == "__main__":
    main()

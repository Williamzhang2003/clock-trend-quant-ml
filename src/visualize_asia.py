"""
Cross-Market Blind Transfer Visualizations (`src/visualize_asia.py`):
  1. `asia_fig1_equity_and_drawdown.png`:
     2x2 comparison of Nikkei 225 (^N225) and Hang Seng (^HSI) Log NAV & Drawdowns (2004-2026).
  2. `asia_fig2_cross_market_diagnosis.png`:
     1x2 comparison of Raw Sharpe & Calmar across SPY vs N225 vs HSI, plus Model 1
     Proposal Distribution (Long% / Flat% / Short%) testing the 98.6% always-long trap.
"""
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_asia_equity_and_drawdown(n225_data: Dict, hsi_data: Dict, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.6), sharex="col", gridspec_kw={"height_ratios": [1.85, 1.0]})
    fig.patch.set_facecolor("white")

    panels = [
        (0, n225_data, "Nikkei 225 (^N225, JPY, Rf~0%)", [("2004-01-02", "2012-12-31", "2004-2012 Pre-QE Deflation")]),
        (1, hsi_data, "Hang Seng Index (^HSI, HKD)", [("2021-02-18", "2024-09-15", "2021-2024 Bear Market")]),
    ]

    curve_styles = [
        ("V3_Meta_HMM_Credit", "V3 Meta: HMM+Credit", "#1d4ed8", "-", 2.2),
        ("V3_Meta_HMM_Credit_VIX", "V3 Meta: HMM+Credit+VIX", "#0891b2", "-.", 1.5),
        ("V2_Champion", "V2: Vibe+Credit", "#7c3aed", "--", 1.7),
        ("A0_Pure_Vibe", "A0: Pure Vibe", "#059669", "-", 1.4),
        ("Pure_Human", "Pure Human Rules", "#d97706", ":", 1.3),
        ("Buy_Hold", "Index Buy & Hold", "#475569", "-", 1.4),
    ]

    for col_idx, mdata, title, spans in panels:
        ax_eq = axes[0, col_idx]
        ax_dd = axes[1, col_idx]
        dates = pd.to_datetime(mdata["dates"])

        for s, e, _ in spans:
            ax_eq.axvspan(pd.to_datetime(s), pd.to_datetime(e), color="#fef3c7", alpha=0.55, zorder=0)
            ax_dd.axvspan(pd.to_datetime(s), pd.to_datetime(e), color="#fef3c7", alpha=0.55, zorder=0)

        for cid, label, color, ls, lw in curve_styles:
            bt = mdata["bts"][cid]
            hf = mdata["metrics"][cid]
            lbl = f"{label} (Sh {hf['raw_sharpe_rf0']:.2f} | DD {hf['max_dd']*100:.0f}%)"
            ax_eq.plot(dates, bt["equity"], color=color, ls=ls, lw=lw, label=lbl, alpha=0.92)
            if cid in ("Buy_Hold", "A0_Pure_Vibe", "V2_Champion", "V3_Meta_HMM_Credit"):
                if cid == "Buy_Hold":
                    ax_dd.fill_between(dates, bt["drawdown"] * 100, 0, color="#94a3b8", alpha=0.28, label="Buy & Hold DD")
                else:
                    ax_dd.plot(dates, bt["drawdown"] * 100, color=color, ls=ls, lw=1.4, label=f"{label} DD")

        ax_eq.set_yscale("log")
        ax_eq.set_title(f"{title} — Zero-Tuning Blind Transfer (2004-2026)", fontsize=11.5, fontweight="bold")
        ax_eq.set_ylabel("Cumulative NAV (Log Scale)")
        ax_eq.grid(True, linestyle="--", alpha=0.35)
        ax_eq.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="white")

        ax_dd.set_ylabel("Drawdown (%)")
        ax_dd.set_ylim(-68, 3)
        ax_dd.set_xlabel("Out-of-Sample Date")
        ax_dd.grid(True, linestyle="--", alpha=0.35)
        ax_dd.legend(loc="lower left", fontsize=7.8, ncol=2, frameon=True, facecolor="white")

    plt.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_cross_market_diagnosis(
    spy_summary: Dict, n225_data: Dict, hsi_data: Dict, out_path: Path
) -> None:
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(14.5, 5.6), gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.patch.set_facecolor("white")

    # Left: Raw Sharpe (Rf=0) across SPY, N225, HSI for 5 key models
    model_labels = ["Buy & Hold", "Pure Human", "A0 Pure Vibe\n(Wait: V1 on SPY)", "V2\n(Vibe+Credit)", "V3 Meta\n(HMM+Credit)"]
    # Pull SPY metrics from summary_metrics_v3.json
    spy_comp = {row["config_id"]: row for row in spy_summary["comparison_table"]}
    spy_raw = [
        spy_comp["SPY_BH"]["raw_sharpe_rf0"],
        spy_comp["Pure_Human"]["raw_sharpe_rf0"],
        spy_comp["V1_Baseline"]["raw_sharpe_rf0"],
        spy_comp["V2_Champion"]["raw_sharpe_rf0"],
        spy_comp["V3_Meta_HMM_Credit"]["raw_sharpe_rf0"],
    ]
    n225_raw = [
        n225_data["metrics"]["Buy_Hold"]["raw_sharpe_rf0"],
        n225_data["metrics"]["Pure_Human"]["raw_sharpe_rf0"],
        n225_data["metrics"]["A0_Pure_Vibe"]["raw_sharpe_rf0"],
        n225_data["metrics"]["V2_Champion"]["raw_sharpe_rf0"],
        n225_data["metrics"]["V3_Meta_HMM_Credit"]["raw_sharpe_rf0"],
    ]
    hsi_raw = [
        hsi_data["metrics"]["Buy_Hold"]["raw_sharpe_rf0"],
        hsi_data["metrics"]["Pure_Human"]["raw_sharpe_rf0"],
        hsi_data["metrics"]["A0_Pure_Vibe"]["raw_sharpe_rf0"],
        hsi_data["metrics"]["V2_Champion"]["raw_sharpe_rf0"],
        hsi_data["metrics"]["V3_Meta_HMM_Credit"]["raw_sharpe_rf0"],
    ]

    x = np.arange(len(model_labels))
    w = 0.25
    b1 = ax0.bar(x - w, spy_raw, width=w, color="#2563eb", label="US SPY (Strong Bull)")
    b2 = ax0.bar(x, n225_raw, width=w, color="#059669", label="Japan Nikkei 225 (Deflation -> QE)")
    b3 = ax0.bar(x + w, hsi_raw, width=w, color="#dc2626", label="HK Hang Seng (Choppy / Bear)")
    ax0.axhline(0, color="#334155", lw=1.0)
    ax0.set_xticks(x)
    ax0.set_xticklabels(["Buy & Hold", "Human Rules", "Pure Vibe\n(V1/A0)", "V2\n(Vibe+Credit)", "V3 Meta\n(HMM+Credit)"], fontsize=8.8)
    ax0.set_ylim(min(min(spy_raw + n225_raw + hsi_raw), 0.0) - 0.14, max(spy_raw + n225_raw + hsi_raw) + 0.16)
    ax0.set_ylabel("Raw Sharpe Ratio (Rf=0, 2004-2026)")
    ax0.set_title("Cross-Market Generalization: US vs Japan vs Hong Kong", fontsize=11.5, fontweight="bold")
    ax0.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="white")
    ax0.grid(True, axis="y", linestyle="--", alpha=0.35)

    for b in list(b1) + list(b2) + list(b3):
        v = b.get_height()
        va = "bottom" if v >= 0 else "top"
        off = v + 0.015 if v >= 0 else v - 0.025
        ax0.text(b.get_x() + b.get_width() / 2, off, f"{v:.2f}", ha="center", va=va, fontsize=7.6, fontweight="bold")

    # Right: Model 1 Proposal Distribution (Long% / Flat% / Short%) across 3 Markets!
    spy_tel = spy_summary["veto_telemetry"]
    spy_tot = max(spy_tel["m1_long_days"] + spy_tel["m1_short_days"] + (5776 - spy_tel["m1_proposal_days"]), 1)
    spy_l = 100.0 * spy_tel["m1_long_days"] / 5776.0
    spy_s = 100.0 * spy_tel["m1_short_days"] / 5776.0
    spy_f = 100.0 - spy_l - spy_s

    n225_tel = n225_data["m1_telemetry"]
    hsi_tel = hsi_data["m1_telemetry"]

    mkts = ["US SPY", "Japan Nikkei 225", "HK Hang Seng"]
    longs = np.array([spy_l, n225_tel["long_pct"], hsi_tel["long_pct"]])
    flats = np.array([spy_f, n225_tel["flat_pct"], hsi_tel["flat_pct"]])
    shorts = np.array([spy_s, n225_tel["short_pct"], hsi_tel["short_pct"]])

    xm = np.arange(len(mkts))
    ax1.bar(xm, longs, width=0.50, color="#22c55e", label="M1 Long Proposal (+1)")
    ax1.bar(xm, flats, bottom=longs, width=0.50, color="#cbd5e1", label="M1 Flat / No Setup (0)")
    ax1.bar(xm, shorts, bottom=longs + flats, width=0.50, color="#ef4444", label="M1 Short Proposal (-1)")
    ax1.set_xticks(xm)
    ax1.set_xticklabels(mkts, fontsize=9.5, fontweight="bold")
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Share of Out-of-Sample Days (%)")
    ax1.set_title("Model 1 Proposal Behavior Across Regimes\n(Does Non-US Break the 98.6% Always-Long Trap?)", fontsize=10.8, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.2, frameon=True, facecolor="white")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35)

    for i in range(len(mkts)):
        ax1.text(xm[i], longs[i] / 2.0, f"L:{longs[i]:.1f}%", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#052e16")
        if flats[i] >= 5.0:
            ax1.text(xm[i], longs[i] + flats[i] / 2.0, f"F:{flats[i]:.1f}%", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#334155")
        if shorts[i] >= 5.0:
            ax1.text(xm[i], longs[i] + flats[i] + shorts[i] / 2.0, f"S:{shorts[i]:.1f}%", ha="center", va="center", fontsize=8.8, fontweight="bold", color="white")

    plt.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

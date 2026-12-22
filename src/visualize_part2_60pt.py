"""
Visualization suite for Part 2 Phase 1 (60-Point Pure Math Multi-Asset Baseline,
STRICTLY 2004-2018 Dev Window — Holdout Vault 2019-2026 physically excluded!).
Pure ASCII English labels to prevent missing CJK glyphs.
"""
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_part2_equity_and_drawdown(
    bts: Dict[str, pd.DataFrame],
    metrics: Dict[str, dict],
    out_path: Path,
) -> None:
    fig, (ax_eq, ax_dd) = plt.subplots(2, 1, figsize=(13.5, 9.2), sharex=True, gridspec_kw={"height_ratios": [1.45, 1.0]})
    fig.patch.set_facecolor("white")

    styles = [
        ("Trend_VolParity_1.5x", "#7C3AED", "-", 2.2, "Trend Vol-Parity 1.5x"),
        ("Trend_VolParity_1.0x", "#0EA5E9", "-", 2.0, "Trend Vol-Parity 1.0x"),
        ("Static_VolParity_1.0x", "#10B981", "--", 1.7, "Static Long-Only Vol-Parity 1.0x"),
        ("Benchmark_60_40", "#F59E0B", "-.", 1.7, "60/40 (SPY/UST10Y)"),
        ("SPY_Buy_Hold", "#6B7280", ":", 1.4, "SPY Buy & Hold"),
    ]

    for cid, col, ls, lw, name in styles:
        bt = bts[cid]
        m = metrics[cid]
        dts = pd.to_datetime(bt["Date"])
        lbl = f"{name} (ExSh={m['excess_sharpe']:.2f}, CAGR={m['cagr_pct']:.1f}%, DD={m['max_dd_pct']:.1f}%)"
        ax_eq.plot(dts, bt["equity"].values, color=col, ls=ls, lw=lw, label=lbl, alpha=0.95)
        ax_dd.plot(dts, bt["drawdown"].values * 100.0, color=col, ls=ls, lw=lw, label=name, alpha=0.92)

    # Highlight crisis regimes strictly inside 2004-2018 dev vault
    crisis_spans = [
        ("2008-01-01", "2008-12-31", "#FEE2E2", "2008 GFC"),
        ("2011-05-01", "2011-12-31", "#FEF3C7", "2011 Euro"),
        ("2014-07-01", "2016-02-28", "#E0E7FF", "14-16 CommBear"),
        ("2018-01-26", "2018-12-31", "#F3E8FF", "2018 Hike"),
    ]
    for s, e, col, tag in crisis_spans:
        sd, ed = pd.to_datetime(s), pd.to_datetime(e)
        ax_eq.axvspan(sd, ed, color=col, alpha=0.42, zorder=0)
        ax_dd.axvspan(sd, ed, color=col, alpha=0.42, zorder=0)
        mid = sd + (ed - sd) / 2
        ax_eq.text(mid, 0.02, tag, ha="center", va="bottom", fontsize=7.5, color="#374151", transform=ax_eq.get_xaxis_transform())

    ax_eq.set_yscale("log")
    ax_eq.set_ylabel("NAV (log scale, 2004=1.0)", fontsize=10)
    ax_eq.set_title("Part 2 (60-pt Baseline, Zero ML): Multi-Asset Equity Curve [DEV ONLY: 2004-2018, Vault 2019-2026 LOCKED]", fontsize=12, fontweight="bold")
    ax_eq.grid(True, alpha=0.25)
    ax_eq.legend(loc="upper left", fontsize=8.1, framealpha=0.92)

    ax_dd.axhline(0.0, color="black", lw=0.7, alpha=0.5)
    ax_dd.set_ylabel("Drawdown (%)", fontsize=10)
    ax_dd.set_xlabel("Date (Holdout Vault 2019-2026-05-18 Excluded)", fontsize=10)
    ax_dd.grid(True, alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_part2_asset_attribution(
    attr_rows: List[dict],
    metrics: Dict[str, dict],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.2))
    fig.patch.set_facecolor("white")

    labels = [r["label"] for r in attr_rows]
    cls_colors = {"Equity": "#7C3AED", "Bond": "#0EA5E9", "Commodity": "#F59E0B"}
    cols = [cls_colors[r["asset_class"]] for r in attr_rows]
    x = np.arange(len(labels))

    # --- Top-Left: Standalone Buy&Hold vs Rule-M1 Excess Sharpe (2004-2018) ---
    ax = axes[0, 0]
    w = 0.36
    bh_sh = [r["bh_excess_sharpe"] for r in attr_rows]
    m1_sh = [r["m1_excess_sharpe"] for r in attr_rows]
    b1 = ax.bar(x - w / 2, bh_sh, w, color="#9CA3AF", label="Buy & Hold (ExSh)")
    b2 = ax.bar(x + w / 2, m1_sh, w, color=cols, alpha=0.92, label="Frozen Rule-M1 + TBill (ExSh)")
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            va = "bottom" if v >= 0 else "top"
            off = 0.018 if v >= 0 else -0.018
            ax.text(b.get_x() + b.get_width() / 2, v + off, f"{v:.2f}", ha="center", va=va, fontsize=6.4)
    ax.axhline(0.0, color="black", lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.0)
    ax.set_ylabel("Excess Sharpe (2004-2018)")
    ax.set_title("Standalone 9 Assets: Buy & Hold vs Frozen Rule-M1", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.0, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    # --- Top-Right: Portfolio Annualized Excess PnL Contribution (%) ---
    ax = axes[0, 1]
    pnls = [r["port_ann_excess_pnl_pct"] for r in attr_rows]
    bars = ax.bar(x, pnls, color=cols, alpha=0.92)
    for b, v in zip(bars, pnls):
        va = "bottom" if v >= 0 else "top"
        off = 0.025 if v >= 0 else -0.025
        ax.text(b.get_x() + b.get_width() / 2, v + off, f"{v:+.2f}%", ha="center", va=va, fontsize=6.8)
    ax.axhline(0.0, color="black", lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.0)
    ax.set_ylabel("Annualized Excess PnL (%/yr)")
    ax.set_title("Trend Vol-Parity 1.0x: Annualized Excess PnL Contribution", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    # --- Bottom-Left: Realized Risk Contribution Share (%) & Avg |Weight| (%) ---
    ax = axes[1, 0]
    risk_sh = [r["port_risk_share_pct"] for r in attr_rows]
    avg_w = [r["port_avg_abs_w_pct"] for r in attr_rows]
    b1 = ax.bar(x - w / 2, avg_w, w, color="#CBD5E1", edgecolor="#64748B", lw=0.6, label="Avg |Weight| (%)")
    b2 = ax.bar(x + w / 2, risk_sh, w, color=cols, alpha=0.92, label="Realized Risk Share (%)")
    for b, v in zip(b2, risk_sh):
        va = "bottom" if v >= 0 else "top"
        off = 0.6 if v >= 0 else -0.6
        ax.text(b.get_x() + b.get_width() / 2, v + off, f"{v:.1f}%", ha="center", va=va, fontsize=6.3)
    ax.axhline(0.0, color="black", lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.0)
    ax.set_ylabel("Percent (%)")
    ax.set_title("Weight Allocation vs Euler Realized Risk Share (1.0x)", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.0, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # --- Bottom-Right: Crisis & Stress Episode Returns (2004-2018 Dev Vault) ---
    ax = axes[1, 1]
    ep_keys = ["2008_GFC", "2011_EuroDebt", "2014_2016_CommBear", "2018_RateHike"]
    ep_lbls = ["2008 GFC", "2011 EuroDebt", "2014-16\nCommBear", "2018\nRateHike"]
    ex = np.arange(len(ep_keys))
    cmp_items = [
        ("SPY_Buy_Hold", "SPY B&H", "#9CA3AF"),
        ("Benchmark_60_40", "60/40", "#F59E0B"),
        ("Static_VolParity_1.0x", "Static VP 1x", "#10B981"),
        ("Trend_VolParity_1.0x", "Trend VP 1x", "#0EA5E9"),
        ("Trend_VolParity_1.5x", "Trend VP 1.5x", "#7C3AED"),
    ]
    bw = 0.16
    for i, (cid, lbl, col) in enumerate(cmp_items):
        vals = [metrics[cid]["episodes_cum_ret_pct"].get(ek, 0.0) for ek in ep_keys]
        bars = ax.bar(ex + (i - 2) * bw, vals, bw, color=col, label=lbl, alpha=0.93)
        for b, v in zip(bars, vals):
            va = "bottom" if v >= 0 else "top"
            off = 0.8 if v >= 0 else -0.8
            ax.text(b.get_x() + b.get_width() / 2, v + off, f"{v:+.0f}%", ha="center", va=va, fontsize=5.8, rotation=90)
    ax.axhline(0.0, color="black", lw=0.7)
    ax.set_xticks(ex)
    ax.set_xticklabels(ep_lbls, fontsize=8.8)
    ax.set_ylabel("Cumulative Return (%)")
    ax.set_title("Crisis & Stress Episode Performance (DEV 2004-2018)", fontsize=11, fontweight="bold")
    ax.legend(fontsize=7.3, ncol=2, loc="lower left")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Part 2 (60-pt Baseline, Zero ML): 9-Asset Attribution & Crisis Defense [DEV ONLY: 2004-2018]",
        fontsize=13,
        fontweight="bold",
        y=0.992,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

"""
Visualization helpers for Part 2 Stage 1 (40 -> 65 pts) Signal Layer Ablation
(`src/visualize_part2_stage1.py`). Pure ASCII English labels, DEV ONLY <= 2018-12-31.
"""
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SHORT_NAMES = {
    "S0_Discrete_Rule": "S0\nRule",
    "S1_Cont_SingleH": "S1\n1H-Cont",
    "S2_Cont_MultiH_Raw": "S2\nMH-Raw",
    "S3_Cont_MultiH_EMA5": "S3\nMH-EMA5",
    "S4_Cont_MultiH_EMA10": "S4\nMH-EMA10",
    "S5_Cont_MultiH_EMA5_Hyst": "S5\nEMA5+Hyst",
}

ASSET_SHORT = {
    "SPY": "SPY",
    "HSI": "HSI",
    "UST10Y": "UST10Y",
    "USDJPY": "USDJPY",
    "GC1": "GC1",
    "CO1": "CO1",
    "HG1": "HG1",
    "S1": "S1",
    "LC1": "LC1",
    "SB1": "SB1",
}

CLASS_COLORS = {
    "Equity": "#1f77b4",
    "Bond": "#2ca02c",
    "FX": "#9467bd",
    "Commodity": "#d95f02",
}


def plot_stage1_ablation_overview(
    ablation_df: pd.DataFrame,
    cost_stress_15: Dict[str, Dict[str, dict]],
    bts_15: Dict[str, pd.DataFrame],
    metrics_15: Dict[str, dict],
    winner_name: str,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2), dpi=160)
    fig.patch.set_facecolor("white")

    # Panel A: Equity curves (1.5x cap, 3 bps, log scale)
    ax = axes[0, 0]
    plot_specs = [
        ("S0_Discrete_Rule", f"S0 Discrete Rule 1.5x (ExSh={metrics_15['S0_Discrete_Rule']['excess_sharpe']:.3f})", "#7f7f7f", "--", 1.8),
        (winner_name, f"{winner_name} 1.5x (ExSh={metrics_15[winner_name]['excess_sharpe']:.3f})", "#0b5394", "-", 2.3),
        ("Benchmark_60_40", f"60/40 SPY+UST10Y (ExSh={metrics_15['Benchmark_60_40']['excess_sharpe']:.3f})", "#2ca02c", "-.", 1.6),
        ("Static_VolParity_1.5x", f"Static VolParity 1.5x (ExSh={metrics_15['Static_VolParity_1.5x']['excess_sharpe']:.3f})", "#d95f02", ":", 1.6),
    ]
    for cid, label, color, ls, lw in plot_specs:
        bt = bts_15[cid]
        dt = pd.to_datetime(bt["Date"])
        ax.plot(dt, bt["equity"].values, label=label, color=color, linestyle=ls, linewidth=lw)
    ax.set_yscale("log")
    ax.set_title("A. Dev Equity Curves (Golden 10+1, 3 bps, 2004-2018)", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("Growth of $1 (Log Scale)")
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.2, loc="upper left", frameon=True, framealpha=0.9)

    # Panel B: Drawdowns
    ax = axes[0, 1]
    for cid, label, color, ls, lw in plot_specs:
        bt = bts_15[cid]
        dt = pd.to_datetime(bt["Date"])
        short_lbl = label.split(" (")[0] + f" (MaxDD={metrics_15[cid]['max_dd_pct']:.1f}%)"
        ax.plot(dt, bt["drawdown"].values * 100.0, label=short_lbl, color=color, linestyle=ls, linewidth=lw * 0.9)
    ax.axhline(0.0, color="#333333", linewidth=0.8)
    ax.set_title("B. Underwater Drawdowns (2004-2018, Vault Locked)", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("Drawdown (%)")
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.2, loc="lower left", frameon=True, framealpha=0.9)

    # Panel C: Turnover collapse (S0 -> S5, 1.0x vs 1.5x)
    ax = axes[1, 0]
    variants = list(SHORT_NAMES.keys())
    x = np.arange(len(variants))
    w = 0.36
    sub10 = ablation_df[(ablation_df["lev_cap"] == "1.0x") & (ablation_df["signal"].isin(variants))].set_index("signal")
    sub15 = ablation_df[(ablation_df["lev_cap"] == "1.5x") & (ablation_df["signal"].isin(variants))].set_index("signal")
    t10 = [float(sub10.loc[v, "ann_turnover"]) for v in variants]
    t15 = [float(sub15.loc[v, "ann_turnover"]) for v in variants]
    b1 = ax.bar(x - w / 2, t10, w, label="1.0x Gross Cap", color="#6baed6", edgecolor="#2b5c8f", linewidth=0.7)
    b2 = ax.bar(x + w / 2, t15, w, label="1.5x Gross Cap", color="#08519c", edgecolor="#042c54", linewidth=0.7)
    ax.axhline(12.0, color="#c0392b", linestyle="--", linewidth=1.4, label="Target <= 12x/yr")
    ax.axhline(15.0, color="#e67e22", linestyle=":", linewidth=1.2, label="Upper Gate 15x/yr")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.6, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_NAMES[v] for v in variants], fontsize=8.5)
    ax.set_ylabel("Annualized One-Way Turnover (x/yr)")
    ax.set_ylim(0, max(t15) + 8.0)
    ax.set_title("C. Turnover Collapse Across Signal Ladder (S0 -> S5)", fontsize=11.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.2, loc="upper right", frameon=True)

    # Panel D: Cost stress Excess Sharpe (1.5x cap: 3 / 5 / 10 bps)
    ax = axes[1, 1]
    wb = 0.25
    sh3 = [cost_stress_15[v]["3bps"]["excess_sharpe"] for v in variants]
    sh5 = [cost_stress_15[v]["5bps"]["excess_sharpe"] for v in variants]
    sh10 = [cost_stress_15[v]["10bps"]["excess_sharpe"] for v in variants]
    bars3 = ax.bar(x - wb, sh3, wb, label="3 bps", color="#2ca02c", alpha=0.88)
    bars5 = ax.bar(x, sh5, wb, label="5 bps", color="#f39c12", alpha=0.88)
    bars10 = ax.bar(x + wb, sh10, wb, label="10 bps", color="#c0392b", alpha=0.88)
    ax.axhline(0.0, color="#222222", linewidth=0.9)
    for bar_group in (bars3, bars5, bars10):
        for bar in bar_group:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            off = 0.015 if h >= 0 else -0.015
            ax.text(bar.get_x() + bar.get_width() / 2, h + off, f"{h:.2f}", ha="center", va=va, fontsize=6.6, rotation=0)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_NAMES[v] for v in variants], fontsize=8.5)
    ax.set_ylabel("Excess Sharpe (rf = 13W T-Bill)")
    ax.set_title("D. Cost Resilience Stress Test (1.5x Cap: 3 / 5 / 10 bps)", fontsize=11.5, fontweight="bold")
    ymin = min(0.0, min(sh10) - 0.10)
    ymax = max(sh3) + 0.16
    ax.set_ylim(ymin, ymax)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.5, loc="upper right", ncol=3, frameon=True)

    fig.suptitle(
        "Part 2 Stage 1 (40 -> 65 pts): Pure-Math Signal Refactoring on Golden 10+1 (2004-2018 Dev Vault)",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.962])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_stage1_golden10_attribution(
    attr_s0: List[dict],
    attr_win: List[dict],
    winner_name: str,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.9), dpi=160, gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.patch.set_facecolor("white")

    # Panel A: 10-asset Net Excess PnL & Cost Drag comparison (S0 vs Winner, 1.0x cap)
    ax = axes[0]
    labels = [ASSET_SHORT[r["asset"]] for r in attr_win]
    x = np.arange(len(labels))
    w = 0.21
    pnl0 = [r["port_ann_excess_pnl_pct"] for r in attr_s0]
    pnlw = [r["port_ann_excess_pnl_pct"] for r in attr_win]
    cst0 = [-r["port_ann_cost_pct"] for r in attr_s0]
    cstw = [-r["port_ann_cost_pct"] for r in attr_win]

    ax.bar(x - 1.5 * w, pnl0, w, label="S0 Net PnL (%/yr)", color="#9ecae1", edgecolor="#4a7ea8", linewidth=0.6)
    ax.bar(x - 0.5 * w, pnlw, w, label=f"{SHORT_NAMES[winner_name].replace(chr(10), ' ')} Net PnL (%/yr)", color="#08519c", edgecolor="#042c54", linewidth=0.6)
    ax.bar(x + 0.5 * w, cst0, w, label="S0 Cost Drag (-%/yr)", color="#fcae91", edgecolor="#b25941", linewidth=0.6)
    ax.bar(x + 1.5 * w, cstw, w, label=f"{SHORT_NAMES[winner_name].replace(chr(10), ' ')} Cost Drag (-%/yr)", color="#cb181d", edgecolor="#7f0f13", linewidth=0.6)
    ax.axhline(0.0, color="#222222", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.0, fontweight="bold")
    ax.set_ylabel("Annualized Portfolio Contribution (%/yr)")
    ax.set_title("A. 10-Asset Net Excess PnL vs Cost Drag (1.0x Cap, 3 bps)", fontsize=11.2, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.0, loc="best", frameon=True)

    # Panel B: 4-Asset-Class Net Excess PnL & Euler Risk Share (Winner, 1.0x cap)
    ax = axes[1]
    classes = ["Equity", "Bond", "FX", "Commodity"]
    cls_pnl = {c: 0.0 for c in classes}
    cls_cst = {c: 0.0 for c in classes}
    cls_rsk = {c: 0.0 for c in classes}
    for r in attr_win:
        c = r["asset_class"]
        cls_pnl[c] += r["port_ann_excess_pnl_pct"]
        cls_cst[c] += r["port_ann_cost_pct"]
        cls_rsk[c] += r["port_risk_share_pct"]

    xc = np.arange(len(classes))
    pnls = [cls_pnl[c] for c in classes]
    rsks = [cls_rsk[c] for c in classes]
    colors = [CLASS_COLORS[c] for c in classes]

    bars = ax.bar(xc, pnls, width=0.55, color=colors, alpha=0.88, edgecolor="#222222", linewidth=0.7)
    ax.axhline(0.0, color="#222222", linewidth=0.9)
    for idx, bar in enumerate(bars):
        h = bar.get_height()
        c = classes[idx]
        # Give Bond / FX slightly extra headroom so the secondary-axis dot never touches the label
        off = 0.24 if idx in (1, 2) else (0.10 if h >= 0 else -0.08)
        va = "bottom" if h >= 0 else "top"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + off,
            f"{h:+.2f}%/yr\n(cost {cls_cst[c]:.2f}%)",
            ha="center",
            va=va,
            fontsize=8.1,
            fontweight="bold",
        )
    ax.set_ylabel("Annualized Net Excess PnL (%/yr)", color="#222222")
    ax.set_xticks(xc)
    ax.set_xticklabels(
        ["Equity\n(2 assets)", "Bond\n(1 asset)", "FX\n(1 asset)", "Commodity\n(6 assets)"],
        fontsize=9.0,
        fontweight="bold",
    )
    ymax = max(pnls) + 0.72
    ymin = min(0.0, min(pnls) - 0.35)
    ax.set_ylim(ymin, ymax)

    # Secondary axis: Euler risk share % (clean non-overlapping labels)
    ax2 = ax.twinx()
    ax2.plot(xc, rsks, color="#111111", marker="o", linewidth=1.8, markersize=6.5, label="Euler Risk Share (%)", zorder=5)
    for idx, rv in enumerate(rsks):
        if idx == 3:
            y_txt, va_txt = rv - 4.5, "top"
        elif idx == 0:
            y_txt, va_txt = rv + 3.0, "bottom"
        else:
            y_txt, va_txt = rv - 3.2, "top"
        ax2.text(
            xc[idx], y_txt, f"Risk {rv:.1f}%",
            ha="center", va=va_txt, fontsize=7.6, color="#111111", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#444444", alpha=0.95, linewidth=0.7),
            zorder=6,
        )
    ax2.set_ylabel("Realized Euler Risk Share (%)", color="#111111")
    ax2.set_ylim(-8.0, max(max(rsks) + 18.0, 92.0))
    ax2.legend(loc="upper left", fontsize=8.2, frameon=True)
    ax.set_title(f"B. 4-Class Attribution & Risk Share ({SHORT_NAMES[winner_name].replace(chr(10), ' ')}, 1.0x)", fontsize=11.2, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Part 2 Stage 1 Attribution: Signal Smoothing Impact on UST10Y & Golden 10+1 (2004-2018)",
        fontsize=13.0,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.945])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)

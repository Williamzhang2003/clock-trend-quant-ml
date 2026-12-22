"""
Visualization helpers for Part 2 Phase A (Model 1 Multi-Style Trend Alpha Engine)
(`src/visualize_part2_phaseA.py`). Pure ASCII English labels, DEV ONLY <= 2018-12-31.
"""
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SHORT_A = {
    "A0_Clock_S3": "A0\nClockS3",
    "A1_Breakout_MultiH": "A1\nBrkout",
    "A2_TSMOM_WideSpec": "A2\nTSMOM",
    "A3_AntiOverext_EWMAC": "A3\nCFM-EW",
    "A4_Trend_Accel": "A4\nAccel",
    "A5_Core_MultiStyle": "A5\nCoreMS",
    "A6_Pure_Inst_Trend": "A6\nInstMS",
    "A7_MultiStyle_Plus_Accel": "A7\nMS+Acc",
}


def plot_phaseA_ablation_overview(
    variant_order: List[str],
    ablation_df: pd.DataFrame,
    bts_p4a_15: Dict[str, pd.DataFrame],
    metrics_p4a_15: Dict[str, dict],
    winner_name: str,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 10.4), dpi=160)
    fig.patch.set_facecolor("white")

    # Panel A: Equity curves (P4a 1.5x, 3 bps, log scale)
    ax = axes[0, 0]
    specs = [
        ("A0_Clock_S3", f"A0 Clock S3 (ExSh={metrics_p4a_15['A0_Clock_S3']['excess_sharpe']:.3f})", "#7f7f7f", "--", 1.8),
        (winner_name, f"{winner_name} (ExSh={metrics_p4a_15[winner_name]['excess_sharpe']:.3f})", "#0b5394", "-", 2.3),
        ("Benchmark_60_40", f"60/40 SPY+UST10Y (ExSh={metrics_p4a_15['Benchmark_60_40']['excess_sharpe']:.3f})", "#2ca02c", "-.", 1.6),
        ("Static_VolParity_1.5x", f"Static VolParity 1.5x (ExSh={metrics_p4a_15['Static_VolParity_1.5x']['excess_sharpe']:.3f})", "#d95f02", ":", 1.6),
    ]
    for cid, label, color, ls, lw in specs:
        bt = bts_p4a_15[cid]
        dt = pd.to_datetime(bt["Date"])
        ax.plot(dt, bt["equity"].values, label=label, color=color, linestyle=ls, linewidth=lw)
    ax.set_yscale("log")
    ax.set_title("A. Dev Equity Curves (P4a 1.5x, 3 bps, 2004-2018)", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("Growth of $1 (Log Scale)")
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.9, loc="upper left", frameon=True, framealpha=0.92)

    # Panel B: Drawdowns
    ax = axes[0, 1]
    for cid, label, color, ls, lw in specs:
        bt = bts_p4a_15[cid]
        dt = pd.to_datetime(bt["Date"])
        short_lbl = label.split(" (")[0] + f" (MaxDD={metrics_p4a_15[cid]['max_dd_pct']:.1f}%)"
        ax.plot(dt, bt["drawdown"].values * 100.0, label=short_lbl, color=color, linestyle=ls, linewidth=lw * 0.9)
    ax.axhline(0.0, color="#333333", linewidth=0.8)
    ax.set_title("B. Underwater Drawdowns (2004-2018, Vault Locked)", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("Drawdown (%)")
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.9, loc="lower left", frameon=True, framealpha=0.92)

    # Panel C: Excess Sharpe (3 / 5 / 10 bps) across A0 -> A7 (P4a 1.5x)
    ax = axes[1, 0]
    sub = ablation_df[(ablation_df["base"] == "P4a_CostAware_L1_k2") & (ablation_df["lev_cap"] == "1.5x")].set_index("variant")
    x = np.arange(len(variant_order))
    wb = 0.25
    sh3 = [float(sub.loc[v, "excess_sharpe_3bps"]) for v in variant_order]
    sh5 = [float(sub.loc[v, "excess_sharpe_5bps"]) for v in variant_order]
    sh10 = [float(sub.loc[v, "excess_sharpe_10bps"]) for v in variant_order]
    b3 = ax.bar(x - wb, sh3, wb, label="3 bps", color="#2ca02c", alpha=0.88)
    b5 = ax.bar(x, sh5, wb, label="5 bps", color="#f39c12", alpha=0.88)
    b10 = ax.bar(x + wb, sh10, wb, label="10 bps", color="#c0392b", alpha=0.88)
    ax.axhline(0.0, color="#222222", linewidth=0.9)
    ax.axhline(metrics_p4a_15["Static_VolParity_1.5x"]["excess_sharpe"], color="#d95f02", linestyle=":", linewidth=1.3, label="Static RP")
    for grp in (b3, b5, b10):
        for bar in grp:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            off = 0.015 if h >= 0 else -0.015
            ax.text(bar.get_x() + bar.get_width() / 2, h + off, f"{h:.2f}", ha="center", va=va, fontsize=6.2)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_A[v] for v in variant_order], fontsize=8.0)
    ax.set_ylabel("Excess Sharpe (rf = 13W T-Bill)")
    ax.set_ylim(min(0.0, min(sh10) - 0.14), max(max(sh3), 0.72) + 0.16)
    ax.set_title("C. Multi-Style Trend Sharpe Ladder (P4a 1.5x: 3/5/10 bps)", fontsize=11.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.6, loc="upper left", ncol=4, frameon=True)

    # Panel D: Calmar & Annualized Turnover
    ax = axes[1, 1]
    cals = [float(sub.loc[v, "calmar"]) for v in variant_order]
    turns = [float(sub.loc[v, "ann_turnover"]) for v in variant_order]
    bars = ax.bar(x, cals, width=0.55, color="#3182bd", alpha=0.85, edgecolor="#08306b", linewidth=0.7, label="Calmar Ratio")
    ax.axhline(0.0, color="#222222", linewidth=0.9)
    for bar in bars:
        h = bar.get_height()
        va = "bottom" if h >= 0 else "top"
        off = 0.015 if h >= 0 else -0.015
        ax.text(bar.get_x() + bar.get_width() / 2, h + off, f"{h:.2f}", ha="center", va=va, fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_A[v] for v in variant_order], fontsize=8.0)
    ax.set_ylabel("Calmar Ratio (CAGR / |MaxDD|)", color="#08306b")
    ax.set_ylim(min(0.0, min(cals) - 0.10), max(max(cals), 0.55) + 0.16)
    ax.grid(axis="y", alpha=0.25)

    ax2 = ax.twinx()
    ax2.plot(x, turns, color="#cb181d", marker="o", linewidth=1.8, markersize=6, label="Turnover (x/yr)")
    ax2.set_ylabel("Annualized Turnover (x/yr)", color="#cb181d")
    ax2.set_ylim(0, max(max(turns) + 6.0, 20.0))
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8.0, frameon=True)
    ax.set_title("D. Calmar Ratio vs Annualized Turnover (P4a 1.5x)", fontsize=11.5, fontweight="bold")

    fig.suptitle(
        "Part 2 Phase A: Multi-Style Trend Alpha Engine Refactoring (Golden 10+1, 2004-2018 Dev Vault)",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.960])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_phaseA_revival_and_corr(
    revival_df: pd.DataFrame,
    corr_df: pd.DataFrame,
    winner_name: str,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15.4, 6.0), dpi=160, gridspec_kw={"width_ratios": [1.30, 1.0]})
    fig.patch.set_facecolor("white")

    # Panel A: 10-asset standalone signal Excess Sharpe (A0 vs Phase A Winner)
    ax = axes[0]
    assets = revival_df["asset"].tolist()
    x = np.arange(len(assets))
    w = 0.36
    s0 = revival_df["a0_m1_sharpe"].values
    sw = revival_df["winner_m1_sharpe"].values
    b1 = ax.bar(x - w / 2, s0, w, label="A0 Clock S3", color="#a6bddb", edgecolor="#4a7ea8", linewidth=0.7)
    b2 = ax.bar(x + w / 2, sw, w, label=winner_name, color="#08519c", edgecolor="#042c54", linewidth=0.7)
    ax.axhline(0.0, color="#222222", linewidth=0.9)
    for grp in (b1, b2):
        for bar in grp:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            off = 0.015 if h >= 0 else -0.015
            ax.text(bar.get_x() + bar.get_width() / 2, h + off, f"{h:+.2f}", ha="center", va=va, fontsize=6.4)
    ax.set_xticks(x)
    ax.set_xticklabels(assets, fontsize=8.8, fontweight="bold")
    ax.set_ylabel("Standalone Signal Excess Sharpe (3 bps)")
    ymin = min(-0.20, float(min(np.min(s0), np.min(sw))) - 0.10)
    ymax = float(max(np.max(s0), np.max(sw))) + 0.14
    ax.set_ylim(ymin, ymax)
    ax.set_title(f"A. 10-Asset Standalone Revival: A0 vs {winner_name}", fontsize=11.0, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.3, loc="upper left", frameon=True)

    # Panel B: Correlation heatmap of A0..A4 daily portfolio excess returns
    ax = axes[1]
    mat = corr_df.values
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-0.2, vmax=1.0, aspect="auto")
    short_lbls = [SHORT_A[c].replace("\n", " ") for c in corr_df.columns]
    ax.set_xticks(np.arange(len(short_lbls)))
    ax.set_yticks(np.arange(len(short_lbls)))
    ax.set_xticklabels(short_lbls, fontsize=8.2, rotation=20, ha="right")
    ax.set_yticklabels(short_lbls, fontsize=8.2)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt_col = "white" if abs(val) > 0.65 else "#111111"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8.3, fontweight="bold", color=txt_col)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("B. Sub-Engine Return Correlation (P4a 1.5x)", fontsize=11.0, fontweight="bold")

    fig.suptitle(
        "Part 2 Phase A Diagnostics: Asset-Level Alpha Revival & Sub-Engine Diversity (2004-2018)",
        fontsize=13.0,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.945])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)

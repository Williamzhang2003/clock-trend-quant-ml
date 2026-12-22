"""
Visualization helpers for Part 2 Phase B (Orthogonal Non-Trend Alpha Families)
(`src/visualize_part2_phaseB.py`). Pure ASCII English labels, DEV ONLY <= 2018-12-31.
"""
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SHORT_B = {
    "A5_Core_MultiStyle": "A5\nTrend",
    "B1_CS_Mom_RV": "B1\nCSMom",
    "B2_Native_Carry": "B2\nCarry",
    "B3a_TS_Value_5Y": "B3a\nTSVal",
    "B3b_CS_Value_5Y": "B3b\nCSVal",
    "B4_ST_Reversal": "B4\nSTRev",
    "B5_Trend_Plus_CSMom": "B5\n+CSMom",
    "B6_Trend_Plus_Carry": "B6\n+Carry",
    "B7_Trend_Plus_CSVal": "B7\n+CSVal",
    "B8_Trend_Plus_STRev": "B8\n+STRev",
    "B9_MultiAlpha_All": "B9\nAll",
    "B10_MultiAlpha_Pruned": "B10\nPruned",
}


def plot_phaseB_ablation_overview(
    variant_order: List[str],
    ablation_df: pd.DataFrame,
    alpha_reg_df: pd.DataFrame,
    bts_p4a_15: Dict[str, pd.DataFrame],
    metrics_p4a_15: Dict[str, dict],
    winner_name: str,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(16.4, 10.6), dpi=160)
    fig.patch.set_facecolor("white")

    # Panel A: Equity curves (P4a 1.5x, 3 bps, log scale)
    ax = axes[0, 0]
    specs = [
        ("A5_Core_MultiStyle", f"A5 Trend Only (ExSh={metrics_p4a_15['A5_Core_MultiStyle']['excess_sharpe']:.3f})", "#7f7f7f", "--", 1.8),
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
    ax.legend(fontsize=7.8, loc="upper left", frameon=True, framealpha=0.92)

    # Panel B: Underwater Drawdowns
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
    ax.legend(fontsize=7.8, loc="lower left", frameon=True, framealpha=0.92)

    # Panel C: Excess Sharpe (3 / 5 / 10 bps) across A5 + B1..B10 (P4a 1.5x)
    ax = axes[1, 0]
    sub = ablation_df[(ablation_df["base"] == "P4a_CostAware_L1_k2") & (ablation_df["lev_cap"] == "1.5x")].set_index("variant")
    x = np.arange(len(variant_order))
    wb = 0.27
    sh3 = [float(sub.loc[v, "excess_sharpe_3bps"]) for v in variant_order]
    sh10 = [float(sub.loc[v, "excess_sharpe_10bps"]) for v in variant_order]
    ax.bar(x - wb / 2, sh3, wb, label="3 bps", color="#2ca02c", alpha=0.88)
    ax.bar(x + wb / 2, sh10, wb, label="10 bps", color="#c0392b", alpha=0.88)
    ax.axhline(0.0, color="#222222", linewidth=0.9)
    ax.axhline(metrics_p4a_15["Static_VolParity_1.5x"]["excess_sharpe"], color="#d95f02", linestyle=":", linewidth=1.3, label="Static RP")
    for idx in range(len(variant_order)):
        h = sh3[idx]
        ax.text(x[idx] - wb / 2, h + (0.015 if h >= 0 else -0.025), f"{h:.2f}", ha="center", va="bottom" if h >= 0 else "top", fontsize=6.1)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_B[v] for v in variant_order], fontsize=7.0)
    ax.set_ylabel("Excess Sharpe (rf = 13W T-Bill)")
    ax.set_ylim(min(-0.35, min(sh10) - 0.14), max(max(sh3), 0.78) + 0.16)
    ax.set_title("C. Orthogonal Alpha Families & Blends (P4a 1.5x)", fontsize=11.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.8, loc="upper left", ncol=3, frameon=True)

    # Panel D: OLS True Alpha (%/yr) vs Static_VolParity_1.5x (t-stat annotated)
    ax = axes[1, 1]
    blends = [v for v in variant_order if v in ("A5_Core_MultiStyle", "B5_Trend_Plus_CSMom", "B6_Trend_Plus_Carry", "B7_Trend_Plus_CSVal", "B8_Trend_Plus_STRev", "B9_MultiAlpha_All", "B10_MultiAlpha_Pruned")]
    reg_sub = alpha_reg_df[(alpha_reg_df["benchmark"] == "Static_VolParity_1.5x") & (alpha_reg_df["variant"].isin(blends))].set_index("variant")
    xb = np.arange(len(blends))
    alphas = [float(reg_sub.loc[v, "alpha_ann_pct"]) for v in blends]
    tstats = [float(reg_sub.loc[v, "t_stat"]) for v in blends]
    betas = [float(reg_sub.loc[v, "beta"]) for v in blends]
    bars = ax.bar(xb, alphas, width=0.56, color="#3182bd", alpha=0.86, edgecolor="#08306b", linewidth=0.7)
    ax.axhline(0.0, color="#222222", linewidth=0.9)
    for idx, bar in enumerate(bars):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + (0.08 if h >= 0 else -0.08),
            f"{h:+.2f}%\n(t={tstats[idx]:.2f})\nB={betas[idx]:.2f}",
            ha="center", va="bottom" if h >= 0 else "top", fontsize=6.6, fontweight="bold",
        )
    ax.set_xticks(xb)
    ax.set_xticklabels([SHORT_B[v] for v in blends], fontsize=7.8)
    ax.set_ylabel("Annualized OLS Alpha vs Static RP (%/yr)")
    ax.set_ylim(min(0.0, min(alphas) - 0.6), max(alphas) + 1.15)
    ax.set_title("D. True Alpha Check: OLS Regression vs Static VolParity 1.5x", fontsize=11.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Part 2 Phase B: Orthogonal Non-Trend Alpha Families (Golden 10+1, 2004-2018 Dev Vault)",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.960])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_phaseB_corr_and_attribution(
    corr_df: pd.DataFrame,
    attr_df: pd.DataFrame,
    winner_name: str,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15.6, 6.0), dpi=160, gridspec_kw={"width_ratios": [1.05, 1.32]})
    fig.patch.set_facecolor("white")

    # Panel A: Orthogonal Alpha Family Correlation Heatmap
    ax = axes[0]
    mat = corr_df.values
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-0.8, vmax=1.0, aspect="auto")
    short_lbls = [SHORT_B[c].replace("\n", " ") for c in corr_df.columns]
    ax.set_xticks(np.arange(len(short_lbls)))
    ax.set_yticks(np.arange(len(short_lbls)))
    ax.set_xticklabels(short_lbls, fontsize=8.4, rotation=20, ha="right")
    ax.set_yticklabels(short_lbls, fontsize=8.4)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt_col = "white" if abs(val) > 0.55 else "#111111"
            ax.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=8.2, fontweight="bold", color=txt_col)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("A. Orthogonal Family Daily Return Correlation\n(P4a 1.5x, 2004-2018)", fontsize=11.0, fontweight="bold")

    # Panel B: 10-asset net excess PnL (A5 vs Winner)
    ax = axes[1]
    assets = attr_df["asset"].tolist()
    x = np.arange(len(assets))
    w = 0.36
    p_a5 = attr_df["a5_port_net_pnl_pct"].values
    p_wn = attr_df["winner_port_net_pnl_pct"].values
    b1 = ax.bar(x - w / 2, p_a5, w, label="A5 Trend Only (%/yr)", color="#a6bddb", edgecolor="#4a7ea8", linewidth=0.7)
    b2 = ax.bar(x + w / 2, p_wn, w, label=f"{winner_name} (%/yr)", color="#08519c", edgecolor="#042c54", linewidth=0.7)
    ax.axhline(0.0, color="#222222", linewidth=0.9)
    for grp in (b1, b2):
        for bar in grp:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            off = 0.025 if h >= 0 else -0.025
            ax.text(bar.get_x() + bar.get_width() / 2, h + off, f"{h:+.2f}", ha="center", va=va, fontsize=6.2)
    ax.set_xticks(x)
    ax.set_xticklabels(assets, fontsize=8.8, fontweight="bold")
    ax.set_ylabel("Annualized Net Excess PnL (%/yr)")
    ymin = min(-0.20, float(min(np.min(p_a5), np.min(p_wn))) - 0.14)
    ymax = float(max(np.max(p_a5), np.max(p_wn))) + 0.22
    ax.set_ylim(ymin, ymax)
    ax.set_title(f"B. 10-Asset Net Excess PnL: A5 vs {winner_name} (P4a 1.5x)", fontsize=11.0, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.3, loc="upper left", frameon=True)

    fig.suptitle(
        "Part 2 Phase B Diagnostics: Genuine Orthogonality & Asset-Level PnL Impact (2004-2018)",
        fontsize=13.0,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.945])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)

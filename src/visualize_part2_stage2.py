"""
Visualization helpers for Part 2 Stage 2 (65 -> 75 pts) Portfolio & Risk Layer Ablation
(`src/visualize_part2_stage2.py`). Pure ASCII English labels, DEV ONLY <= 2018-12-31.
"""
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SHORT_STAGE2 = {
    "P0_Stage1_VolParity": "P0\nStage1",
    "P1_AsymVol_VolParity": "P1\nAsymVol",
    "P1b_AsymVol_CovBrake": "P1b\nCovBrk",
    "P2_ERC_VolTarget": "P2\nERC+VT",
    "P3a_Hier4_EqualClass": "P3a\n4ClsEq",
    "P3b_Hier4_EffBets": "P3b\n4ClsPR",
    "P3c_HRP_VolTarget": "P3c\nHRP+VT",
    "P4a_CostAware_L1_k2": "P4a\nL1(k=2)",
    "P4b_CostAware_L1_k5": "P4b\nL1(k=5)",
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


def plot_stage2_ablation_overview(
    ladder_order: List[str],
    cost_stress_15: Dict[str, Dict[str, dict]],
    bts_15: Dict[str, pd.DataFrame],
    metrics_15: Dict[str, dict],
    winner_name: str,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 10.4), dpi=160)
    fig.patch.set_facecolor("white")

    # Panel A: Equity curves (1.5x cap, 3 bps, log scale)
    ax = axes[0, 0]
    plot_specs = [
        ("P0_Stage1_VolParity", f"P0 Stage1 S3 1.5x (ExSh={metrics_15['P0_Stage1_VolParity']['excess_sharpe']:.3f})", "#7f7f7f", "--", 1.8),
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
    ax.legend(fontsize=8.0, loc="upper left", frameon=True, framealpha=0.92)

    # Panel B: Underwater Drawdowns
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
    ax.legend(fontsize=8.0, loc="lower left", frameon=True, framealpha=0.92)

    # Panel C: Excess Sharpe 3 / 5 / 10 bps across P0 -> P4b (1.5x cap)
    ax = axes[1, 0]
    x = np.arange(len(ladder_order))
    wb = 0.26
    sh3 = [cost_stress_15[v]["3bps"]["excess_sharpe"] for v in ladder_order]
    sh5 = [cost_stress_15[v]["5bps"]["excess_sharpe"] for v in ladder_order]
    sh10 = [cost_stress_15[v]["10bps"]["excess_sharpe"] for v in ladder_order]
    b3 = ax.bar(x - wb, sh3, wb, label="3 bps", color="#2ca02c", alpha=0.88)
    b5 = ax.bar(x, sh5, wb, label="5 bps", color="#f39c12", alpha=0.88)
    b10 = ax.bar(x + wb, sh10, wb, label="10 bps", color="#c0392b", alpha=0.88)
    ax.axhline(0.0, color="#222222", linewidth=0.9)
    for grp in (b3, b5, b10):
        for bar in grp:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=6.4)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_STAGE2[v] for v in ladder_order], fontsize=7.9)
    ax.set_ylabel("Excess Sharpe (rf = 13W T-Bill)")
    ax.set_ylim(0.0, max(sh3) + 0.16)
    ax.set_title("C. Stage 2 Cost Resilience Ladder (1.5x Cap: 3 / 5 / 10 bps)", fontsize=11.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.2, loc="upper right", ncol=3, frameon=True)

    # Panel D: Rolling 63-day realized portfolio volatility (1.5x cap)
    ax = axes[1, 1]
    bt_p0 = bts_15["P0_Stage1_VolParity"]
    bt_win = bts_15[winner_name]
    dt_p0 = pd.to_datetime(bt_p0["Date"])
    rv_p0 = bt_p0["net_ret"].rolling(63, min_periods=20).std() * np.sqrt(252.0) * 100.0
    rv_win = bt_win["net_ret"].rolling(63, min_periods=20).std() * np.sqrt(252.0) * 100.0
    ax.plot(dt_p0, rv_p0.values, label=f"P0 Stage1 (avg={metrics_15['P0_Stage1_VolParity']['ann_vol_pct']:.2f}%)", color="#7f7f7f", linestyle="--", linewidth=1.6)
    ax.plot(dt_p0, rv_win.values, label=f"{winner_name} (avg={metrics_15[winner_name]['ann_vol_pct']:.2f}%)", color="#0b5394", linewidth=2.0)
    ax.axhline(10.0, color="#c0392b", linestyle=":", linewidth=1.5, label="Target Vol (10.0%)")
    ax.set_title("D. 63-Day Realized Volatility & Crisis Vol-Targeting (1.5x)", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("Annualized Volatility (%)")
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.2, loc="upper right", frameon=True)

    fig.suptitle(
        "Part 2 Stage 2 (65 -> 75 pts): Covariance, Risk Budgeting & Cost-Aware L1 on Golden 10+1 (2004-2018)",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.960])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_stage2_risk_balance_and_cost(
    attr_p0_15: List[dict],
    attr_win_15: List[dict],
    winner_name: str,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15.4, 5.9), dpi=160, gridspec_kw={"width_ratios": [1.0, 1.38]})
    fig.patch.set_facecolor("white")

    # Panel A: 4-Asset-Class Realized Euler Risk Share (P0 vs Stage 2 Winner, 1.5x cap)
    ax = axes[0]
    classes = ["Equity", "Bond", "FX", "Commodity"]
    rsk_p0 = {c: 0.0 for c in classes}
    rsk_win = {c: 0.0 for c in classes}
    for r in attr_p0_15:
        rsk_p0[r["asset_class"]] += r["port_risk_share_pct"]
    for r in attr_win_15:
        rsk_win[r["asset_class"]] += r["port_risk_share_pct"]

    xc = np.arange(len(classes))
    w = 0.35
    b1 = ax.bar(xc - w / 2, [rsk_p0[c] for c in classes], w, label="P0 Stage1 Vol-Parity", color="#a6bddb", edgecolor="#4a7ea8", linewidth=0.7)
    b2 = ax.bar(xc + w / 2, [rsk_win[c] for c in classes], w, label=SHORT_STAGE2[winner_name].replace("\n", " "), color="#08519c", edgecolor="#042c54", linewidth=0.7)
    ax.axhline(25.0, color="#c0392b", linestyle="--", linewidth=1.4, label="Ideal 4-Class Balance (25%)")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels(["Equity\n(2 assets)", "Bond\n(1 asset)", "FX\n(1 asset)", "Commodity\n(6 assets)"], fontsize=9.0, fontweight="bold")
    ax.set_ylabel("Realized Euler Risk Share (%)")
    ax.set_ylim(0, max(max(rsk_p0.values()), max(rsk_win.values())) + 14.0)
    ax.set_title("A. 4-Class Realized Risk Share (1.5x Cap, 3 bps)", fontsize=11.2, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.2, loc="upper left", frameon=True)

    # Panel B: 10-Asset Net Excess PnL & Cost Drag (P0 vs Stage 2 Winner, 1.5x cap)
    ax = axes[1]
    labels = [ASSET_SHORT[r["asset"]] for r in attr_win_15]
    xa = np.arange(len(labels))
    wa = 0.21
    pnl0 = [r["port_ann_excess_pnl_pct"] for r in attr_p0_15]
    pnlw = [r["port_ann_excess_pnl_pct"] for r in attr_win_15]
    cst0 = [-r["port_ann_cost_pct"] for r in attr_p0_15]
    cstw = [-r["port_ann_cost_pct"] for r in attr_win_15]

    ax.bar(xa - 1.5 * wa, pnl0, wa, label="P0 Net PnL (%/yr)", color="#9ecae1", edgecolor="#4a7ea8", linewidth=0.6)
    ax.bar(xa - 0.5 * wa, pnlw, wa, label="Stage2 Net PnL (%/yr)", color="#08519c", edgecolor="#042c54", linewidth=0.6)
    ax.bar(xa + 0.5 * wa, cst0, wa, label="P0 Cost Drag (-%/yr)", color="#fcae91", edgecolor="#b25941", linewidth=0.6)
    ax.bar(xa + 1.5 * wa, cstw, wa, label="Stage2 Cost Drag (-%/yr)", color="#cb181d", edgecolor="#7f0f13", linewidth=0.6)
    ax.axhline(0.0, color="#222222", linewidth=0.9)
    ax.set_xticks(xa)
    ax.set_xticklabels(labels, fontsize=9.0, fontweight="bold")
    ax.set_ylabel("Annualized Portfolio Contribution (%/yr)")
    ax.set_title("B. 10-Asset Net Excess PnL vs Cost Drag (1.5x Cap, 3 bps)", fontsize=11.2, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.0, loc="upper left", frameon=True)

    fig.suptitle(
        "Part 2 Stage 2 Risk Balance & Asset Attribution (2004-2018 Dev Vault)",
        fontsize=13.0,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.945])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)

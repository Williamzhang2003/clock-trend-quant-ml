"""
Visualization helpers for Part 2 Phase C (Global 28+1 Institutional CTA Universe)
(`src/visualize_part2_phaseC.py`). Pure ASCII English labels, DEV ONLY <= 2018-12-31.
"""
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CLASS_COLORS = {
    "Equity": "#1f77b4",
    "Bond": "#2ca02c",
    "FX": "#9467bd",
    "Commodity": "#d95f02",
}


def plot_phaseC_breadth_overview(
    ablation_df: pd.DataFrame,
    alpha_reg_df: pd.DataFrame,
    golden10_ref: Dict[str, dict],
    bts_dev: Dict[str, pd.DataFrame],
    metrics_dev: Dict[str, dict],
    winner_key: str,
    winner_label: str,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(16.4, 10.6), dpi=160)
    fig.patch.set_facecolor("white")

    # Panel A: Equity curves (2004-2018, 3 bps, log scale)
    ax = axes[0, 0]
    specs = [
        ("Win28", f"{winner_label} (ExSh={metrics_dev[winner_key]['excess_sharpe']:.3f})", "#0b5394", "-", 2.3),
        ("B10_15", f"28+1 B10 P4a 1.5x (ExSh={metrics_dev['P4a_L1|B10_MultiAlpha_Pruned|1.5x']['excess_sharpe']:.3f})", "#17becf", "--", 1.7),
        ("Static28", f"Static RP 28 (2.5x, ExSh={metrics_dev['Static_VP28_2.5x']['excess_sharpe']:.3f})", "#d95f02", ":", 1.6),
        ("60_40", f"60/40 SPY+UST10Y (ExSh={metrics_dev['Benchmark_60_40']['excess_sharpe']:.3f})", "#2ca02c", "-.", 1.6),
    ]
    bt_map = {
        "Win28": bts_dev[winner_key],
        "B10_15": bts_dev["P4a_L1|B10_MultiAlpha_Pruned|1.5x"],
        "Static28": bts_dev["Static_VP28_2.5x"],
        "60_40": bts_dev["Benchmark_60_40"],
    }
    for k, label, color, ls, lw in specs:
        bt = bt_map[k]
        dt = pd.to_datetime(bt["Date"])
        ax.plot(dt, bt["equity"].values, label=label, color=color, linestyle=ls, linewidth=lw)
    ax.set_yscale("log")
    ax.set_title("A. Dev Equity Curves: Global 28+1 vs Benchmarks (2004-2018)", fontsize=11.4, fontweight="bold")
    ax.set_ylabel("Growth of $1 (Log Scale)")
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.8, loc="upper left", frameon=True, framealpha=0.92)

    # Panel B: Drawdowns
    ax = axes[0, 1]
    dd_map = {
        "Win28": metrics_dev[winner_key]["max_dd_pct"],
        "B10_15": metrics_dev["P4a_L1|B10_MultiAlpha_Pruned|1.5x"]["max_dd_pct"],
        "Static28": metrics_dev["Static_VP28_2.5x"]["max_dd_pct"],
        "60_40": metrics_dev["Benchmark_60_40"]["max_dd_pct"],
    }
    for k, label, color, ls, lw in specs:
        bt = bt_map[k]
        dt = pd.to_datetime(bt["Date"])
        short_lbl = label.split(" (")[0] + f" (MaxDD={dd_map[k]:.1f}%)"
        ax.plot(dt, bt["drawdown"].values * 100.0, label=short_lbl, color=color, linestyle=ls, linewidth=lw * 0.9)
    ax.axhline(0.0, color="#333333", linewidth=0.8)
    ax.set_title("B. Underwater Drawdowns (2004-2018, Vault Locked)", fontsize=11.4, fontweight="bold")
    ax.set_ylabel("Drawdown (%)")
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.8, loc="lower left", frameon=True, framealpha=0.92)

    # Panel C: Breadth Jump — Golden 10+1 (1.5x) vs Global 28+1 (P4a 2.5x & P3a 2.5x) across 4 Alphas
    ax = axes[1, 0]
    alphas = ["A0_Clock_S3", "A5_Core_MultiStyle", "B9_MultiAlpha_All", "B10_MultiAlpha_Pruned"]
    alpha_lbls = ["A0\nClock S3", "A5\nMulti-Trend", "B9 All\n(Zero Prune)", "B10 Pruned\n(Frozen)"]
    x = np.arange(len(alphas))
    w = 0.25
    g10_3 = [golden10_ref[a]["sh3"] for a in alphas]
    p4_25 = [float(ablation_df[(ablation_df["exec_layer"] == "P4a_L1") & (ablation_df["alpha"] == a) & (ablation_df["lev_cap"] == "2.5x")]["excess_sharpe_3bps"].iloc[0]) for a in alphas]
    p3_25 = [float(ablation_df[(ablation_df["exec_layer"] == "P3a_Hier4_L1") & (ablation_df["alpha"] == a) & (ablation_df["lev_cap"] == "2.5x")]["excess_sharpe_3bps"].iloc[0]) for a in alphas]
    b1 = ax.bar(x - w, g10_3, w, label="Golden 10+1 (P4a 1.5x)", color="#a6bddb", edgecolor="#4a7ea8", linewidth=0.7)
    b2 = ax.bar(x, p4_25, w, label="Global 28+1 (P4a 2.5x)", color="#08519c", edgecolor="#042c54", linewidth=0.7)
    b3 = ax.bar(x + w, p3_25, w, label="Global 28+1 (P3a Hier4 2.5x)", color="#d95f02", edgecolor="#7f3700", linewidth=0.7)
    for grp in (b1, b2, b3):
        for bar in grp:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(alpha_lbls, fontsize=8.5)
    ax.set_ylabel("Excess Sharpe (3 bps, rf = 13W T-Bill)")
    ax.set_ylim(0.0, max(max(g10_3), max(p4_25), max(p3_25), 0.9) + 0.18)
    ax.set_title("C. Breadth Leap: Golden 10+1 vs Global 28+1 (3 bps)", fontsize=11.4, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.8, loc="upper left", frameon=True)

    # Panel D: OLS True Alpha vs 60/40 and Static_VP28_2.5x
    ax = axes[1, 1]
    reg_show = alpha_reg_df[alpha_reg_df["alpha"].isin(["B9_MultiAlpha_All", "B10_MultiAlpha_Pruned"]) & (alpha_reg_df["lev_cap"] == "2.5x")].copy()
    reg_show["lbl"] = reg_show["exec_layer"].str.replace("_L1", "") + "\n" + reg_show["alpha"].str.split("_").str[0]
    labels_u = list(dict.fromkeys(reg_show["lbl"].tolist()))
    xr = np.arange(len(labels_u))
    wr = 0.35
    r60 = reg_show[reg_show["benchmark"] == "Benchmark_60_40"].set_index("lbl")
    rst = reg_show[reg_show["benchmark"] == "Static_VP28_2.5x"].set_index("lbl")
    a60 = [float(r60.loc[l, "alpha_ann_pct"]) for l in labels_u]
    t60 = [float(r60.loc[l, "t_stat"]) for l in labels_u]
    ast = [float(rst.loc[l, "alpha_ann_pct"]) for l in labels_u]
    tst = [float(rst.loc[l, "t_stat"]) for l in labels_u]
    g_a = ax.bar(xr - wr / 2, a60, wr, label="vs 60/40", color="#2ca02c", alpha=0.86)
    g_b = ax.bar(xr + wr / 2, ast, wr, label="vs Static RP 28 (2.5x)", color="#3182bd", alpha=0.86)
    ax.axhline(0.0, color="#222222", linewidth=0.9)
    for idx, bar in enumerate(g_a):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.08, f"{h:+.1f}%\nt={t60[idx]:.1f}", ha="center", va="bottom", fontsize=6.7, fontweight="bold")
    for idx, bar in enumerate(g_b):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.08, f"{h:+.1f}%\nt={tst[idx]:.1f}", ha="center", va="bottom", fontsize=6.7, fontweight="bold")
    ax.set_xticks(xr)
    ax.set_xticklabels(labels_u, fontsize=8.0)
    ax.set_ylabel("Annualized OLS True Alpha (%/yr)")
    ax.set_ylim(0.0, max(max(a60), max(ast)) + 1.45)
    ax.set_title("D. True Alpha Check: Global 28+1 Multi-Alpha (2.5x)", fontsize=11.4, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.2, loc="upper left", frameon=True)

    fig.suptitle(
        "Part 2 Phase C: Global 28+1 Institutional CTA Universe Expansion (2004-2018 Dev Vault)",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.960])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_phaseC_class_and_top_assets(
    attr_p4a: List[dict],
    attr_p3a: List[dict],
    winner_attr: List[dict],
    winner_label: str,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(16.0, 6.4), dpi=160, gridspec_kw={"width_ratios": [1.0, 1.42]})
    fig.patch.set_facecolor("white")

    # Panel A: 4-Class Risk Share comparison (P4a vs P3a Hier4 on Global 28+1)
    ax = axes[0]
    classes = ["Equity", "Bond", "FX", "Commodity"]
    def _cls_sum(rows: List[dict], field: str) -> List[float]:
        d = {c: 0.0 for c in classes}
        for r in rows:
            d[r["asset_class"]] += r[field]
        return [d[c] for c in classes]

    xc = np.arange(len(classes))
    w = 0.35
    r_p4 = _cls_sum(attr_p4a, "port_risk_share_pct")
    r_p3 = _cls_sum(attr_p3a, "port_risk_share_pct")
    b1 = ax.bar(xc - w / 2, r_p4, w, label="P4a L1 (28-asset VP)", color="#a6bddb", edgecolor="#4a7ea8", linewidth=0.7)
    b2 = ax.bar(xc + w / 2, r_p3, w, label="P3a Hier4+L1 (4-Class Eq)", color="#08519c", edgecolor="#042c54", linewidth=0.7)
    ax.axhline(25.0, color="#c0392b", linestyle="--", linewidth=1.3, label="Ideal 4-Class Share (25%)")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels(["Equity\n(4)", "Bond\n(2)", "FX\n(5)", "Commodity\n(17)"], fontsize=9.0, fontweight="bold")
    ax.set_ylabel("Realized Euler Risk Share (%)")
    ax.set_ylim(0, max(max(r_p4), max(r_p3)) + 14.0)
    ax.set_title("A. 4-Class Risk Share: P4a vs P3a Hier4 (28+1, 2.5x)", fontsize=11.0, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.0, loc="upper left", frameon=True)

    # Panel B: All 28 assets sorted by net excess PnL (%/yr)
    ax = axes[1]
    rows_sorted = sorted(winner_attr, key=lambda r: r["port_ann_excess_pnl_pct"])
    labels = [r["asset"] for r in rows_sorted]
    vals = [r["port_ann_excess_pnl_pct"] for r in rows_sorted]
    cols = [CLASS_COLORS[r["asset_class"]] for r in rows_sorted]
    y = np.arange(len(labels))
    ax.barh(y, vals, color=cols, alpha=0.86, edgecolor="#222222", linewidth=0.4)
    ax.axvline(0.0, color="#222222", linewidth=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.3)
    ax.set_xlabel("Annualized Net Excess PnL Contribution (%/yr, 3 bps)")
    # Custom legend patches for classes
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=CLASS_COLORS[c], label=c) for c in classes]
    ax.legend(handles=handles, fontsize=8.0, loc="lower right", frameon=True)
    pos_cnt = sum(1 for v in vals if v > 0)
    ax.set_title(f"B. 28-Market Net PnL Attribution: {winner_label}\n({pos_cnt}/28 profitable markets!)", fontsize=11.0, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)

    fig.suptitle(
        "Part 2 Phase C Attribution: Global 28+1 Diversification & Risk Balance (2004-2018)",
        fontsize=13.0,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.945])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)

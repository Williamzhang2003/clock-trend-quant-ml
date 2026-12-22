"""
Visualization helpers for Part 2 Stage 3 (75 -> 85+ pts) Pooled Meta-Sizing & HMM Ablation
(`src/visualize_part2_stage3.py`). Pure ASCII English labels, DEV ONLY <= 2018-12-31.
"""
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODEL_SHORT = {
    "Stage2_Baseline": "Stage2\nNo-ML",
    "M1_Ridge_3A": "M1\nRidge-3A",
    "M2_Logistic_3A": "M2\nLogit-3A",
    "M3_LGBM_3A": "M3\nLGBM-3A",
    "M4_Best_3A_Carry": "M4\n+Carry",
}


def plot_stage3_ablation_overview(
    model_order: List[str],
    ablation_df: pd.DataFrame,
    bts_p4a_15: Dict[str, pd.DataFrame],
    metrics_p4a_15: Dict[str, dict],
    winner_label: str,
    winner_bt: pd.DataFrame,
    winner_m: dict,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 10.4), dpi=160)
    fig.patch.set_facecolor("white")

    # Panel A: Equity curves (1.5x cap, 3 bps, log scale)
    ax = axes[0, 0]
    specs = [
        ("Stage2_P4a", bts_p4a_15["Stage2_Baseline"], f"Stage2 P4a (No ML, ExSh={metrics_p4a_15['Stage2_Baseline']['excess_sharpe']:.3f})", "#7f7f7f", "--", 1.8),
        ("Stage3_Win", winner_bt, f"{winner_label} (ExSh={winner_m['excess_sharpe']:.3f})", "#0b5394", "-", 2.3),
        ("60_40", bts_p4a_15["Benchmark_60_40"], f"60/40 SPY+UST10Y (ExSh={metrics_p4a_15['Benchmark_60_40']['excess_sharpe']:.3f})", "#2ca02c", "-.", 1.6),
        ("Static_15", bts_p4a_15["Static_VolParity_1.5x"], f"Static VolParity 1.5x (ExSh={metrics_p4a_15['Static_VolParity_1.5x']['excess_sharpe']:.3f})", "#d95f02", ":", 1.6),
    ]
    for _, bt, label, color, ls, lw in specs:
        dt = pd.to_datetime(bt["Date"])
        ax.plot(dt, bt["equity"].values, label=label, color=color, linestyle=ls, linewidth=lw)
    ax.set_yscale("log")
    ax.set_title("A. Dev Equity Curves (Golden 10+1, 3 bps, 2004-2018)", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("Growth of $1 (Log Scale)")
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.8, loc="upper left", frameon=True, framealpha=0.92)

    # Panel B: Underwater Drawdowns
    ax = axes[0, 1]
    for _, bt, label, color, ls, lw in specs:
        dt = pd.to_datetime(bt["Date"])
        dd_min = float(bt["drawdown"].min() * 100.0)
        short_lbl = label.split(" (")[0] + f" (MaxDD={dd_min:.1f}%)"
        ax.plot(dt, bt["drawdown"].values * 100.0, label=short_lbl, color=color, linestyle=ls, linewidth=lw * 0.9)
    ax.axhline(0.0, color="#333333", linewidth=0.8)
    ax.set_title("B. Underwater Drawdowns (2004-2018, Vault Locked)", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("Drawdown (%)")
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.8, loc="lower left", frameon=True, framealpha=0.92)

    # Panel C: Excess Sharpe (3 / 5 / 10 bps) on primary base P4a_CostAware_L1_k2 (1.5x)
    ax = axes[1, 0]
    sub_p4a = ablation_df[(ablation_df["base"] == "P4a_CostAware_L1_k2") & (ablation_df["lev_cap"] == "1.5x")].set_index("meta_model")
    x = np.arange(len(model_order))
    wb = 0.25
    sh3 = [float(sub_p4a.loc[m, "excess_sharpe_3bps"]) for m in model_order]
    sh5 = [float(sub_p4a.loc[m, "excess_sharpe_5bps"]) for m in model_order]
    sh10 = [float(sub_p4a.loc[m, "excess_sharpe_10bps"]) for m in model_order]
    b3 = ax.bar(x - wb, sh3, wb, label="3 bps", color="#2ca02c", alpha=0.88)
    b5 = ax.bar(x, sh5, wb, label="5 bps", color="#f39c12", alpha=0.88)
    b10 = ax.bar(x + wb, sh10, wb, label="10 bps", color="#c0392b", alpha=0.88)
    ax.axhline(0.0, color="#222222", linewidth=0.9)
    for grp in (b3, b5, b10):
        for bar in grp:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_SHORT.get(m, m) for m in model_order], fontsize=8.8)
    ax.set_ylabel("Excess Sharpe (rf = 13W T-Bill)")
    ax.set_ylim(0.0, max(max(sh3), 0.7) + 0.16)
    ax.set_title("C. Meta-Sizing Ablation on P4a_CostAware_L1_k2 (1.5x Cap)", fontsize=11.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.3, loc="upper right", ncol=3, frameon=True)

    # Panel D: Cross-base comparison (P1 vs P4a vs P3a_Hier4): Stage 2 No-ML vs Best Meta Model (1.5x, 3 bps & 10 bps)
    ax = axes[1, 1]
    bases = ["P1_AsymVol_VolParity", "P4a_CostAware_L1_k2", "P3a_Hier4_EqualClass"]
    base_labels = ["P1 AsymVol\n(Simple)", "P4a L1 (k=2)\n(Low Turn)", "P3a 4-Class Eq\n(Balanced)"]
    best_ml_only = max(
        [m for m in model_order if m != "Stage2_Baseline"],
        key=lambda m: float(sub_p4a.loc[m, "excess_sharpe_10bps"]) + float(sub_p4a.loc[m, "excess_sharpe_3bps"]),
    )
    sub15 = ablation_df[ablation_df["lev_cap"] == "1.5x"]
    xb = np.arange(len(bases))
    w = 0.19
    s2_3 = [float(sub15[(sub15["base"] == b) & (sub15["meta_model"] == "Stage2_Baseline")]["excess_sharpe_3bps"].iloc[0]) for b in bases]
    s3_3 = [float(sub15[(sub15["base"] == b) & (sub15["meta_model"] == best_ml_only)]["excess_sharpe_3bps"].iloc[0]) for b in bases]
    s2_10 = [float(sub15[(sub15["base"] == b) & (sub15["meta_model"] == "Stage2_Baseline")]["excess_sharpe_10bps"].iloc[0]) for b in bases]
    s3_10 = [float(sub15[(sub15["base"] == b) & (sub15["meta_model"] == best_ml_only)]["excess_sharpe_10bps"].iloc[0]) for b in bases]

    g1 = ax.bar(xb - 1.5 * w, s2_3, w, label="No-ML (3bps)", color="#9ecae1", edgecolor="#4a7ea8", linewidth=0.6)
    g2 = ax.bar(xb - 0.5 * w, s3_3, w, label=f"{best_ml_only.split('_')[0]} (3bps)", color="#08519c", edgecolor="#042c54", linewidth=0.6)
    g3 = ax.bar(xb + 0.5 * w, s2_10, w, label="No-ML (10bps)", color="#fcae91", edgecolor="#b25941", linewidth=0.6)
    g4 = ax.bar(xb + 1.5 * w, s3_10, w, label=f"{best_ml_only.split('_')[0]} (10bps)", color="#cb181d", edgecolor="#7f0f13", linewidth=0.6)
    for grp in (g1, g2, g3, g4):
        for bar in grp:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=6.8)
    ax.set_xticks(xb)
    ax.set_xticklabels(base_labels, fontsize=8.8)
    ax.set_ylabel("Excess Sharpe (rf = 13W T-Bill)")
    ax.set_ylim(0.0, max(max(s2_3), max(s3_3), 0.7) + 0.16)
    ax.set_title(f"D. Cross-Base Lift: Stage 2 vs {best_ml_only} (1.5x Cap)", fontsize=11.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.8, loc="upper right", ncol=2, frameon=True)

    fig.suptitle(
        "Part 2 Stage 3 (75 -> 85+ pts): Pooled Meta-Sizing & Causal 3-State HMM (2004-2018 Dev Vault)",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.960])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_stage3_symmetry_and_features(
    symmetry_audit: dict,
    feat_summary: Dict[str, float],
    model_name: str,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15.4, 6.0), dpi=160, gridspec_kw={"width_ratios": [1.0, 1.25]})
    fig.patch.set_facecolor("white")

    # Panel A: Long/Short & 4-Class multiplier distribution (mean + IQR whisker)
    ax = axes[0]
    groups = ["Long", "Short", "Equity", "Bond", "FX", "Commodity"]
    entries = [
        symmetry_audit["long"],
        symmetry_audit["short"],
        symmetry_audit["by_class"]["Equity"],
        symmetry_audit["by_class"]["Bond"],
        symmetry_audit["by_class"]["FX"],
        symmetry_audit["by_class"]["Commodity"],
    ]
    colors = ["#2ca02c", "#d62728", "#1f77b4", "#17becf", "#9467bd", "#ff7f0e"]
    x = np.arange(len(groups))
    means = [e["mean"] for e in entries]
    q25s = [e["q25"] for e in entries]
    q75s = [e["q75"] for e in entries]
    err_lo = [m - q for m, q in zip(means, q25s)]
    err_hi = [q - m for m, q in zip(means, q75s)]

    bars = ax.bar(x, means, width=0.58, color=colors, alpha=0.82, edgecolor="#222222", linewidth=0.7, zorder=3)
    ax.errorbar(x, means, yerr=[err_lo, err_hi], fmt="none", ecolor="#111111", elinewidth=1.6, capsize=5, zorder=4)
    ax.axhline(1.0, color="#222222", linestyle="--", linewidth=1.3, label="Neutral Multiplier (1.00)")
    for idx, bar in enumerate(bars):
        top = max(means[idx], q75s[idx])
        ax.text(bar.get_x() + bar.get_width() / 2, top + 0.025, f"{means[idx]:.2f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=9.0, fontweight="bold")
    ax.set_ylim(0.30, 1.38)
    ax.set_ylabel("Confidence Multiplier m_{i,t} (Mean & IQR)")
    ax.set_title(
        f"A. Symmetry Audit: {model_name}\n(Long-Short diff = {symmetry_audit['long_minus_short_mean']:+.3f})",
        fontsize=11.0, fontweight="bold",
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.2, loc="lower left", frameon=True)

    # Panel B: Top 12 pooled feature coefficients / importances
    ax = axes[1]
    items = list(feat_summary.items())[:12][::-1]
    names = [k for k, _ in items]
    vals = [v for _, v in items]
    bar_colors = ["#08519c" if v >= 0 else "#cb181d" for v in vals]
    y = np.arange(len(names))
    ax.barh(y, vals, color=bar_colors, alpha=0.86, edgecolor="#222222", linewidth=0.6)
    ax.axvline(0.0, color="#222222", linewidth=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8.4)
    xlabel = "Mean Feature Importance (Gain Share)" if all(v >= 0 for v in vals) else "Mean Standardized Coefficient (OOS WF)"
    ax.set_xlabel(xlabel)
    ax.set_title(f"B. Top 12 Pooled Features ({model_name}, 2004-2018)", fontsize=11.0, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)

    fig.suptitle(
        "Part 2 Stage 3 Interpretability: Anti-Bias Symmetry & Weather Feature Drivers (Dev Vault)",
        fontsize=13.0,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.945])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)

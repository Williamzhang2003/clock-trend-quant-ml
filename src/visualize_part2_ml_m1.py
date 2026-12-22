"""
Visualization module for Part 2 (60 -> 80 pts, Step 1):
Cross-Asset Pooled Odd-Symmetric ML Model 1 (`src/visualize_part2_ml_m1.py`)
Pure ASCII English labels; MPLCONFIGDIR=/tmp/mpl_cache.
"""
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.titlesize": 11,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "figure.dpi": 140,
})


def _short_tag(tag: str) -> str:
    rep = {
        "M1_SymRidge": "Ridge",
        "M2_SymLGBM_Direct": "LGBM",
        "M3_SymResidual_Hybrid": "Resid",
        "M4_InnerCV_Champion": "M4_Dyn",
    }
    if tag in rep:
        return rep[tag]
    parts = tag.split("__")
    if len(parts) == 2:
        return f"{parts[0]}\n{rep.get(parts[1], parts[1])}"
    return tag[:14]


def _feat_category_color(feat: str) -> str:
    if feat in {"credit_spread_z252", "vix_vrpr_z252", "same_class_agree", "stock_bond_corr_60",
                "proj_credit", "proj_dollar", "proj_cuau", "proj_ust_curve", "proj_usdcny"}:
        return "#d62728"  # Macro Smart-Money (red)
    if feat.startswith("hmm_"):
        return "#9467bd"  # HMM Weather (purple)
    if feat in {"consol_tightness_prior", "horizon_dispersion", "efficiency_20",
                "vol_ratio_20_120", "vol_pct_252", "vr_autocorr_252"}:
        return "#ff7f0e"  # Physics Context (orange)
    return "#1f77b4"      # Trend Direction (blue)


def plot_ml_m1_ablation_and_equity(
    ablation_df: pd.DataFrame,
    nav_dict: Dict[str, pd.Series],
    dd_dict: Dict[str, pd.Series],
    dates_oos: pd.DatetimeIndex,
    anchor_sh3: Dict[str, float],
    champ_label: str,
    out_path: Path,
) -> None:
    """
    Fig 1:
      - Top (full width): Grouped bars of Inner-CV vs ExSh (3bps) & ExSh (10bps)
        for all P4a 1.5x base ML variants + M4 dynamic champion, vs S3/A5/Static RP lines.
      - Bottom-Left: 2004-2018 Equity Curve (log scale / indexed to 1.0).
      - Bottom-Right: Underwater Drawdown Curves.
    """
    sub = ablation_df[(ablation_df["base"] == "P4a_CostAware_L1_k2") & (ablation_df["lev_cap"] == "1.5x") & (ablation_df["group"] == "BaseML")].copy()
    fig = plt.figure(figsize=(14.5, 9.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.38, wspace=0.22)

    # Panel A: Grouped bar chart
    ax1 = fig.add_subplot(gs[0, :])
    labels = [_short_tag(t) for t in sub["variant"].values]
    x = np.arange(len(labels))
    w = 0.25

    ax1.bar(x - w, sub["mean_inner_cv"].values, width=w, color="#7f7f7f", alpha=0.85, label="Mean Inner-CV Score")
    b3 = ax1.bar(x, sub["excess_sharpe_3bps"].values, width=w, color="#1f77b4", label="OOS ExSh (3 bps)")
    b10 = ax1.bar(x + w, sub["excess_sharpe_10bps"].values, width=w, color="#2ca02c", alpha=0.9, label="OOS ExSh (10 bps)")

    # Reference lines
    ax1.axhline(anchor_sh3["A5_Core_MultiStyle"], color="#d62728", linestyle="--", linewidth=1.4, label=f"A5 Pure Trend ({anchor_sh3['A5_Core_MultiStyle']:.3f})")
    ax1.axhline(anchor_sh3["A0_Clock_S3"], color="#ff7f0e", linestyle=":", linewidth=1.4, label=f"A0 Clock S3 ({anchor_sh3['A0_Clock_S3']:.3f})")
    ax1.axhline(anchor_sh3["Static_VolParity_1.5x"], color="#333333", linestyle="-.", linewidth=1.1, label=f"Static RP 1.5x ({anchor_sh3['Static_VolParity_1.5x']:.3f})")

    for bar in b3:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2.0, h + (0.022 if h >= 0 else -0.045),
                 f"{h:.2f}", ha="center", va="bottom" if h >= 0 else "top", fontsize=7.2,
                 color="#0d3b66", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.12", facecolor="white", alpha=0.86, edgecolor="none"))

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.8)
    ax1.set_ylabel("Score / Annualized Excess Sharpe")
    ax1.set_title("Part 2 Step 1 (2004-2018 Dev, P4a 1.5x): Drawers x Model Architectures (Inner-CV vs OOS ExSh)")
    ax1.axhline(0.0, color="#444444", linewidth=0.7)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=6, frameon=False)
    ymin = min(-0.05, float(sub[["mean_inner_cv", "excess_sharpe_3bps", "excess_sharpe_10bps"]].min().min()) - 0.08)
    ymax = max(0.80, float(sub[["mean_inner_cv", "excess_sharpe_3bps"]].max().max()) + 0.14)
    ax1.set_ylim(ymin, ymax)

    # Panel B: Equity Curve
    ax2 = fig.add_subplot(gs[1, 0])
    palette = {
        champ_label: ("#1f77b4", 2.1, "-"),
        "A5_Core_MultiStyle": ("#d62728", 1.5, "--"),
        "A0_Clock_S3": ("#ff7f0e", 1.3, ":"),
        "Static_VolParity_1.5x": ("#333333", 1.2, "-."),
        "Benchmark_60_40": ("#7f7f7f", 1.1, "-"),
    }
    for name, nav in nav_dict.items():
        col, lw, ls = palette.get(name, ("#2ca02c", 1.4, "-"))
        ax2.plot(dates_oos, nav.values, color=col, linewidth=lw, linestyle=ls, label=name)
    ax2.set_title("Cumulative Growth of $1 (2004-2018 Dev, 3 bps)")
    ax2.set_ylabel("NAV ($1 start)")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.85, fontsize=7.5)

    # Panel C: Drawdown
    ax3 = fig.add_subplot(gs[1, 1])
    for name, dd in dd_dict.items():
        col, lw, ls = palette.get(name, ("#2ca02c", 1.4, "-"))
        ax3.plot(dates_oos, dd.values * 100.0, color=col, linewidth=lw, linestyle=ls, label=name)
    ax3.set_title("Underwater Drawdown (%) (2004-2018 Dev, 3 bps)")
    ax3.set_ylabel("Drawdown (%)")
    ax3.grid(alpha=0.25)
    ax3.legend(loc="lower left", frameon=True, framealpha=0.85, fontsize=7.5)

    fig.subplots_adjust(left=0.06, right=0.98, top=0.94, bottom=0.08)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_ml_m1_blackbox_diagnostics(
    champ_sig_oos: np.ndarray,
    sym_stats: dict,
    class_ic_ml: Dict[str, float],
    class_pnl_ml: Dict[str, float],
    class_pnl_a5: Dict[str, float],
    gain_importance: Dict[str, float],
    eta_logs: List[dict],
    champ_title: str,
    out_path: Path,
) -> None:
    """
    Fig 2 (2x2 Black-Box Diagnostics):
      - A: Long/Short signal distribution histogram + symmetry stats.
      - B: 4-Class OOF IC & Annualized Net PnL Contribution (ML Champ vs A5).
      - C: Top 12 LightGBM feature gain shares color-coded by drawer category.
      - D: Annual evolution of chosen residual injection weight eta_Y (2004-2018).
    """
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 8.9))
    plt.subplots_adjust(hspace=0.36, wspace=0.28, left=0.145, right=0.97, top=0.91, bottom=0.09)

    # Panel A: Signal Distribution
    ax = axes[0, 0]
    vals = champ_sig_oos[np.isfinite(champ_sig_oos)]
    ax.hist(vals, bins=40, color="#1f77b4", alpha=0.78, edgecolor="white", linewidth=0.4)
    ax.axvline(0.0, color="#333333", linestyle="--", linewidth=1.1)
    ax.axvline(float(np.mean(vals)), color="#d62728", linestyle="-", linewidth=1.3, label=f"Mean={np.mean(vals):+.3f}")
    txt = (
        f"Long (>0): {sym_stats['long_pct']:.1f}%\n"
        f"Short (<0): {sym_stats['short_pct']:.1f}%\n"
        f"RMS(|s|): {sym_stats['sig_rms']:.3f}\n"
        f"Zero-bias err: {sym_stats['max_zero_err']:.1e}"
    )
    ax.text(0.03, 0.95, txt, transform=ax.transAxes, va="top", fontsize=7.8,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.88, edgecolor="#cccccc"))
    ax.set_title("A. Odd-Symmetric Signal Distribution (OOS 2004-2018)")
    ax.set_xlabel("Signal s in [-1, +1]")
    ax.set_ylabel("Asset-Day Count")
    ax.legend(loc="upper right", fontsize=7.8)
    ax.grid(alpha=0.22)

    # Panel B: 4-Class Net PnL + OOF IC annotation
    ax = axes[0, 1]
    classes = ["Equity", "Bond", "FX", "Commodity"]
    xc = np.arange(len(classes))
    wc = 0.35
    ml_p = [class_pnl_ml.get(c, 0.0) for c in classes]
    a5_p = [class_pnl_a5.get(c, 0.0) for c in classes]
    b1 = ax.bar(xc - wc / 2, ml_p, width=wc, color="#1f77b4", label="ML Champion")
    b2 = ax.bar(xc + wc / 2, a5_p, width=wc, color="#d62728", alpha=0.85, label="A5 Pure Trend")
    ax.axhline(0.0, color="#444444", linewidth=0.8)
    ax.set_xticks(xc)
    ax.set_xticklabels([f"{c}\n(IC={class_ic_ml.get(c, 0.0):+.3f})" for c in classes], fontsize=8.0)
    ax.set_ylabel("Annualized Net Excess Contribution (%/yr)")
    ax.set_title("B. 4-Class Net PnL Attribution & OOF IC")
    ax.legend(loc="upper left", fontsize=7.8)
    ax.grid(axis="y", alpha=0.22)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + (0.04 if h >= 0 else -0.09),
                    f"{h:+.2f}", ha="center", va="bottom" if h >= 0 else "top", fontsize=7.0)

    # Panel C: Top 12 LightGBM feature gains
    ax = axes[1, 0]
    if gain_importance:
        top_items = list(gain_importance.items())[:12][::-1]
        f_names = [k for k, _ in top_items]
        f_vals = [v * 100.0 for _, v in top_items]
        f_cols = [_feat_category_color(k) for k in f_names]
        ax.barh(f_names, f_vals, color=f_cols, alpha=0.9)
        ax.set_xlabel("Mean Gain Share (%)")
        ax.set_title("C. Top 12 LightGBM Features (Color = Drawer Category)")
        from matplotlib.patches import Patch
        legend_handles = [
            Patch(color="#1f77b4", label="D1 Dir"),
            Patch(color="#ff7f0e", label="D2 Physics"),
            Patch(color="#9467bd", label="D3 HMM"),
            Patch(color="#d62728", label="D4 Macro"),
        ]
        ax.legend(handles=legend_handles, loc="lower right", fontsize=7.2, frameon=True, framealpha=0.9)
        ax.grid(axis="x", alpha=0.22)
    else:
        ax.text(0.5, 0.5, "No LightGBM features (Linear Model Selected)", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("C. Feature Importance")

    # Panel D: Annual eta_Y evolution
    ax = axes[1, 1]
    yrs = [int(r["year"]) for r in eta_logs]
    etas = [float(r["eta"]) for r in eta_logs]
    ax.plot(yrs, etas, marker="o", color="#2ca02c", linewidth=2.0, markersize=5.5, label="Chosen eta_Y (Inner-CV)")
    ax.fill_between(yrs, 0.0, etas, color="#2ca02c", alpha=0.14)
    ax.set_ylim(-0.05, 1.12)
    ax.set_xticks(yrs[::2])
    ax.set_xlabel("OOS Year Y (Trained Strictly on <= Y-1)")
    ax.set_ylabel("Residual Injection Weight eta")
    ax.set_title("D. Annual Residual Weight eta_Y (Inner-CV Selected)")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=7.8)

    fig.suptitle(f"Black-Box Audit & Symmetry Diagnostics: {champ_title}", fontsize=12.5, fontweight="bold")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)

"""
Visualization module for Part 2 Step 2 (60 -> 80 pts):
Pure-Math 3D Joint Convex Portfolio Optimization (`src/visualize_part2_step2_3d.py`)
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
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.6,
    "figure.dpi": 140,
})


def plot_step2_3d_plateau_and_equity(
    ablation_df: pd.DataFrame,
    nav_dict: Dict[str, pd.Series],
    dd_dict: Dict[str, pd.Series],
    dates_oos: pd.DatetimeIndex,
    out_path: Path,
) -> None:
    """
    Fig 1 (2x2):
      - Top-Left: rho shrinkage plateau (0.00, 0.25, 0.50, 0.75, 1.00 + DynLW)
        comparing D123__M1 and M4 ExSh 3bps & 10bps vs horizontal Q0 dashed anchors.
      - Top-Right: Q0 -> Q6 (+ top R2) grouped bars (ExSh 3bps / 10bps / Calmar) on D123__M1.
      - Bottom-Left: 2004-2018 Equity curves.
      - Bottom-Right: Underwater drawdowns.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.2))
    plt.subplots_adjust(hspace=0.36, wspace=0.24, left=0.07, right=0.97, top=0.91, bottom=0.09)

    # Panel A: Rho plateau
    ax = axes[0, 0]
    rho_map = [
        ("Q2d_3D_FixRho_000", 0.00),
        ("Q2c_3D_FixRho_025", 0.25),
        ("Q2b_3D_FixRho_050", 0.50),
        ("Q2a_3D_FixRho_075", 0.75),
        ("Q1_3D_Sanity_Rho100", 1.00),
    ]
    xs = [p[1] for p in rho_map]
    for sig_name, col, mk, q0_ls in [
        ("D123__M1_SymRidge", "#1f77b4", "o", "--"),
        ("M4_InnerCV_Champion", "#2ca02c", "s", ":"),
    ]:
        sub = ablation_df[(ablation_df["signal"] == sig_name) & (ablation_df["lev_cap"] == "1.5x")].set_index("variant")
        sh3 = [float(sub.loc[v, "excess_sharpe_3bps"]) for v, _ in rho_map]
        sh10 = [float(sub.loc[v, "excess_sharpe_10bps"]) for v, _ in rho_map]
        q0_3 = float(sub.loc["Q0_2D_P4a_Baseline", "excess_sharpe_3bps"])
        lbl = "D123_M1" if "D123" in sig_name else "M4_Dyn"
        ax.plot(xs, sh3, marker=mk, color=col, linewidth=2.0, label=f"{lbl} ExSh 3bps")
        ax.plot(xs, sh10, marker=mk, color=col, linewidth=1.2, linestyle="-.", alpha=0.72, label=f"{lbl} ExSh 10bps")
        ax.axhline(q0_3, color=col, linestyle=q0_ls, linewidth=1.1, alpha=0.65, label=f"{lbl} Q0 ({q0_3:.3f})")
        # DynLW marker at x = 1.12
        lw3 = float(sub.loc["Q3_3D_DynLW", "excess_sharpe_3bps"])
        lw10 = float(sub.loc["Q3_3D_DynLW", "excess_sharpe_10bps"])
        ax.scatter([1.14], [lw3], color=col, marker="*", s=110, zorder=5)
        ax.scatter([1.14], [lw10], color=col, marker="*", s=70, alpha=0.65, zorder=5)

    ax.set_xticks(xs + [1.14])
    ax.set_xticklabels(["0.00", "0.25", "0.50", "0.75", "1.00", "DynLW"])
    ax.set_xlabel("Diagonal Shrinkage rho (0=Full Cov, 1=2D Diag)")
    ax.set_ylabel("Annualized Excess Sharpe")
    ax.set_title("A. Shrinkage Plateau (1.5x, Stars = Dynamic Ledoit-Wolf)")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=6.9, ncol=2, framealpha=0.9)

    # Panel B: Q0 -> Q6 grouped bars on D123__M1_SymRidge
    ax = axes[0, 1]
    sub_d = ablation_df[(ablation_df["signal"] == "D123__M1_SymRidge") & (ablation_df["lev_cap"] == "1.5x")].set_index("variant")
    order = [
        ("Q0_2D_P4a_Baseline", "Q0\nP4a"),
        ("Q2b_3D_FixRho_050", "Q2b\n0.50"),
        ("Q3_3D_DynLW", "Q3\nLW"),
        ("Q4a_3D_FixRho050_Sign", "Q4a\n0.5+S"),
        ("Q4b_3D_DynLW_Sign", "Q4b\nLW+S"),
        ("Q5_3D_CausalSNR", "Q5\nSNR"),
        ("Q6_3D_SoftComCap", "Q6\nComCap"),
    ]
    for opt_r2, lbl_r2 in [
        ("R2_VolMatched_FixRho050_Sign", "R2\nVM0.5"),
        ("R2_Q5_DownsideOnly", "R2\nSNRDn"),
    ]:
        if opt_r2 in sub_d.index:
            order.append((opt_r2, lbl_r2))
    bx = np.arange(len(order))
    bw = 0.26
    v3 = [float(sub_d.loc[v, "excess_sharpe_3bps"]) for v, _ in order]
    v10 = [float(sub_d.loc[v, "excess_sharpe_10bps"]) for v, _ in order]
    vc = [float(sub_d.loc[v, "calmar"]) for v, _ in order]

    bars3 = ax.bar(bx - bw, v3, width=bw, color="#1f77b4", label="ExSh 3bps")
    ax.bar(bx, v10, width=bw, color="#2ca02c", label="ExSh 10bps")
    ax.bar(bx + bw, vc, width=bw, color="#ff7f0e", alpha=0.9, label="Calmar")
    ax.axhline(v3[0], color="#d62728", linestyle="--", linewidth=1.1, alpha=0.75)
    for b in bars3:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2.0, h + 0.012, f"{h:.3f}", ha="center", va="bottom",
                fontsize=6.5, fontweight="bold", color="#0d3b66",
                bbox=dict(boxstyle="round,pad=0.08", facecolor="white", alpha=0.82, edgecolor="none"))
    ax.set_xticks(bx)
    ax.set_xticklabels([l for _, l in order], fontsize=7.5)
    ax.set_ylim(0.0, max(v3 + vc) + 0.14)
    ax.set_ylabel("Metric Value")
    ax.set_title("B. Q0 -> Q6 Ablation Ladder (D123__M1_SymRidge, 1.5x)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower right", fontsize=7.4, ncol=3, framealpha=0.9)

    # Panel C: Equity curves
    ax = axes[1, 0]
    styles = [
        ("#1f77b4", 2.0, "-"),
        ("#d62728", 1.5, "--"),
        ("#2ca02c", 1.4, "-."),
        ("#ff7f0e", 1.3, ":"),
        ("#333333", 1.1, "-"),
        ("#7f7f7f", 1.0, "-"),
    ]
    for idx_s, (name, eq) in enumerate(nav_dict.items()):
        c, lw, ls = styles[idx_s % len(styles)]
        ax.plot(dates_oos, eq.values, color=c, linewidth=lw, linestyle=ls, label=name)
    ax.set_title("C. Cumulative Growth of $1 (2004-2018 Dev, 3 bps)")
    ax.set_ylabel("NAV ($1 start)")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=7.2, framealpha=0.88)

    # Panel D: Drawdown curves
    ax = axes[1, 1]
    for idx_s, (name, dd) in enumerate(dd_dict.items()):
        c, lw, ls = styles[idx_s % len(styles)]
        ax.plot(dates_oos, dd.values * 100.0, color=c, linewidth=lw, linestyle=ls, label=name)
    ax.set_title("D. Underwater Drawdown (%) (2004-2018 Dev, 3 bps)")
    ax.set_ylabel("Drawdown (%)")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", fontsize=7.2, framealpha=0.88)

    fig.suptitle("Part 2 Step 2: Pure-Math 3D Joint Convex Portfolio Optimization (Golden 10+1, Dev Vault)", fontsize=12.5, fontweight="bold")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_step2_3d_risk_lw_and_diagnostics(
    lw_series_252: pd.Series,
    lw_series_504: pd.Series,
    dates_oos: pd.DatetimeIndex,
    class_risk_dict: Dict[str, Dict[str, float]],
    asset_pnl_dict: Dict[str, Dict[str, float]],
    assets: List[str],
    ghost_turn_rows: List[dict],
    out_path: Path,
) -> None:
    """
    Fig 2 (2x2):
      - A: Dynamic Ledoit-Wolf rho_t^LW trajectory (W=252 & W=504).
      - B: 4-Class Realized Euler Risk Shares (Q0 vs Q4a vs Q6).
      - C: 10-Asset Annualized Net Excess Contribution (Q0 vs Best 3D vs Q5).
      - D: Counter-trend ghost hedge rate (%) vs Annualized Turnover.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.0))
    plt.subplots_adjust(hspace=0.38, wspace=0.26, left=0.07, right=0.97, top=0.91, bottom=0.10)

    # Panel A: LW series
    ax = axes[0, 0]
    ax.plot(dates_oos, lw_series_252.values, color="#1f77b4", linewidth=1.6, label=f"LW W=252 (mean={lw_series_252.mean():.2f})")
    ax.plot(dates_oos, lw_series_504.values, color="#ff7f0e", linewidth=1.5, linestyle="--", label=f"LW W=504 (mean={lw_series_504.mean():.2f})")
    ax.axhline(0.50, color="#333333", linestyle=":", linewidth=1.1, label="Fixed Prior 0.50")
    for s_dt, e_dt, s_lbl in [("2008-06-01", "2009-03-31", "2008"), ("2011-05-01", "2011-11-30", "2011"), ("2015-01-01", "2015-12-31", "2015")]:
        ax.axvspan(pd.to_datetime(s_dt), pd.to_datetime(e_dt), color="#d62728", alpha=0.10)
    txt = f"W252 min={lw_series_252.min():.2f}, max={lw_series_252.max():.2f}, std={lw_series_252.std():.2f}"
    ax.text(0.02, 0.94, txt, transform=ax.transAxes, va="top", fontsize=7.6,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.88, edgecolor="#cccccc"))
    ax.set_ylim(0.05, 1.00)
    ax.set_ylabel("Shrinkage Intensity rho_t")
    ax.set_title("A. Dynamic Ledoit-Wolf Shrinkage (Non-Overlapping 5d Blocks)")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=7.6)

    # Panel B: 4-Class Euler Risk Shares
    ax = axes[0, 1]
    classes = ["Equity", "Bond", "FX", "Commodity"]
    xc = np.arange(len(classes))
    names_b = list(class_risk_dict.keys())
    bw = 0.80 / max(len(names_b), 1)
    cols_b = ["#7f7f7f", "#1f77b4", "#2ca02c", "#ff7f0e"]
    for i, nm in enumerate(names_b):
        vals = [class_risk_dict[nm].get(c, 0.0) for c in classes]
        bs = ax.bar(xc + (i - (len(names_b) - 1) / 2.0) * bw, vals, width=bw, color=cols_b[i % len(cols_b)], label=nm)
        for b in bs:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2.0, h + 1.0, f"{h:.0f}%", ha="center", va="bottom", fontsize=6.6)
    ax.set_xticks(xc)
    ax.set_xticklabels(classes)
    ax.set_ylabel("Realized Euler Risk Share (%)")
    ax.set_title("B. 4-Class Realized Risk Share (D123__M1_SymRidge, 1.5x)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left", fontsize=7.4)

    # Panel C: 10-Asset Annualized Net Excess PnL
    ax = axes[1, 0]
    xa = np.arange(len(assets))
    names_c = list(asset_pnl_dict.keys())
    cw = 0.82 / max(len(names_c), 1)
    cols_c = ["#7f7f7f", "#1f77b4", "#d62728"]
    for i, nm in enumerate(names_c):
        vals = [asset_pnl_dict[nm].get(a, 0.0) for a in assets]
        ax.bar(xa + (i - (len(names_c) - 1) / 2.0) * cw, vals, width=cw, color=cols_c[i % len(cols_c)], label=nm)
    ax.axhline(0.0, color="#333333", linewidth=0.8)
    ax.set_xticks(xa)
    ax.set_xticklabels(assets, fontsize=7.8)
    ax.set_ylabel("Net Excess PnL Contribution (%/yr)")
    ax.set_title("C. 10-Asset Attribution (D123__M1_SymRidge, 1.5x)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left", fontsize=7.4)

    # Panel D: Counter-trend ghost hedge % vs Turnover
    ax = axes[1, 1]
    labels_d = [r["label"] for r in ghost_turn_rows]
    xd = np.arange(len(labels_d))
    ct_vals = [float(r["counter_trend_pct"]) for r in ghost_turn_rows]
    turn_vals = [float(r["ann_turnover"]) for r in ghost_turn_rows]

    ax2 = ax.twinx()
    b_ct = ax.bar(xd - 0.18, ct_vals, width=0.36, color="#d62728", alpha=0.82, label="Ghost Hedge (%)")
    b_tr = ax2.bar(xd + 0.18, turn_vals, width=0.36, color="#1f77b4", alpha=0.85, label="Ann. Turnover (x)")
    for b in b_ct:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2.0, h + 0.25, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.5, color="#8c1515")
    for b in b_tr:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2.0, h + 0.25, f"{h:.1f}x", ha="center", va="bottom", fontsize=6.5, color="#0d3b66")

    ax.set_xticks(xd)
    ax.set_xticklabels(labels_d, fontsize=7.6)
    ax.set_ylabel("Counter-Trend Asset-Days (%)", color="#8c1515")
    ax2.set_ylabel("Annualized Turnover (x)", color="#0d3b66")
    ax.set_ylim(0, max(ct_vals + [5.0]) * 1.25)
    ax2.set_ylim(0, max(turn_vals + [10.0]) * 1.25)
    ax.set_title("D. Ghost Counter-Trend Hedges & Turnover (D123__M1, 1.5x)")
    ax.grid(axis="y", alpha=0.22)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.4, framealpha=0.9)

    fig.suptitle("3D MVO Diagnostics: Dynamic Shrinkage, Risk Balance, Attribution & Sign Consistency", fontsize=12.5, fontweight="bold")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)

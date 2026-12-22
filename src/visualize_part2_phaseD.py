"""
Visualization module for Part 2 Phase D Finale (`src/visualize_part2_phaseD.py`):
One-Shot Holdout Unlock (2019-01-02 -> 2026-05-18) & Full 2004-2026 Archive.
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

VAULT_DT = pd.to_datetime("2019-01-01")


def plot_phaseD_equity_and_holdout(
    bt_map: Dict[str, pd.DataFrame],
    metrics_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """
    Fig 1:
      - Top (full width): 2004-2026 cumulative NAV with Holdout Vault shaded (>= 2019-01-01).
      - Bottom-Left: 2004-2026 underwater drawdowns with Holdout Vault shaded.
      - Bottom-Right: Grouped bar chart of Excess Sharpe (3 bps) in Dev / Holdout / Full.
    """
    fig = plt.figure(figsize=(14.6, 9.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.35, wspace=0.22)

    palette = {
        "C1_Champ_D123_Q2a": ("#1f77b4", 2.1, "-"),
        "C2_DynM4_Q2a": ("#17becf", 1.5, "-."),
        "C3_2D_D123_Q0": ("#2ca02c", 1.4, "--"),
        "C4_Formula_A5_Q0": ("#ff7f0e", 1.3, ":"),
        "Static_VolParity_1.5x": ("#333333", 1.15, "-."),
        "Benchmark_60_40": ("#7f7f7f", 1.1, "-"),
        "SPY_Buy_Hold": ("#d62728", 0.95, ":"),
    }

    # Panel A: Equity curve (log scale for clean 22-year readability)
    ax1 = fig.add_subplot(gs[0, :])
    sample_dates = pd.to_datetime(next(iter(bt_map.values()))["Date"])
    ax1.axvspan(VAULT_DT, sample_dates.max(), color="#ffeb99", alpha=0.28, label="Holdout Vault (2019-2026)")
    ax1.axvline(VAULT_DT, color="#b8860b", linestyle="--", linewidth=1.4)
    for name, bt in bt_map.items():
        if name == "C1_Champ_D123_Q2a_1.0x":
            continue
        col, lw, ls = palette.get(name, ("#444444", 1.2, "-"))
        ax1.plot(pd.to_datetime(bt["Date"]), bt["equity"].values, color=col, linewidth=lw, linestyle=ls, label=name)
    ax1.set_yscale("log")
    ax1.set_ylabel("NAV ($1 Start, Log Scale)")
    ax1.set_title("Part 2 Finale (2004-2026): Cumulative Equity Curves (Dev 2004-2018 vs Unlocked Holdout 2019-2026)")
    ax1.text(VAULT_DT, ax1.get_ylim()[1] * 0.85, "  Vault Unlock\n  2019-01-01", color="#8b6508", fontsize=8.0, fontweight="bold", va="top")
    ax1.grid(alpha=0.25, which="both")
    ax1.legend(loc="upper left", ncol=2, fontsize=7.6, framealpha=0.90)

    # Panel B: Underwater Drawdown
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.axvspan(VAULT_DT, sample_dates.max(), color="#ffeb99", alpha=0.28)
    ax2.axvline(VAULT_DT, color="#b8860b", linestyle="--", linewidth=1.2)
    for name in ["C1_Champ_D123_Q2a", "C3_2D_D123_Q0", "C4_Formula_A5_Q0", "Static_VolParity_1.5x", "Benchmark_60_40"]:
        if name in bt_map:
            bt = bt_map[name]
            col, lw, ls = palette[name]
            ax2.plot(pd.to_datetime(bt["Date"]), bt["drawdown"].values * 100.0, color=col, linewidth=lw, linestyle=ls, label=name)
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_title("Underwater Drawdown (%) (2004-2026)")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="lower left", fontsize=7.2, framealpha=0.88)

    # Panel C: Excess Sharpe (3 bps) grouped bars: Dev / Holdout / Full
    ax3 = fig.add_subplot(gs[1, 1])
    order = [
        ("C1_Champ_D123_Q2a", "C1\nD123+Q2a"),
        ("C2_DynM4_Q2a", "C2\nM4+Q2a"),
        ("C3_2D_D123_Q0", "C3\nD123+Q0"),
        ("C4_Formula_A5_Q0", "C4\nA5+Q0"),
        ("Static_VolParity_1.5x", "Static\nRP"),
        ("Benchmark_60_40", "60/40"),
        ("SPY_Buy_Hold", "SPY\nB&H"),
    ]
    x = np.arange(len(order))
    w = 0.26
    for pi, (per, col, lbl) in enumerate([
        ("Dev", "#7f7f7f", "Dev (04-18)"),
        ("Holdout", "#d62728", "Holdout (19-26)"),
        ("Full", "#1f77b4", "Full (04-26)"),
    ]):
        vals = []
        for sname, _ in order:
            sub = metrics_df[(metrics_df["strategy"] == sname) & (metrics_df["period"] == per)]
            vals.append(float(sub.iloc[0]["exsh_3bps"]) if len(sub) else 0.0)
        bars = ax3.bar(x + (pi - 1) * w, vals, width=w, color=col, alpha=0.90, label=lbl)
        if per == "Holdout":
            for b in bars:
                h = b.get_height()
                ax3.text(b.get_x() + b.get_width() / 2.0, h + (0.015 if h >= 0 else -0.05),
                         f"{h:.2f}", ha="center", va="bottom" if h >= 0 else "top",
                         fontsize=6.3, color="#8c1515", fontweight="bold")
    ax3.axhline(0.0, color="#333333", linewidth=0.8)
    ax3.set_xticks(x)
    ax3.set_xticklabels([l for _, l in order], fontsize=7.2)
    ax3.set_ylabel("Excess Sharpe (3 bps)")
    ax3.set_title("Dev vs Unlocked Holdout vs Full Excess Sharpe")
    ax3.grid(axis="y", alpha=0.25)
    ax3.legend(loc="upper right", fontsize=7.2, framealpha=0.9)

    fig.subplots_adjust(left=0.06, right=0.98, top=0.94, bottom=0.08)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_phaseD_crisis_smile_and_fof(
    crisis_rows: List[dict],
    worst_spy_months: List[dict],
    holdout_class_pnl: Dict[str, float],
    holdout_ls_pnl: Dict[str, float],
    fof_bts_holdout: Dict[str, pd.DataFrame],
    out_path: Path,
) -> None:
    """
    Fig 2 (2x2):
      - A: Crisis Smile across 7 major episodes (C1 vs 60/40 vs SPY).
      - B: Worst 10% SPY calendar months (Full 2004-2026) — C1 return & win rate.
      - C: Holdout (2019-2026) 4-Class + Long/Short Net Excess PnL Attribution (C1).
      - D: FOF Enhancement in Holdout (100% 60/40 vs 75/25 C1 raw & vol-matched).
    """
    fig, axes = plt.subplots(2, 2, figsize=(14.6, 9.2))
    plt.subplots_adjust(hspace=0.38, wspace=0.26, left=0.07, right=0.97, top=0.91, bottom=0.10)

    # Panel A: Crisis Smile
    ax = axes[0, 0]
    labels_a = [r["short_label"] for r in crisis_rows]
    xa = np.arange(len(labels_a))
    bw = 0.26
    for idx_s, (key, col, lbl) in enumerate([
        ("C1_pct", "#1f77b4", "C1 Champ"),
        ("B6040_pct", "#7f7f7f", "60/40"),
        ("SPY_pct", "#d62728", "SPY B&H"),
    ]):
        vals = [float(r[key]) for r in crisis_rows]
        ax.bar(xa + (idx_s - 1) * bw, vals, width=bw, color=col, alpha=0.88, label=lbl)
    ax.axhline(0.0, color="#333333", linewidth=0.8)
    ax.set_xticks(xa)
    ax.set_xticklabels(labels_a, fontsize=7.4)
    ax.set_ylabel("Episode Cumulative Return (%)")
    ax.set_title("A. Crisis Smile: Dev & Unlocked Holdout Regimes")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower right", fontsize=7.5, framealpha=0.9)

    # Panel B: Worst 10% SPY months
    ax = axes[0, 1]
    spy_m = np.array([r["SPY_pct"] for r in worst_spy_months])
    c1_m = np.array([r["C1_pct"] for r in worst_spy_months])
    b60_m = np.array([r["B6040_pct"] for r in worst_spy_months])
    win_rate = float(np.mean(c1_m > 0.0) * 100.0)
    xm = np.arange(len(worst_spy_months))
    ax.bar(xm - 0.22, spy_m, width=0.42, color="#d62728", alpha=0.72, label=f"SPY (mean={np.mean(spy_m):+.1f}%)")
    ax.bar(xm + 0.22, c1_m, width=0.42, color="#1f77b4", alpha=0.90, label=f"C1 (mean={np.mean(c1_m):+.1f}%, win={win_rate:.0f}%)")
    ax.axhline(0.0, color="#333333", linewidth=0.8)
    ax.set_xticks(xm[::max(1, len(xm) // 9)])
    ax.set_xticklabels([worst_spy_months[i]["month"] for i in range(0, len(xm), max(1, len(xm) // 9))], rotation=30, fontsize=7.0)
    ax.set_ylabel("Monthly Return (%)")
    ax.set_title(f"B. Worst 10% SPY Months (2004-2026, n={len(xm)})")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower right", fontsize=7.5, framealpha=0.9)

    # Panel C: Holdout 4-Class + Long/Short Attribution
    ax = axes[1, 0]
    cats = ["Equity", "Bond", "FX", "Commodity", "Long Leg", "Short Leg"]
    vals_c = [
        holdout_class_pnl.get("Equity", 0.0),
        holdout_class_pnl.get("Bond", 0.0),
        holdout_class_pnl.get("FX", 0.0),
        holdout_class_pnl.get("Commodity", 0.0),
        holdout_ls_pnl.get("Long", 0.0),
        holdout_ls_pnl.get("Short", 0.0),
    ]
    cols_c = ["#1f77b4", "#1f77b4", "#1f77b4", "#1f77b4", "#2ca02c", "#d62728"]
    bars = ax.bar(cats, vals_c, color=cols_c, alpha=0.88)
    ax.axhline(0.0, color="#333333", linewidth=0.8)
    ax.axvline(3.5, color="#888888", linestyle="--", linewidth=1.0)
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2.0, h + (0.08 if h >= 0 else -0.14),
                f"{h:+.2f}%", ha="center", va="bottom" if h >= 0 else "top", fontsize=7.2, fontweight="bold")
    ax.set_ylabel("Annualized Net Excess PnL (%/yr)")
    ax.set_title("C. Holdout (2019-2026) C1 Attribution: 4-Class & Long/Short")
    ax.grid(axis="y", alpha=0.25)

    # Panel D: FOF Enhancement in Holdout (2019-2026)
    ax = axes[1, 1]
    styles_d = {
        "FOF_100_60_40": ("#7f7f7f", 1.5, "--"),
        "FOF_75_25_C1_Raw": ("#1f77b4", 2.0, "-"),
        "FOF_75_25_C1_VM": ("#2ca02c", 1.8, "-."),
    }
    for name, bt in fof_bts_holdout.items():
        col, lw, ls = styles_d.get(name, ("#333333", 1.3, "-"))
        ax.plot(pd.to_datetime(bt["Date"]), bt["equity"].values, color=col, linewidth=lw, linestyle=ls, label=name)
    ax.set_ylabel("NAV ($1 at 2019-01-02)")
    ax.set_title("D. FOF Holdout Test (2019-2026): 60/40 vs +25% C1")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=7.6, framealpha=0.9)

    fig.suptitle("Part 2 Finale Diagnostics: Crisis Smile, Tail Convexity, Holdout Attribution & FOF Test", fontsize=12.5, fontweight="bold")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)

"""
Diagnostic and comparison visualizations for Route 1 Standard Meta-Labeling
(`src/visualize_route1.py`). Pure ASCII English labels to avoid CJK glyph issues.
"""
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


STYLE_MAP = {
    "Buy_Hold": {"color": "#6B7280", "ls": "--", "lw": 1.3, "label": "Buy & Hold"},
    "Pure_Human": {"color": "#D97706", "ls": "-.", "lw": 1.5, "label": "Pure Human (M1)"},
    "R1_LocalHMM": {"color": "#0EA5E9", "ls": "-", "lw": 1.5, "label": "R1 LocalHMM"},
    "R1_HMM_Credit": {"color": "#10B981", "ls": "-", "lw": 1.6, "label": "R1 HMM+Credit"},
    "R1_HMM_Credit_VIX": {"color": "#7C3AED", "ls": "-", "lw": 1.9, "label": "R1 HMM+Credit+VIX"},
}


def plot_route1_equity_and_dd(results_by_market: Dict[str, dict], out_path: Path) -> None:
    """
    3 rows (SPY, N225, HSI) x 2 cols (Log Equity Curve, Drawdown %), highlighting
    each market's Inner-CV selected Route 1 variant with a thicker line and star.
    """
    order = [("spy", "US SPY (Excess vs 13W T-Bill)"), ("n225", "Japan Nikkei 225 (JPY, Rf=0)"), ("hsi", "HK Hang Seng (Excess vs 13W T-Bill)")]
    fig, axes = plt.subplots(3, 2, figsize=(15, 12.5), sharex=False)
    fig.patch.set_facecolor("white")

    for r_idx, (mkey, mtitle) in enumerate(order):
        res = results_by_market[mkey]
        dates = pd.to_datetime(res["dates"])
        winner = res["selected_r1_cid"]

        ax_eq = axes[r_idx, 0]
        ax_dd = axes[r_idx, 1]

        for cid in ["Buy_Hold", "Pure_Human", "R1_LocalHMM", "R1_HMM_Credit", "R1_HMM_Credit_VIX"]:
            bt = res["bts"][cid]
            st = STYLE_MAP[cid]
            hf = res["metrics"][cid]
            is_win = cid == winner
            lw = st["lw"] + (0.8 if is_win else 0.0)
            lbl = st["label"] + (" [InnerCV*]" if is_win else "")
            if cid == "Buy_Hold" or is_win or cid == "Pure_Human":
                lbl += f" (Sh={hf['sharpe']:.2f}, DD={hf['max_dd']*100:.0f}%)"

            eq = bt["equity"].values
            dd = (eq / np.maximum.accumulate(eq) - 1.0) * 100.0
            alpha = 1.0 if (is_win or cid in ("Buy_Hold", "Pure_Human")) else 0.72
            ax_eq.plot(dates, eq, color=st["color"], linestyle=st["ls"], linewidth=lw, alpha=alpha, label=lbl)
            ax_dd.plot(dates, dd, color=st["color"], linestyle=st["ls"], linewidth=lw, alpha=alpha, label=st["label"] + ("*" if is_win else ""))

        ax_eq.set_yscale("log")
        ax_eq.set_title(f"{mtitle} - Log Equity (2004-2026)", fontsize=11, fontweight="bold")
        ax_eq.set_ylabel("NAV (log)")
        ax_eq.grid(True, alpha=0.25)
        ax_eq.legend(loc="upper left", fontsize=7.6, framealpha=0.88)

        ax_dd.set_title(f"{mtitle} - Drawdown (%)", fontsize=11, fontweight="bold")
        ax_dd.set_ylabel("Drawdown (%)")
        ax_dd.grid(True, alpha=0.25)
        ax_dd.axhline(0.0, color="black", lw=0.6, alpha=0.5)

    fig.suptitle(
        "Route 1 Standard Meta-Labeling (Zero-Training Human Rule M1 + 100%-History HMM/Macro M2)",
        fontsize=13.5,
        fontweight="bold",
        y=0.992,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_route1_diagnostics(
    results_by_market: Dict[str, dict],
    prior_refs: Dict[str, dict],
    out_path: Path,
) -> None:
    """
    2x2 Diagnostic Panel:
      - TL: Primary Sharpe comparison (B&H vs Pure Human vs Old V3 vs Route 1 Winner vs R1 LocalHMM)
      - TR: Equal-Exposure MC Percentile across the 3 markets
      - BL: Long vs Short Model 2 Veto Precision (Avg 20d Aligned Return: Full Pass vs Vetoed)
      - BR: Top-10 Model 2 Feature Importances (SPY vs N225 vs HSI for R1_HMM_Credit_VIX)
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5))
    fig.patch.set_facecolor("white")

    mkeys = ["spy", "n225", "hsi"]
    mlabels = ["US SPY\n(ExSharpe)", "Nikkei 225\n(RawSh, Rf=0)", "Hang Seng\n(ExSharpe)"]
    x = np.arange(len(mkeys))

    # --- Top-left: Primary Sharpe ---
    ax = axes[0, 0]
    w = 0.17
    s_bh = [results_by_market[m]["metrics"]["Buy_Hold"]["sharpe"] for m in mkeys]
    s_hum = [results_by_market[m]["metrics"]["Pure_Human"]["sharpe"] for m in mkeys]
    s_old_v3 = [prior_refs[m]["old_v3_sharpe"] for m in mkeys]
    s_r1_loc = [results_by_market[m]["metrics"]["R1_LocalHMM"]["sharpe"] for m in mkeys]
    s_r1_win = [
        results_by_market[m]["metrics"][results_by_market[m]["selected_r1_cid"]]["sharpe"]
        for m in mkeys
    ]

    series_tl = [
        ("Buy & Hold", s_bh, "#9CA3AF"),
        ("Pure Human (M1)", s_hum, "#D97706"),
        ("Old V3 (ML M1)", s_old_v3, "#EF4444"),
        ("R1 LocalHMM", s_r1_loc, "#0EA5E9"),
        ("R1 InnerCV*", s_r1_win, "#7C3AED"),
    ]
    for i, (lbl, vals, col) in enumerate(series_tl):
        bars = ax.bar(x + (i - 2) * w, vals, w, color=col, label=lbl, alpha=0.92)
        for b, v in zip(bars, vals):
            va = "bottom" if v >= 0 else "top"
            offset = 0.012 if v >= 0 else -0.012
            ax.text(b.get_x() + b.get_width() / 2, v + offset, f"{v:.2f}", ha="center", va=va, fontsize=6.5, rotation=0)

    ax.axhline(0.0, color="black", lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(mlabels)
    ax.set_ylabel("Primary Sharpe")
    ax.set_title("Primary Sharpe: Old V3 (ML M1) vs Route 1 (Rule M1)", fontsize=11, fontweight="bold")
    ax.legend(fontsize=7.5, ncol=2, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # --- Top-right: Equal-Exposure MC Percentile ---
    ax = axes[0, 1]
    w2 = 0.20
    mc_hum = [results_by_market[m]["metrics"]["Pure_Human"]["equal_exposure_mc"]["sharpe_percentile"] for m in mkeys]
    mc_old_v3 = [prior_refs[m]["old_v3_mc"] for m in mkeys]
    mc_r1_loc = [results_by_market[m]["metrics"]["R1_LocalHMM"]["equal_exposure_mc"]["sharpe_percentile"] for m in mkeys]
    mc_r1_win = [
        results_by_market[m]["metrics"][results_by_market[m]["selected_r1_cid"]]["equal_exposure_mc"]["sharpe_percentile"]
        for m in mkeys
    ]
    for i, (lbl, vals, col) in enumerate([
        ("Pure Human (M1)", mc_hum, "#D97706"),
        ("Old V3 (ML M1)", mc_old_v3, "#EF4444"),
        ("R1 LocalHMM", mc_r1_loc, "#0EA5E9"),
        ("R1 InnerCV*", mc_r1_win, "#7C3AED"),
    ]):
        bars = ax.bar(x + (i - 1.5) * w2, vals, w2, color=col, label=lbl, alpha=0.92)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=6.8)

    ax.axhline(50.0, color="gray", ls="--", lw=0.8, alpha=0.7)
    ax.set_ylim(0, 112)
    ax.set_xticks(x)
    ax.set_xticklabels(["US SPY", "Nikkei 225", "Hang Seng"])
    ax.set_ylabel("Monte Carlo Percentile (%)")
    ax.set_title("Pure Timing Skill (Equal-Exposure MC Percentile)", fontsize=11, fontweight="bold")
    ax.legend(fontsize=7.5, ncol=2, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # --- Bottom-left: Long vs Short Veto Precision (Avg 20d Aligned Return %) ---
    ax = axes[1, 0]
    cats = ["SPY\nLong", "SPY\nShort", "N225\nLong", "N225\nShort", "HSI\nLong", "HSI\nShort"]
    cx = np.arange(len(cats))
    pass_vals = []
    veto_vals = []
    for m in mkeys:
        vt = results_by_market[m]["veto_telemetry"][results_by_market[m]["selected_r1_cid"]]
        pass_vals.extend([vt["long"]["avg_20d_full_pct"], vt["short"]["avg_20d_full_pct"]])
        veto_vals.extend([vt["long"]["avg_20d_vetoed_pct"], vt["short"]["avg_20d_vetoed_pct"]])

    bw = 0.34
    b1 = ax.bar(cx - bw / 2, pass_vals, bw, color="#10B981", label="Full Pass (1.0x)")
    b2 = ax.bar(cx + bw / 2, veto_vals, bw, color="#EF4444", label="Vetoed (0.0x)")
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            if np.isnan(v):
                continue
            va = "bottom" if v >= 0 else "top"
            off = 0.04 if v >= 0 else -0.04
            ax.text(b.get_x() + b.get_width() / 2, v + off, f"{v:+.2f}", ha="center", va=va, fontsize=6.5)

    ax.axhline(0.0, color="black", lw=0.7)
    ax.set_xticks(cx)
    ax.set_xticklabels(cats, fontsize=8.5)
    ax.set_ylabel("Avg Fwd 20d Aligned Return (%)")
    ax.set_title("Model 2 Veto Precision: Long vs Short (R1 InnerCV*)", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8, loc="best")
    ax.grid(axis="y", alpha=0.25)

    # --- Bottom-right: Top-10 Model 2 Feature Importances (R1_HMM_Credit_VIX) ---
    ax = axes[1, 1]
    imp_spy = results_by_market["spy"]["m2_importances"]["R1_HMM_Credit_VIX"]
    imp_n225 = results_by_market["n225"]["m2_importances"]["R1_HMM_Credit_VIX"]
    imp_hsi = results_by_market["hsi"]["m2_importances"]["R1_HMM_Credit_VIX"]
    imp_df = pd.DataFrame({"SPY": imp_spy, "N225": imp_n225, "HSI": imp_hsi}).fillna(0.0)
    imp_df["mean"] = imp_df.mean(axis=1)
    top10 = imp_df.sort_values("mean", ascending=False).head(10).iloc[::-1]

    y = np.arange(len(top10))
    bh = 0.26
    ax.barh(y + bh, top10["SPY"].values * 100, bh, color="#7C3AED", label="SPY")
    ax.barh(y, top10["N225"].values * 100, bh, color="#0EA5E9", label="N225")
    ax.barh(y - bh, top10["HSI"].values * 100, bh, color="#F59E0B", label="HSI")
    ax.set_yticks(y)
    ax.set_yticklabels(top10.index.tolist(), fontsize=7.8)
    ax.set_xlabel("Mean Split Share (%)")
    ax.set_title("Top-10 Model 2 Features (R1_HMM_Credit_VIX)", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="x", alpha=0.25)

    fig.suptitle(
        "Route 1 Cross-Market Diagnostics, Long/Short Veto Precision & Feature Importances",
        fontsize=13.5,
        fontweight="bold",
        y=0.992,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

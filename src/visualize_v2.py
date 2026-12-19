"""
Phase 1 (60 -> 80) Visualizations comparing V1 Baseline, V2 Cross-Market Ensemble,
50/50 Portfolio Overlay, and SPY Buy & Hold across 2004-2026 Out-of-Sample.
"""
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DRAWER_COLORS = {
    "vibe": "#2563eb",
    "credit": "#dc2626",
    "vix_atr": "#7c3aed",
    "rates_usd": "#059669",
}

DRAWER_LABELS = {
    "vibe": "K-Line Vibe (Clock / Box / Deduction)",
    "credit": "Smart-Money Credit Spread (FRED Baa/Aaa)",
    "vix_atr": "Implied Vol & True Range (VIX / VRPR / NATR)",
    "rates_usd": "Macro Liquidity (10Y-3M Curve / Rate & USD Shock)",
}


def plot_v2_equity_and_drawdown(
    oos_df: pd.DataFrame,
    bt_v2: pd.DataFrame,
    bt_v1: pd.DataFrame,
    bt_bh: pd.DataFrame,
    hf_v2: Dict,
    hf_v1: Dict,
    hf_bh: Dict,
    out_path: Path,
) -> None:
    dates = pd.to_datetime(oos_df["Date"])
    fig, axes = plt.subplots(
        3, 1, figsize=(13.5, 9.8), sharex=True, gridspec_kw={"height_ratios": [2.4, 1.35, 1.0]}
    )
    fig.patch.set_facecolor("white")

    crises = [
        ("2007-10-09", "2009-03-09", "2008 GFC"),
        ("2020-02-19", "2020-03-23", "COVID"),
        ("2022-01-03", "2022-10-12", "2022 Rate Bear"),
    ]
    for ax in axes:
        for s, e, _ in crises:
            ax.axvspan(pd.to_datetime(s), pd.to_datetime(e), color="#fee2e2", alpha=0.55, zorder=0)
        ax.grid(True, linestyle="--", alpha=0.35)

    blend_eq = np.cumprod(1.0 + 0.5 * bt_bh["net_ret"].values + 0.5 * bt_v2["net_ret"].values)
    b50 = hf_v2["portfolio_50_50_blend"]

    ax0 = axes[0]
    ax0.plot(
        dates,
        bt_v2["equity"],
        color="#1d4ed8",
        lw=2.3,
        label=f"V2 Macro+Vibe Ensemble (CAGR {hf_v2['cagr']*100:.1f}% | Sharpe {hf_v2['sharpe']:.2f} | MaxDD {hf_v2['max_dd']*100:.1f}% | Calmar {hf_v2['calmar']:.2f})",
    )
    ax0.plot(
        dates,
        blend_eq,
        color="#059669",
        lw=1.8,
        ls="-.",
        label=f"50/50 Blend (SPY + V2) (CAGR {b50['cagr']*100:.1f}% | Sharpe {b50['sharpe']:.2f} | MaxDD {b50['max_dd']*100:.1f}% | Calmar {b50['calmar']:.2f})",
    )
    ax0.plot(
        dates,
        bt_v1["equity"],
        color="#d97706",
        lw=1.5,
        ls="--",
        alpha=0.9,
        label=f"V1 Baseline Pure Vibe (CAGR {hf_v1['cagr']*100:.1f}% | Sharpe {hf_v1['sharpe']:.2f} | MaxDD {hf_v1['max_dd']*100:.1f}% | Calmar {hf_v1['calmar']:.2f})",
    )
    ax0.plot(
        dates,
        bt_bh["equity"],
        color="#475569",
        lw=1.4,
        alpha=0.82,
        label=f"SPY Buy & Hold (CAGR {hf_bh['cagr']*100:.1f}% | Sharpe {hf_bh['sharpe']:.2f} | MaxDD {hf_bh['max_dd']*100:.1f}% | Calmar {hf_bh['calmar']:.2f})",
    )
    ax0.set_yscale("log")
    ax0.set_ylabel("Cumulative NAV (Log Scale)")
    ax0.set_title(
        "Phase 1 (60 → 80) Out-of-Sample Economic Performance on SPY (2004–2026, Net of 3 bps Cost, 0% Cash Rate)",
        fontsize=12.5,
        fontweight="bold",
        pad=10,
    )
    ax0.legend(loc="upper left", frameon=True, facecolor="white", fontsize=9.0)

    ax1 = axes[1]
    ax1.fill_between(dates, bt_bh["drawdown"] * 100, 0, color="#94a3b8", alpha=0.30, label="SPY Drawdown")
    ax1.plot(dates, bt_v1["drawdown"] * 100, color="#d97706", lw=1.2, ls="--", alpha=0.85, label="V1 Baseline Drawdown")
    ax1.plot(dates, bt_v2["drawdown"] * 100, color="#1d4ed8", lw=1.7, label="V2 Ensemble Drawdown")
    ax1.set_ylabel("Drawdown (%)")
    ax1.set_ylim(-60, 2)
    ax1.legend(loc="lower left", frameon=True, facecolor="white", fontsize=8.8, ncol=3)

    ax2 = axes[2]
    ax2.step(dates, bt_v2["pos"], where="post", color="#0f766e", lw=1.1)
    ax2.fill_between(
        dates, 0, bt_v2["pos"], where=(bt_v2["pos"] >= 0), step="post", color="#10b981", alpha=0.35
    )
    ax2.fill_between(
        dates, 0, bt_v2["pos"], where=(bt_v2["pos"] < 0), step="post", color="#ef4444", alpha=0.45
    )
    ax2.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax2.set_ylim(-1.18, 1.18)
    ax2.set_ylabel("V2 Position")
    ax2.set_xlabel("Date (Out-of-Sample Expanding Walk-Forward)")

    plt.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_ablation_and_importances(
    ablation_rows: List[Dict],
    importances: pd.Series,
    feature_groups: Dict[str, List[str]],
    out_path: Path,
) -> None:
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(14.0, 5.8), gridspec_kw={"width_ratios": [1.05, 1.35]})
    fig.patch.set_facecolor("white")

    names = [r["short_name"] for r in ablation_rows]
    sharpes = [r["sharpe"] for r in ablation_rows]
    calmars = [r["calmar"] for r in ablation_rows]
    x = np.arange(len(names))
    w = 0.36

    b1 = ax0.bar(x - w / 2, sharpes, width=w, color="#1d4ed8", label="OOS Sharpe Ratio")
    b2 = ax0.bar(x + w / 2, calmars, width=w, color="#059669", label="OOS Calmar (CAGR / MaxDD)")
    ax0.set_xticks(x)
    ax0.set_xticklabels(names, rotation=20, fontsize=8.8)
    ax0.set_ylim(0, max(max(sharpes), max(calmars)) + 0.16)
    ax0.set_ylabel("Ratio")
    ax0.set_title("Stage 4 Feature Module Ablation Progression", fontsize=11.5, fontweight="bold")
    ax0.legend(loc="upper left", fontsize=8.8, frameon=True, facecolor="white")
    ax0.grid(True, axis="y", linestyle="--", alpha=0.35)

    for b in list(b1) + list(b2):
        val = b.get_height()
        ax0.text(
            b.get_x() + b.get_width() / 2,
            val + 0.015,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )

    # Right panel: Top 15 V2 Feature Importances colored by Orthogonal Drawer
    col_to_drawer = {}
    for g, cols in feature_groups.items():
        for c in cols:
            col_to_drawer[c] = g

    top = importances[importances > 0].head(15).iloc[::-1]
    drawers = [col_to_drawer.get(f, "vibe") for f in top.index]
    colors = [DRAWER_COLORS.get(d, "#64748b") for d in drawers]

    ax1.barh(range(len(top)), top.values * 100.0, color=colors, height=0.72)
    ax1.set_yticks(range(len(top)))
    ax1.set_yticklabels(top.index, fontsize=9)
    ax1.set_xlabel("Walk-Forward Ensemble Importance Share (%)")
    ax1.set_title("Top 15 V2 Features Across Orthogonal Drawers", fontsize=11.5, fontweight="bold")
    ax1.grid(True, axis="x", linestyle="--", alpha=0.35)

    seen = []
    handles = []
    for d in drawers[::-1]:
        if d not in seen:
            seen.append(d)
            handles.append(plt.Rectangle((0, 0), 1, 1, color=DRAWER_COLORS[d], label=DRAWER_LABELS[d]))
    ax1.legend(handles=handles, loc="lower right", fontsize=8.0, frameon=True, facecolor="white")

    plt.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_v2_case_studies(full_df: pd.DataFrame, out_path: Path) -> None:
    windows = [
        ("2008-01-02", "2009-05-01", "Case 1: 2008 GFC (Credit Widening Defense & Panic Bottom Re-entry)"),
        ("2015-05-01", "2016-12-30", "Case 2: 2015–2016 >6m Consolidation & Credit-Confirmed Breakout"),
        ("2019-12-01", "2021-02-28", "Case 3: 2020 COVID Flash Crash (VIX/VRPR Shock & Recovery)"),
        ("2021-12-01", "2023-07-31", "Case 4: 2022 Rate-Shock Bear Market & 2023 Uptrend"),
    ]
    df = full_df.copy()
    df["dt"] = pd.to_datetime(df["Date"])

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.8))
    fig.patch.set_facecolor("white")

    pos_color_map = {
        1.0: ("#bbf7d0", 0.45),
        0.5: ("#dcfce7", 0.35),
        0.0: ("#f1f5f9", 0.25),
        -0.5: ("#fee2e2", 0.42),
        -1.0: ("#fecaca", 0.56),
    }

    for ax, (s_date, e_date, title) in zip(axes.flat, windows):
        sub = df[(df["dt"] >= pd.to_datetime(s_date)) & (df["dt"] <= pd.to_datetime(e_date))].copy()
        if sub.empty:
            continue

        ax.plot(sub["dt"], sub["Close"], color="#0f172a", lw=1.7, label="SPY Close (Log)")
        ax.plot(sub["dt"], sub["MA20"], color="#2563eb", lw=1.2, label="MA 20")
        ax.plot(sub["dt"], sub["MA60"], color="#d97706", lw=1.2, label="MA 60")
        ax.plot(sub["dt"], sub["MA120"], color="#7c3aed", lw=1.3, label="MA 120")
        ax.plot(sub["dt"], sub["Deduct20"], color="#94a3b8", lw=0.9, ls=":", label="MA20 Deduct")

        dts = sub["dt"].values
        poss = sub["v2_pos"].fillna(0.0).values
        start_i = 0
        for i in range(1, len(sub) + 1):
            if i == len(sub) or poss[i] != poss[start_i]:
                col, alp = pos_color_map.get(float(poss[start_i]), ("#f1f5f9", 0.2))
                end_dt = dts[i] if i < len(sub) else dts[-1]
                ax.axvspan(dts[start_i], end_dt, color=col, alpha=alp, zorder=0)
                start_i = i

        pos_diff = pd.Series(poss).diff().fillna(0.0).values
        up_idx = np.where(pos_diff > 0)[0]
        dn_idx = np.where(pos_diff < 0)[0]
        if len(up_idx) > 0:
            ax.scatter(sub["dt"].iloc[up_idx], sub["Close"].iloc[up_idx], marker="^", color="#15803d", s=36, zorder=5, label="Increase Pos")
        if len(dn_idx) > 0:
            ax.scatter(sub["dt"].iloc[dn_idx], sub["Close"].iloc[dn_idx], marker="v", color="#b91c1c", s=36, zorder=5, label="Reduce/Short Pos")

        ax.set_yscale("log")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.tick_params(axis="x", rotation=20, labelsize=8.5)

    axes[0, 0].legend(loc="lower left", fontsize=7.8, ncol=2, frameon=True, facecolor="white")
    fig.suptitle(
        "V2 Visual Audit: Log Price, MA 20/60/120, Deduction Price & V2 Discrete Position Shading",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_crisis_alpha_and_audits(
    hf_v2: Dict, hf_v1: Dict, audit_res: Dict, out_path: Path
) -> None:
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13.8, 5.4), gridspec_kw={"width_ratios": [1.3, 1.0]})
    fig.patch.set_facecolor("white")

    ep_keys = [
        ("2004_2009_NonBull_Era", "2004–2009\nLost-Decade Era"),
        ("2008_GFC_PeakToTrough", "2008 GFC\nPeak-to-Trough"),
        ("2020_COVID_Crash", "2020 COVID\nFlash Crash"),
        ("2022_RateHike_Bear", "2022 Rate-Hike\nBear Market"),
    ]
    v2_vals, v1_vals, spy_vals, xlabels = [], [], [], []
    for k, lbl in ep_keys:
        if k in hf_v2["crisis_alpha"]["episodes"]:
            xlabels.append(lbl)
            v2_vals.append(hf_v2["crisis_alpha"]["episodes"][k]["strategy_cum_ret"] * 100.0)
            v1_vals.append(hf_v1["crisis_alpha"]["episodes"][k]["strategy_cum_ret"] * 100.0)
            spy_vals.append(hf_v2["crisis_alpha"]["episodes"][k]["spy_cum_ret"] * 100.0)

    x = np.arange(len(xlabels))
    w = 0.26
    ax0.bar(x - w, v2_vals, width=w, color="#1d4ed8", label="V2 Macro+Vibe Ensemble")
    ax0.bar(x, v1_vals, width=w, color="#d97706", label="V1 Baseline Pure Vibe")
    ax0.bar(x + w, spy_vals, width=w, color="#94a3b8", label="SPY Buy & Hold")
    ax0.axhline(0, color="#334155", lw=0.9)
    ax0.set_xticks(x)
    ax0.set_xticklabels(xlabels, fontsize=8.8)
    ax0.set_ylabel("Cumulative Return (%)")
    ax0.set_title("Crisis Alpha & Non-Bull Regime Stress Performance", fontsize=11.5, fontweight="bold")
    ax0.legend(loc="lower left", fontsize=8.5, frameon=True, facecolor="white")
    ax0.grid(True, axis="y", linestyle="--", alpha=0.35)

    # Right panel: Permutation & Equal-Exposure Timing Benchmark
    perm = audit_res["label_permutation"]
    mc_v2 = hf_v2["equal_exposure_mc"]
    labels = ["Sign-Flip\nPerm Mean", "V1 Baseline\n(60-pt)", "Equal-Exp\nRandom MC", "V2 Ensemble\n(Phase 1)"]
    vals = [perm["mean_shuffled_sharpe"], hf_v1["sharpe"], mc_v2["mc_mean_sharpe"], hf_v2["sharpe"]]
    cols = ["#cbd5e1", "#d97706", "#64748b", "#1d4ed8"]

    bars = ax1.bar(range(len(vals)), vals, color=cols, width=0.52)
    ax1.axhline(0, color="#334155", lw=1.0)
    ax1.set_ylim(min(min(vals), 0.0) - 0.14, max(vals) + 0.16)
    ax1.set_xticks(range(len(vals)))
    ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.set_ylabel("Out-of-Sample Sharpe Ratio")
    t_err = audit_res["pipeline_truncation"]["max_pos_diff"]
    ax1.set_title(
        f"Anti-Leakage & Pure Timing Benchmark\n(Truncation Error = {t_err:.1e} | Equal-Exp Rank = {mc_v2['sharpe_percentile']:.0f}%)",
        fontsize=10.8,
        fontweight="bold",
    )
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35)

    for b, v in zip(bars, vals):
        va = "bottom" if v >= 0 else "top"
        off = v + 0.02 if v >= 0 else v - 0.04
        ax1.text(b.get_x() + b.get_width() / 2, off, f"{v:.2f}", ha="center", va=va, fontsize=8.8, fontweight="bold")

    plt.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

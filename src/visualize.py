"""
Generate interpretability & economic performance charts for the SPY Clock + Deduction Price
Walk-Forward AI Strategy.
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


FEATURE_CATEGORY_MAP = {
    "ang_": "Clock Angle (时钟方向)",
    "clock_": "Clock Angle (时钟方向)",
    "ma20_clock": "Clock Angle (时钟方向)",
    "ma60_clock": "Clock Angle (时钟方向)",
    "ann_slope": "Clock Angle (时钟方向)",
    "consol_": "Consolidation >6m (密集成交)",
    "box_": "Consolidation >6m (密集成交)",
    "ma_ribbon": "MA Ribbon & Mouth (密集与开口)",
    "mouth_": "MA Ribbon & Mouth (密集与开口)",
    "ma_align": "MA Ribbon & Mouth (密集与开口)",
    "gap_ma": "MA Ribbon & Mouth (密集与开口)",
    "ma60_120": "MA Ribbon & Mouth (密集与开口)",
    "deduct": "Deduction Price (抵扣价)",
    "dist_deduct": "Deduction Price (抵扣价)",
    "rule2_": "Deduction Price (抵扣价)",
    "rule3_": "Deduction Price (抵扣价)",
    "dist_p_ma": "Price vs MA (围绕均线波动)",
    "z_dist_p": "Price vs MA (围绕均线波动)",
    "dist_ma20": "Price vs MA (围绕均线波动)",
    "ret_": "Price vs MA (围绕均线波动)",
}

CAT_COLORS = {
    "Clock Angle (时钟方向)": "#2563eb",
    "Consolidation >6m (密集成交)": "#7c3aed",
    "MA Ribbon & Mouth (密集与开口)": "#059669",
    "Deduction Price (抵扣价)": "#d97706",
    "Price vs MA (围绕均线波动)": "#0891b2",
    "Vol & Liquidity (波动与量能)": "#64748b",
}


def _categorize_feature(fname: str) -> str:
    for prefix, cat in FEATURE_CATEGORY_MAP.items():
        if fname.startswith(prefix) or prefix in fname:
            return cat
    return "Vol & Liquidity (波动与量能)"


def plot_equity_and_drawdown(
    oos_df: pd.DataFrame,
    bt_ai: pd.DataFrame,
    bt_human: pd.DataFrame,
    bt_bh: pd.DataFrame,
    m_ai: Dict,
    m_human: Dict,
    m_bh: Dict,
    out_path: Path,
) -> None:
    dates = pd.to_datetime(oos_df["Date"])
    fig, axes = plt.subplots(
        3, 1, figsize=(13, 9.5), sharex=True, gridspec_kw={"height_ratios": [2.4, 1.3, 1.0]}
    )
    fig.patch.set_facecolor("white")

    # Shaded stress periods
    crises = [
        ("2007-10-15", "2009-03-09", "2008 GFC"),
        ("2020-02-19", "2020-03-23", "COVID"),
        ("2022-01-03", "2022-10-12", "2022 Bear"),
    ]
    for ax in axes:
        for s, e, _ in crises:
            ax.axvspan(pd.to_datetime(s), pd.to_datetime(e), color="#fee2e2", alpha=0.55, zorder=0)
        ax.grid(True, linestyle="--", alpha=0.35)

    # Panel 1: Log Equity Curve
    ax0 = axes[0]
    ax0.plot(
        dates,
        bt_ai["equity"],
        color="#1d4ed8",
        lw=2.2,
        label=f"AI Walk-Forward Tree (CAGR {m_ai['cagr']*100:.1f}% | Sharpe {m_ai['sharpe']:.2f} | MaxDD {m_ai['max_dd']*100:.1f}%)",
    )
    ax0.plot(
        dates,
        bt_bh["equity"],
        color="#475569",
        lw=1.5,
        alpha=0.85,
        label=f"SPY Buy & Hold (CAGR {m_bh['cagr']*100:.1f}% | Sharpe {m_bh['sharpe']:.2f} | MaxDD {m_bh['max_dd']*100:.1f}%)",
    )
    ax0.plot(
        dates,
        bt_human["equity"],
        color="#d97706",
        lw=1.4,
        linestyle="--",
        alpha=0.9,
        label=f"Pure Human Rules (CAGR {m_human['cagr']*100:.1f}% | Sharpe {m_human['sharpe']:.2f} | MaxDD {m_human['max_dd']*100:.1f}%)",
    )
    ax0.set_yscale("log")
    ax0.set_ylabel("Cumulative NAV (Log Scale)")
    ax0.set_title(
        "Out-of-Sample Economic Performance on SPY (2004–2026, Net of 3 bps Transaction Cost)",
        fontsize=13,
        fontweight="bold",
        pad=10,
    )
    ax0.legend(loc="upper left", frameon=True, facecolor="white", fontsize=9.5)

    # Panel 2: Drawdown
    ax1 = axes[1]
    ax1.fill_between(dates, bt_bh["drawdown"] * 100, 0, color="#94a3b8", alpha=0.35, label="SPY Drawdown")
    ax1.plot(dates, bt_ai["drawdown"] * 100, color="#1d4ed8", lw=1.6, label="AI Strategy Drawdown")
    ax1.plot(dates, bt_human["drawdown"] * 100, color="#d97706", lw=1.1, ls="--", alpha=0.8, label="Human Rules Drawdown")
    ax1.set_ylabel("Drawdown (%)")
    ax1.set_ylim(-60, 2)
    ax1.legend(loc="lower left", frameon=True, facecolor="white", fontsize=8.5, ncol=3)

    # Panel 3: Discrete Position
    ax2 = axes[2]
    ax2.step(dates, bt_ai["pos"], where="post", color="#0f766e", lw=1.1)
    ax2.fill_between(
        dates, 0, bt_ai["pos"], where=(bt_ai["pos"] >= 0), step="post", color="#10b981", alpha=0.35
    )
    ax2.fill_between(
        dates, 0, bt_ai["pos"], where=(bt_ai["pos"] < 0), step="post", color="#ef4444", alpha=0.45
    )
    ax2.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax2.set_ylim(-1.15, 1.15)
    ax2.set_ylabel("AI Position")
    ax2.set_xlabel("Date (Out-of-Sample Walk-Forward)")

    plt.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance_and_clock_regimes(
    importances: pd.Series, oos_df: pd.DataFrame, bt_ai: pd.DataFrame, out_path: Path
) -> None:
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13.5, 5.8), gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.patch.set_facecolor("white")

    top = importances.head(15).iloc[::-1]
    cats = [_categorize_feature(f) for f in top.index]
    colors = [CAT_COLORS.get(c, "#64748b") for c in cats]

    ax0.barh(range(len(top)), top.values * 100, color=colors, edgecolor="none", height=0.72)
    ax0.set_yticks(range(len(top)))
    ax0.set_yticklabels(top.index, fontsize=9)
    ax0.set_xlabel("Average Split Gain / Importance Share (%)")
    ax0.set_title("Top 15 AI Feature Importances (Grouped by Vibe Logic)", fontsize=11.5, fontweight="bold")
    ax0.grid(True, axis="x", linestyle="--", alpha=0.35)

    # Legend by category
    seen = []
    handles = []
    for c in cats[::-1]:
        if c not in seen:
            seen.append(c)
            handles.append(plt.Rectangle((0, 0), 1, 1, color=CAT_COLORS[c], label=c.split(" (")[0]))
    ax0.legend(handles=handles, loc="lower right", fontsize=8, frameon=True, facecolor="white")

    # Right panel: AI behavior across the 5 Clock Regimes
    regime_labels = {
        -2.0: "5:00–6:00\nDown Accel",
        -1.0: "3:30–5:00\nDowntrend",
        0.0: "2:30–3:30\nConsolidation",
        1.0: "1:00–2:30\nUptrend",
        2.0: "12:00–1:00\nUp Accel",
    }
    tmp = pd.DataFrame(
        {
            "regime": oos_df["clock_regime"].values,
            "held_pos": bt_ai["held_pos"].values,
            "net_ret": bt_ai["net_ret"].values,
            "spy_ret": bt_ai["spy_ret"].values,
        }
    )
    keys = [-2.0, -1.0, 0.0, 1.0, 2.0]
    avg_pos = []
    counts_pct = []
    for k in keys:
        sub = tmp[tmp["regime"] == k]
        avg_pos.append(float(sub["held_pos"].mean()) if len(sub) > 0 else 0.0)
        counts_pct.append(100.0 * len(sub) / max(len(tmp), 1))

    x = np.arange(len(keys))
    bar_colors = ["#dc2626" if p < -0.05 else ("#16a34a" if p > 0.25 else "#64748b") for p in avg_pos]
    bars = ax1.bar(x, avg_pos, color=bar_colors, width=0.58, alpha=0.88)
    ax1.axhline(0, color="#334155", lw=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels([regime_labels[k] for k in keys], fontsize=8.5)
    ax1.set_ylim(-1.18, 1.25)
    ax1.set_ylabel("AI Average Discrete Position [-1, +1]")
    ax1.set_title("AI Position Allocation Across the 5 Clock Regimes", fontsize=11.5, fontweight="bold")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35)

    for b, p, cp in zip(bars, avg_pos, counts_pct):
        va = "bottom" if p >= 0 else "top"
        y_off = p + 0.04 if p >= 0 else p - 0.08
        ax1.text(
            b.get_x() + b.get_width() / 2.0,
            y_off,
            f"{p:+.2f}\n({cp:.0f}%d)",
            ha="center",
            va=va,
            fontsize=8,
            fontweight="bold",
        )

    plt.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_regime_case_studies(full_df: pd.DataFrame, out_path: Path) -> None:
    windows = [
        ("2008-01-02", "2009-05-01", "Case 1: 2008 Financial Crisis (Breakdown & Short/Cash Defense)"),
        ("2015-05-01", "2016-12-30", "Case 2: 2015–2016 >6m Consolidation Box & Bullish Mouth Breakout"),
        ("2019-12-01", "2021-02-28", "Case 3: 2020 COVID Crash (MA20+Deduct20 Exit & Trend Re-entry)"),
        ("2021-12-01", "2023-07-31", "Case 4: 2022 Rate-Hike Bear Market & 2023 Recovery"),
    ]
    df = full_df.copy()
    df["dt"] = pd.to_datetime(df["Date"])

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.8))
    fig.patch.set_facecolor("white")

    pos_color_map = {
        1.0: ("#bbf7d0", 0.45),
        0.5: ("#dcfce7", 0.35),
        0.0: ("#f1f5f9", 0.25),
        -0.5: ("#fee2e2", 0.40),
        -1.0: ("#fecaca", 0.55),
    }

    for ax, (s_date, e_date, title) in zip(axes.flat, windows):
        sub = df[(df["dt"] >= pd.to_datetime(s_date)) & (df["dt"] <= pd.to_datetime(e_date))].copy()
        if sub.empty:
            continue

        ax.plot(sub["dt"], sub["Close"], color="#0f172a", lw=1.7, label="SPY Close (Log)")
        ax.plot(sub["dt"], sub["MA20"], color="#2563eb", lw=1.2, label="MA 20")
        ax.plot(sub["dt"], sub["MA60"], color="#d97706", lw=1.2, label="MA 60")
        ax.plot(sub["dt"], sub["MA120"], color="#7c3aed", lw=1.3, label="MA 120")
        ax.plot(sub["dt"], sub["Deduct20"], color="#94a3b8", lw=0.9, ls=":", label="MA20 Deduct (t-19)")

        # Background shading by AI discrete position
        dts = sub["dt"].values
        poss = sub["ai_pos"].fillna(0.0).values
        start_i = 0
        for i in range(1, len(sub) + 1):
            if i == len(sub) or poss[i] != poss[start_i]:
                col, alp = pos_color_map.get(float(poss[start_i]), ("#f1f5f9", 0.2))
                end_dt = dts[i] if i < len(sub) else dts[-1]
                ax.axvspan(dts[start_i], end_dt, color=col, alpha=alp, zorder=0)
                start_i = i

        # Mark position transitions
        pos_diff = pd.Series(poss).diff().fillna(0.0).values
        up_idx = np.where(pos_diff > 0)[0]
        dn_idx = np.where(pos_diff < 0)[0]
        if len(up_idx) > 0:
            ax.scatter(
                sub["dt"].iloc[up_idx],
                sub["Close"].iloc[up_idx],
                marker="^",
                color="#15803d",
                s=36,
                zorder=5,
                label="Increase Pos",
            )
        if len(dn_idx) > 0:
            ax.scatter(
                sub["dt"].iloc[dn_idx],
                sub["Close"].iloc[dn_idx],
                marker="v",
                color="#b91c1c",
                s=36,
                zorder=5,
                label="Reduce/Short Pos",
            )

        ax.set_yscale("log")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.tick_params(axis="x", rotation=20, labelsize=8.5)

    axes[0, 0].legend(loc="lower left", fontsize=7.8, ncol=2, frameon=True, facecolor="white")
    fig.suptitle(
        "Log-Scale Visual Audit: Price, MA 20/60/120, Deduction Price & AI Position Shading (Green=Long, Gray=Flat, Red=Short)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_yearly_and_sanity(
    bt_ai: pd.DataFrame, bt_bh: pd.DataFrame, perm_res: Dict, trunc_res: Dict, out_path: Path
) -> None:
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.65, 1.0]})
    fig.patch.set_facecolor("white")

    tmp = pd.DataFrame(
        {
            "year": pd.to_datetime(bt_ai["Date"]).dt.year,
            "ai_r": bt_ai["net_ret"].values,
            "bh_r": bt_bh["net_ret"].values,
        }
    )
    yr_ai = tmp.groupby("year")["ai_r"].apply(lambda s: (1.0 + s).prod() - 1.0) * 100.0
    yr_bh = tmp.groupby("year")["bh_r"].apply(lambda s: (1.0 + s).prod() - 1.0) * 100.0

    x = np.arange(len(yr_ai))
    w = 0.38
    ax0.bar(x - w / 2, yr_ai.values, width=w, color="#1d4ed8", label="AI Walk-Forward Tree")
    ax0.bar(x + w / 2, yr_bh.values, width=w, color="#94a3b8", label="SPY Buy & Hold")
    ax0.axhline(0, color="#334155", lw=0.9)
    ax0.set_xticks(x)
    ax0.set_xticklabels(yr_ai.index.astype(str), rotation=45, fontsize=8.5)
    ax0.set_ylabel("Annual Net Return (%)")
    ax0.set_title("Year-by-Year Out-of-Sample Returns (2004–2026)", fontsize=11.5, fontweight="bold")
    ax0.legend(loc="upper left", fontsize=8.8, frameon=True, facecolor="white")
    ax0.grid(True, axis="y", linestyle="--", alpha=0.35)

    # Right panel: Permutation Sanity Test
    labels = [f"Shuffle #{i+1}" for i in range(len(perm_res["shuffled_sharpes"]))] + ["Real AI\nStrategy"]
    vals = list(perm_res["shuffled_sharpes"]) + [perm_res["real_oos_sharpe"]]
    cols = ["#cbd5e1"] * len(perm_res["shuffled_sharpes"]) + ["#1d4ed8"]

    bars = ax1.bar(range(len(vals)), vals, color=cols, width=0.55)
    ax1.axhline(0, color="#334155", lw=1.0)
    ax1.set_ylim(min(min(vals), 0.0) - 0.14, max(max(vals), 0.2) + 0.14)
    ax1.set_xticks(range(len(vals)))
    ax1.set_xticklabels(labels, rotation=25, fontsize=8.5)
    ax1.set_ylabel("Out-of-Sample Sharpe Ratio")
    ax1.set_title(
        f"Anti-Leakage Audit: Permutation vs Real\n(Truncation Max Error = {trunc_res['max_pos_diff']:.1e})",
        fontsize=11,
        fontweight="bold",
    )
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35)

    for b, v in zip(bars, vals):
        va = "bottom" if v >= 0 else "top"
        off = v + 0.02 if v >= 0 else v - 0.05
        ax1.text(b.get_x() + b.get_width() / 2, off, f"{v:.2f}", ha="center", va=va, fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

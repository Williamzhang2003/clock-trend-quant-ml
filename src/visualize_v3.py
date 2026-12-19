"""
Phase 2 (80 -> 90) Visualizations for Causal 3-State HMM + Two-Stage Meta-Labeling (`V3`):
  1. `v3_fig1_hmm_weather_regimes.png`:
     23-year SPY log curve + Causal 3-State HMM weather probabilities (Calm/Choppy/Crisis)
     + Crisis vs Calm year average weather bar comparison.
  2. `v3_fig2_equity_drawdown_v1_v2_v3.png`:
     V1 vs V2 vs V2.5 (Control) vs V3 (Meta-Labeling) vs 50/50 Blend vs SPY Buy & Hold
     with unified 13-week US T-Bill Excess Sharpe in legends.
  3. `v3_fig3_meta_veto_case_studies.png`:
     4 classic regimes (2008 GFC, 2015-16 Consolidation, 2020 COVID, 2022 Rate Bear)
     showing Model 1 Proposals vs Model 2 Vetoes (X) & Half-Cuts.
  4. `v3_fig4_meta_importances_and_audits.png`:
     Model 2 Feature Importances grouped by drawer + Unified 13-week T-Bill Excess-Sharpe
     Anti-Leakage & Equal-Exposure MC Audit.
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


M2_DRAWER_COLORS = {
    "hmm": "#0891b2",
    "credit": "#dc2626",
    "vix_atr": "#7c3aed",
    "rates_usd": "#059669",
    "m1_summary": "#2563eb",
}

M2_DRAWER_LABELS = {
    "hmm": "Causal 3-State HMM Weather",
    "credit": "Smart-Money Credit Spread",
    "vix_atr": "Implied Vol & ATR (VIX / VRPR / NATR)",
    "rates_usd": "Yield Curve & USD Shocks",
    "m1_summary": "Model 1 K-Line Proposal Summary",
}


def plot_hmm_weather_regimes(oos_df: pd.DataFrame, v3_oos: pd.DataFrame, out_path: Path) -> None:
    dates = pd.to_datetime(oos_df["Date"])
    fig, axes = plt.subplots(
        3, 1, figsize=(13.8, 9.2), gridspec_kw={"height_ratios": [1.8, 1.5, 1.1]}
    )
    fig.patch.set_facecolor("white")

    ax0 = axes[0]
    ax0.plot(dates, oos_df["Close"], color="#0f172a", lw=1.6, label="SPY Adjusted Close (Log Scale)")
    ax0.set_yscale("log")
    ax0.set_ylabel("SPY Price (Log)")
    ax0.set_title(
        "Causal 3-State Gaussian HMM Market Weather Detection (2004–2026 Out-of-Sample Forward Filtering Only)",
        fontsize=12.5,
        fontweight="bold",
        pad=10,
    )
    ax0.grid(True, linestyle="--", alpha=0.35)
    ax0.legend(loc="upper left", frameon=True, facecolor="white", fontsize=9.2)

    ax1 = axes[1]
    calm = v3_oos["hmm_prob_calm"].values * 100.0
    choppy = v3_oos["hmm_prob_choppy"].values * 100.0
    crisis = v3_oos["hmm_prob_crisis"].values * 100.0
    ax1.stackplot(
        dates,
        calm,
        choppy,
        crisis,
        labels=["Calm Trend (State 0)", "Choppy / Divergent (State 1)", "Crisis / Crash (State 2)"],
        colors=["#86efac", "#fde047", "#f87171"],
        alpha=0.85,
    )
    ax1.set_ylim(0, 100)
    ax1.set_ylabel("Filtered Prob (%)")
    ax1.set_xlabel("Date")
    ax1.legend(loc="upper right", ncol=3, frameon=True, facecolor="white", fontsize=9.0)
    ax1.grid(True, linestyle="--", alpha=0.3)

    # Bottom panel: Representative Crisis vs Calm Years
    ax2 = axes[2]
    yr_df = pd.DataFrame(
        {
            "year": pd.to_datetime(oos_df["Date"]).dt.year,
            "calm": calm,
            "choppy": choppy,
            "crisis": crisis,
        }
    )
    sel_years = [2008, 2013, 2017, 2020, 2022, 2024]
    sub_y = yr_df[yr_df["year"].isin(sel_years)].groupby("year").mean()
    x = np.arange(len(sub_y))
    w = 0.25
    ax2.bar(x - w, sub_y["calm"], width=w, color="#22c55e", label="Avg Calm %")
    ax2.bar(x, sub_y["choppy"], width=w, color="#eab308", label="Avg Choppy %")
    ax2.bar(x + w, sub_y["crisis"], width=w, color="#ef4444", label="Avg Crisis %")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{y}" for y in sub_y.index], fontsize=9.5, fontweight="bold")
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("Annual Avg (%)")
    ax2.set_title("Canonical Regime Separation: Crisis Years (2008/2020/2022) vs Calm Bull Years (2013/2017/2024)", fontsize=10.5, fontweight="bold")
    ax2.legend(loc="upper right", ncol=3, fontsize=8.8, frameon=True, facecolor="white")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_v3_equity_and_drawdown(
    oos_df: pd.DataFrame,
    bt_v3: pd.DataFrame,
    bt_v25: pd.DataFrame,
    bt_v2: pd.DataFrame,
    bt_v1: pd.DataFrame,
    bt_bh: pd.DataFrame,
    hf_v3: Dict,
    hf_v25: Dict,
    hf_v2: Dict,
    hf_v1: Dict,
    hf_bh: Dict,
    out_path: Path,
) -> None:
    dates = pd.to_datetime(oos_df["Date"])
    fig, axes = plt.subplots(
        3, 1, figsize=(13.8, 10.2), sharex=True, gridspec_kw={"height_ratios": [2.5, 1.35, 1.0]}
    )
    fig.patch.set_facecolor("white")

    crises = [
        ("2007-10-09", "2009-03-09"),
        ("2020-02-19", "2020-03-23"),
        ("2022-01-03", "2022-10-12"),
    ]
    for ax in axes:
        for s, e in crises:
            ax.axvspan(pd.to_datetime(s), pd.to_datetime(e), color="#fee2e2", alpha=0.50, zorder=0)
        ax.grid(True, linestyle="--", alpha=0.35)

    blend_eq = np.cumprod(1.0 + 0.5 * bt_bh["net_ret"].values + 0.5 * bt_v3["net_ret"].values)
    b50 = hf_v3["portfolio_50_50_blend"]

    ax0 = axes[0]
    ax0.plot(
        dates,
        bt_v3["equity"],
        color="#1d4ed8",
        lw=2.4,
        label=f"V3 HMM+Meta-Labeling (CAGR {hf_v3['cagr']*100:.1f}% | ExSharpe {hf_v3['sharpe']:.2f} | MaxDD {hf_v3['max_dd']*100:.1f}% | Calmar {hf_v3['calmar']:.2f})",
    )
    ax0.plot(
        dates,
        blend_eq,
        color="#059669",
        lw=1.7,
        ls="-.",
        label=f"50/50 Blend (SPY+V3) (CAGR {b50['cagr']*100:.1f}% | ExSharpe {b50['sharpe']:.2f} | MaxDD {b50['max_dd']*100:.1f}% | Calmar {b50['calmar']:.2f})",
    )
    ax0.plot(
        dates,
        bt_v2["equity"],
        color="#7c3aed",
        lw=1.5,
        ls="--",
        label=f"V2 Champion (80-pt) (CAGR {hf_v2['cagr']*100:.1f}% | ExSharpe {hf_v2['sharpe']:.2f} | MaxDD {hf_v2['max_dd']*100:.1f}% | Calmar {hf_v2['calmar']:.2f})",
    )
    ax0.plot(
        dates,
        bt_v25["equity"],
        color="#0891b2",
        lw=1.2,
        ls=":",
        alpha=0.9,
        label=f"V2.5 Single-Stage+HMM (CAGR {hf_v25['cagr']*100:.1f}% | ExSharpe {hf_v25['sharpe']:.2f} | MaxDD {hf_v25['max_dd']*100:.1f}%)",
    )
    ax0.plot(
        dates,
        bt_v1["equity"],
        color="#d97706",
        lw=1.2,
        ls="--",
        alpha=0.75,
        label=f"V1 Baseline (60-pt) (CAGR {hf_v1['cagr']*100:.1f}% | ExSharpe {hf_v1['sharpe']:.2f} | MaxDD {hf_v1['max_dd']*100:.1f}%)",
    )
    ax0.plot(
        dates,
        bt_bh["equity"],
        color="#475569",
        lw=1.4,
        alpha=0.80,
        label=f"SPY Buy & Hold (CAGR {hf_bh['cagr']*100:.1f}% | ExSharpe {hf_bh['sharpe']:.2f} | MaxDD {hf_bh['max_dd']*100:.1f}% | Calmar {hf_bh['calmar']:.2f})",
    )
    ax0.set_yscale("log")
    ax0.set_ylabel("Cumulative NAV (Log Scale)")
    ax0.set_title(
        "Phase 2 (80 → 90) Out-of-Sample Performance: Unified 13-Week T-Bill Excess Sharpe (2004–2026, 3 bps Cost, 0% Cash)",
        fontsize=12.0,
        fontweight="bold",
        pad=10,
    )
    ax0.legend(loc="upper left", frameon=True, facecolor="white", fontsize=8.3)

    ax1 = axes[1]
    ax1.fill_between(dates, bt_bh["drawdown"] * 100, 0, color="#94a3b8", alpha=0.28, label="SPY Drawdown")
    ax1.plot(dates, bt_v2["drawdown"] * 100, color="#7c3aed", lw=1.2, ls="--", alpha=0.85, label="V2 Drawdown")
    ax1.plot(dates, bt_v3["drawdown"] * 100, color="#1d4ed8", lw=1.7, label="V3 Meta-Labeling Drawdown")
    ax1.set_ylabel("Drawdown (%)")
    ax1.set_ylim(-60, 2)
    ax1.legend(loc="lower left", frameon=True, facecolor="white", fontsize=8.8, ncol=3)

    ax2 = axes[2]
    ax2.step(dates, bt_v3["pos"], where="post", color="#0f766e", lw=1.1)
    ax2.fill_between(dates, 0, bt_v3["pos"], where=(bt_v3["pos"] >= 0), step="post", color="#10b981", alpha=0.35)
    ax2.fill_between(dates, 0, bt_v3["pos"], where=(bt_v3["pos"] < 0), step="post", color="#ef4444", alpha=0.45)
    ax2.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax2.set_ylim(-1.18, 1.18)
    ax2.set_ylabel("V3 Position")
    ax2.set_xlabel("Date (Out-of-Sample Expanding Walk-Forward)")

    plt.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_meta_veto_case_studies(df: pd.DataFrame, v3_out: pd.DataFrame, out_path: Path) -> None:
    windows = [
        ("2008-01-02", "2009-05-01", "Case 1: 2008 GFC (M1 Proposals vs M2 Crisis Vetoes)"),
        ("2015-05-01", "2016-12-30", "Case 2: 2015–2016 Consolidation (M2 Half-Cut & Breakout Pass)"),
        ("2019-12-01", "2021-02-28", "Case 3: 2020 COVID Flash Crash (M2 Veto vs Rapid Re-entry)"),
        ("2021-12-01", "2023-07-31", "Case 4: 2022 Rate-Hike Bear Market (M2 Defense & 2023 Recovery)"),
    ]
    work = pd.DataFrame(
        {
            "dt": pd.to_datetime(df["Date"]),
            "Close": df["Close"].values,
            "MA20": df["MA20"].values,
            "MA60": df["MA60"].values,
            "MA120": df["MA120"].values,
            "p1_side": v3_out["p1_side"].fillna(0.0).values,
            "v3_pos": v3_out["v3_pos"].fillna(0.0).values,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.8))
    fig.patch.set_facecolor("white")

    pos_color_map = {
        1.0: ("#bbf7d0", 0.45),
        0.5: ("#dcfce7", 0.35),
        0.0: ("#f1f5f9", 0.30),
        -0.5: ("#fee2e2", 0.42),
        -1.0: ("#fecaca", 0.56),
    }

    for ax, (s_dt, e_dt, title) in zip(axes.flat, windows):
        sub = work[(work["dt"] >= pd.to_datetime(s_dt)) & (work["dt"] <= pd.to_datetime(e_dt))].copy().reset_index(drop=True)
        if sub.empty:
            continue

        ax.plot(sub["dt"], sub["Close"], color="#0f172a", lw=1.7, label="SPY Close (Log)")
        ax.plot(sub["dt"], sub["MA20"], color="#2563eb", lw=1.1, label="MA 20")
        ax.plot(sub["dt"], sub["MA60"], color="#d97706", lw=1.1, label="MA 60")
        ax.plot(sub["dt"], sub["MA120"], color="#7c3aed", lw=1.2, label="MA 120")

        dts = sub["dt"].values
        poss = sub["v3_pos"].values
        start_i = 0
        for i in range(1, len(sub) + 1):
            if i == len(sub) or poss[i] != poss[start_i]:
                col, alp = pos_color_map.get(float(poss[start_i]), ("#f1f5f9", 0.2))
                end_dt = dts[i] if i < len(sub) else dts[-1]
                ax.axvspan(dts[start_i], end_dt, color=col, alpha=alp, zorder=0)
                start_i = i

        # Highlight M2 Veto days (where Model 1 proposed a trade, but Model 2 forced 0.0!)
        veto_mask = (sub["p1_side"] != 0.0) & (sub["v3_pos"] == 0.0)
        half_mask = (sub["p1_side"] != 0.0) & (sub["v3_pos"].abs() == 0.5)
        if veto_mask.any():
            # Plot veto markers sparsely (every 3rd day in streak) so chart stays clean
            v_idx = np.where(veto_mask.values)[0][::3]
            ax.scatter(
                sub["dt"].iloc[v_idx],
                sub["Close"].iloc[v_idx],
                marker="x",
                color="#dc2626",
                s=34,
                lw=1.4,
                zorder=5,
                label="M2 Vetoed M1 Proposal (0.0)",
            )
        if half_mask.any():
            h_idx = np.where(half_mask.values)[0][::5]
            ax.scatter(
                sub["dt"].iloc[h_idx],
                sub["Close"].iloc[h_idx],
                marker="d",
                color="#d97706",
                s=22,
                alpha=0.8,
                zorder=4,
                label="M2 Half-Cut (0.5x)",
            )

        ax.set_yscale("log")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.tick_params(axis="x", rotation=20, labelsize=8.5)

    axes[0, 0].legend(loc="lower left", fontsize=7.6, ncol=2, frameon=True, facecolor="white")
    fig.suptitle(
        "Two-Stage Meta-Labeling Audit: Model 1 K-Line Proposals vs Model 2 Vetoes (Red X) & Half-Cuts (Amber Diamond)",
        fontsize=12.0,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_meta_importances_and_audits(
    meta_importances: pd.Series,
    feature_groups: Dict[str, List[str]],
    hf_v3: Dict,
    hf_v2: Dict,
    hf_v1: Dict,
    audit_res: Dict,
    out_path: Path,
) -> None:
    from hmm_regime import HMM_FEATURE_COLS

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(14.0, 5.6), gridspec_kw={"width_ratios": [1.3, 1.05]})
    fig.patch.set_facecolor("white")

    def _m2_drawer(col: str) -> str:
        if col in HMM_FEATURE_COLS:
            return "hmm"
        for d in ("credit", "vix_atr", "rates_usd"):
            if col in feature_groups.get(d, []):
                return d
        return "m1_summary"

    top = meta_importances[meta_importances > 0].head(15).iloc[::-1]
    drawers = [_m2_drawer(c) for c in top.index]
    colors = [M2_DRAWER_COLORS.get(d, "#64748b") for d in drawers]

    ax0.barh(range(len(top)), top.values * 100.0, color=colors, height=0.72)
    ax0.set_yticks(range(len(top)))
    ax0.set_yticklabels(top.index, fontsize=8.8)
    ax0.set_xlabel("Model 2 Meta-Approval Importance Share (%)")
    ax0.set_title("Model 2 (Risk & Sizing Gatekeeper) Top 15 Features", fontsize=11.5, fontweight="bold")
    ax0.grid(True, axis="x", linestyle="--", alpha=0.35)

    seen = []
    handles = []
    for d in drawers[::-1]:
        if d not in seen:
            seen.append(d)
            handles.append(plt.Rectangle((0, 0), 1, 1, color=M2_DRAWER_COLORS[d], label=M2_DRAWER_LABELS[d]))
    ax0.legend(handles=handles, loc="lower right", fontsize=7.8, frameon=True, facecolor="white")

    # Right panel: Unified 13-week T-Bill Excess Sharpe Audit
    perm = audit_res["label_permutation"]
    mc_v3 = hf_v3["equal_exposure_mc"]
    labels = ["Sign-Flip\nPerm Mean", "V1 Baseline\n(60-pt)", "Equal-Exp\nRandom MC", "V2 (80-pt)\nSingle-Stage", "V3 (90-pt)\nHMM+Meta"]
    vals = [
        perm["mean_shuffled_excess_sharpe"],
        hf_v1["sharpe"],
        mc_v3["mc_mean_sharpe"],
        hf_v2["sharpe"],
        hf_v3["sharpe"],
    ]
    cols = ["#cbd5e1", "#d97706", "#64748b", "#7c3aed", "#1d4ed8"]

    bars = ax1.bar(range(len(vals)), vals, color=cols, width=0.54)
    ax1.axhline(0, color="#334155", lw=1.0)
    ax1.set_ylim(min(min(vals), 0.0) - 0.14, max(vals) + 0.16)
    ax1.set_xticks(range(len(vals)))
    ax1.set_xticklabels(labels, fontsize=8.4)
    ax1.set_ylabel("13-Week T-Bill Excess Sharpe Ratio")
    t_err = audit_res["pipeline_truncation"]["max_pos_diff"]
    ax1.set_title(
        f"Unified Excess-Sharpe & Anti-Leakage Audit\n(Full Truncation Error = {t_err:.1e} | Equal-Exp Rank = {mc_v3['sharpe_percentile']:.0f}%)",
        fontsize=10.5,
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

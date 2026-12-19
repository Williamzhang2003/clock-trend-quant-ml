"""
Diagnostic and ablation visualizations for the 3 Route 1 Upgrades
(`src/visualize_r1_upgrades.py`). Pure ASCII English labels.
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
    "Pure_Human_TBill": {"color": "#D97706", "ls": "-.", "lw": 1.5, "label": "Pure Human (TBill)"},
    "R1_Veto_CountryMacro_TBill": {"color": "#10B981", "ls": "-", "lw": 1.6, "label": "Veto + CountryMacro (TBill)"},
    "R1_FullAuth_LocalHMM_TBill": {"color": "#0EA5E9", "ls": "-", "lw": 1.7, "label": "FullAuth + LocalHMM (TBill)"},
    "R1_FullAuth_CountryMacro_TBill": {"color": "#7C3AED", "ls": "-", "lw": 2.1, "label": "FullAuth + CountryMacro (TBill)"},
}


def plot_r1_upgrades_equity_dd(results_by_market: Dict[str, dict], out_path: Path) -> None:
    order = [
        ("spy", "US SPY (Excess vs 13W T-Bill)"),
        ("n225", "Japan Nikkei 225 (Excess vs 13W T-Bill*)"),
        ("hsi", "HK Hang Seng (Excess vs 13W T-Bill)"),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(15.5, 12.8), sharex=False)
    fig.patch.set_facecolor("white")

    for r_idx, (mkey, mtitle) in enumerate(order):
        res = results_by_market[mkey]
        dates = pd.to_datetime(res["dates"])
        ax_eq = axes[r_idx, 0]
        ax_dd = axes[r_idx, 1]

        for cid in [
            "Buy_Hold",
            "Pure_Human_TBill",
            "R1_Veto_CountryMacro_TBill",
            "R1_FullAuth_LocalHMM_TBill",
            "R1_FullAuth_CountryMacro_TBill",
        ]:
            bt = res["bts"][cid]
            hf = res["metrics"][cid]
            st = STYLE_MAP[cid]
            eq = bt["equity"].values
            dd = (eq / np.maximum.accumulate(eq) - 1.0) * 100.0
            lbl = f"{st['label']} (ExSh={hf['sharpe']:.2f}, DD={hf['max_dd']*100:.0f}%)"
            ax_eq.plot(dates, eq, color=st["color"], ls=st["ls"], lw=st["lw"], label=lbl, alpha=0.95)
            ax_dd.plot(dates, dd, color=st["color"], ls=st["ls"], lw=st["lw"], label=st["label"], alpha=0.95)

        if mkey == "spy" and "V2_Champion_TBill" in res["bts"]:
            bt_v2 = res["bts"]["V2_Champion_TBill"]
            hf_v2 = res["metrics"]["V2_Champion_TBill"]
            eq_v2 = bt_v2["equity"].values
            dd_v2 = (eq_v2 / np.maximum.accumulate(eq_v2) - 1.0) * 100.0
            ax_eq.plot(
                dates, eq_v2, color="#EF4444", ls=":", lw=1.7,
                label=f"V2 Champion (TBill) (ExSh={hf_v2['sharpe']:.2f}, DD={hf_v2['max_dd']*100:.0f}%)",
            )
            ax_dd.plot(dates, dd_v2, color="#EF4444", ls=":", lw=1.5, label="V2 Champion (TBill)")

        ax_eq.set_yscale("log")
        ax_eq.set_title(f"{mtitle} - Log Equity (2004-2026)", fontsize=11, fontweight="bold")
        ax_eq.set_ylabel("NAV (log)")
        ax_eq.grid(True, alpha=0.25)
        ax_eq.legend(loc="upper left", fontsize=7.2, framealpha=0.88)

        ax_dd.set_title(f"{mtitle} - Drawdown (%)", fontsize=11, fontweight="bold")
        ax_dd.set_ylabel("Drawdown (%)")
        ax_dd.grid(True, alpha=0.25)
        ax_dd.axhline(0.0, color="black", lw=0.6, alpha=0.5)

    fig.suptitle(
        "Route 1 Three Upgrades: Local Country Macro + 13W US T-Bill Cash + Full Override Authority (Rule-M1 Only)",
        fontsize=13,
        fontweight="bold",
        y=0.992,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_r1_upgrades_ablation(results_by_market: Dict[str, dict], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.8))
    fig.patch.set_facecolor("white")

    mkeys = ["spy", "n225", "hsi"]
    mlabels = ["US SPY", "Nikkei 225*", "Hang Seng"]
    x = np.arange(len(mkeys))

    # --- Top-Left: Excess Sharpe Ablation Ladder ---
    ax = axes[0, 0]
    ladder = [
        ("Buy_Hold", "B&H", "#9CA3AF"),
        ("Pure_Human_Cash0", "Human (0%)", "#F59E0B"),
        ("Pure_Human_TBill", "Human (TBill)", "#D97706"),
        ("R1_Veto_LocalHMM_Cash0", "Veto Local (0%)", "#7DD3FC"),
        ("R1_Veto_LocalHMM_TBill", "Veto Local (TB)", "#0284C7"),
        ("R1_Veto_CountryMacro_TBill", "Veto Ctry (TB)", "#10B981"),
        ("R1_FullAuth_LocalHMM_TBill", "Full Local (TB)", "#6366F1"),
        ("R1_FullAuth_CountryMacro_TBill", "Full Ctry (TB)", "#7C3AED"),
    ]
    w = 0.105
    for i, (cid, lbl, col) in enumerate(ladder):
        vals = [results_by_market[m]["metrics"][cid]["sharpe"] for m in mkeys]
        bars = ax.bar(x + (i - 3.5) * w, vals, w, color=col, label=lbl, alpha=0.94)
        for b, v in zip(bars, vals):
            va = "bottom" if v >= 0 else "top"
            off = 0.010 if v >= 0 else -0.010
            ax.text(b.get_x() + b.get_width() / 2, v + off, f"{v:.2f}", ha="center", va=va, fontsize=5.7, rotation=90)
    ax.axhline(0.0, color="black", lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(mlabels, fontsize=9.5)
    ax.set_ylabel("Excess Sharpe (vs 13W US T-Bill)")
    ax.set_title("Excess Sharpe Ablation Ladder (2004-2026)", fontsize=11, fontweight="bold")
    ax.legend(fontsize=6.7, ncol=2, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # --- Top-Right: Calmar Ratio Comparison ---
    ax = axes[0, 1]
    cal_items = [
        ("Buy_Hold", "B&H", "#9CA3AF"),
        ("Pure_Human_TBill", "Human (TB)", "#D97706"),
        ("R1_Veto_LocalHMM_TBill", "Veto Local (TB)", "#0284C7"),
        ("R1_Veto_CountryMacro_TBill", "Veto Ctry (TB)", "#10B981"),
        ("R1_FullAuth_LocalHMM_TBill", "Full Local (TB)", "#6366F1"),
        ("R1_FullAuth_CountryMacro_TBill", "Full Ctry (TB)", "#7C3AED"),
    ]
    w2 = 0.135
    for i, (cid, lbl, col) in enumerate(cal_items):
        vals = [results_by_market[m]["metrics"][cid]["calmar"] for m in mkeys]
        bars = ax.bar(x + (i - 2.5) * w2, vals, w2, color=col, label=lbl, alpha=0.94)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.006, f"{v:.2f}", ha="center", va="bottom", fontsize=6.4)
    ax.axhline(0.0, color="black", lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(mlabels, fontsize=9.5)
    ax.set_ylabel("Calmar Ratio (CAGR / |MaxDD|)")
    ax.set_title("Calmar Ratio Across 3 Markets (TBill Cash)", fontsize=11, fontweight="bold")
    ax.legend(fontsize=7.2, ncol=2, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # --- Bottom-Left: FullAuth CountryMacro Override Action Share (%) ---
    ax = axes[1, 0]
    cats = ["Confirm\n(Agree)", "Veto\n(->Flat)", "Reverse\n(L<->S)", "Solo Entry\n(Flat->L/S)", "Stay Flat\n(Both 0)"]
    cx = np.arange(len(cats))
    bw = 0.25
    colors_m = {"spy": "#7C3AED", "n225": "#0EA5E9", "hsi": "#F59E0B"}
    labels_m = {"spy": "US SPY", "n225": "Nikkei 225", "hsi": "Hang Seng"}
    for i, m in enumerate(mkeys):
        ov = results_by_market[m]["override_telemetry"]["R1_FullAuth_CountryMacro_TBill"]["action_summary"]
        vals = [
            ov["confirm"]["pct"],
            ov["veto"]["pct"],
            ov["reverse"]["pct"],
            ov["solo_entry"]["pct"],
            ov["stay_flat"]["pct"],
        ]
        bars = ax.bar(cx + (i - 1) * bw, vals, bw, color=colors_m[m], label=labels_m[m], alpha=0.92)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.3)
    ax.set_xticks(cx)
    ax.set_xticklabels(cats, fontsize=8.3)
    ax.set_ylabel("% of OOS Days")
    ax.set_title("Model 2 Override Actions (FullAuth CountryMacro)", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # --- Bottom-Right: Top-6 Country Macro Features per Market (Side-by-Side Horizontal) ---
    ax = axes[1, 1]
    imp_lines = []
    for m, tag, col in [("spy", "SPY", "#7C3AED"), ("n225", "N225", "#0EA5E9"), ("hsi", "HSI", "#F59E0B")]:
        s = results_by_market[m]["m2_importances"]["R1_FullAuth_CountryMacro_TBill"].head(4)
        for fname, fval in s.items():
            imp_lines.append((f"[{tag}] {fname}", float(fval) * 100.0, col))
    imp_lines = imp_lines[::-1]
    y = np.arange(len(imp_lines))
    ax.barh(y, [t[1] for t in imp_lines], color=[t[2] for t in imp_lines], alpha=0.90)
    ax.set_yticks(y)
    ax.set_yticklabels([t[0] for t in imp_lines], fontsize=7.6)
    ax.set_xlabel("Mean Split Share (%)")
    ax.set_title("Top-4 Model 2 Features per Market (FullAuth CountryMacro)", fontsize=11, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)

    fig.suptitle(
        "Three Upgrades Ablation, Override Action Matrix & Country-Specific Drivers",
        fontsize=13,
        fontweight="bold",
        y=0.992,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

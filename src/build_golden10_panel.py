"""
Build unified Part 2 Golden `10 + 1` Multi-Asset daily panel
(`data/multi_asset_panel_golden10_daily.csv`) aligned onto the US `SPY` trading calendar
(`1996-10-31 -> 2026-05-18`, strictly ZERO bfill on USDJPY).

Asset Pool (10 Risk Assets across 4 Asset Classes + 1 Cash Base = 10 + 1):
  - Equities (2)   : SPY (US), HSI (HK, strict t-1 lag from existing panel)
  - Bonds (1)      : UST10Y (10Y US Treasury Constant-Maturity Par-Bond Total Return)
  - FX (1)         : USDJPY (strict t-1 lag `Date_FX < Date_US`, ZERO bfill)
  - Commodities (6): GC1 (Gold), CO1 (Brent), HG1 (Copper), S1 (Soybeans),
                     LC1 (Live Cattle), SB1 (Sugar #11) [Bloomberg roll-adjusted ER]
  - Cash Base (1)  : rate3m_lag1 (13-week US T-Bill yield in %, t-1 lagged)

NOTE: This script prints ONLY structural data-integrity checks (row counts, date ranges,
      null counts, min/max). It NEVER computes or prints returns/Sharpe after 2018-12-31
      (Holdout Vault remains physically locked).
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
BASE_PANEL_CSV = DATA_DIR / "multi_asset_panel_daily.csv"
USDJPY_CSV = DATA_DIR / "usdjpy_daily.csv"
COMM_XLSX = DATA_DIR / "Commodities Data.xlsx"
OUT_CSV = DATA_DIR / "multi_asset_panel_golden10_daily.csv"

START_FILTER_DATE = "1996-10-30"
END_CAP_DATE = "2026-05-18"

NEW_COMM_COLS = {
    "LC1": "LIVE CATTLE FUTR  Aug25",
    "SB1": "SUGAR #11 (WORLD) Jul25",
}


def main() -> None:
    print("[1/4] Loading base multi-asset panel (keeping SPY, HSI, UST10Y, GC1, CO1, HG1, S1, rate3m_lag1)...")
    base = pd.read_csv(BASE_PANEL_CSV)
    base = base[(base["Date"] >= START_FILTER_DATE) & (base["Date"] <= END_CAP_DATE)].copy()
    base = base.sort_values("Date").drop_duplicates(subset=["Date"], keep="last").reset_index(drop=True)

    keep_cols = [
        "Date",
        "SPY_Open", "SPY_High", "SPY_Low", "SPY_Close", "SPY_Volume",
        "rate3m_lag1",
        "HSI_Open", "HSI_High", "HSI_Low", "HSI_Close", "HSI_Volume",
        "UST10Y_yield_pct", "UST10Y_Close",
        "GC1_Close", "CO1_Close", "HG1_Close", "S1_Close",
    ]
    missing = [c for c in keep_cols if c not in base.columns]
    if missing:
        raise KeyError(f"Missing expected columns in base panel: {missing}")

    panel = base[keep_cols].copy()
    panel["Date_dt"] = pd.to_datetime(panel["Date"])

    print("[2/4] Merging USDJPY with strict Date_FX < Date_US lag (allow_exact_matches=False, ZERO bfill)...")
    fx = pd.read_csv(USDJPY_CSV)
    fx["Date_dt"] = pd.to_datetime(fx["Date"])
    fx = fx.sort_values("Date_dt").drop_duplicates(subset=["Date_dt"], keep="last").reset_index(drop=True)
    fx_keep = fx[["Date_dt", "Open", "High", "Low", "Close"]].rename(
        columns={
            "Open": "USDJPY_Open",
            "High": "USDJPY_High",
            "Low": "USDJPY_Low",
            "Close": "USDJPY_Close",
        }
    )
    panel = pd.merge_asof(
        panel.sort_values("Date_dt"),
        fx_keep,
        on="Date_dt",
        direction="backward",
        allow_exact_matches=False,
    )

    n_before_drop = len(panel)
    lead_nan_dates = panel.loc[panel["USDJPY_Close"].isna(), "Date"].tolist()
    panel = panel.dropna(subset=["USDJPY_Open", "USDJPY_High", "USDJPY_Low", "USDJPY_Close"]).reset_index(drop=True)
    print(f"      Dropped {n_before_drop - len(panel)} leading row(s) with no prior USDJPY quote: {lead_nan_dates}")

    print("[3/4] Merging LC1 (Live Cattle) & SB1 (Sugar #11) from Commodities Data.xlsx...")
    ri = pd.read_excel(COMM_XLSX, sheet_name="Return Indices")
    comm_new = pd.DataFrame()
    comm_new["Date_dt"] = pd.to_datetime(ri["Dates"], errors="coerce")
    for short_name, raw_col in NEW_COMM_COLS.items():
        if raw_col not in ri.columns:
            raise KeyError(f"Missing column {raw_col!r} in Return Indices sheet")
        comm_new[f"{short_name}_Close"] = pd.to_numeric(ri[raw_col], errors="coerce")
    comm_new = (
        comm_new.dropna(subset=["Date_dt"])
        .drop_duplicates(subset=["Date_dt"], keep="last")
        .sort_values("Date_dt")
        .reset_index(drop=True)
    )

    panel = pd.merge_asof(
        panel.sort_values("Date_dt"),
        comm_new,
        on="Date_dt",
        direction="backward",
        allow_exact_matches=True,
    )
    for k in NEW_COMM_COLS:
        panel[f"{k}_Close"] = panel[f"{k}_Close"].ffill()

    panel = panel.drop(columns=["Date_dt"])

    # Verify strict column ordering
    final_cols = [
        "Date",
        "SPY_Open", "SPY_High", "SPY_Low", "SPY_Close", "SPY_Volume",
        "HSI_Open", "HSI_High", "HSI_Low", "HSI_Close", "HSI_Volume",
        "UST10Y_yield_pct", "UST10Y_Close",
        "USDJPY_Open", "USDJPY_High", "USDJPY_Low", "USDJPY_Close",
        "GC1_Close", "CO1_Close", "HG1_Close", "S1_Close", "LC1_Close", "SB1_Close",
        "rate3m_lag1",
    ]
    panel = panel[final_cols]

    print("[4/4] Running structural data-integrity assertions (ZERO post-2018 performance stats)...")
    price_cols = [
        "SPY_Close", "HSI_Close", "UST10Y_Close", "USDJPY_Close",
        "GC1_Close", "CO1_Close", "HG1_Close", "S1_Close", "LC1_Close", "SB1_Close",
    ]
    print(f"\n=== Golden 10+1 Structural Summary ===")
    print(f"Rows: {len(panel)} | Range: {panel['Date'].iloc[0]} -> {panel['Date'].iloc[-1]}")

    for col in panel.columns:
        if col == "Date":
            continue
        n_null = int(panel[col].isna().sum())
        if n_null > 0:
            raise AssertionError(f"Found {n_null} NaN(s) in column {col}")

    for col in price_cols + ["rate3m_lag1"]:
        mn = float(panel[col].min())
        mx = float(panel[col].max())
        n_null = int(panel[col].isna().sum())
        print(f"  {col:14s}: nulls={n_null}, min={mn:10.4f}, max={mx:10.4f}")
        if col != "rate3m_lag1" and mn <= 0.0:
            raise AssertionError(f"Non-positive value found in {col}: min={mn}")

    # Double-check USDJPY strict t-1 lag on a sample of dates (no exact same-day leakage)
    sample_dates = ["1996-10-31", "1996-11-04", "2008-10-15", "2018-12-24"]
    fx_map = fx.set_index("Date")["Close"].to_dict()
    for d in sample_dates:
        row_val = float(panel.loc[panel["Date"] == d, "USDJPY_Close"].iloc[0])
        same_day = fx_map.get(d, None)
        prior_candidates = fx.loc[fx["Date"] < d]
        expected = float(prior_candidates["Close"].iloc[-1])
        if abs(row_val - expected) > 1e-12:
            raise AssertionError(f"USDJPY lag violation on {d}: got {row_val}, expected {expected}")
        print(f"  Lag check {d}: panel_USDJPY={row_val:.4f} == prev_FX_close={expected:.4f} (same_day={same_day})")

    panel.to_csv(OUT_CSV, index=False)
    print(f"\nSaved clean Golden 10+1 panel to {OUT_CSV}")


if __name__ == "__main__":
    main()

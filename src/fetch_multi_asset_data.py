"""
Build unified Part 2 `9 + 1` Multi-Asset daily panel (`data/multi_asset_panel_daily.csv`)
aligned onto US `SPY` trading calendar (`1993-01-29 -> 2026-05-18`).

Plan B asset pool (3 Equities + 2 US Treasury Total-Return Indices + 4 Bloomberg Commodity ER + 1 T-Bill Cash):
  - Equities (3)   : SPY (US), ^N225 (Japan, strict t-1 lag), ^HSI (HK, strict t-1 lag)
  - Bonds (2)      : UST10Y (10Y Constant-Maturity Par Bond Total Return), UST20Y (20Y, Jan-Sep 1993 spliced with 30Y)
                     reconstructed causally from official US Treasury daily par yield curves (`home.treasury.gov`)
  - Commodities (4): GC1 (Gold), CO1 (Brent Crude), HG1 (COMEX Copper), S1 (Soybeans)
                     from `data/Commodities Data.xlsx` sheet `Return Indices` (roll-adjusted ER)
  - Cash Base (1)  : rate3m_lag1 (13-week US T-Bill yield in %, t-1 lagged)

NOTE: This script prints ONLY structural data-integrity checks (row counts, date ranges, min/max, null counts).
      It NEVER computes or prints returns/Sharpe after 2018-12-31 (Holdout Vault remains strictly locked).
"""
import io
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from curl_cffi import requests as cr

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_CSV = DATA_DIR / "multi_asset_panel_daily.csv"

END_CAP_DATE = "2026-05-18"
START_CAP_DATE = "1993-01-29"

COMMODITY_COLS = {
    "GC1": "GOLD 100 OZ FUTR  Jun25",
    "CO1": "BRENT CRUDE FUTR  Jul25",
    "HG1": "COPPER FUTURE     Jul25",
    "S1": "SOYBEAN FUTURE    Jul25",
}


def fetch_us_treasury_par_yields(start_yr: int = 1993, end_yr: int = 2026) -> pd.DataFrame:
    """Fetch official daily US Treasury par yield curve CSVs from home.treasury.gov."""
    frames = []
    for yr in range(start_yr, end_yr + 1):
        url = (
            f"https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
            f"daily-treasury-rates.csv/{yr}/all?type=daily_treasury_yield_curve"
            f"&field_tdr_date_value={yr}&page&_format=csv"
        )
        last_err = None
        df_yr = None
        for attempt in range(3):
            try:
                r = cr.get(url, impersonate="chrome", timeout=20)
                if r.status_code == 200 and "Date" in r.text[:80]:
                    df_yr = pd.read_csv(io.StringIO(r.text))
                    break
                last_err = f"HTTP {r.status_code}"
            except Exception as exc:
                last_err = exc
            time.sleep(0.5 + attempt * 0.5)
        if df_yr is None:
            raise RuntimeError(f"Failed to fetch US Treasury yields for {yr}: {last_err}")
        keep = pd.DataFrame()
        keep["Date_dt"] = pd.to_datetime(df_yr["Date"], errors="coerce")
        keep["y10"] = pd.to_numeric(df_yr.get("10 Yr"), errors="coerce")
        keep["y20"] = pd.to_numeric(df_yr.get("20 Yr"), errors="coerce")
        keep["y30"] = pd.to_numeric(df_yr.get("30 Yr"), errors="coerce")
        keep = keep.dropna(subset=["Date_dt"])
        frames.append(keep)
        time.sleep(0.08)

    all_y = pd.concat(frames, ignore_index=True)
    all_y = all_y.drop_duplicates(subset=["Date_dt"], keep="last").sort_values("Date_dt").reset_index(drop=True)
    all_y["y20_spliced"] = all_y["y20"].combine_first(all_y["y30"])
    all_y["y10"] = all_y["y10"].ffill()
    all_y["y20_spliced"] = all_y["y20_spliced"].ffill()
    if all_y["y10"].isna().any() or all_y["y20_spliced"].isna().any():
        raise RuntimeError("Unexpected NaNs in US Treasury 10Y / 20Y yield curves")
    return all_y


def build_par_bond_tr_index(yield_pct: np.ndarray, maturity_yrs: float) -> np.ndarray:
    """
    Reconstruct strictly causal Constant-Maturity Semi-Annual Par-Bond Total Return Index:
      Given y_{t-1} and y_t (in decimal), M' = M - 1/252, h = y_t / 2:
        P_t = (y_{t-1}/2) * (1 - (1+h)^(-2M')) / h + (1+h)^(-2M')
        r_t = (P_t - 1.0) + y_{t-1} / 252.0
    `r_t` depends ONLY on y_{t-1} and y_t (zero look-ahead).
    """
    y = np.asarray(yield_pct, dtype=float) / 100.0
    n = len(y)
    m_prime = maturity_yrs - (1.0 / 252.0)
    idx = np.empty(n, dtype=float)
    idx[0] = 100.0
    for t in range(1, n):
        y_prev = y[t - 1]
        y_curr = y[t]
        h = y_curr / 2.0
        if abs(h) < 1e-8:
            price = 1.0 + (y_prev - y_curr) * m_prime
        else:
            disc = (1.0 + h) ** (-2.0 * m_prime)
            price = (y_prev / 2.0) * (1.0 - disc) / h + disc
        r_t = (price - 1.0) + y_prev / 252.0
        idx[t] = idx[t - 1] * (1.0 + r_t)
    if np.any(~np.isfinite(idx)) or np.any(idx <= 0.0):
        raise RuntimeError(f"Invalid bond total-return index for M={maturity_yrs}")
    return idx


def load_commodities_er() -> pd.DataFrame:
    xlsx_path = DATA_DIR / "Commodities Data.xlsx"
    ri = pd.read_excel(xlsx_path, sheet_name="Return Indices")
    out = pd.DataFrame()
    out["Date_dt"] = pd.to_datetime(ri["Dates"], errors="coerce")
    for short_name, raw_col in COMMODITY_COLS.items():
        if raw_col not in ri.columns:
            raise KeyError(f"Missing column {raw_col!r} in Commodities Data.xlsx Return Indices")
        out[f"{short_name}_Close"] = pd.to_numeric(ri[raw_col], errors="coerce")
    out = out.dropna(subset=["Date_dt"]).drop_duplicates(subset=["Date_dt"], keep="last")
    out = out.sort_values("Date_dt").reset_index(drop=True)
    return out


def align_strict_asia_ohlc(
    us_dates: pd.DataFrame, csv_path: Path, prefix: str
) -> pd.DataFrame:
    """
    Strictly backward timezone merge (`allow_exact_matches=False`):
    US trading day `t` sees ONLY Asian OHLC rows with `Date_Asia < Date_US`.
    """
    adf = pd.read_csv(csv_path)
    adf["Date_dt"] = pd.to_datetime(adf["Date"])
    adf = adf.sort_values("Date_dt").reset_index(drop=True)
    keep = adf[["Date_dt", "Open", "High", "Low", "Close", "Volume"]].rename(
        columns={
            "Open": f"{prefix}_Open",
            "High": f"{prefix}_High",
            "Low": f"{prefix}_Low",
            "Close": f"{prefix}_Close",
            "Volume": f"{prefix}_Volume",
        }
    )
    merged = pd.merge_asof(
        us_dates.sort_values("Date_dt"),
        keep,
        on="Date_dt",
        direction="backward",
        allow_exact_matches=False,
    )
    for col in [f"{prefix}_Open", f"{prefix}_High", f"{prefix}_Low", f"{prefix}_Close"]:
        merged[col] = merged[col].ffill().bfill()
    merged[f"{prefix}_Volume"] = merged[f"{prefix}_Volume"].fillna(0.0)
    return merged.drop(columns=["Date_dt"])


def main() -> None:
    print("[1/4] Loading master SPY calendar (1993-01-29 -> 2026-05-18)...")
    spy_raw = pd.read_csv(DATA_DIR / "spy_macro_daily.csv")
    spy_raw = spy_raw[(spy_raw["Date"] >= START_CAP_DATE) & (spy_raw["Date"] <= END_CAP_DATE)].copy()
    spy_raw = spy_raw.sort_values("Date").drop_duplicates(subset=["Date"], keep="last").reset_index(drop=True)

    panel = pd.DataFrame(
        {
            "Date": spy_raw["Date"].astype(str),
            "SPY_Open": pd.to_numeric(spy_raw["Open"], errors="coerce"),
            "SPY_High": pd.to_numeric(spy_raw["High"], errors="coerce"),
            "SPY_Low": pd.to_numeric(spy_raw["Low"], errors="coerce"),
            "SPY_Close": pd.to_numeric(spy_raw["Close"], errors="coerce"),
            "SPY_Volume": pd.to_numeric(spy_raw["Volume"], errors="coerce").fillna(0.0),
            "rate3m_lag1": pd.to_numeric(spy_raw["rate3m_lag1"], errors="coerce").ffill().bfill(),
        }
    )
    us_dates = pd.DataFrame({"Date_dt": pd.to_datetime(panel["Date"])})

    print("[2/4] Aligning Nikkei 225 (^N225) & Hang Seng (^HSI) with strict Date_Asia < Date_US lag...")
    n225_al = align_strict_asia_ohlc(us_dates, DATA_DIR / "n225_macro_daily.csv", "N225")
    hsi_al = align_strict_asia_ohlc(us_dates, DATA_DIR / "hsi_macro_daily.csv", "HSI")
    panel = pd.concat([panel, n225_al, hsi_al], axis=1)

    print("[3/4] Fetching official US Treasury daily yields (1993-2026) & building Par-Bond TR indices...")
    ust_y = fetch_us_treasury_par_yields(1993, 2026)
    ust_y["UST10Y_Close"] = build_par_bond_tr_index(ust_y["y10"].values, maturity_yrs=10.0)
    ust_y["UST20Y_Close"] = build_par_bond_tr_index(ust_y["y20_spliced"].values, maturity_yrs=20.0)
    ust_m = pd.merge_asof(
        us_dates.sort_values("Date_dt"),
        ust_y[["Date_dt", "y10", "y20_spliced", "UST10Y_Close", "UST20Y_Close"]].sort_values("Date_dt"),
        on="Date_dt",
        direction="backward",
        allow_exact_matches=True,
    )
    panel["UST10Y_yield_pct"] = ust_m["y10"].ffill().values
    panel["UST20Y_yield_pct"] = ust_m["y20_spliced"].ffill().values
    panel["UST10Y_Close"] = ust_m["UST10Y_Close"].ffill().values
    panel["UST20Y_Close"] = ust_m["UST20Y_Close"].ffill().values
    print(f"      US Treasury raw curve rows: {len(ust_y)} ({ust_y['Date_dt'].iloc[0].strftime('%Y-%m-%d')} -> {ust_y['Date_dt'].iloc[-1].strftime('%Y-%m-%d')})")

    print("[4/4] Loading Bloomberg Commodity Futures Return Indices (GC1, CO1, HG1, S1)...")
    comm = load_commodities_er()
    comm_m = pd.merge_asof(
        us_dates.sort_values("Date_dt"),
        comm.sort_values("Date_dt"),
        on="Date_dt",
        direction="backward",
        allow_exact_matches=True,
    )
    for k in COMMODITY_COLS:
        panel[f"{k}_Close"] = comm_m[f"{k}_Close"].ffill().values

    # Strict integrity assertions (NO post-2018 performance stats printed!)
    close_cols = [
        "SPY_Close", "N225_Close", "HSI_Close",
        "UST10Y_Close", "UST20Y_Close",
        "GC1_Close", "CO1_Close", "HG1_Close", "S1_Close",
        "rate3m_lag1",
    ]
    print("\n=== Structural Data-Integrity Summary (NO performance computed) ===")
    print(f"Rows: {len(panel)} | Range: {panel['Date'].iloc[0]} -> {panel['Date'].iloc[-1]}")
    for col in close_cols:
        n_null = int(panel[col].isna().sum())
        mn = float(panel[col].min())
        mx = float(panel[col].max())
        print(f"  {col:14s}: nulls={n_null}, min={mn:.4f}, max={mx:.4f}")
        if n_null > 0:
            raise AssertionError(f"Found {n_null} NaNs in {col}")
        if col != "rate3m_lag1" and mn <= 0.0:
            raise AssertionError(f"Non-positive value in {col}: min={mn}")

    panel.to_csv(OUT_CSV, index=False)
    print(f"\nSaved clean unified 9+1 panel to {OUT_CSV}")


if __name__ == "__main__":
    main()

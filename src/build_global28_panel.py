"""
Build unified Part 2 Phase C `Global 28 + 1` Institutional CTA daily panel
(`data/multi_asset_panel_global28_daily.csv`), aligned onto US `SPY` trading calendar
(`1996-10-31 -> 2026-05-18`, strictly ZERO bfill on FX, strict t-1 async lags!).

Asset Pool (28 Risk Assets across 4 Asset Classes + 1 Cash Base = 28 + 1):
  - Equities (4)    : SPY (US), HSI (HK t-1), N225 (JP t-1), GDAXI (DE t-1)
  - Bonds (2)       : UST2Y, UST10Y (causal Par-Bond TR from official home.treasury.gov yields)
  - G10 FX (5)      : USDJPY (t-1, Yahoo cache), GBPUSD / AUDUSD / CADUSD / CHFUSD (t-1, HKMA Open API)
  - Commodities (17): ALL 6 sub-sectors from `Commodities Data.xlsx` Return Indices (zero dup/neg):
                      Energy (CO1, NG1), Precious (GC1, SI1), Industrial (HG1, LAL, LNI, LZN),
                      Grains (C1, S1, W1), Softs (KC1, CT1, SB1, CC1), Livestock (LC1, LH1)
  - Cash Base (1)   : rate3m_lag1 (13-week US T-Bill)

NOTE: Prints ONLY structural integrity checks (row counts, date ranges, nulls, min/max, lag checks).
      NEVER computes or prints returns/Sharpe after 2018-12-31 (Holdout Vault remains locked).
"""
import io
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from curl_cffi import requests as cr

from fetch_multi_asset_data import build_par_bond_tr_index

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
BASE_PANEL_CSV = DATA_DIR / "multi_asset_panel_daily.csv"
USDJPY_CSV = DATA_DIR / "usdjpy_daily.csv"
GDAXI_CSV = DATA_DIR / "gdaxi_daily.csv"
COMM_XLSX = DATA_DIR / "Commodities Data.xlsx"
HKMA_CACHE_CSV = DATA_DIR / "hkma_g10_fx_daily.csv"
OUT_CSV = DATA_DIR / "multi_asset_panel_global28_daily.csv"

START_FILTER_DATE = "1996-10-30"
END_CAP_DATE = "2026-05-18"

COMMODITY_17_MAP: Dict[str, str] = {
    # Energy (2)
    "CO1": "BRENT CRUDE FUTR  Jul25",
    "NG1": "NATURAL GAS FUTR  Jun25",
    # Precious (2)
    "GC1": "GOLD 100 OZ FUTR  Jun25",
    "SI1": "SILVER FUTURE     Jul25",
    # Industrial (4)
    "HG1": "COPPER FUTURE     Jul25",
    "LAL": "LME ALUMINIUM",
    "LNI": "LME NICKEL",
    "LZN": "LME ZINC",
    # Grains (3)
    "C1": "CORN FUTURE       Jul25",
    "S1": "SOYBEAN FUTURE    Jul25",
    "W1": "WHEAT FUTURE(CBT) Jul25",
    # Softs (4)
    "KC1": "COFFEE 'C' FUTURE Jul25",
    "CT1": "COTTON NO.2 FUTR  Jul25",
    "SB1": "SUGAR #11 (WORLD) Jul25",
    "CC1": "COCOA FUTURE      Jul25",
    # Livestock (2)
    "LC1": "LIVE CATTLE FUTR  Aug25",
    "LH1": "LEAN HOGS FUTURE  Jul25",
}


def fetch_us_treasury_2y_10y(start_yr: int = 1996, end_yr: int = 2026) -> pd.DataFrame:
    """Fetch official daily US Treasury 2Y & 10Y par yields from home.treasury.gov."""
    frames = []
    for yr in range(start_yr, end_yr + 1):
        url = (
            f"https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
            f"daily-treasury-rates.csv/{yr}/all?type=daily_treasury_yield_curve"
            f"&field_tdr_date_value={yr}&page&_format=csv"
        )
        df_yr = None
        last_err = None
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
            raise RuntimeError(f"Failed US Treasury fetch for {yr}: {last_err}")
        keep = pd.DataFrame()
        keep["Date_dt"] = pd.to_datetime(df_yr["Date"], errors="coerce")
        keep["y2"] = pd.to_numeric(df_yr.get("2 Yr"), errors="coerce")
        keep["y10"] = pd.to_numeric(df_yr.get("10 Yr"), errors="coerce")
        keep = keep.dropna(subset=["Date_dt"])
        frames.append(keep)
        time.sleep(0.06)

    all_y = pd.concat(frames, ignore_index=True)
    all_y = all_y.drop_duplicates(subset=["Date_dt"], keep="last").sort_values("Date_dt").reset_index(drop=True)
    all_y["y2"] = all_y["y2"].ffill()
    all_y["y10"] = all_y["y10"].ffill()
    if all_y["y2"].isna().any() or all_y["y10"].isna().any():
        raise RuntimeError("Unexpected NaNs in US Treasury 2Y/10Y curves")
    return all_y


def fetch_hkma_g10_fx(start_date: str = "1996-10-20", end_date: str = "2026-05-19") -> pd.DataFrame:
    """
    Fetch official daily HKD cross rates from HKMA Open API (`er-eeri-daily`),
    cache locally to `data/hkma_g10_fx_daily.csv`, and compute clean USD pairs:
      GBPUSD = gbp/usd, AUDUSD = aud/usd, CADUSD = cad/usd, CHFUSD = chf/usd
    """
    if HKMA_CACHE_CSV.exists():
        print(f"      Loading cached HKMA FX file: {HKMA_CACHE_CSV}")
        return pd.read_csv(HKMA_CACHE_CSV)

    records: List[dict] = []
    offset = 0
    page_size = 1000
    while True:
        url = (
            "https://api.hkma.gov.hk/public/market-data-and-statistics/"
            f"monthly-statistical-bulletin/er-ir/er-eeri-daily"
            f"?pagesize={page_size}&offset={offset}&choose=end_of_day&from={start_date}&to={end_date}"
        )
        r = None
        last_err = None
        for attempt in range(3):
            try:
                resp = cr.get(url, impersonate="chrome", timeout=25)
                if resp.status_code == 200:
                    r = resp.json()
                    break
                last_err = f"HTTP {resp.status_code}"
            except Exception as exc:
                last_err = exc
            time.sleep(0.7 + attempt * 0.5)
        if r is None:
            raise RuntimeError(f"HKMA FX API failed at offset={offset}: {last_err}")

        recs = r.get("result", {}).get("records", [])
        if not recs:
            break
        for rec in recs:
            records.append(
                {
                    "Date": rec.get("end_of_day"),
                    "usd": rec.get("usd"),
                    "gbp": rec.get("gbp"),
                    "aud": rec.get("aud"),
                    "cad": rec.get("cad"),
                    "chf": rec.get("chf"),
                }
            )
        if len(recs) < page_size:
            break
        offset += page_size
        time.sleep(0.08)

    df = pd.DataFrame(records)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).drop_duplicates(subset=["Date"], keep="last").sort_values("Date").reset_index(drop=True)
    for col in ("usd", "gbp", "aud", "cad", "chf"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df.loc[df[col] <= 0.0, col] = np.nan

    # Compute USD pairs and strictly causal glitch sanitization (|pct_change| > 25% -> ffill prior valid)
    out = pd.DataFrame({"Date": df["Date"].dt.strftime("%Y-%m-%d")})
    for fx_name, num_col in [
        ("GBPUSD", "gbp"),
        ("AUDUSD", "aud"),
        ("CADUSD", "cad"),
        ("CHFUSD", "chf"),
    ]:
        s = (df[num_col] / df["usd"]).values.astype(float)
        clean = s.copy()
        last_good = np.nan
        n_glitch = 0
        for i in range(len(s)):
            v = s[i]
            if not np.isfinite(v) or v <= 0.0:
                clean[i] = last_good
                continue
            if np.isfinite(last_good) and abs(v / last_good - 1.0) > 0.25:
                clean[i] = last_good
                n_glitch += 1
            else:
                clean[i] = v
                last_good = v
        out[fx_name] = clean
        if n_glitch > 0:
            print(f"      Sanitized {n_glitch} single-day glitch quote(s) in {fx_name} (causal ffill)")

    out = out.dropna().reset_index(drop=True)
    out.to_csv(HKMA_CACHE_CSV, index=False)
    print(f"      Fetched & cached {len(out)} HKMA G10 FX rows ({out['Date'].iloc[0]} -> {out['Date'].iloc[-1]})")
    return out


def _merge_strict_lag_series(
    us_dates: pd.DataFrame, df_src: pd.DataFrame, date_col: str, col_map: Dict[str, str]
) -> pd.DataFrame:
    """Strict backward merge `Date_src < Date_US` (`allow_exact_matches=False`, ZERO bfill)."""
    src = df_src.copy()
    src["Date_dt"] = pd.to_datetime(src[date_col])
    src = src.sort_values("Date_dt").drop_duplicates(subset=["Date_dt"], keep="last").reset_index(drop=True)
    keep = src[["Date_dt"] + list(col_map.keys())].rename(columns=col_map)
    m = pd.merge_asof(
        us_dates.sort_values("Date_dt"),
        keep,
        on="Date_dt",
        direction="backward",
        allow_exact_matches=False,
    )
    return m.drop(columns=["Date_dt"])


def main() -> None:
    print("[1/5] Loading base SPY/HSI/N225/rate3m_lag1 calendar (1996-10-30 -> 2026-05-18)...")
    base = pd.read_csv(BASE_PANEL_CSV)
    base = base[(base["Date"] >= START_FILTER_DATE) & (base["Date"] <= END_CAP_DATE)].copy()
    base = base.sort_values("Date").drop_duplicates(subset=["Date"], keep="last").reset_index(drop=True)

    panel = base[
        [
            "Date",
            "SPY_Open", "SPY_High", "SPY_Low", "SPY_Close", "SPY_Volume",
            "HSI_Open", "HSI_High", "HSI_Low", "HSI_Close", "HSI_Volume",
            "N225_Open", "N225_High", "N225_Low", "N225_Close", "N225_Volume",
            "rate3m_lag1",
        ]
    ].copy()
    us_dates = pd.DataFrame({"Date_dt": pd.to_datetime(panel["Date"])})

    print("[2/5] Merging GDAXI (strict t-1 lag)...")
    gdaxi = pd.read_csv(GDAXI_CSV)
    gdaxi_m = _merge_strict_lag_series(
        us_dates, gdaxi, "Date",
        {"Open": "GDAXI_Open", "High": "GDAXI_High", "Low": "GDAXI_Low", "Close": "GDAXI_Close"},
    )
    panel = pd.concat([panel, gdaxi_m], axis=1)

    print("[3/5] Fetching official US Treasury 2Y & 10Y yields & reconstructing Par-Bond TR indices...")
    ust = fetch_us_treasury_2y_10y(1996, 2026)
    ust["UST2Y_Close"] = build_par_bond_tr_index(ust["y2"].values, maturity_yrs=2.0)
    ust["UST10Y_Close"] = build_par_bond_tr_index(ust["y10"].values, maturity_yrs=10.0)
    ust_m = pd.merge_asof(
        us_dates.sort_values("Date_dt"),
        ust[["Date_dt", "y2", "y10", "UST2Y_Close", "UST10Y_Close"]].sort_values("Date_dt"),
        on="Date_dt",
        direction="backward",
        allow_exact_matches=True,
    )
    panel["UST2Y_yield_pct"] = ust_m["y2"].ffill().values
    panel["UST10Y_yield_pct"] = ust_m["y10"].ffill().values
    panel["UST2Y_Close"] = ust_m["UST2Y_Close"].ffill().values
    panel["UST10Y_Close"] = ust_m["UST10Y_Close"].ffill().values

    print("[4/5] Merging G10 FX (USDJPY + HKMA GBPUSD/AUDUSD/CADUSD/CHFUSD, strict t-1, ZERO bfill)...")
    jpy = pd.read_csv(USDJPY_CSV)
    jpy_m = _merge_strict_lag_series(us_dates, jpy, "Date", {"Close": "USDJPY_Close"})
    hkma = fetch_hkma_g10_fx("1996-10-20", "2026-05-19")
    hkma_m = _merge_strict_lag_series(
        us_dates, hkma, "Date",
        {"GBPUSD": "GBPUSD_Close", "AUDUSD": "AUDUSD_Close", "CADUSD": "CADUSD_Close", "CHFUSD": "CHFUSD_Close"},
    )
    panel = pd.concat([panel, jpy_m, hkma_m], axis=1)

    # Drop leading row(s) with no prior FX quote (strictly NO bfill!)
    fx_close_cols = ["USDJPY_Close", "GBPUSD_Close", "AUDUSD_Close", "CADUSD_Close", "CHFUSD_Close"]
    n_before = len(panel)
    dropped_dates = panel.loc[panel[fx_close_cols].isna().any(axis=1), "Date"].tolist()
    panel = panel.dropna(subset=fx_close_cols).reset_index(drop=True)
    us_dates_clean = pd.DataFrame({"Date_dt": pd.to_datetime(panel["Date"])})
    print(f"      Dropped {n_before - len(panel)} leading row(s) without prior FX quotes: {dropped_dates}")

    print("[5/5] Merging 17 Bloomberg Commodity Futures Return Indices (all 6 sub-sectors)...")
    ri = pd.read_excel(COMM_XLSX, sheet_name="Return Indices")
    comm = pd.DataFrame({"Date_dt": pd.to_datetime(ri["Dates"], errors="coerce")})
    for short, raw_col in COMMODITY_17_MAP.items():
        if raw_col not in ri.columns:
            raise KeyError(f"Missing column {raw_col!r} in Return Indices")
        comm[f"{short}_Close"] = pd.to_numeric(ri[raw_col], errors="coerce")
    comm = comm.dropna(subset=["Date_dt"]).drop_duplicates(subset=["Date_dt"], keep="last").sort_values("Date_dt").reset_index(drop=True)
    comm_m = pd.merge_asof(
        us_dates_clean.sort_values("Date_dt"),
        comm,
        on="Date_dt",
        direction="backward",
        allow_exact_matches=True,
    )
    for short in COMMODITY_17_MAP:
        panel[f"{short}_Close"] = comm_m[f"{short}_Close"].ffill().values

    # Structural assertions ONLY (ZERO post-2018 performance stats!)
    all_28_close = [
        "SPY_Close", "HSI_Close", "N225_Close", "GDAXI_Close",
        "UST2Y_Close", "UST10Y_Close",
        "USDJPY_Close", "GBPUSD_Close", "AUDUSD_Close", "CADUSD_Close", "CHFUSD_Close",
    ] + [f"{k}_Close" for k in COMMODITY_17_MAP]

    print("\n=== Global 28+1 Structural Integrity Summary ===")
    print(f"Rows: {len(panel)} | Range: {panel['Date'].iloc[0]} -> {panel['Date'].iloc[-1]} | Assets: {len(all_28_close)}")
    for col in panel.columns:
        if col == "Date":
            continue
        n_null = int(panel[col].isna().sum())
        if n_null > 0:
            raise AssertionError(f"Found {n_null} NaN(s) in {col}")

    for col in all_28_close:
        mn = float(panel[col].min())
        mx = float(panel[col].max())
        if mn <= 0.0:
            raise AssertionError(f"Non-positive value in {col}: min={mn}")
        print(f"  {col:14s}: min={mn:10.4f}, max={mx:10.4f}")

    # Verify strict t-1 lag on HKMA GBPUSD & GDAXI for sample dates
    hk_map = hkma.set_index("Date")["GBPUSD"].to_dict()
    for d in ["1996-10-31", "2008-10-15", "2018-12-24"]:
        val = float(panel.loc[panel["Date"] == d, "GBPUSD_Close"].iloc[0])
        exp = float(hkma.loc[hkma["Date"] < d, "GBPUSD"].iloc[-1])
        if abs(val - exp) > 1e-12:
            raise AssertionError(f"GBPUSD lag violation on {d}: got {val}, exp {exp}")
        print(f"  Lag check GBPUSD {d}: panel={val:.5f} == prev_HKMA={exp:.5f} (same_day={hk_map.get(d)})")

    panel.to_csv(OUT_CSV, index=False)
    print(f"\nSaved clean Global 28+1 panel to {OUT_CSV}")


if __name__ == "__main__":
    main()

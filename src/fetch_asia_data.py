"""
Fetch Nikkei 225 (^N225) and Hang Seng Index (^HSI) daily OHLCV (1991-present)
and align US macro / VIX series from `data/spy_macro_daily.csv` with STRICT
Asian timezone zero-look-ahead alignment:
  - Tokyo / Hong Kong close 12-15 hours BEFORE New York closes on the same calendar date.
  - Using `pd.merge_asof(..., direction="backward", allow_exact_matches=False)` guarantees
    that Asian trading day `t` ONLY sees US macro/VIX values from strictly earlier US
    calendar dates (`Date_US < Date_Asia`), completely preventing timezone leakage.
"""
import json
import sys
import time
import urllib.parse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from fetch_macro_data import http_get_text

DATA_DIR = ROOT / "data"
SPY_MACRO_CSV = DATA_DIR / "spy_macro_daily.csv"


def fetch_eastmoney_index(secid: str) -> pd.DataFrame:
    """
    Fetch full daily OHLCV (`f51=Date, f52=Open, f53=Close, f54=High, f55=Low, f56=Volume`)
    from Eastmoney historical kline API in local market dates.
    """
    url = (
        f"https://push2his.eastmoney.com/api/qt/stock/kline/get"
        f"?secid={secid}&fields1=f1,f2,f3,f4,f5,f6"
        f"&fields2=f51,f52,f53,f54,f55,f56&klt=101&fqt=1&beg=19910101&end=20270101"
    )
    text = http_get_text(url, timeout_sec=25)
    payload = json.loads(text)
    klines = payload["data"]["klines"]
    rows = [line.split(",") for line in klines]
    df = pd.DataFrame(rows, columns=["Date", "Open", "Close", "High", "Low", "Volume"])
    for col in ["Open", "Close", "High", "Low", "Volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Close"]).drop_duplicates(subset=["Date"], keep="last")
    df = df[df["Close"] > 0].copy()
    df["raw_close"] = df["Close"]
    df["Open"] = df["Open"].fillna(df["Close"])
    df["High"] = np.maximum(df["High"].fillna(df["Close"]), df["Close"])
    df["Low"] = np.where(
        df["Low"].isna() | (df["Low"] <= 0) | (df["Low"] > df["Close"]),
        df["Close"],
        df["Low"],
    )
    df["Volume"] = df["Volume"].fillna(0.0)
    df["Date_dt"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date_dt").reset_index(drop=True)
    return df[["Date", "Date_dt", "Open", "High", "Low", "Close", "Volume", "raw_close"]]


def fetch_yahoo_ohlcv(symbol: str, local_tz: str) -> pd.DataFrame:
    """Fallback: Fetch daily OHLCV from Yahoo Finance v8 chart API using local market timezone."""
    period1 = 662688000  # 1991-01-01 UTC
    period2 = int(time.time()) + 86400
    enc = urllib.parse.quote(symbol)
    urls = [
        f"https://query1.finance.yahoo.com/v8/finance/chart/{enc}?period1={period1}&period2={period2}&interval=1d&includeAdjustedClose=true",
        f"https://query2.finance.yahoo.com/v8/finance/chart/{enc}?period1={period1}&period2={period2}&interval=1d&includeAdjustedClose=true",
    ]
    last_err = None
    for url in urls:
        try:
            text = http_get_text(url, timeout_sec=25)
            payload = json.loads(text)
            res = payload["chart"]["result"][0]
            ts = res["timestamp"]
            q = res["indicators"]["quote"][0]
            adj = (
                res["indicators"]["adjclose"][0]["adjclose"]
                if "adjclose" in res["indicators"]
                else q["close"]
            )
            dates = (
                pd.to_datetime(ts, unit="s", utc=True)
                .tz_convert(local_tz)
                .strftime("%Y-%m-%d")
            )
            df = pd.DataFrame(
                {
                    "Date": dates,
                    "raw_open": pd.to_numeric(q["open"], errors="coerce"),
                    "raw_high": pd.to_numeric(q["high"], errors="coerce"),
                    "raw_low": pd.to_numeric(q["low"], errors="coerce"),
                    "raw_close": pd.to_numeric(q["close"], errors="coerce"),
                    "adj_close": pd.to_numeric(adj, errors="coerce"),
                    "Volume": pd.to_numeric(q["volume"], errors="coerce").fillna(0.0),
                }
            )
            df = df.dropna(subset=["raw_close"]).drop_duplicates(subset=["Date"], keep="last")
            df = df[df["raw_close"] > 0].copy()
            df["adj_close"] = df["adj_close"].fillna(df["raw_close"])
            adj_factor = np.where(df["raw_close"] > 0, df["adj_close"] / df["raw_close"], 1.0)
            df["Open"] = df["raw_open"].fillna(df["raw_close"]) * adj_factor
            df["High"] = np.maximum(df["raw_high"].fillna(df["raw_close"]) * adj_factor, df["adj_close"])
            df["Low"] = df["raw_low"].fillna(df["raw_close"]) * adj_factor
            df["Low"] = np.where((df["Low"] <= 0) | (df["Low"] > df["adj_close"]), df["adj_close"], df["Low"])
            df["Close"] = df["adj_close"]
            df["Date_dt"] = pd.to_datetime(df["Date"])
            df = df.sort_values("Date_dt").reset_index(drop=True)
            if len(df) > 2000:
                return df[["Date", "Date_dt", "Open", "High", "Low", "Close", "Volume", "raw_close"]]
        except Exception as exc:
            last_err = exc
            time.sleep(1.0)
    raise RuntimeError(f"Failed to fetch {symbol}: {last_err}")


def merge_us_macro_asof_strict(asia_df: pd.DataFrame, us_macro_df: pd.DataFrame) -> pd.DataFrame:
    """
    Strictly backward merge with `allow_exact_matches=False`:
    Asian date `t` ONLY receives US rows with `Date_US < Date_Asia`.
    """
    merged = pd.merge_asof(
        asia_df.sort_values("Date_dt"),
        us_macro_df.sort_values("Date_dt"),
        on="Date_dt",
        direction="backward",
        allow_exact_matches=False,
    )
    merged = merged[merged["Date"] >= "1993-01-29"].reset_index(drop=True)
    return merged.drop(columns=["Date_dt"])


def main() -> None:
    if not SPY_MACRO_CSV.exists():
        raise FileNotFoundError(f"Missing {SPY_MACRO_CSV}")

    spy_macro = pd.read_csv(SPY_MACRO_CSV)
    macro_cols = ["vix_close", "baa10y_lag1", "aaa10y_lag1", "rate3m_lag1", "rate10y_lag1", "dxy_lag1"]
    us_macro = spy_macro[["Date"] + macro_cols].copy()
    us_macro["Date_dt"] = pd.to_datetime(us_macro["Date"])
    us_macro = us_macro.drop(columns=["Date"]).sort_values("Date_dt").reset_index(drop=True)

    targets = [
        ("^N225", "100.N225", "Asia/Tokyo", DATA_DIR / "n225_macro_daily.csv"),
        ("^HSI", "100.HSI", "Asia/Hong_Kong", DATA_DIR / "hsi_macro_daily.csv"),
    ]

    for sym, em_secid, tz, out_csv in targets:
        print(f"Fetching {sym} ({em_secid}, {tz})...")
        try:
            raw_asia = fetch_eastmoney_index(em_secid)
            print(f"  Eastmoney {em_secid} ok: {len(raw_asia)} rows")
        except Exception as e:
            print(f"  Eastmoney failed ({e}), falling back to Yahoo {sym}...")
            raw_asia = fetch_yahoo_ohlcv(sym, tz)

        # Restrict to <= SPY macro coverage end date (2026-12-16) for clean alignment
        raw_asia = raw_asia[raw_asia["Date"] <= spy_macro["Date"].max()].copy()
        merged = merge_us_macro_asof_strict(raw_asia, us_macro)
        merged.to_csv(out_csv, index=False)
        print(f"Saved {len(merged)} rows ({merged['Date'].iloc[0]} -> {merged['Date'].iloc[-1]}) to {out_csv}")
        print("Non-null counts & nonzero Volume days:")
        print(merged[["Close"] + macro_cols].notna().sum().to_string())
        print(f"Nonzero Volume days: {(merged['Volume'] > 0).sum()} / {len(merged)}")
        print("Head & Tail sample:")
        print(merged[["Date", "Open", "High", "Low", "Close", "Volume", "vix_close", "baa10y_lag1"]].head(2).to_string(index=False))
        print(merged[["Date", "Open", "High", "Low", "Close", "Volume", "vix_close", "baa10y_lag1"]].tail(3).to_string(index=False))
        print("-" * 60)


if __name__ == "__main__":
    main()

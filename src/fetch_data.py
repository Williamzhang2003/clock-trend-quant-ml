"""
Fetch SPY daily historical data from free public sources (Stooq adjusted daily CSV,
with Yahoo Finance fallbacks) and save clean adjusted OHLCV data.
"""
import io
import json
import time
import urllib.request
from pathlib import Path

import pandas as pd


DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OUT_CSV = DATA_DIR / "spy_daily.csv"


def fetch_stooq(symbol: str = "spy.us") -> pd.DataFrame:
    """
    Fetch daily dividend-and-split-adjusted OHLCV directly from Stooq CSV endpoint.
    Stooq daily series for US ETFs (spy.us) are split- and dividend-adjusted.
    """
    url = f"https://stooq.com/q/d/l/?s={symbol}&i=d"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
        )
    }
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=25) as resp:
        text = resp.read().decode("utf-8")
    if "Date,Open,High,Low,Close" not in text:
        raise RuntimeError(f"Unexpected Stooq response: {text[:200]}")
    df = pd.read_csv(io.StringIO(text))
    if df.empty:
        raise RuntimeError("Stooq returned empty dataframe")
    df["raw_close"] = df["Close"]
    return df[["Date", "Open", "High", "Low", "Close", "Volume", "raw_close"]]


def fetch_yahoo_v8(symbol: str = "SPY") -> pd.DataFrame:
    """Fallback: Fetch daily OHLCV + Adj Close from Yahoo Finance v8 chart API."""
    period1 = 725846400  # 1993-01-01 UTC
    period2 = int(time.time()) + 86400
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
        f"?period1={period1}&period2={period2}&interval=1d&includeAdjustedClose=true"
    )
    headers = {"User-Agent": "Mozilla/5.0"}
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=20) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    result = payload["chart"]["result"][0]
    timestamps = result["timestamp"]
    quote = result["indicators"]["quote"][0]
    adjclose = result["indicators"]["adjclose"][0]["adjclose"]
    dates = (
        pd.to_datetime(timestamps, unit="s", utc=True)
        .tz_convert("America/New_York")
        .strftime("%Y-%m-%d")
    )
    df = pd.DataFrame(
        {
            "Date": dates,
            "raw_open": quote["open"],
            "raw_high": quote["high"],
            "raw_low": quote["low"],
            "raw_close": quote["close"],
            "adj_close": adjclose,
            "Volume": quote["volume"],
        }
    ).dropna(subset=["raw_close", "adj_close"])
    adj_factor = df["adj_close"] / df["raw_close"]
    df["Open"] = df["raw_open"] * adj_factor
    df["High"] = df["raw_high"] * adj_factor
    df["Low"] = df["raw_low"] * adj_factor
    df["Close"] = df["adj_close"]
    return df[["Date", "Open", "High", "Low", "Close", "Volume", "raw_close"]]


def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["Close"]).copy()
    df = df.drop_duplicates(subset=["Date"], keep="last")
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    for col in ["Open", "High", "Low", "Close", "raw_close"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["Volume"] = pd.to_numeric(df["Volume"], errors="coerce").fillna(0.0)
    df = df[(df["Close"] > 0) & (df["High"] >= df["Low"])].reset_index(drop=True)
    df["Date"] = df["Date"].dt.strftime("%Y-%m-%d")
    return df[["Date", "Open", "High", "Low", "Close", "Volume", "raw_close"]]


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = None
    for name, fn in [("Stooq", fetch_stooq), ("Yahoo v8", fetch_yahoo_v8)]:
        try:
            print(f"Attempting {name}...")
            cand = fn()
            cand = clean_df(cand)
            if len(cand) > 1000:
                df = cand
                print(f"{name} succeeded with {len(df)} rows.")
                break
        except Exception as exc:
            print(f"{name} failed: {exc}")

    if df is None or df.empty:
        raise SystemExit("All data sources failed!")

    df.to_csv(OUT_CSV, index=False)
    print(f"Saved {len(df)} trading days to {OUT_CSV}")
    print(f"Date range: {df['Date'].iloc[0]} -> {df['Date'].iloc[-1]}")
    print("First 3 rows:")
    print(df.head(3).to_string(index=False))
    print("Last 3 rows:")
    print(df.tail(3).to_string(index=False))


if __name__ == "__main__":
    main()

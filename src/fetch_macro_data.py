"""
Fetch cross-market primary series (1991–2026) and merge onto SPY daily calendar
with strict Point-in-Time (PIT) anti-misalignment rules.
Uses `curl_cffi` (browser TLS) / macOS `/usr/bin/curl` to avoid Anaconda OpenSSL3 EOF errors,
and includes official CBOE CDN + FRED CDN + Yahoo Finance v8 endpoints.
"""
import io
import json
import subprocess
import time
import urllib.parse
from pathlib import Path

import numpy as np
import pandas as pd


DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SPY_CSV = DATA_DIR / "spy_daily.csv"
OUT_MACRO_CSV = DATA_DIR / "spy_macro_daily.csv"

UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)


def http_get_text(url: str, timeout_sec: int = 20) -> str:
    """Fetch URL text reliably via curl_cffi (if installed) or macOS /usr/bin/curl."""
    last_err = None
    # 1. Try curl_cffi with browser TLS fingerprint
    try:
        from curl_cffi import requests as c_requests
        r = c_requests.get(url, impersonate="chrome", timeout=timeout_sec)
        if r.status_code == 200 and len(r.text) > 100:
            return r.text
        last_err = f"curl_cffi status {r.status_code}"
    except Exception as e:
        last_err = e

    # 2. Fallback to macOS native /usr/bin/curl
    for attempt in range(2):
        try:
            proc = subprocess.run(
                [
                    "/usr/bin/curl",
                    "-sSL",
                    "--compressed",
                    "--connect-timeout",
                    "8",
                    "--max-time",
                    str(timeout_sec),
                    "-A",
                    UA,
                    url,
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            if len(proc.stdout) > 100:
                return proc.stdout
        except Exception as e:
            last_err = e
            time.sleep(0.8)

    raise RuntimeError(f"GET failed for {url}: {last_err}")


def fetch_fred_cdn(series_id: str) -> pd.Series:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    text = http_get_text(url, timeout_sec=18)
    if "DATE" not in text.upper() and "observation_date" not in text:
        raise RuntimeError(f"Unexpected FRED CSV for {series_id}: {text[:120]}")
    df = pd.read_csv(io.StringIO(text))
    dcol, vcol = df.columns[0], df.columns[1]
    df[dcol] = pd.to_datetime(df[dcol]).dt.strftime("%Y-%m-%d")
    df[vcol] = pd.to_numeric(df[vcol], errors="coerce")
    df = df[df[dcol] >= "1991-01-01"].dropna(subset=[vcol]).drop_duplicates(subset=[dcol], keep="last")
    s = df.set_index(dcol)[vcol]
    s.name = series_id
    return s


def fetch_cboe_vix() -> pd.Series:
    """Official CBOE daily VIX history CSV (1990-present)."""
    url = "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"
    text = http_get_text(url, timeout_sec=18)
    df = pd.read_csv(io.StringIO(text))
    df["DATE"] = pd.to_datetime(df["DATE"]).dt.strftime("%Y-%m-%d")
    df["CLOSE"] = pd.to_numeric(df["CLOSE"], errors="coerce")
    df = df[df["DATE"] >= "1991-01-01"].dropna(subset=["CLOSE"]).drop_duplicates(subset=["DATE"], keep="last")
    return df.set_index("DATE")["CLOSE"]


def fetch_yahoo_series(symbol: str, col_name: str, use_adj: bool = False) -> pd.Series:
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
            text = http_get_text(url, timeout_sec=18)
            payload = json.loads(text)
            res = payload["chart"]["result"][0]
            ts = res["timestamp"]
            if use_adj and "adjclose" in res["indicators"]:
                vals = res["indicators"]["adjclose"][0]["adjclose"]
            else:
                vals = res["indicators"]["quote"][0]["close"]
            dates = (
                pd.to_datetime(ts, unit="s", utc=True)
                .tz_convert("America/New_York")
                .strftime("%Y-%m-%d")
            )
            s = (
                pd.DataFrame({"Date": dates, col_name: pd.to_numeric(vals, errors="coerce")})
                .dropna()
                .drop_duplicates(subset=["Date"], keep="last")
                .set_index("Date")[col_name]
            )
            if len(s) > 500:
                return s
        except Exception as exc:
            last_err = exc
            time.sleep(0.8)
    raise RuntimeError(f"Yahoo fetch failed for {symbol}: {last_err}")


def align_causal_to_calendar(
    master_dates: pd.Index, ext_series: pd.Series, lag_trading_days: int
) -> pd.Series:
    union_idx = master_dates.union(ext_series.index).sort_values()
    aligned = ext_series.reindex(union_idx).ffill().reindex(master_dates)
    if lag_trading_days > 0:
        aligned = aligned.shift(lag_trading_days)
    return aligned


def main() -> None:
    if not SPY_CSV.exists():
        raise FileNotFoundError(f"Missing {SPY_CSV}")

    spy = pd.read_csv(SPY_CSV)
    spy_dates = pd.Index(spy["Date"].astype(str), name="Date")
    out = spy.copy().set_index("Date")

    # 1. Option Implied Volatility (^VIX, same-day US market close t)
    print("1. Fetching CBOE VIX (1991-2026)...")
    vix_raw = None
    for vname, vfn in [
        ("CBOE Official CDN", fetch_cboe_vix),
        ("Yahoo ^VIX", lambda: fetch_yahoo_series("^VIX", "VIX", False)),
        ("FRED VIXCLS", lambda: fetch_fred_cdn("VIXCLS")),
    ]:
        try:
            vix_raw = vfn()
            print(f"   {vname} ok: {len(vix_raw)} rows ({vix_raw.index[0]} -> {vix_raw.index[-1]})")
            break
        except Exception as e:
            print(f"   {vname} failed: {e}")
    if vix_raw is None:
        raise SystemExit("All VIX sources failed!")
    out["vix_close"] = align_causal_to_calendar(spy_dates, vix_raw, lag_trading_days=0)

    # 2. Corporate Bond Credit Spreads (FRED Full-History Moody's BAA10Y & AAA10Y + ICE HY/IG OAS)
    print("2. Fetching Corporate Bond Credit Spreads...")
    try:
        baa10y = fetch_fred_cdn("BAA10Y")
        aaa10y = fetch_fred_cdn("AAA10Y")
        hy_oas = fetch_fred_cdn("BAMLH0A0HYM2")
        ig_oas = fetch_fred_cdn("BAMLC0A0CM")
        out["baa10y_lag1"] = align_causal_to_calendar(spy_dates, baa10y, lag_trading_days=1)
        out["aaa10y_lag1"] = align_causal_to_calendar(spy_dates, aaa10y, lag_trading_days=1)
        out["hy_oas_lag1"] = align_causal_to_calendar(spy_dates, hy_oas, lag_trading_days=1)
        out["ig_oas_lag1"] = align_causal_to_calendar(spy_dates, ig_oas, lag_trading_days=1)
        out["credit_source"] = "FRED_MOODYS_AND_OAS"
        print(f"   FRED Credit ok: BAA10Y={len(baa10y)}, AAA10Y={len(aaa10y)}, HY={len(hy_oas)}, IG={len(ig_oas)}")
    except Exception as e:
        print(f"   FRED OAS fallback ({e}) -> Vanguard HY/IG vs Treasury daily spread...")
        vwehx = fetch_yahoo_series("VWEHX", "hy_tr", use_adj=True)
        vfitx = fetch_yahoo_series("VFITX", "tsy_mid_tr", use_adj=True)
        vwesx = fetch_yahoo_series("VWESX", "ig_tr", use_adj=True)
        vustx = fetch_yahoo_series("VUSTX", "tsy_long_tr", use_adj=True)
        common_hy = vwehx.index.union(vfitx.index).sort_values()
        hy_sp = -100.0 * np.log(vwehx.reindex(common_hy).ffill() / vfitx.reindex(common_hy).ffill())
        common_ig = vwesx.index.union(vustx.index).sort_values()
        ig_sp = -100.0 * np.log(vwesx.reindex(common_ig).ffill() / vustx.reindex(common_ig).ffill())
        out["baa10y_lag1"] = align_causal_to_calendar(spy_dates, ig_sp, lag_trading_days=1)
        out["hy_oas_lag1"] = align_causal_to_calendar(spy_dates, hy_sp, lag_trading_days=1)
        out["ig_oas_lag1"] = align_causal_to_calendar(spy_dates, ig_sp, lag_trading_days=1)
        out["credit_source"] = "YAHOO_VANGUARD_CORP_TSY_SPREAD"
        print(f"   Vanguard HY/IG vs Treasury spread ok: {len(vwehx)} rows")

    # 3. US Treasury Yield Curve (3M & 10Y, lagged t-1)
    print("3. Fetching US Treasury Yield Curve (3M & 10Y)...")
    try:
        r3m = fetch_fred_cdn("DGS3MO").combine_first(fetch_fred_cdn("DTB3"))
        r10y = fetch_fred_cdn("DGS10")
        print(f"   FRED DGS3MO/DGS10 ok: 3M={len(r3m)}, 10Y={len(r10y)}")
    except Exception as e:
        print(f"   FRED yields fallback to Yahoo ^IRX/^TNX ({e})...")
        r3m = fetch_yahoo_series("^IRX", "rate3m", use_adj=False)
        r10y = fetch_yahoo_series("^TNX", "rate10y", use_adj=False)
        print(f"   Yahoo ^IRX ({len(r3m)}) & ^TNX ({len(r10y)}) ok.")
    out["rate3m_lag1"] = align_causal_to_calendar(spy_dates, r3m, lag_trading_days=1)
    out["rate10y_lag1"] = align_causal_to_calendar(spy_dates, r10y, lag_trading_days=1)

    # 4. US Dollar Index (DX-Y.NYB or FRED Trade-Weighted USD, lagged t-1)
    print("4. Fetching US Dollar Liquidity Index...")
    try:
        dxy = fetch_yahoo_series("DX-Y.NYB", "dxy", use_adj=False)
        print(f"   Yahoo DX-Y.NYB ok: {len(dxy)} rows ({dxy.index[0]} -> {dxy.index[-1]})")
    except Exception as e:
        print(f"   Yahoo DX-Y.NYB fallback to FRED DTWEXBGS/DTWEXAFEGS ({e})...")
        dtw_new = fetch_fred_cdn("DTWEXBGS")      # 2006-01-02+
        dtw_old = fetch_fred_cdn("DTWEXM")        # 1973-01-02 to 2020-01-01
        # Causally splice at 2006-01-03 using exact 2006-01-03 overlap ratio (historical pre-2007 splice!)
        overlap_date = "2006-01-03"
        ratio = float(dtw_new.loc[overlap_date] / dtw_old.loc[overlap_date]) if overlap_date in dtw_new.index and overlap_date in dtw_old.index else 1.0
        dxy = pd.concat([dtw_old[dtw_old.index < "2006-01-02"] * ratio, dtw_new]).sort_index()
        print(f"   FRED spliced USD index ok: {len(dxy)} rows")
    out["dxy_lag1"] = align_causal_to_calendar(spy_dates, dxy, lag_trading_days=1)

    out = out.reset_index()
    out.to_csv(OUT_MACRO_CSV, index=False)

    print(f"\nSaved merged PIT dataset ({len(out)} rows, credit={out['credit_source'].iloc[-1]}) to {OUT_MACRO_CSV}")
    check_cols = ["Close", "baa10y_lag1", "aaa10y_lag1", "hy_oas_lag1", "vix_close", "rate3m_lag1", "rate10y_lag1", "dxy_lag1"]
    print("Non-null counts across 8,529 trading days:")
    print(out[check_cols].notna().sum().to_string())
    print("\nLast 3 rows:")
    print(out[["Date"] + check_cols].tail(3).to_string(index=False))


if __name__ == "__main__":
    main()

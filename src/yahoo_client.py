"""
Shared, polite Yahoo Finance daily OHLCV / close client for this project.

Fixes the common causes of HTTP 429 (Too Many Requests) / 403 (Forbidden) in the
previous ad-hoc fetchers:
  1. Process-wide request throttling (default >= 2.0s between Yahoo requests).
  2. Local disk caching (`data/.cache/yahoo/`, default TTL 12h) so repeated runs
     do not re-hit Yahoo for unchanged historical series.
  3. Proper session reuse (via `curl_cffi` when installed) + exponential backoff
     with jitter honoring `Retry-After` on HTTP 429 / 5xx.
  4. Fast fallback to `yfinance` (which manages Yahoo cookies/crumbs natively)
     before giving up with a clear `YahooAccessError` so callers can switch to
     non-Yahoo official sources (Stooq / FRED / CBOE / US Treasury / Eastmoney).

Environment variables (all optional):
  YAHOO_MIN_INTERVAL     Minimum seconds between Yahoo HTTP calls (default: 2.0)
  YAHOO_CACHE_TTL_HOURS  Disk cache TTL in hours; 0 disables cache (default: 12)
  YAHOO_MAX_RETRIES      Max retries per endpoint on 429/5xx (default: 2)
"""
from __future__ import annotations

import json
import os
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "data" / ".cache" / "yahoo"

DEFAULT_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)

_last_request_ts: float = 0.0
_cf_session = None


class YahooAccessError(RuntimeError):
    """Raised when Yahoo Finance rejects a request (e.g., persistent 429/403)."""

    def __init__(self, symbol: str, status_code: Optional[int], message: str) -> None:
        self.symbol = symbol
        self.status_code = status_code
        super().__init__(message)


def _get_min_interval() -> float:
    try:
        return max(0.0, float(os.environ.get("YAHOO_MIN_INTERVAL", "2.0")))
    except ValueError:
        return 2.0


def _get_cache_ttl_sec() -> float:
    try:
        hours = float(os.environ.get("YAHOO_CACHE_TTL_HOURS", "12"))
        return max(0.0, hours * 3600.0)
    except ValueError:
        return 12 * 3600.0


def _get_max_retries() -> int:
    try:
        return max(0, int(os.environ.get("YAHOO_MAX_RETRIES", "2")))
    except ValueError:
        return 2


def _throttle() -> None:
    global _last_request_ts
    min_gap = _get_min_interval()
    now = time.monotonic()
    wait = (_last_request_ts + min_gap) - now
    if wait > 0:
        time.sleep(wait)
    _last_request_ts = time.monotonic()


def _parse_retry_after(raw_value: Optional[str], default_wait: float) -> float:
    if not raw_value:
        return default_wait
    try:
        return min(60.0, max(1.0, float(raw_value.strip())))
    except ValueError:
        return default_wait


def _cache_path(symbol: str, start_date: str, local_tz: str) -> Path:
    safe_sym = re.sub(r"[^A-Za-z0-9_.-]+", "_", symbol)
    safe_tz = re.sub(r"[^A-Za-z0-9_.-]+", "_", local_tz)
    return CACHE_DIR / f"{safe_sym}_{start_date}_{safe_tz}.csv"


def _load_cache(path: Path) -> Optional[pd.DataFrame]:
    ttl = _get_cache_ttl_sec()
    if ttl <= 0 or not path.exists():
        return None
    age = time.time() - path.stat().st_mtime
    if age > ttl:
        return None
    try:
        df = pd.read_csv(path)
        if not df.empty and {"Date", "Open", "High", "Low", "Close", "Volume", "raw_close"}.issubset(df.columns):
            return df
    except Exception:
        return None
    return None


def _save_cache(path: Path, df: pd.DataFrame) -> None:
    if _get_cache_ttl_sec() <= 0 or df.empty:
        return
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
    except Exception:
        pass


def _get_cf_session():
    global _cf_session
    if _cf_session is not None:
        return _cf_session
    try:
        from curl_cffi import requests as c_requests
        _cf_session = c_requests.Session(impersonate="chrome")
        return _cf_session
    except Exception:
        return None


def _http_get_with_backoff(url: str, symbol: str, timeout_sec: int = 20) -> str:
    """GET a Yahoo endpoint using a shared session, throttling, and Retry-After backoff."""
    max_retries = _get_max_retries()
    headers = {
        "User-Agent": DEFAULT_UA,
        "Accept": "application/json,text/plain,*/*",
        "Accept-Language": "en-US,en;q=0.9",
    }
    session = _get_cf_session()
    last_status: Optional[int] = None
    last_err: str = "unknown error"

    for attempt in range(max_retries + 1):
        _throttle()
        retry_after_header: Optional[str] = None
        try:
            if session is not None:
                resp = session.get(url, headers=headers, timeout=timeout_sec)
                last_status = resp.status_code
                retry_after_header = resp.headers.get("Retry-After")
                if resp.status_code == 200 and resp.text:
                    return resp.text
                last_err = f"HTTP {resp.status_code}"
            else:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                    last_status = getattr(resp, "status", 200)
                    text = resp.read().decode("utf-8")
                    if text:
                        return text
        except urllib.error.HTTPError as exc:
            last_status = exc.code
            retry_after_header = exc.headers.get("Retry-After") if exc.headers else None
            last_err = f"HTTP {exc.code}: {exc.reason}"
        except Exception as exc:
            last_status = None
            last_err = str(exc)

        # Do not keep hammering Yahoo on permanent 403/404; only retry 429 or 5xx/network glitches.
        retryable = (last_status == 429) or (last_status is not None and last_status >= 500) or (last_status is None)
        if not retryable or attempt >= max_retries:
            break

        base_wait = 3.0 * (2 ** attempt) + random.uniform(0.3, 1.2)
        wait_sec = _parse_retry_after(retry_after_header, base_wait)
        print(f"   [Yahoo] {symbol} got {last_err}; backing off {wait_sec:.1f}s (attempt {attempt + 1}/{max_retries})...")
        time.sleep(wait_sec)

    raise YahooAccessError(
        symbol=symbol,
        status_code=last_status,
        message=f"Yahoo v8 rejected {symbol} ({last_err})",
    )


def _parse_v8_chart_json(text: str, local_tz: str) -> pd.DataFrame:
    payload = json.loads(text)
    chart = payload.get("chart") or {}
    if chart.get("error"):
        raise RuntimeError(f"Yahoo chart error: {chart['error']}")
    results = chart.get("result") or []
    if not results:
        raise RuntimeError("Yahoo chart returned empty result list")
    res = results[0]
    timestamps = res["timestamp"]
    quote = res["indicators"]["quote"][0]
    adj_list = (
        res["indicators"]["adjclose"][0]["adjclose"]
        if "adjclose" in res["indicators"] and res["indicators"]["adjclose"]
        else quote["close"]
    )
    dates = (
        pd.to_datetime(timestamps, unit="s", utc=True)
        .tz_convert(local_tz)
        .strftime("%Y-%m-%d")
    )
    df = pd.DataFrame(
        {
            "Date": dates,
            "raw_open": pd.to_numeric(quote["open"], errors="coerce"),
            "raw_high": pd.to_numeric(quote["high"], errors="coerce"),
            "raw_low": pd.to_numeric(quote["low"], errors="coerce"),
            "raw_close": pd.to_numeric(quote["close"], errors="coerce"),
            "adj_close": pd.to_numeric(adj_list, errors="coerce"),
            "Volume": pd.Series(pd.to_numeric(quote["volume"], errors="coerce")).fillna(0.0).to_numpy(),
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
    df = df.sort_values("Date").reset_index(drop=True)
    return df[["Date", "Open", "High", "Low", "Close", "Volume", "raw_close"]]


def _fetch_via_yfinance(symbol: str, start_date: str, local_tz: str) -> pd.DataFrame:
    """Fallback using yfinance (handles Yahoo cookies/crumbs natively)."""
    import yfinance as yf

    _throttle()
    ticker = yf.Ticker(symbol)
    hist = ticker.history(start=start_date, interval="1d", auto_adjust=False, actions=False)
    if hist is None or hist.empty:
        raise YahooAccessError(symbol, None, f"yfinance returned empty dataframe for {symbol}")
    idx = pd.to_datetime(hist.index)
    if idx.tz is not None:
        idx = idx.tz_convert(local_tz)
    dates = idx.strftime("%Y-%m-%d")
    raw_close = pd.to_numeric(hist["Close"], errors="coerce")
    adj_close = pd.to_numeric(hist.get("Adj Close", hist["Close"]), errors="coerce")
    df = pd.DataFrame(
        {
            "Date": dates,
            "raw_open": pd.to_numeric(hist["Open"], errors="coerce"),
            "raw_high": pd.to_numeric(hist["High"], errors="coerce"),
            "raw_low": pd.to_numeric(hist["Low"], errors="coerce"),
            "raw_close": raw_close,
            "adj_close": adj_close,
            "Volume": pd.Series(pd.to_numeric(hist["Volume"], errors="coerce")).fillna(0.0).to_numpy()
            if "Volume" in hist.columns
            else 0.0,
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
    df = df.sort_values("Date").reset_index(drop=True)
    return df[["Date", "Open", "High", "Low", "Close", "Volume", "raw_close"]]


def fetch_yahoo_ohlcv_df(
    symbol: str,
    start_date: str = "1991-01-01",
    local_tz: str = "America/New_York",
    min_rows: int = 100,
    timeout_sec: int = 25,
) -> pd.DataFrame:
    """
    Fetch adjusted daily OHLCV from Yahoo Finance with caching, throttling,
    Retry-After backoff, and yfinance fallback.
    """
    cache_file = _cache_path(symbol, start_date, local_tz)
    cached = _load_cache(cache_file)
    if cached is not None and len(cached) >= min_rows:
        return cached

    period1 = int(pd.Timestamp(start_date, tz="UTC").timestamp())
    period2 = int(time.time()) + 86400
    enc = urllib.parse.quote(symbol)
    urls = [
        f"https://query1.finance.yahoo.com/v8/finance/chart/{enc}?period1={period1}&period2={period2}&interval=1d&includeAdjustedClose=true",
        f"https://query2.finance.yahoo.com/v8/finance/chart/{enc}?period1={period1}&period2={period2}&interval=1d&includeAdjustedClose=true",
    ]

    last_err: Optional[Exception] = None
    last_status: Optional[int] = None
    for url in urls:
        try:
            text = _http_get_with_backoff(url, symbol=symbol, timeout_sec=timeout_sec)
            df = _parse_v8_chart_json(text, local_tz=local_tz)
            if len(df) >= min_rows:
                _save_cache(cache_file, df)
                return df
            last_err = RuntimeError(f"Only {len(df)} rows returned for {symbol}")
        except YahooAccessError as exc:
            last_err = exc
            last_status = exc.status_code
            # If query1 explicitly returned 429/403, don't hammer query2 immediately—fall back to yfinance.
            if exc.status_code in (403, 429):
                break
        except Exception as exc:
            last_err = exc

    try:
        df = _fetch_via_yfinance(symbol=symbol, start_date=start_date, local_tz=local_tz)
        if len(df) >= min_rows:
            _save_cache(cache_file, df)
            return df
        last_err = RuntimeError(f"yfinance returned only {len(df)} rows for {symbol}")
    except Exception as exc:
        last_err = f"{last_err}; yfinance fallback failed: {exc}"

    raise YahooAccessError(
        symbol=symbol,
        status_code=last_status,
        message=(
            f"Yahoo Finance failed for {symbol} ({last_err}). "
            "If this persists with 429/403, your current egress IP may be rate-limited or blocked by Yahoo; "
            "wait before retrying, use a cached dataset, or switch to an official non-Yahoo source (Stooq / FRED / CBOE / US Treasury)."
        ),
    )


def fetch_yahoo_close_series(
    symbol: str,
    col_name: str,
    use_adj: bool = False,
    start_date: str = "1991-01-01",
    local_tz: str = "America/New_York",
    min_rows: int = 500,
) -> pd.Series:
    """Fetch a single daily Close / Adj Close Series from Yahoo Finance."""
    df = fetch_yahoo_ohlcv_df(
        symbol=symbol,
        start_date=start_date,
        local_tz=local_tz,
        min_rows=min_rows,
    )
    src_col = "Close" if use_adj else "raw_close"
    s = (
        df[["Date", src_col]]
        .rename(columns={src_col: col_name})
        .dropna()
        .drop_duplicates(subset=["Date"], keep="last")
        .set_index("Date")[col_name]
    )
    return s

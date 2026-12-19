"""
Fetch Japan & Hong Kong/China local country macro datasets (Point-in-Time, strictly causal):
  1. Japan (`data/n225_local_macro_daily.csv`):
     - FRED `DEXJPUS` (NY noon USD/JPY, 1971-2026), merged strictly backward (`Date_US < Date_Tokyo`).
     - Japan MOF official daily JGB yield curve (`jgbcme_all.csv` + `jgbcme.csv`), `lag_trading_days=1`.
       Fallback: FRED monthly `IRLTLT01JPM156N` (10Y) & `IR3TIB01JPM156N` (3M) with +45d publication lag.
  2. Hong Kong (`data/hsi_local_macro_daily.csv`):
     - FRED `DEXCHUS` (USD/CNY) & `DEXHKUS` (USD/HKD), merged strictly backward (`Date_US < Date_HK`).
     - Eastmoney Shanghai Composite Index (`1.000001`), daily `sse_close`, `sse_natr14`, `sse_natr60`,
       aligned onto HK calendar with `lag_trading_days=1`.
     - HKMA Open API daily interbank liquidity (`hibor_overnight`, `hibor_fixing_1m`, `closing_balance`),
       aligned onto HK calendar with `lag_trading_days=1` (if reachable and >= 2000 records).
"""
import io
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from fetch_macro_data import UA, align_causal_to_calendar

DATA_DIR = ROOT / "data"


def http_get_local(url: str, timeout_sec: int = 30) -> str:
    """Robust HTTP GET preferring HTTP/1.1 + retries (avoids curl exit 92 HTTP/2 stream resets)."""
    last_err = None
    try:
        from curl_cffi import requests as c_requests
        for _ in range(2):
            try:
                r = c_requests.get(url, impersonate="chrome", timeout=timeout_sec)
                if r.status_code == 200 and len(r.text) > 100:
                    return r.text
                last_err = f"curl_cffi status {r.status_code}"
            except Exception as e:
                last_err = e
                time.sleep(0.8)
    except Exception as e:
        last_err = e

    for flags in (["--http1.1"], []):
        for _ in range(2):
            try:
                proc = subprocess.run(
                    [
                        "/usr/bin/curl",
                        "-sSL",
                        *flags,
                        "--compressed",
                        "--connect-timeout",
                        "12",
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
                time.sleep(1.0)
    raise RuntimeError(f"GET failed for {url}: {last_err}")


def fetch_fred_local(series_id: str) -> pd.Series:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    text = http_get_local(url, timeout_sec=35)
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


def fetch_sina_sse() -> pd.DataFrame:
    """Fetch Shanghai Composite (`sh000001`) daily OHLCV from Sina Finance API."""
    url = (
        "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/"
        "CN_MarketData.getKLineData?symbol=sh000001&scale=240&ma=no&datalen=10000"
    )
    text = http_get_local(url, timeout_sec=35)
    data = json.loads(text)
    if not isinstance(data, list) or len(data) < 3000:
        raise RuntimeError(f"Sina SSE returned unexpected payload len={len(data) if isinstance(data, list) else type(data)}")
    df = pd.DataFrame(data).rename(
        columns={"day": "Date", "open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"}
    )
    for col in ["Open", "Close", "High", "Low", "Volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Date", "Close"]).drop_duplicates(subset=["Date"], keep="last")
    df = df[df["Close"] > 0].copy()
    df["Open"] = df["Open"].fillna(df["Close"])
    df["High"] = np.maximum(df["High"].fillna(df["Close"]), df["Close"])
    df["Low"] = np.where(
        df["Low"].isna() | (df["Low"] <= 0) | (df["Low"] > df["Close"]),
        df["Close"],
        df["Low"],
    )
    df["Volume"] = df["Volume"].fillna(0.0)
    df = df.sort_values("Date").reset_index(drop=True)
    return df[["Date", "Open", "High", "Low", "Close", "Volume"]]


def fetch_eastmoney_local(secid: str) -> pd.DataFrame:
    """Fetch Eastmoney daily OHLCV in safe 10-year chunks (avoids exit 52 empty reply)."""
    chunks = [
        ("19910101", "20001231"),
        ("20010101", "20101231"),
        ("20110101", "20201231"),
        ("20210101", "20270101"),
    ]
    rows = []
    for beg, end in chunks:
        url = (
            f"https://push2his.eastmoney.com/api/qt/stock/kline/get"
            f"?secid={secid}&fields1=f1,f2,f3,f4,f5,f6"
            f"&fields2=f51,f52,f53,f54,f55,f56&klt=101&fqt=1&beg={beg}&end={end}"
        )
        ok = False
        last_err = None
        for attempt in range(3):
            try:
                text = http_get_local(url, timeout_sec=25)
                payload = json.loads(text)
                klines = payload.get("data", {}).get("klines", [])
                rows.extend([line.split(",") for line in klines])
                ok = True
                break
            except Exception as e:
                last_err = e
                time.sleep(1.0 + attempt * 0.8)
        if not ok:
            raise RuntimeError(f"Eastmoney {secid} chunk {beg}-{end} failed: {last_err}")
        time.sleep(0.35)
    df = pd.DataFrame(rows, columns=["Date", "Open", "Close", "High", "Low", "Volume"])
    for col in ["Open", "Close", "High", "Low", "Volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Close"]).drop_duplicates(subset=["Date"], keep="last")
    df = df[df["Close"] > 0].copy()
    df["Open"] = df["Open"].fillna(df["Close"])
    df["High"] = np.maximum(df["High"].fillna(df["Close"]), df["Close"])
    df["Low"] = np.where(
        df["Low"].isna() | (df["Low"] <= 0) | (df["Low"] > df["Close"]),
        df["Close"],
        df["Low"],
    )
    df["Volume"] = df["Volume"].fillna(0.0)
    df = df.sort_values("Date").reset_index(drop=True)
    return df[["Date", "Open", "High", "Low", "Close", "Volume"]]


def _merge_us_series_strict(asia_df: pd.DataFrame, s: pd.Series, col_name: str) -> pd.Series:
    """
    Strictly backward merge with `allow_exact_matches=False`:
    Asian trading day `t` ONLY sees US noon/close values from `Date_US < Date_Asia`.
    """
    us_df = pd.DataFrame(
        {"Date_dt": pd.to_datetime(s.index), col_name: pd.to_numeric(s.values, errors="coerce")}
    ).dropna().sort_values("Date_dt")
    left = pd.DataFrame({"Date_dt": pd.to_datetime(asia_df["Date"])}).sort_values("Date_dt")
    merged = pd.merge_asof(left, us_df, on="Date_dt", direction="backward", allow_exact_matches=False)
    return pd.Series(merged[col_name].values, index=asia_df.index, name=col_name)


def _parse_mof_jgb_csv(text: str) -> pd.DataFrame:
    lines = text.splitlines()
    header_idx = None
    for i, line in enumerate(lines[:20]):
        if line.strip().startswith("Date,") or line.strip().startswith('"Date"'):
            header_idx = i
            break
    if header_idx is None:
        raise RuntimeError(f"Could not find 'Date,' header in MOF JGB CSV: {text[:200]}")
    df = pd.read_csv(io.StringIO("\n".join(lines[header_idx:])))
    df.columns = [str(c).strip() for c in df.columns]
    if "Date" not in df.columns:
        raise RuntimeError(f"Missing Date column in MOF CSV: {list(df.columns)}")
    out = pd.DataFrame()
    out["Date"] = pd.to_datetime(df["Date"], errors="coerce").dt.strftime("%Y-%m-%d")
    for src_col, dst_col in [("1Y", "jgb1y"), ("2Y", "jgb2y"), ("10Y", "jgb10y")]:
        if src_col in df.columns:
            out[dst_col] = pd.to_numeric(df[src_col].replace("-", np.nan), errors="coerce")
        else:
            out[dst_col] = np.nan
    out = out.dropna(subset=["Date"]).drop_duplicates(subset=["Date"], keep="last")
    out = out[out["Date"] >= "1991-01-01"].sort_values("Date").reset_index(drop=True)
    return out


def fetch_japan_jgb_yields() -> Tuple[pd.DataFrame, str]:
    """Fetch daily JGB yields from Japan Ministry of Finance; fallback to FRED monthly +45d lag."""
    hist_url = "https://www.mof.go.jp/english/policy/jgbs/reference/interest_rate/historical/jgbcme_all.csv"
    curr_url = "https://www.mof.go.jp/english/policy/jgbs/reference/interest_rate/jgbcme.csv"
    try:
        print("  Fetching Japan MOF daily JGB historical CSV...")
        hist_text = http_get_local(hist_url, timeout_sec=35)
        df_hist = _parse_mof_jgb_csv(hist_text)
        try:
            curr_text = http_get_local(curr_url, timeout_sec=25)
            df_curr = _parse_mof_jgb_csv(curr_text)
            df_all = pd.concat([df_hist, df_curr], ignore_index=True)
            df_all = df_all.drop_duplicates(subset=["Date"], keep="last").sort_values("Date").reset_index(drop=True)
        except Exception as e_curr:
            print(f"    Companion current-month jgbcme.csv skipped ({e_curr}), using historical CSV.")
            df_all = df_hist
        if len(df_all) >= 3000 and df_all["jgb10y"].notna().sum() >= 3000:
            print(
                f"    MOF JGB ok: {len(df_all)} rows ({df_all['Date'].iloc[0]} -> {df_all['Date'].iloc[-1]}), "
                f"10Y non-null={df_all['jgb10y'].notna().sum()}"
            )
            return df_all, "JAPAN_MOF_DAILY"
        raise RuntimeError(f"MOF JGB row count too low: {len(df_all)}")
    except Exception as exc:
        print(f"    MOF JGB failed ({exc}); falling back to FRED monthly (+45d publication lag)...")
        jp10 = fetch_fred_local("IRLTLT01JPM156N")
        jp3m = fetch_fred_local("IR3TIB01JPM156N")
        idx10 = (pd.to_datetime(jp10.index) + pd.Timedelta(days=45)).strftime("%Y-%m-%d")
        idx3m = (pd.to_datetime(jp3m.index) + pd.Timedelta(days=45)).strftime("%Y-%m-%d")
        s10 = pd.Series(jp10.values, index=idx10, name="jgb10y")
        s2 = pd.Series(jp3m.values, index=idx3m, name="jgb2y")
        s1 = pd.Series(jp3m.values, index=idx3m, name="jgb1y")
        df_fb = pd.concat([s1, s2, s10], axis=1).reset_index().rename(columns={"index": "Date"})
        df_fb = df_fb.sort_values("Date").drop_duplicates(subset=["Date"], keep="last").reset_index(drop=True)
        print(
            f"    FRED monthly fallback ok: {len(df_fb)} rows ({df_fb['Date'].iloc[0]} -> {df_fb['Date'].iloc[-1]})"
        )
        return df_fb, "FRED_MONTHLY_LAG45D"


def fetch_hkma_liquidity() -> Optional[pd.DataFrame]:
    """
    Paginate HKMA Open API daily interbank liquidity figures.
    Returns DataFrame with Date, hibor_overnight, hibor_fixing_1m, closing_balance (or None on failure).
    """
    base = (
        "https://api.hkma.gov.hk/public/market-data-and-statistics/"
        "daily-monetary-statistics/daily-figures-interbank-liquidity"
    )
    records = []
    pagesize = 1000
    max_pages = 12
    print("  Fetching HKMA Open API daily interbank liquidity...")
    for page in range(max_pages):
        offset = page * pagesize
        url = f"{base}?pagesize={pagesize}&offset={offset}"
        try:
            txt = http_get_local(url, timeout_sec=30)
            payload = json.loads(txt)
            batch = payload.get("result", {}).get("records", [])
            if not batch:
                break
            records.extend(batch)
            if len(batch) < pagesize:
                break
            time.sleep(0.15)
        except Exception as exc:
            print(f"    HKMA page {page} (offset={offset}) error: {exc}")
            if page == 0:
                return None
            break

    if len(records) < 2000:
        print(f"    HKMA returned only {len(records)} rows (< 2000); skipping.")
        return None

    rows = []
    for rec in records:
        rows.append(
            {
                "Date": rec.get("end_of_date"),
                "hibor_on": pd.to_numeric(rec.get("hibor_overnight"), errors="coerce"),
                "hibor_1m": pd.to_numeric(rec.get("hibor_fixing_1m"), errors="coerce"),
                "hk_agg_bal": pd.to_numeric(rec.get("closing_balance"), errors="coerce"),
            }
        )
    df = pd.DataFrame(rows).dropna(subset=["Date"])
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce").dt.strftime("%Y-%m-%d")
    df = df.dropna(subset=["Date"]).drop_duplicates(subset=["Date"], keep="last")
    df = df.sort_values("Date").reset_index(drop=True)
    print(
        f"    HKMA ok: {len(df)} rows ({df['Date'].iloc[0]} -> {df['Date'].iloc[-1]}), "
        f"hibor_1m non-null={df['hibor_1m'].notna().sum()}, "
        f"agg_bal non-null={df['hk_agg_bal'].notna().sum()}"
    )
    return df


def fetch_hkma_daily_fx() -> pd.DataFrame:
    """
    Fetch official daily spot FX rates from HKMA Open API `er-eeri-daily` (1993-present):
      - Field `end_of_day` (ISO date)
      - `usd`, `jpy`, `cny` are HKD per 1 unit of foreign currency ->
        usdhkd = usd, usdjpy = usd / jpy, usdcny = usd / cny.
    """
    base = (
        "https://api.hkma.gov.hk/public/market-data-and-statistics/"
        "monthly-statistical-bulletin/er-ir/er-eeri-daily"
    )
    pagesize = 1000
    max_pages = 14
    records = []
    print("\n=== [0/2] Fetching HKMA Official Daily FX (er-eeri-daily) ===")
    for page in range(max_pages):
        offset = page * pagesize
        url = f"{base}?pagesize={pagesize}&offset={offset}"
        txt = http_get_local(url, timeout_sec=30)
        payload = json.loads(txt)
        batch = payload.get("result", {}).get("records", [])
        if not batch:
            break
        records.extend(batch)
        oldest = min((r.get("end_of_day", "9999-99-99") for r in batch), default="9999-99-99")
        if len(batch) < pagesize or oldest < "1991-01-01":
            break
        time.sleep(0.12)

    rows = []
    for rec in records:
        dt = rec.get("end_of_day")
        usd = pd.to_numeric(rec.get("usd"), errors="coerce")
        jpy = pd.to_numeric(rec.get("jpy"), errors="coerce")
        cny = pd.to_numeric(rec.get("cny"), errors="coerce")
        usdhkd = float(usd) if pd.notna(usd) and usd > 0 else np.nan
        usdjpy = float(usd / jpy) if pd.notna(usd) and pd.notna(jpy) and jpy > 0 else np.nan
        usdcny = float(usd / cny) if pd.notna(usd) and pd.notna(cny) and cny > 0 else np.nan
        rows.append({"Date": dt, "usdhkd": usdhkd, "usdjpy": usdjpy, "usdcny": usdcny})

    fx = pd.DataFrame(rows).dropna(subset=["Date"])
    fx["Date"] = pd.to_datetime(fx["Date"], errors="coerce").dt.strftime("%Y-%m-%d")
    fx = fx.dropna(subset=["Date"]).drop_duplicates(subset=["Date"], keep="last")
    fx = fx[fx["Date"] >= "1991-01-01"].sort_values("Date").reset_index(drop=True)
    # Clean rare HKMA source decimal typos / bad quotes (causal point-wise physical band filter)
    for col, lo, hi in [("usdjpy", 60.0, 220.0), ("usdcny", 4.0, 10.0), ("usdhkd", 7.5, 8.0)]:
        bad = fx[col].notna() & ((fx[col] < lo) | (fx[col] > hi))
        if bad.any():
            bad_rows = fx.loc[bad, ["Date", col]].to_dict("records")
            print(f"    [WARN] Dropping {int(bad.sum())} implausible {col} quote(s): {bad_rows[:5]}")
            fx.loc[bad, col] = np.nan

    if len(fx) < 8000:
        raise RuntimeError(f"HKMA FX returned only {len(fx)} rows (< 8000)")
    print(f"  HKMA FX ok: {len(fx)} rows ({fx['Date'].iloc[0]} -> {fx['Date'].iloc[-1]})")
    for c in ("usdjpy", "usdcny", "usdhkd"):
        print(f"    {c:7s}: non-null={fx[c].notna().sum():5d}, min={fx[c].min():.4f}, max={fx[c].max():.4f}")
    return fx


def build_japan_local_dataset(fx_df: pd.DataFrame) -> None:
    print("\n=== [1/2] Building Japan Local Macro Dataset (n225_local_macro_daily.csv) ===")
    base_csv = DATA_DIR / "n225_macro_daily.csv"
    out_csv = DATA_DIR / "n225_local_macro_daily.csv"
    df = pd.read_csv(base_csv)
    jp_dates = pd.Index(df["Date"].astype(str), name="Date")

    fx_idx = fx_df.set_index("Date")
    df["usdjpy_lag1"] = align_causal_to_calendar(jp_dates, fx_idx["usdjpy"].dropna(), lag_trading_days=1).values
    df["fx_source"] = "HKMA_ER_EERI_DAILY"

    jgb_df, jgb_src = fetch_japan_jgb_yields()
    jgb_idx = jgb_df.set_index("Date")
    if jgb_src == "JAPAN_MOF_DAILY":
        df["jgb1y_lag1"] = align_causal_to_calendar(jp_dates, jgb_idx["jgb1y"].dropna(), lag_trading_days=1).values
        df["jgb2y_lag1"] = align_causal_to_calendar(jp_dates, jgb_idx["jgb2y"].dropna(), lag_trading_days=1).values
        df["jgb10y_lag1"] = align_causal_to_calendar(jp_dates, jgb_idx["jgb10y"].dropna(), lag_trading_days=1).values
    else:
        # FRED monthly already shifted forward by +45 calendar days for publication lag
        df["jgb1y_lag1"] = align_causal_to_calendar(jp_dates, jgb_idx["jgb1y"].dropna(), lag_trading_days=0).values
        df["jgb2y_lag1"] = align_causal_to_calendar(jp_dates, jgb_idx["jgb2y"].dropna(), lag_trading_days=0).values
        df["jgb10y_lag1"] = align_causal_to_calendar(jp_dates, jgb_idx["jgb10y"].dropna(), lag_trading_days=0).values
    df["jgb_source"] = jgb_src

    df.to_csv(out_csv, index=False)
    print(f"  Saved {len(df)} rows ({df['Date'].iloc[0]} -> {df['Date'].iloc[-1]}) to {out_csv}")
    for c in ["usdjpy_lag1", "jgb1y_lag1", "jgb2y_lag1", "jgb10y_lag1"]:
        s = df.loc[df[c].notna(), "Date"]
        rng_str = f"{s.iloc[0]} -> {s.iloc[-1]}" if len(s) > 0 else "EMPTY"
        print(f"    {c:14s}: {df[c].notna().sum():4d}/{len(df)} non-null ({rng_str})")


def build_hk_local_dataset(fx_df: pd.DataFrame) -> None:
    print("\n=== [2/2] Building Hong Kong / China Local Macro Dataset (hsi_local_macro_daily.csv) ===")
    base_csv = DATA_DIR / "hsi_macro_daily.csv"
    out_csv = DATA_DIR / "hsi_local_macro_daily.csv"
    df = pd.read_csv(base_csv)
    hk_dates = pd.Index(df["Date"].astype(str), name="Date")

    fx_idx = fx_df.set_index("Date")
    df["usdcny_lag1"] = align_causal_to_calendar(hk_dates, fx_idx["usdcny"].dropna(), lag_trading_days=1).values
    df["usdhkd_lag1"] = align_causal_to_calendar(hk_dates, fx_idx["usdhkd"].dropna(), lag_trading_days=1).values
    df["fx_source"] = "HKMA_ER_EERI_DAILY"

    print("  Fetching Shanghai Composite (Sina sh000001, fallback Eastmoney 1.000001)...")
    try:
        sse = fetch_sina_sse()
        sse_src = "SINA_SH000001"
    except Exception as e_sina:
        print(f"    Sina failed ({e_sina}), falling back to Eastmoney...")
        sse = fetch_eastmoney_local("1.000001")
        sse_src = "EASTMONEY_1.000001"
    sse = sse.sort_values("Date").reset_index(drop=True)
    prev_c = sse["Close"].shift(1)
    tr = pd.concat(
        [(sse["High"] - sse["Low"]), (sse["High"] - prev_c).abs(), (sse["Low"] - prev_c).abs()],
        axis=1,
    ).max(axis=1)
    sse["sse_natr14"] = (tr.rolling(14, min_periods=14).mean() / sse["Close"]).clip(lower=1e-4)
    sse["sse_natr60"] = (tr.rolling(60, min_periods=30).mean() / sse["Close"]).clip(lower=1e-4)
    sse_idx = sse.set_index("Date")
    df["sse_close_lag1"] = align_causal_to_calendar(hk_dates, sse_idx["Close"].dropna(), lag_trading_days=1).values
    df["sse_natr14_lag1"] = align_causal_to_calendar(hk_dates, sse_idx["sse_natr14"].dropna(), lag_trading_days=1).values
    df["sse_natr60_lag1"] = align_causal_to_calendar(hk_dates, sse_idx["sse_natr60"].dropna(), lag_trading_days=1).values
    df["sse_source"] = sse_src
    print(f"    {sse_src} ok: {len(sse)} rows ({sse['Date'].iloc[0]} -> {sse['Date'].iloc[-1]})")

    hkma = fetch_hkma_liquidity()
    if hkma is not None:
        hkma_idx = hkma.set_index("Date")
        df["hibor_on_lag1"] = align_causal_to_calendar(hk_dates, hkma_idx["hibor_on"].dropna(), lag_trading_days=1).values
        df["hibor_1m_lag1"] = align_causal_to_calendar(hk_dates, hkma_idx["hibor_1m"].dropna(), lag_trading_days=1).values
        df["hk_agg_bal_lag1"] = align_causal_to_calendar(hk_dates, hkma_idx["hk_agg_bal"].dropna(), lag_trading_days=1).values
        df["hkma_available"] = True
    else:
        df["hibor_on_lag1"] = np.nan
        df["hibor_1m_lag1"] = np.nan
        df["hk_agg_bal_lag1"] = np.nan
        df["hkma_available"] = False

    df.to_csv(out_csv, index=False)
    print(f"  Saved {len(df)} rows ({df['Date'].iloc[0]} -> {df['Date'].iloc[-1]}) to {out_csv}")
    for c in ["usdcny_lag1", "usdhkd_lag1", "sse_close_lag1", "sse_natr14_lag1", "hibor_on_lag1", "hibor_1m_lag1", "hk_agg_bal_lag1"]:
        s = df.loc[df[c].notna(), "Date"]
        rng_str = f"{s.iloc[0]} -> {s.iloc[-1]}" if len(s) > 0 else "EMPTY"
        print(f"    {c:16s}: {df[c].notna().sum():4d}/{len(df)} non-null ({rng_str})")


def main() -> None:
    fx_df = fetch_hkma_daily_fx()
    build_japan_local_dataset(fx_df)
    build_hk_local_dataset(fx_df)
    print("\nAll local Asia macro datasets fetched cleanly!")


if __name__ == "__main__":
    main()

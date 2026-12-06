"""Download free data into data/*.csv.

Every source is fetched separately, so one failing source never stops the
others. A summary of what worked is written to data/fetch_status.json.

Sources (all free, no API keys):
- Coin Metrics Community API: BTC price and on-chain (CC BY-NC 4.0, attribution)
- Coin Metrics public data file on GitHub: history seed if the API is down
- Kraken public price feed: fills any recent days Coin Metrics has not published
- alternative.me: Crypto Fear & Greed Index (attribution)
- FRED, Federal Reserve Bank of St. Louis: macro and liquidity series
"""
import io
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

DATA = Path(__file__).resolve().parent.parent / "data"
HEADERS = {"User-Agent": "btc-cycle-dashboard/1.0 (personal, non-commercial)"}
TIMEOUT = 60

CM_API = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"
CM_SEED = "https://raw.githubusercontent.com/coinmetrics/data/master/csv/btc.csv"
CM_METRICS = [
    "PriceUSD", "CapMrktCurUSD", "CapMVRVCur", "SplyCur",
    "IssTotUSD", "volume_reported_spot_usd_1d",
]
KRAKEN = "https://api.kraken.com/0/public/OHLC?pair=XBTUSD&interval=1440"
FNG = "https://api.alternative.me/fng/?limit=0&format=json"
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"
FRED_API = ("https://api.stlouisfed.org/fred/series/observations?series_id={}&api_key={}"
            "&file_type=json&observation_start=2002-01-01")
FRED_SERIES = {
    "WALCL": "Fed total assets ($m, weekly)",
    "RRPONTSYD": "Overnight reverse repo ($bn, daily)",
    "WTREGEN": "Treasury General Account ($m, weekly)",
    "DGS2": "2-year Treasury yield (%)",
    "DFF": "Effective fed funds rate (%)",
    "DTWEXBGS": "Broad US dollar index",
    "M2SL": "M2 money supply ($bn, monthly)",
}

status = {}


def get(url, headers=None, tries=3, timeout=TIMEOUT, **kw):
    """GET with a few retries; raises the last error if every try fails."""
    err = None
    for i in range(tries):
        try:
            r = requests.get(url, headers=headers or HEADERS, timeout=timeout, **kw)
            r.raise_for_status()
            return r
        except requests.RequestException as e:
            err = e
            time.sleep(5 * (i + 1))
    raise err


# FRED's download endpoint can stall for non-browser clients.
FRED_HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
                              "Chrome/124.0 Safari/537.36", "Accept": "text/csv,*/*"}


def cm_api(metrics):
    """Fetch metrics from the Coin Metrics Community API, following pages."""
    params = {
        "assets": "btc",
        "metrics": ",".join(metrics),
        "frequency": "1d",
        "start_time": "2010-07-18",
        "page_size": 10000,
        "paging_from": "start",
    }
    rows, url = [], CM_API
    while url:
        r = requests.get(url, params=params, headers=HEADERS, timeout=TIMEOUT)
        if r.status_code == 429:
            time.sleep(10)
            continue
        r.raise_for_status()
        body = r.json()
        rows.extend(body.get("data", []))
        url, params = body.get("next_page_url"), None
        time.sleep(1)  # stay well under 10 requests per 6 seconds
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["time"]).dt.tz_localize(None).dt.normalize()
    df = df.drop(columns=[c for c in ("asset", "time") if c in df]).set_index("date")
    return df.apply(pd.to_numeric, errors="coerce")


def fetch_coinmetrics():
    frames, ok, missing = [], [], []
    try:
        frames.append(cm_api(CM_METRICS))
        ok = list(CM_METRICS)
    except Exception:  # noqa: BLE001
        # Some metric may be paid-only now: try one by one and keep what works.
        for m in CM_METRICS:
            try:
                frames.append(cm_api([m]))
                ok.append(m)
            except Exception:  # noqa: BLE001
                missing.append(m)
    api = pd.concat(frames, axis=1) if frames else pd.DataFrame()
    api = api.loc[:, ~api.columns.duplicated()]

    seed = pd.DataFrame()
    try:
        seed = pd.read_csv(io.StringIO(get(CM_SEED).text), low_memory=False)
        seed["date"] = pd.to_datetime(seed["time"]).dt.normalize()
        keep = [c for c in CM_METRICS if c in seed]
        seed = seed.set_index("date")[keep].apply(pd.to_numeric, errors="coerce")
    except Exception as e:  # noqa: BLE001
        status["coinmetrics_seed"] = {"ok": False, "error": str(e)[:200]}

    # Previous file keeps history if both sources fail today.
    prev = DATA / "btc.csv"
    old = pd.read_csv(prev, index_col="date", parse_dates=True) if prev.exists() else pd.DataFrame()

    df = api.combine_first(old).combine_first(seed) if not api.empty else old.combine_first(seed)
    status["coinmetrics_api"] = {
        "ok": not api.empty, "metrics_ok": ok, "metrics_missing": missing,
        "last_date": str(api.index.max().date()) if not api.empty else None,
    }
    return df


def fetch_kraken():
    """Daily closes for roughly the last 720 days; fills days Coin Metrics lacks."""
    body = get(KRAKEN).json()
    if body.get("error"):
        raise RuntimeError(body["error"])
    key = next(k for k in body["result"] if k != "last")
    k = pd.DataFrame(body["result"][key]).iloc[:, [0, 4]]
    k.columns = ["ts", "close"]
    k["date"] = pd.to_datetime(k["ts"].astype(int), unit="s").dt.normalize()
    k = k.set_index("date")["close"].astype(float)
    today = pd.Timestamp(datetime.now(timezone.utc).date())
    return k[k.index < today]  # drop today's unfinished candle


def main():
    DATA.mkdir(exist_ok=True)

    btc = fetch_coinmetrics()
    try:
        kr = fetch_kraken()
        before = btc["PriceUSD"].last_valid_index() if "PriceUSD" in btc else None
        btc = btc.reindex(btc.index.union(kr.index))
        fill = btc["PriceUSD"].isna() & btc.index.isin(kr.index)
        btc.loc[fill, "PriceUSD"] = kr[btc.index[fill]].values
        status["kraken"] = {"ok": True, "days_filled": int(fill.sum()),
                            "coinmetrics_price_last": str(before.date()) if before is not None else None}
    except Exception as e:  # noqa: BLE001
        status["kraken"] = {"ok": False, "error": str(e)[:200]}

    if btc.empty or "PriceUSD" not in btc or btc["PriceUSD"].dropna().empty:
        print("FATAL: no BTC price data from any source")
        sys.exit(1)
    btc = btc[btc.index >= "2010-07-18"].sort_index()
    btc.index.name = "date"
    btc.to_csv(DATA / "btc.csv", float_format="%.8g")
    status["btc_price_last"] = str(btc["PriceUSD"].last_valid_index().date())
    if "CapMVRVCur" in btc:
        status["btc_onchain_last"] = str(btc["CapMVRVCur"].last_valid_index().date())

    try:
        fng = pd.DataFrame(get(FNG).json()["data"])
        fng["date"] = pd.to_datetime(fng["timestamp"].astype(int), unit="s").dt.normalize()
        fng = fng.set_index("date").sort_index()[["value", "value_classification"]]
        fng.to_csv(DATA / "fear_greed.csv")
        status["fear_greed"] = {"ok": True, "last_date": str(fng.index.max().date())}
    except Exception as e:  # noqa: BLE001
        status["fear_greed"] = {"ok": False, "error": str(e)[:200]}

    macro = []
    key = os.environ.get("FRED_API_KEY", "").strip()
    for sid in FRED_SERIES:
        try:
            if key:  # official API: reliable from cloud servers, free key
                obs = get(FRED_API.format(sid, key), timeout=30).json()["observations"]
                s = pd.DataFrame(obs)[["date", "value"]]
                s["value"] = pd.to_numeric(s["value"], errors="coerce")
            else:    # keyless download page: often stalls from cloud servers, so one short try
                s = pd.read_csv(io.StringIO(get(FRED.format(sid), headers=FRED_HEADERS, tries=1,
                                                timeout=15).text), na_values=".")
            s.columns = ["date", sid]
            s["date"] = pd.to_datetime(s["date"])
            macro.append(s.set_index("date")[sid])
            status[f"fred_{sid}"] = {"ok": True, "last_date": str(s["date"].max().date())}
        except Exception as e:  # noqa: BLE001
            msg = str(e).replace(key, "***") if key else str(e)
            status[f"fred_{sid}"] = {"ok": False, "error": msg[:200]}
            if not key:
                break  # keyless route is down; skip the rest rather than wait
        time.sleep(0.6)
    if macro:
        old = DATA / "macro.csv"
        m = pd.concat(macro, axis=1).sort_index()
        if old.exists():
            m = m.combine_first(pd.read_csv(old, index_col="date", parse_dates=True))
        m.index.name = "date"
        m.to_csv(DATA / "macro.csv")

    status["fetched_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
    (DATA / "fetch_status.json").write_text(json.dumps(status, indent=2))
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()

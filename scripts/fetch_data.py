"""Download free data into data/*.csv.

Every source is fetched separately, so one failing source never stops the
others. A summary of what worked is written to data/fetch_status.json.

Sources (all free, no API keys):
- Coin Metrics Community API: BTC price and on-chain (CC BY-NC 4.0, attribution)
- Coin Metrics public data file on GitHub: history seed if the API is down
- Kraken public price feed: fills any recent days Coin Metrics has not published
- alternative.me: Crypto Fear & Greed Index (attribution)
- FRED, Federal Reserve Bank of St. Louis: macro and liquidity series
- Bitview (Bitcoin Research Kit): second source that checks MVRV and Puell; RHODL ratio (CC BY 4.0, attribution)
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

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
# Licensed third-party data is kept in cache/ (restored between runs by GitHub's
# cache, never committed to the public repo).
CACHE = ROOT / "cache"
HEADERS = {"User-Agent": "btc-cycle-dashboard/1.0 (personal, non-commercial)"}
TIMEOUT = 60

CM_API = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"
CM_SEED = "https://raw.githubusercontent.com/coinmetrics/data/master/csv/btc.csv"
CM_METRICS = [
    "PriceUSD", "CapMrktCurUSD", "CapMVRVCur", "SplyCur",
    "IssTotUSD", "volume_reported_spot_usd_1d", "BlkCnt",
    "HashRate",   # added 07 Dec 2026 for the bottom checklist (hash ribbon); free community metric
    # added 08 Dec 2026 for the exchange activity charts (context only): BTC on exchange wallets Coin Metrics has
    # identified, and the daily flows into and out of them; free community metrics
    "SplyExNtv", "FlowInExNtv", "FlowOutExNtv",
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
    "DGS10": "10-year Treasury yield (%) (bottom checklist)",
    "DFF": "Effective fed funds rate (%)",
    "DTWEXBGS": "Broad US dollar index",
    "DEXUSEU": "US dollars per euro (daily, for the exit planner euro view)",
    "M2SL": "M2 money supply ($bn, monthly)",
}
FRED_LICENSED = {"SP500": "S&P 500 index (S&P Dow Jones Indices; cache only)"}

# BGeometrics free tier: 8 requests/hour and 15/day per key. Seven calls, at most
# once every 20 hours, keeps manual re-runs inside that.
BGEO = "https://bitcoin-data.com/v1/{}"
BGEO_METRICS = {
    "supply-profit": "supply_profit",
    "nupl": "nupl",
    "sth-realized-price": "sth_realized_price",
    "lth-realized-price": "lth_realized_price",
    "bitcoin-dominance": "btc_dominance",
    "stablecoin-supply": "stablecoin_supply",
    "terminal-price": "terminal_price",
    # added 06 Dec 2026: 4 years of history on the free plan (CryptoQuant's free plan only gives 30 days)
    "etf-btc-total": "etf_btc_total",
    "etf-flow-btc": "etf_flow_btc",
    "funding-rate": "funding_rate",
    "open-interest-futures": "oi_futures",
    "sth-sopr": "sth_sopr",
}
BGEO_REFRESH_H = 40   # each metric about every two days ("a few days behind is fine")
BGEO_PER_RUN = 9      # free plan: 10 calls an hour
BGEO_PER_DAY = 14     # free plan: 15 calls a day
BGEO_MIN_HOURS = 20
COINGLASS = "https://open-api-v4.coinglass.com/api/futures/supported-coins"
# CryptoQuant free (Basic) plan: market data only, daily, 30 days of history, 10 calls/min, 10,000 credits/month,
# personal licence. Data stays in the Actions cache (not the public repo); history builds up day by day.
CQ = "https://api.cryptoquant.com/v1/btc/market-data/{}"
CQ_ENDPOINTS = {  # endpoint: (prefix for columns, extra query parameters)
    "funding-rates": ("cq_funding", {"exchange": "all_exchange"}),
    "open-interest": ("cq_oi", {"exchange": "all_exchange"}),
    "coinbase-premium-index": ("cq_cbprem", {}),
    "liquidations": ("cq_liq", {"exchange": "all_exchange"}),
    "taker-buy-sell-stats": ("cq_taker", {"exchange": "all_exchange"}),
}
# Added 06 Dec 2026 (all free):
KRAKEN_GOLD = "https://api.kraken.com/0/public/OHLC?pair=PAXGUSD&interval={}"
ECB_EURUSD = ("https://data-api.ecb.europa.eu/service/data/EXR/D.USD.EUR.SP00.A"
              "?format=csvdata&detail=dataonly")   # ECB euro reference rate, US dollars per euro, daily, no key
BITSTAMP_OHLC = "https://www.bitstamp.net/api/v2/ohlc/btcusd/"  # free, no key; daily candles since Aug 2011  # PAXG = 1 troy ounce of gold
LLAMA_STABLES = "https://stablecoins.llama.fi/stablecoincharts/all"            # no key
DERIBIT_DVOL = "https://www.deribit.com/api/v2/public/get_volatility_index_data"  # no key
COINALYZE = "https://api.coinalyze.net/v1/{}"  # free key, 40 calls/min (one call per symbol)
CZ_EXCHANGES = ("Binance", "Bybit", "OKX", "BitMEX", "Deribit", "Bitget")
CZ_MAX_SYMBOLS = 12
CZ_MIN_HOURS = 20
CQ_MIN_HOURS = 20   # at most one full fetch a day, however often the workflow runs
CQ_PAUSE = 7        # seconds between calls: stays under 10 calls a minute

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

    # Revision check (07 Dec 2026): did the source silently change history we already had? Compare fresh API values
    # with yesterday's file for the last 400 days, ignoring the newest 7 (those settle normally).
    rev = {}
    if not api.empty and not old.empty:
        cut_hi = api.index.max() - pd.Timedelta(days=7)
        cut_lo = cut_hi - pd.Timedelta(days=400)
        # SplyExNtv: tracked for the exchange charts only (not in freshness.REVISION_LIMIT, so it never flags an alert)
        for col in ("PriceUSD", "CapMVRVCur", "IssTotUSD", "HashRate", "SplyExNtv"):
            if col in api and col in old:
                both = pd.concat([api[col], old[col]], axis=1, keys=["new", "old"]).dropna()
                both = both[(both.index > cut_lo) & (both.index <= cut_hi) & (both["old"] != 0)]
                if len(both):
                    d = (both["new"] / both["old"] - 1).abs() * 100
                    rev[col] = {"max_pct": round(float(d.max()), 3), "date": str(d.idxmax().date()),
                                "rows_changed": int((d > 0.01).sum())}
    status["revisions"] = rev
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


def fetch_gold():
    """Gold in USD from PAXG on Kraken: weekly closes since listing, daily closes for the last ~720 days."""
    today = pd.Timestamp(datetime.now(timezone.utc).date())
    parts = {}
    for iv in (10080, 1440):
        body = get(KRAKEN_GOLD.format(iv)).json()
        if body.get("error"):
            raise RuntimeError(body["error"])
        key = next(k for k in body["result"] if k != "last")
        k = pd.DataFrame(body["result"][key]).iloc[:, [0, 4]]
        k.columns = ["ts", "close"]
        start = pd.to_datetime(k["ts"].astype(int), unit="s").dt.normalize()
        days = 6 if iv == 10080 else 0  # a weekly candle closes six days after it opens
        ser = pd.Series(k["close"].astype(float).values, index=start + pd.Timedelta(days=days))
        parts[iv] = ser[ser.index < today]  # drop unfinished candles
        time.sleep(1)
    new = parts[1440].combine_first(parts[10080]).rename("paxg_usd")
    out = DATA / "gold.csv"
    if out.exists():
        new = new.combine_first(pd.read_csv(out, index_col="date", parse_dates=True)["paxg_usd"])
    new.index.name = "date"
    new.sort_index().to_frame().to_csv(out)
    status["gold_paxg"] = {"ok": True, "first": str(new.index.min().date()), "last_date": str(new.index.max().date())}


def fetch_ecb():
    """ECB euro foreign exchange reference rate (USD per EUR), published each TARGET business day around 16:00 CET.
    Free reuse with the source quoted ("Source: ECB statistics"). Replaces FRED's copy, which lags about two weeks."""
    df = pd.read_csv(io.StringIO(get(ECB_EURUSD).text))
    if not {"TIME_PERIOD", "OBS_VALUE"} <= set(df.columns):
        raise RuntimeError(f"unexpected ECB columns: {list(df.columns)[:8]}")
    s = pd.Series(pd.to_numeric(df["OBS_VALUE"], errors="coerce").values,
                  index=pd.to_datetime(df["TIME_PERIOD"]), name="usd_per_eur").dropna().sort_index()
    if s.empty or not s.between(0.5, 2.5).all():
        raise RuntimeError("ECB EUR/USD values missing or outside 0.5-2.5")
    out = DATA / "eurusd_ecb.csv"
    if out.exists():
        s = s.combine_first(pd.read_csv(out, index_col="date", parse_dates=True)["usd_per_eur"])
    s.index.name = "date"
    s.sort_index().to_frame().to_csv(out)
    status["ecb_eurusd"] = {"ok": True, "first": str(s.index.min().date()), "last_date": str(s.index.max().date()),
                            "last": round(float(s.iloc[-1]), 4)}


# Bitview (24 Dec 2026, Ben's yes in chat): a free second source for on-chain data, calculated by the open-source
# Bitcoin Research Kit from its own Bitcoin node. No key or account; data licensed CC BY 4.0, credit "Bitview
# (bitview.space)". It promises no uptime, so it is only ever a second source: it checks Coin Metrics' MVRV and Puell
# multiple and feeds two charts (RHODL ratio, balanced price) and the balanced price row of the view-only bottom checklist.
# No score, plan step or alert trigger is calculated from it.
BITVIEW = "https://bitview.space/api/series/bulk"
BITVIEW_SERIES = {"price": "price", "mvrv": "mvrv", "puell_multiple": "puell", "rhodl_ratio": "rhodl",
                  "coindays_destroyed_cumulative": "cdd"}   # running total; saved as coin days destroyed per day
BITVIEW_ROWS = 4000   # days per call. Bitview refuses replies above 320,000 bytes (its llms.txt, Dec 2026): 6 series x
# 8 bytes x 4,000 days = 192,000. Two calls a day until 2032, then three.


def bitview_table(text, today):
    """Check a Bitview reply and return finished days only. Raises on anything short, undated or implausible, so a bad
    reply never replaces the last good file."""
    df = pd.read_csv(io.StringIO(text))
    missing = {"date", *BITVIEW_SERIES} - set(df.columns)
    if missing:
        raise RuntimeError(f"Bitview reply lacks {sorted(missing)}; got {list(df.columns)[:8]}")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).set_index("date").sort_index().rename(columns=BITVIEW_SERIES)
    df = df[~df.index.duplicated(keep="last")][list(BITVIEW_SERIES.values())].apply(pd.to_numeric, errors="coerce")
    df["cdd"] = df["cdd"].diff()
    df = df[(df.index < pd.Timestamp(today)) & (df.index >= "2010-07-18")]   # the last row is the running day
    if len(df) < 5000:
        raise RuntimeError(f"Bitview reply has only {len(df)} finished days")
    r = df.iloc[-365:]
    for col, lo, hi in (("price", 1000, 1e7), ("mvrv", 0.3, 10), ("puell", 0.02, 20), ("rhodl", 1e-6, 1e9),
                        ("cdd", 1e4, 1e11)):
        if r[col].notna().sum() < 300 or not r[col].dropna().between(lo, hi).all():
            raise RuntimeError(f"Bitview {col} values missing or outside {lo}-{hi} in the last year")
    df.index.name = "date"
    return df


def fetch_bitview():
    """Whole daily history in a few small calls, so the file is always from one version of the source."""
    today = datetime.now(timezone.utc).date()
    days = (pd.Timestamp(today) - pd.Timestamp("2009-01-01")).days + 1   # day 0 = 1 Jan 2009; the last one is today
    lines = []
    for start in range(500, days, BITVIEW_ROWS):   # day 500 = May 2010, just before the first price
        part = get(BITVIEW, params={"series": ",".join(["date", *BITVIEW_SERIES]), "index": "day1", "start": start,
                                    "limit": BITVIEW_ROWS, "format": "csv"}, tries=2, timeout=40).text.splitlines()
        lines += part if not lines else part[1:]   # one header line only
    df = bitview_table("\n".join(lines), today)
    df.to_csv(DATA / "bitview.csv", float_format="%.6g")
    status["bitview"] = {"ok": True, "first": str(df.index.min().date()), "last_date": str(df.index.max().date()),
                         "rows": len(df)}


def fetch_ohlc():
    """Daily BTC/USD candles (open, high, low, close, volume in BTC) from Bitstamp, for the weekly price-action chart.
    Full history once (about six calls of 1,000 days), then only the last few days. Today's candle is still open."""
    out = DATA / "ohlc.csv"
    old = pd.read_csv(out, index_col="date", parse_dates=True) if out.exists() else None
    start = (old.index.max() - pd.Timedelta(days=5)) if old is not None and len(old) > 1000 else pd.Timestamp("2011-08-18")
    ts, now = int(start.timestamp()), int(datetime.now(timezone.utc).timestamp())
    rows, calls = [], 0
    for _ in range(12):
        r = get(BITSTAMP_OHLC, params={"step": 86400, "limit": 1000, "start": ts}).json()
        calls += 1
        data = (r.get("data") or {}).get("ohlc") or []
        if not data:
            break
        rows += data
        last_ts = int(data[-1]["timestamp"])
        if len(data) < 1000 or last_ts >= now - 86400 or last_ts < ts:
            break
        ts = last_ts + 86400
        time.sleep(1)
    if not rows:
        raise RuntimeError(f"no rows: {str(r)[:120]}")
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["timestamp"].astype("int64"), unit="s").dt.normalize()
    df = df.groupby("date")[["open", "high", "low", "close", "volume"]].last().astype(float)
    df = df[(df[["open", "high", "low", "close"]] > 0).all(axis=1)]
    if old is not None:
        df = df.combine_first(old)
    df.index.name = "date"
    df.sort_index().to_csv(out)
    status["ohlc_bitstamp"] = {"ok": True, "calls": calls, "first": str(df.index.min().date()),
                               "last_date": str(df.index.max().date()), "rows": int(len(df))}


def fetch_stablecoins():
    rows = get(LLAMA_STABLES, headers=HEADERS).json()
    df = pd.DataFrame([{"date": pd.to_datetime(int(r["date"]), unit="s").normalize(),
                        "stable_usd": sum(v for v in (r.get("totalCirculatingUSD") or {}).values() if v)} for r in rows])
    df = df.groupby("date").last()
    df.to_csv(DATA / "stablecoins.csv")
    status["stablecoins_defillama"] = {"ok": True, "first": str(df.index.min().date()), "last_date": str(df.index.max().date())}


def fetch_dvol():
    """Deribit BTC volatility index (DVOL, from 2021), daily candles, paged backwards."""
    end = int(datetime.now(timezone.utc).timestamp() * 1000)
    start = int(pd.Timestamp("2021-01-01").timestamp() * 1000)
    rows = []
    for _ in range(8):
        r = get(DERIBIT_DVOL, params={"currency": "BTC", "start_timestamp": start, "end_timestamp": end,
                                      "resolution": "1D"}, headers=HEADERS).json()
        res = r.get("result") or {}
        rows += res.get("data") or []
        cont = res.get("continuation")
        if not cont or cont <= start:
            break
        end = int(cont)
        time.sleep(1)
    if not rows:
        raise RuntimeError(f"no rows: {str(r)[:120]}")
    df = pd.DataFrame(rows).iloc[:, [0, 4]]
    df.columns = ["ts", "dvol"]
    df["date"] = pd.to_datetime(df["ts"].astype("int64"), unit="ms").dt.normalize()
    df = df.groupby("date")["dvol"].last().to_frame()
    df.to_csv(DATA / "dvol.csv")
    status["dvol_deribit"] = {"ok": True, "first": str(df.index.min().date()), "last_date": str(df.index.max().date())}


def fetch_coinalyze():
    """Funding, open interest and liquidations for the main BTC perpetuals, summed across exchanges.
    Free key: 40 calls a minute, one call per symbol. Daily history is kept by Coinalyze, so the cache can be rebuilt."""
    key = os.environ.get("COINALYZE_KEY", "").strip()
    if not key:
        status["coinalyze"] = {"ok": False, "error": "no key (repository secret COINALYZE_KEY not found)"}
        return
    out, meta_f = CACHE / "coinalyze.csv", CACHE / "coinalyze_meta.json"
    meta = json.loads(meta_f.read_text()) if meta_f.exists() else {}
    now = datetime.now(timezone.utc)
    old = pd.read_csv(out, index_col="date", parse_dates=True) if out.exists() else pd.DataFrame()
    if not old.empty and meta.get("fetched_utc"):
        age_h = (now - datetime.fromisoformat(meta["fetched_utc"])).total_seconds() / 3600
        if age_h < CZ_MIN_HOURS:
            status["coinalyze"] = {"ok": True, "skipped": f"fetched {age_h:.0f}h ago", "rows": int(len(old)),
                                   "first": str(old.index.min().date()), "last_date": str(old.index.max().date())}
            return
    hdr = {**HEADERS, "api_key": key}
    exch = {e["code"]: e["name"] for e in requests.get(COINALYZE.format("exchanges"), headers=hdr, timeout=40).json()}
    mk = requests.get(COINALYZE.format("future-markets"), headers=hdr, timeout=40).json()
    pick = []
    for name in CZ_EXCHANGES:
        cands = [m for m in mk if str(exch.get(m.get("exchange"), "")).lower() == name.lower() and m.get("base_asset") == "BTC"
                 and m.get("is_perpetual") and str(m.get("quote_asset", "")).upper() in ("USDT", "USD", "USDC")]
        cands.sort(key=lambda m: (str(m.get("quote_asset")).upper() != "USDT", m["symbol"]))
        pick += [m["symbol"] for m in cands[:2]]
    pick = pick[:CZ_MAX_SYMBOLS]
    if not pick:
        raise RuntimeError(f"no BTC perpetuals found (exchanges: {list(exch.values())[:12]})")
    same = sorted(pick) == sorted(meta.get("symbols", []))
    if not same:
        old = pd.DataFrame()  # new set of contracts: rebuild the whole history so the sums stay consistent
    since = (old.index.max() - pd.Timedelta(days=10)) if not old.empty else pd.Timestamp("2016-01-01")
    params = {"symbols": ",".join(pick), "interval": "daily", "from": int(since.timestamp()), "to": int(now.timestamp())}
    report, per = {}, {}
    for i, (ep, extra) in enumerate((("open-interest-history", {"convert_to_usd": "true"}),
                                    ("funding-rate-history", {}),
                                    ("liquidation-history", {"convert_to_usd": "true"}))):
        if i:
            time.sleep(62)  # one call per symbol: stay under 40 a minute
        r = requests.get(COINALYZE.format(ep), headers=hdr, params={**params, **extra}, timeout=60)
        if r.status_code != 200:
            report[ep] = f"HTTP {r.status_code}: {clean(r.text[:120], key)}"
            continue
        frames = {}
        for item in r.json():
            h = pd.DataFrame(item.get("history") or [])
            if h.empty or "t" not in h:
                continue
            h.index = pd.to_datetime(h.pop("t").astype("int64"), unit="s").dt.normalize()
            frames[item["symbol"]] = h.apply(pd.to_numeric, errors="coerce")
        per[ep] = frames
        f0 = next(iter(frames.values()), pd.DataFrame())
        report[ep] = {"symbols": len(frames), "fields": list(f0.columns),
                      "first": str(min(x.index.min() for x in frames.values()).date()) if frames else None}
    cols = {}
    oi = per.get("open-interest-history", {})
    if oi:
        oic = pd.DataFrame({s_: f_["c"] for s_, f_ in oi.items() if "c" in f_})
        cols["cz_oi_usd"] = oic.sum(axis=1, min_count=1)
        cols["cz_symbols"] = oic.notna().sum(axis=1)
    fr = per.get("funding-rate-history", {})
    if fr:
        frc = pd.DataFrame({s_: f_["c"] for s_, f_ in fr.items() if "c" in f_})
        if oi:
            w = oic.reindex_like(frc).where(frc.notna())
            cols["cz_funding"] = (frc * w).sum(axis=1, min_count=1) / w.sum(axis=1, min_count=1)
        cols["cz_funding_mean"] = frc.mean(axis=1)
    lq = per.get("liquidation-history", {})
    if lq:
        cols["cz_liq_long"] = pd.DataFrame({s_: f_["l"] for s_, f_ in lq.items() if "l" in f_}).sum(axis=1, min_count=1)
        cols["cz_liq_short"] = pd.DataFrame({s_: f_["s"] for s_, f_ in lq.items() if "s" in f_}).sum(axis=1, min_count=1)
    if cols:
        new = pd.DataFrame(cols).sort_index()
        new = new[new.index < pd.Timestamp(now.date())]  # today's bar is unfinished
        merged = new.combine_first(old) if not old.empty else new
        merged.index.name = "date"
        merged.to_csv(out)
        meta_f.write_text(json.dumps({"fetched_utc": now.isoformat(), "symbols": pick}))
    status["coinalyze"] = {"ok": bool(cols), "symbols": pick, "endpoints": report,
                           "first": str(pd.DataFrame(cols).index.min().date()) if cols else None,
                           "last_date": str(pd.DataFrame(cols).index.max().date()) if cols else None}


def clean(msg, *secrets):
    msg = str(msg)
    for sec in secrets:
        if sec:
            msg = msg.replace(sec, "***")
    return msg[:200]


def fetch_bgeometrics():
    """Free plan: 10 calls/hour, 15/day, last 4 years. Fetch the most overdue metrics first, within both limits."""
    key = os.environ.get("BGEOMETRICS_KEY", "").strip()
    out, meta_f = CACHE / "bgeometrics.csv", CACHE / "bgeometrics_meta.json"
    meta = json.loads(meta_f.read_text()) if meta_f.exists() else {}
    now = datetime.now(timezone.utc)
    today = now.strftime("%Y-%m-%d")
    old = pd.read_csv(out, index_col="date", parse_dates=True) if out.exists() else pd.DataFrame()
    last = meta.get("last", {})
    if not last and meta.get("fetched_utc"):  # older single-timestamp format
        last = {c: meta["fetched_utc"] for c in BGEO_METRICS.values() if c in old.columns}
    used = meta.get("calls_today", 0) if meta.get("day") == today else (
        meta.get("calls", 0) if str(meta.get("fetched_utc", ""))[:10] == today else 0)
    age = lambda c: ((now - datetime.fromisoformat(last[c])).total_seconds() / 3600  # noqa: E731
                     if c in last and c in old.columns else 1e9)
    due = sorted([(ep, c) for ep, c in BGEO_METRICS.items() if age(c) >= BGEO_REFRESH_H], key=lambda x: -age(x[1]))
    budget = max(0, min(BGEO_PER_RUN, BGEO_PER_DAY - used))
    if not due or not budget:
        status["bgeometrics"] = {"ok": True, "skipped": "nothing due" if not due else "daily call limit reached",
                                 "calls_today": used, "last_date": str(old.index.max().date()) if not old.empty else None}
        return
    cols, done, failed, calls = [], [], [], 0
    for ep, col in due[:budget]:
        try:
            calls += 1
            r = requests.get(BGEO.format(ep), params={"token": key} if key else None,
                             headers=HEADERS, timeout=40)
            if r.status_code == 429:
                failed.append(f"{ep} (429 limit reached; stopped)")
                break
            r.raise_for_status()
            df = pd.DataFrame(r.json())
            vals = [c for c in df.columns if c not in ("d", "unixTs", "date", "time")]
            parts = ep.split("-")
            camel = parts[0] + "".join(x.capitalize() for x in parts[1:])  # e.g. openInterestFutures = all exchanges
            main = camel if camel in vals else vals[0]
            idx = pd.to_datetime(df["d"].astype(str).str[:10], errors="coerce")  # some rows carry times
            ser = pd.Series(pd.to_numeric(df[main], errors="coerce").values, index=idx, name=col)
            ser = ser[ser.index.notna()].groupby(level=0).mean()  # several readings a day -> daily average
            if ser.notna().any():
                cols.append(ser.rename(col))
            last[col] = now.isoformat()
            done.append(ep)
        except Exception as e:  # noqa: BLE001
            failed.append(f"{ep}: {clean(e, key)}")
        time.sleep(2)
    if cols:
        new = pd.concat(cols, axis=1).sort_index()
        merged = new.combine_first(old) if not old.empty else new
        merged.index.name = "date"
        merged.to_csv(out)
    meta_f.write_text(json.dumps({"last": last, "day": today, "calls_today": used + calls}))
    status["bgeometrics"] = {"ok": bool(done) or not failed, "metrics_ok": done, "metrics_failed": failed,
                             "calls_made": calls, "calls_today": used + calls,
                             "fields": sorted(c.name for c in cols),
                             "last_date": str(pd.concat(cols, axis=1).index.max().date()) if cols else None}


def fetch_cryptoquant():
    key = os.environ.get("CRYPTOQUANT_KEY", "").strip()
    if not key:
        status["cryptoquant"] = {"ok": False, "error": "no key (repository secret CRYPTOQUANT_KEY not found)"}
        return
    out, meta_f = CACHE / "cryptoquant.csv", CACHE / "cryptoquant_meta.json"
    meta = json.loads(meta_f.read_text()) if meta_f.exists() else {}
    now = datetime.now(timezone.utc)
    old = pd.read_csv(out, index_col="date", parse_dates=True) if out.exists() else pd.DataFrame()
    if not old.empty and meta.get("fetched_utc"):
        age_h = (now - datetime.fromisoformat(meta["fetched_utc"])).total_seconds() / 3600
        if age_h < CQ_MIN_HOURS:
            status["cryptoquant"] = {"ok": True, "skipped": f"fetched {age_h:.0f}h ago (credit guard)",
                                     "last_date": str(old.index.max().date()), "rows": int(len(old))}
            return
    limit = 7 if len(old) >= 20 else 30  # first run backfills the 30 days the free plan allows
    frames, report, calls = [], {}, 0
    for ep, (pre, extra) in CQ_ENDPOINTS.items():
        try:
            calls += 1
            r = requests.get(CQ.format(ep), params={"window": "day", "limit": limit, **extra},
                             headers={**HEADERS, "Authorization": f"Bearer {key}"}, timeout=40)
            if r.status_code in (401, 402, 403, 429):
                report[ep] = f"HTTP {r.status_code} ({clean(r.text[:120], key)}); stopped"
                break
            r.raise_for_status()
            hdr = {k: v for k, v in r.headers.items() if any(w in k.lower() for w in ("limit", "credit", "remaining"))}
            if hdr:
                status.setdefault("cryptoquant_headers", hdr)
            rows = (r.json().get("result") or {}).get("data") or []
            df = pd.DataFrame(rows)
            dcol = next((c for c in ("date", "datetime", "time") if c in df.columns), None)
            if df.empty or dcol is None:
                report[ep] = f"no rows (fields: {list(df.columns)[:8]})"
                continue
            df.index = pd.to_datetime(df.pop(dcol)).dt.tz_localize(None).dt.normalize()
            num = df.apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all")
            num.columns = [f"{pre}_{c}" for c in num.columns]
            frames.append(num[~num.index.duplicated(keep="last")])
            report[ep] = {"rows": int(len(num)), "fields": list(num.columns)}
        except Exception as e:  # noqa: BLE001
            report[ep] = clean(e, key)
        time.sleep(CQ_PAUSE)
    if frames:
        new = pd.concat(frames, axis=1).sort_index()
        merged = new.combine_first(old) if not old.empty else new
        merged.index.name = "date"
        merged.to_csv(out)
        meta_f.write_text(json.dumps({"fetched_utc": now.isoformat(), "calls": calls}))
    status["cryptoquant"] = {"ok": bool(frames), "calls_made": calls, "limit_per_call": limit, "endpoints": report,
                             "last_date": str(pd.concat(frames, axis=1).index.max().date()) if frames else None}


# Into The Cryptoverse (ITC) developer API, added 09 Dec 2026 at Ben's request (included in his ITC Pro plan; ITC's
# admin confirmed GitHub use). Price-based risk model for BTC: today's risk and the risk-to-price ladder. Context only:
# never used in the score, a plan step or an alert. 10 calls a minute per key; this makes 1 call per run. Its reply has
# today's ladder only (no history), so data/itc_btc.csv keeps the daily record. The key stops working when the
# subscription ends (expected 05 Jan 2027): the fetch then reports "ended" and the saved record stays as it is.
ITC_BASE = "https://app.intothecryptoverse.com"
ITC_BTC = ITC_BASE + "/api/v2/risk-models/price-based/crypto/BTC"
ITC_LEVELS = [round(x / 10, 1) for x in range(11)]   # ladder prices kept in the daily record: risk 0.0, 0.1 ... 1.0


def itc_tables(body):
    """The two tables in ITC's reply: price -> risk ("USD", 2,500 USD steps) and risk -> price ("USD-RISK",
    0.025 risk steps). Returns two sorted lists of (x, y); raises if either is missing or malformed."""
    data = (body or {}).get("data") or {}
    p2r = sorted((float(a), float(b)) for a, b in data["USD"])
    r2p = sorted((float(a), float(b)) for a, b in data["USD-RISK"])
    if len(p2r) < 10 or len(r2p) < 10:
        raise ValueError(f"ITC tables too short ({len(p2r)}, {len(r2p)} rows)")
    return p2r, r2p


def itc_record(body, fetched, price):
    """One row of the daily record: today's ladder at risk 0.0-1.0, and ITC risk at the latest daily close
    (ITC's reply has no current reading of its own: the risk is the close placed on today's ladder)."""
    import numpy as np
    p2r, r2p = itc_tables(body)
    px, rk = zip(*p2r)
    row = {"date": fetched[:10], "fetched_utc": fetched}
    if price is not None and len(price):
        close = float(price.iloc[-1])
        row.update(close_date=str(price.index[-1].date()), close_usd=round(close, 2),
                   risk_at_close=round(float(np.interp(close, px, rk)), 4))
    rr, pp = zip(*r2p)
    for lv in ITC_LEVELS:
        row[f"p_r{int(lv * 100):03d}"] = round(float(np.interp(lv, rr, pp)), 2)
    return row


def fetch_itc(price=None):
    key = os.environ.get("ITC_API_KEY", "").strip()
    if not key:
        status["itc"] = {"ok": False, "error": "no key (repository secret ITC_API_KEY not found)"}
        return
    now = datetime.now(timezone.utc)
    r = requests.get(ITC_BTC, params={"format": "json"}, headers={**HEADERS, "X-Api-Key": key,
                     "Accept": "application/json"}, timeout=40)
    rec_f = DATA / "itc_btc.csv"
    last_rec = pd.read_csv(rec_f)["date"].max() if rec_f.exists() else None
    if r.status_code in (401, 402, 403):
        status["itc"] = {"ok": False, "http": r.status_code, "ended": True, "last_date": last_rec,
                         "error": f"key rejected (HTTP {r.status_code}): subscription ended or key disabled; "
                                  f"{clean(r.text[:120], key)}"}
        return
    r.raise_for_status()
    body = r.json()
    fetched = now.strftime("%Y-%m-%d %H:%M")
    row = itc_record(body, fetched, price)   # raises on a changed format, so a bad reply never replaces a good one
    (DATA / "itc_btc_raw.json").write_text(json.dumps({"fetched_utc": fetched, "source": ITC_BTC, "response": body},
                                                      indent=1))
    rec = pd.read_csv(rec_f) if rec_f.exists() else pd.DataFrame()
    rec = pd.concat([rec[rec["date"] != row["date"]] if not rec.empty else rec, pd.DataFrame([row])])
    rec.sort_values("date").to_csv(rec_f, index=False)   # one row per UTC day; the day's latest fetch wins
    status["itc"] = {"ok": True, "http": r.status_code, "fetched_utc": fetched, "last_date": row["date"],
                     "rows": int(len(rec)), "risk_at_close": row.get("risk_at_close"), "close_date": row.get("close_date")}


def itc_end(it, today):
    """The expected end of the ITC feed is not a fault: a rejected key from a few days before the subscription's expected
    end, or any failure from that date on. Mark it ok (ended) so daily checks stay quiet; check_fresh.py logs it as "info"
    and the page drops the ITC section. A passing error before the date is still reported as a fault."""
    from freshness import ITC
    end, today = pd.Timestamp(ITC["end"]), pd.Timestamp(today)
    rejected = it.get("http") in (401, 402, 403) and today >= end - pd.Timedelta(days=ITC["grace_days"])
    if it.get("ok") or "no key" in str(it.get("error", "")) or not (rejected or today >= end):
        return it
    return {**it, "ok": True, "ended": True,
            "note": f"feed ended as expected with the ITC subscription (about {ITC['end']}); record kept"}


def probe_coinglass():
    """One-off check of what the CoinGlass key can access (no plan = no data)."""
    key = os.environ.get("COINGLASS_KEY", "").strip()
    probe_f = CACHE / "coinglass_probe.json"
    if not key or probe_f.exists():
        return
    try:
        r = requests.get(COINGLASS, headers={**HEADERS, "CG-API-KEY": key, "accept": "application/json"},
                         timeout=30)
        body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
        res = {"http": r.status_code, "code": body.get("code"), "msg": clean(body.get("msg", ""), key),
               "has_data": bool(body.get("data"))}
    except Exception as e:  # noqa: BLE001
        res = {"error": clean(e, key)}
    probe_f.write_text(json.dumps(res))
    status["coinglass_probe"] = res


def main():
    DATA.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)

    btc = fetch_coinmetrics()
    try:
        kr = fetch_kraken()
        before = btc["PriceUSD"].last_valid_index() if "PriceUSD" in btc else None
        btc = btc.reindex(btc.index.union(kr.index))
        fill = btc["PriceUSD"].isna() & btc.index.isin(kr.index)
        btc.loc[fill, "PriceUSD"] = kr[btc.index[fill]].values
        # Cross-check: Coin Metrics vs Kraken closes over the last 30 shared days.
        both = pd.concat([btc["PriceUSD"], kr.rename("kr")], axis=1).dropna().iloc[-31:-1]
        if len(both):
            diff = (both["PriceUSD"] / both["kr"] - 1).abs()
            status["price_check"] = {"days": int(len(both)), "max_diff_pct": round(float(diff.max() * 100), 2),
                                     "worst_day": str(diff.idxmax().date())}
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
    licensed = []
    for sid in list(FRED_SERIES) + list(FRED_LICENSED):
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
            (licensed if sid in FRED_LICENSED else macro).append(s.set_index("date")[sid])
            status[f"fred_{sid}"] = {"ok": True, "last_date": str(s["date"].max().date())}
        except Exception as e:  # noqa: BLE001
            msg = str(e).replace(key, "***") if key else str(e)
            status[f"fred_{sid}"] = {"ok": False, "error": msg[:200]}
            if not key:
                break  # keyless route is down; skip the rest rather than wait
        time.sleep(0.6)
    if licensed:
        lic = pd.concat(licensed, axis=1).sort_index()
        old_l = CACHE / "macro_licensed.csv"
        if old_l.exists():
            lic = lic.combine_first(pd.read_csv(old_l, index_col="date", parse_dates=True))
        lic.index.name = "date"
        lic.to_csv(old_l)
    if macro:
        old = DATA / "macro.csv"
        m = pd.concat(macro, axis=1).sort_index()
        if old.exists():
            m = m.combine_first(pd.read_csv(old, index_col="date", parse_dates=True))
        m.index.name = "date"
        m.to_csv(DATA / "macro.csv")

    try:
        fetch_bgeometrics()
    except Exception as e:  # noqa: BLE001
        status["bgeometrics"] = {"ok": False, "error": clean(e, os.environ.get("BGEOMETRICS_KEY", ""))}
    probe_coinglass()
    for name, fn in (("gold_paxg", fetch_gold), ("stablecoins_defillama", fetch_stablecoins), ("dvol_deribit", fetch_dvol),
                     ("ohlc_bitstamp", fetch_ohlc), ("ecb_eurusd", fetch_ecb), ("bitview", fetch_bitview)):
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            status[name] = {"ok": False, "error": str(e)[:200]}
    try:
        fetch_coinalyze()
    except Exception as e:  # noqa: BLE001
        status["coinalyze"] = {"ok": False, "error": clean(e, os.environ.get("COINALYZE_KEY", ""))}
    try:
        fetch_cryptoquant()
    except Exception as e:  # noqa: BLE001
        status["cryptoquant"] = {"ok": False, "error": clean(e, os.environ.get("CRYPTOQUANT_KEY", ""))}
    try:
        fetch_itc(btc["PriceUSD"].dropna())
    except Exception as e:  # noqa: BLE001
        status["itc"] = {"ok": False, "error": clean(e, os.environ.get("ITC_API_KEY", ""))}
    if status.get("itc"):
        status["itc"] = itc_end(status["itc"], datetime.now(timezone.utc).date())

    status["fetched_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
    (DATA / "fetch_status.json").write_text(json.dumps(status, indent=2))
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()

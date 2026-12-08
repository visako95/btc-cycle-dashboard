"""Data-quality guards: how old each source may be before it counts as stale, and sanity checks that flag sudden,
implausible jumps or silent history revisions in the data the rules use.

Used by build_site.py (orange warning at the top of the page, listing each stale source) and by
check_fresh.py (the daily freshness job fails, so GitHub emails you, when a critical source is stale).
Ages are in days, measured from today (UTC) to the last real value in the committed data files.
Limits allow for normal publishing lags: FRED's dollar index is weekly, its EUR rate lags about two weeks,
M2 is monthly.
"""
from pathlib import Path

import pandas as pd

# (file, column, label, max age in days, critical = the daily check fails and emails you)
SOURCES = [
    ("btc.csv", "PriceUSD", "BTC price (Coin Metrics)", 3, True),
    ("btc.csv", "CapMVRVCur", "On-chain MVRV / realised price (Coin Metrics)", 5, True),
    ("btc.csv", "IssTotUSD", "Miner income (Coin Metrics)", 5, True),
    ("btc.csv", "HashRate", "Hashrate (Coin Metrics)", 6, False),
    ("ohlc.csv", "close", "Daily candles and volume (Bitstamp)", 3, True),
    ("fear_greed.csv", "value", "Fear & Greed (alternative.me)", 3, False),
    ("gold.csv", "paxg_usd", "Gold (PAXG, Kraken)", 5, False),
    ("stablecoins.csv", "stable_usd", "Stablecoin supply (DefiLlama)", 4, False),
    ("dvol.csv", None, "Implied volatility (Deribit DVOL)", 4, False),
    ("macro.csv", "DGS10", "10-year yield (FRED)", 10, False),
    ("macro.csv", "DGS2", "2-year yield (FRED)", 10, False),
    ("macro.csv", "DFF", "Fed funds rate (FRED)", 10, False),
    ("macro.csv", "DTWEXBGS", "US dollar index (FRED, weekly)", 17, False),
    ("eurusd_ecb.csv", "usd_per_eur", "EUR/USD (ECB reference rate)", 5, False),
    ("macro.csv", "DEXUSEU", "EUR/USD (FRED backup, lags about 2 weeks)", 24, False),
    ("macro.csv", "WALCL", "Fed balance sheet (FRED, weekly)", 14, False),
    ("macro.csv", "M2SL", "M2 money supply (FRED, monthly)", 75, False),
]


def last_dates(data_dir):
    """Last date with a real value for each source; None if the file or column is missing."""
    out, cache = [], {}
    for fname, col, label, limit, critical in SOURCES:
        path = Path(data_dir) / fname
        last = None
        if path.exists():
            if fname not in cache:
                cache[fname] = pd.read_csv(path, index_col=0, parse_dates=True, low_memory=False)
            df = cache[fname]
            s = df.iloc[:, 0] if col is None else df[col] if col in df else None
            if s is not None and s.notna().any():
                last = pd.Timestamp(s.last_valid_index())
        out.append(dict(label=label, last=last, limit=limit, critical=critical))
    return out


def stale(data_dir, today):
    """Sources older than their limit (or missing), each with its age in days."""
    today = pd.Timestamp(today).normalize()
    res = []
    for r in last_dates(data_dir):
        age = None if r["last"] is None else (today - r["last"]).days
        if age is None or age > r["limit"]:
            res.append(dict(r, age=age))
    return res


# Sanity limits, set from Coin Metrics history 2015-2026 (07 Dec 2026):
# realised cap (market cap / MVRV) moved more than 3% in a day on 0.1% of days, max 8.7% (Dec 2017 blow-off);
# MVRV stayed between 0.56 and 4.72; the 7-day average hashrate moved at most 35% week on week;
# the price moved at most 37.5% in a day (12 Mar 2020).
SANITY = dict(lookback=7, px_day=30.0, rc_day=4.0, mvrv_lo=0.4, mvrv_hi=6.0, hr_week=35.0)
# Largest acceptable silent change to history already held (percent), by column, from fetch_data's revision check.
REVISION_LIMIT = {"PriceUSD": 1.0, "CapMVRVCur": 2.0, "IssTotUSD": 5.0, "HashRate": 10.0}


def sanity(data_dir, today, status=None):
    """Recent readings that look implausible. Each issue: label, date, detail, critical (critical = a value that
    cannot be right, e.g. MVRV out of range or hashrate at or below zero; the rest are big but possible moves to confirm)."""
    data_dir, today = Path(data_dir), pd.Timestamp(today).normalize()
    since = today - pd.Timedelta(days=SANITY["lookback"])
    issues = []

    def add(label, date, detail, critical=False):
        issues.append(dict(label=label, date=pd.Timestamp(date), detail=detail, critical=critical))

    path = data_dir / "btc.csv"
    if path.exists():
        b = pd.read_csv(path, index_col=0, parse_dates=True, low_memory=False)
        if "PriceUSD" in b:
            px = b["PriceUSD"].dropna()
            ch = px.pct_change() * 100
            for d, v in ch[ch.index >= since].items():
                if abs(v) > SANITY["px_day"]:
                    add("BTC price", d, f"moved {v:+.0f}% in one day; confirm on an exchange")
        if {"CapMVRVCur", "CapMrktCurUSD"} <= set(b.columns):
            mv = b["CapMVRVCur"].dropna()
            bad = mv[(mv.index >= since) & ((mv < SANITY["mvrv_lo"]) | (mv > SANITY["mvrv_hi"]))]
            for d, v in bad.items():
                add("MVRV", d, f"reads {v:.2f}, outside the possible range {SANITY['mvrv_lo']}-{SANITY['mvrv_hi']}", True)
            rc = (b["CapMrktCurUSD"] / b["CapMVRVCur"]).dropna()
            rcc = rc.pct_change() * 100
            for d, v in rcc[rcc.index >= since].items():
                if abs(v) > SANITY["rc_day"]:
                    add("MVRV / realised price", d, f"realised price jumped {v:+.1f}% in one day (normal: under 2%)")
        if "HashRate" in b:
            hr = b["HashRate"].dropna()
            for d, v in hr[(hr.index >= since) & (hr <= 0)].items():
                add("Hashrate", d, f"reads {v:g}, which cannot be right", True)
            h7 = hr.rolling(7).mean()
            wk = (h7 / h7.shift(7) - 1) * 100
            for d, v in wk[wk.index >= since].items():
                if abs(v) > SANITY["hr_week"]:
                    add("Hashrate", d, f"7-day average moved {v:+.0f}% in a week (history: at most 35%)")
    st = status
    if st is None and (data_dir / "fetch_status.json").exists():
        import json
        st = json.loads((data_dir / "fetch_status.json").read_text())
    for col, r in ((st or {}).get("revisions") or {}).items():
        lim = REVISION_LIMIT.get(col)
        if lim is not None and r.get("max_pct", 0) > lim:
            add(f"{col} history", r.get("date", today), f"source changed past values by up to {r['max_pct']:.1f}% "
                f"({r.get('rows_changed', '?')} days); rules re-ran on the new values")
    # one line per label and kind: keep the latest date
    seen, out = set(), []
    for i in sorted(issues, key=lambda x: x["date"], reverse=True):
        k = (i["label"], i["critical"], i["detail"].split(" ")[0])
        if k not in seen:
            seen.add(k)
            out.append(i)
    return out


# Whale chart (08 Dec 2026): BTC held by wallets of 1K-10K BTC (BGeometrics). Context only, so these checks are kept
# apart from sanity(): they add a note on the page and a line in the freshness log, but never mark a buy or sell
# alert as unsafe and never fail the daily check. The band held 2.7-3.2M BTC in 2023-2026 (CryptoQuant, CoinGlass);
# a one-day move above 10% has not happened in that time and would more likely be a data error than whales.
WHALE = dict(stale_days=7, lo=1.0e6, hi=6.0e6, day_pct=10.0)


def whale_check(status, today):
    """Notes on the wallet-band data: each has label, date, detail. Empty when fine or not fetched yet."""
    wb = (status or {}).get("whale_bands") or {}
    today = pd.Timestamp(today).normalize()
    label = "Whale wallets 1K-10K BTC (BGeometrics)"
    if wb.get("error"):
        return [dict(label=label, date=today, detail=f"summary failed: {wb['error'][:120]}")]
    if not wb.get("last_date"):
        return []
    last = pd.Timestamp(wb["last_date"])
    out = []
    if (today - last).days > WHALE["stale_days"]:
        out.append(dict(label=label, date=last, detail=f"last value is {(today - last).days} days old "
                        f"(limit {WHALE['stale_days']})"))
    v = (wb.get("last") or {}).get("band_1k_10k")
    if v is not None and not WHALE["lo"] <= v <= WHALE["hi"]:
        out.append(dict(label=label, date=last, detail=f"reads {v:,.0f} BTC, outside the plausible "
                        f"{WHALE['lo'] / 1e6:.0f}-{WHALE['hi'] / 1e6:.0f}M BTC"))
    if (wb.get("max_day_pct_7d") or 0) > WHALE["day_pct"]:
        out.append(dict(label=label, date=pd.Timestamp(wb.get("max_day_date") or last),
                        detail=f"moved {wb['max_day_pct_7d']:.1f}% in one day (limit {WHALE['day_pct']:.0f}%); "
                               "more likely a data error than whales"))
    return out

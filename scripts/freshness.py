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


# Exchange activity charts (08 Dec 2026): Coin Metrics exchange balance and flows. Context only, so these checks are
# kept apart from stale() and sanity(): they add a note to the charts and a line in the freshness log, but never mark
# a buy or sell alert as unsafe and never fail the daily check. Limits from Coin Metrics history 2016-2026: the balance
# stayed between 1.4M and 3.2M BTC; the largest one-day net flow was about 95k BTC; the balance change matched
# inflow minus outflow on 99% of days (a gap means Coin Metrics labelled new exchange wallets).
EXCH = dict(stale_days=5, lo=1.0e6, hi=5.0e6, net_day=150_000, jump=5_000, revision_pct=1.0, lookback=7)


def exchange_check(data_dir, today, status=None):
    """Notes on the exchange data: each has label, date, detail. Empty when fine or not fetched yet."""
    path = Path(data_dir) / "btc.csv"
    cols = ["SplyExNtv", "FlowInExNtv", "FlowOutExNtv"]
    if not path.exists():
        return []
    b = pd.read_csv(path, index_col=0, parse_dates=True, low_memory=False)
    if not set(cols) <= set(b.columns):
        return []
    e = b[cols].dropna()
    if e.empty:
        return []
    today = pd.Timestamp(today).normalize()
    label, out = "Exchange balance and flows (Coin Metrics)", []
    last = e.index[-1]
    if (today - last).days > EXCH["stale_days"]:
        out.append(dict(label=label, date=last, detail=f"last value is {(today - last).days} days old "
                        f"(limit {EXCH['stale_days']})"))
    bal = e["SplyExNtv"]
    if not EXCH["lo"] <= bal.iloc[-1] <= EXCH["hi"]:
        out.append(dict(label=label, date=last, detail=f"balance reads {bal.iloc[-1]:,.0f} BTC, outside the plausible "
                        f"{EXCH['lo'] / 1e6:.0f}-{EXCH['hi'] / 1e6:.0f}M BTC"))
    recent = e[e.index > last - pd.Timedelta(days=EXCH["lookback"])]
    net = recent["FlowInExNtv"] - recent["FlowOutExNtv"]
    for d, v in net[net.abs() > EXCH["net_day"]].items():
        out.append(dict(label=label, date=d, detail=f"net flow of {v:+,.0f} BTC in one day (history: at most about "
                        "95k); confirm before reading anything into it"))
    gap = (bal.diff() - (e["FlowInExNtv"] - e["FlowOutExNtv"]))[recent.index]
    for d, v in gap[gap.abs() > EXCH["jump"]].items():
        out.append(dict(label=label, date=d, detail=f"balance moved {v:+,.0f} BTC more than the flows explain: "
                        "Coin Metrics probably labelled new exchange wallets"))
    st = status
    if st is None and (Path(data_dir) / "fetch_status.json").exists():
        import json
        st = json.loads((Path(data_dir) / "fetch_status.json").read_text())
    r = ((st or {}).get("revisions") or {}).get("SplyExNtv") or {}
    if r.get("max_pct", 0) > EXCH["revision_pct"]:
        out.append(dict(label=label, date=pd.Timestamp(r.get("date", today)),
                        detail=f"Coin Metrics changed past balances by up to {r['max_pct']:.1f}% "
                               f"({r.get('rows_changed', '?')} days), usually after labelling more exchange wallets; "
                               "the charts use the new values"))
    return out

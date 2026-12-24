"""Data-quality guards: how old each source may be before it counts as stale, and sanity checks that flag sudden,
implausible jumps or silent history revisions in the data the rules use.

Used by build_site.py (orange warning at the top of the page, listing each stale source) and by
check_fresh.py (the daily freshness job fails, so GitHub emails you, when a critical source is stale).
Ages are in days, measured from today (UTC) to the last real value in the committed data files.
Limits allow for normal publishing lags: FRED's dollar index is weekly, its EUR rate lags about two weeks,
M2 is monthly: FRED dates each value to the 1st of its month and the Fed (H.6) publishes the next one on the fourth
Tuesday two months later, so the last value is normally 80 to 89 days old just before a release. Its limit is 92 days
(was 75 until 16 Dec 2026, which flagged on-time data every month).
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
    ("macro.csv", "M2SL", "M2 money supply (FRED, monthly)", 92, False),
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
EXCH = dict(stale_days=5, lo=1.0e6, hi=5.0e6, net_day=150_000, revision_pct=1.0, lookback=7)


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
    # Wallet-labelling jumps (reported balance moves with no flow) are not flagged here: in 2026 they happen about twice
    # a month, and the chart already handles them (balance built from flows, jumps marked), so they are not data errors.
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


# Second source for the on-chain data the rules use (24 Dec 2026, Ben's yes in chat). Coin Metrics' MVRV and Puell
# multiple are compared with Bitview, which calculates both from its own Bitcoin node. MVRV is compared through the
# realised price (price / MVRV): the two sources price a wild day a little differently, and that alone would trip a
# direct comparison. Limits from 2013-2026: the realised price differed by at most 1.3% since 2020 (0.5% since 2023) and
# the 7-day Puell by at most 6.4% since 2020 (3.6% since 2023), so neither limit has been crossed since 2020.
# Bitview promises no uptime: when it is missing the answer is "not compared", which is never a failed check.
SECOND = dict(realised_pct=2.0, puell_pct=8.0, lookback=7, stale_days=4)


def second_source(data_dir, today):
    """Coin Metrics against Bitview over the last 7 shared days: dict(state, text, issues, last).
    state: 'ok' (they agree), 'differs' (a gap above the limit) or 'none' (could not be compared; text says why)."""
    data_dir, today = Path(data_dir), pd.Timestamp(today).normalize()

    def none(why, last=None):
        return dict(state="none", text=f"not compared: {why}", issues=[], last=last)

    f_cm, f_bv = data_dir / "btc.csv", data_dir / "bitview.csv"
    if not f_cm.exists() or not f_bv.exists():
        return none("no Bitview data yet")
    try:
        b = pd.read_csv(f_cm, index_col=0, parse_dates=True, low_memory=False)
        v = pd.read_csv(f_bv, index_col=0, parse_dates=True)
        iss = b["IssTotUSD"].dropna()
        puell = iss / iss.rolling(365).mean()
        gaps = {"realised": ((v["price"] / v["mvrv"]) / (b["PriceUSD"] / b["CapMVRVCur"]) - 1) * 100,
                "puell": (v["puell"].rolling(7).mean() / puell.rolling(7).mean() - 1) * 100}
        gaps = {k: g[g.abs() < 1e6].dropna() for k, g in gaps.items()}   # drops days either source lacks, and x/0
        if any(g.empty for g in gaps.values()):
            return none("no shared days")
        last = min(g.index[-1] for g in gaps.values())
        if (today - last).days > SECOND["stale_days"]:
            return none(f"the last shared day is {last:%d %b %Y}", last)
        worst, issues = {}, []
        for k, label, normal in (("realised", "Realised price (used for MVRV)", 1), ("puell", "Puell multiple, 7-day average", 4)):
            g = gaps[k][last - pd.Timedelta(days=SECOND["lookback"] - 1): last]
            d = g.abs().idxmax()
            worst[k] = abs(float(g[d]))
            if worst[k] > SECOND[f"{k}_pct"]:
                issues.append(dict(label=label, date=d, detail=f"Coin Metrics and Bitview differ by {worst[k]:.1f}% "
                                   f"(normal: under {normal}%); one of them is wrong"))
    except Exception as e:  # noqa: BLE001  a second source must never stop the page or the alerts
        return none(f"Bitview data unreadable ({type(e).__name__})")
    if issues:
        return dict(state="differs", text="; ".join(f"{i['label']}: {i['detail']} ({i['date']:%d %b %Y})" for i in issues),
                    issues=issues, last=last)
    return dict(state="ok", issues=[], last=last, text=f"agrees: realised price (used for MVRV) within "
                f"{worst['realised']:.1f}%, Puell multiple within {worst['puell']:.1f}%, 7 days to {last:%d %b %Y}")


# Into The Cryptoverse BTC risk (09 Dec 2026): Cowen's price-based risk ladder from Ben's ITC developer API. Context
# only, like the exchange charts: notes go to the chart and the freshness log, never to a buy or sell alert, and never
# fail the daily check. The API key stops working when Ben's ITC subscription ends (expected 05 Jan 2027): from a few
# days before that date a rejected key is expected, so it is reported once as "info" (feed ended), not as a problem.
ITC = dict(end="2027-01-05", grace_days=3, stale_days=3, ladder_jump_pct=10.0)


def itc_overrun(today):
    """Days the ITC feed has outlived its expected end; 0 until 3 days past it. A working key then may mean the paid plan
    renewed by itself, which Ben does not want to miss."""
    late = (pd.Timestamp(today).normalize() - pd.Timestamp(ITC["end"])).days
    return late if late >= 3 else 0


def itc_feed(data_dir, today, status=None):
    """State of the ITC feed: dict(state=..., last=Timestamp or None, detail=str).
    state: 'none' (never set up), 'live', 'ended' (key rejected around the expected end), 'problem'."""
    import json
    data_dir, today = Path(data_dir), pd.Timestamp(today).normalize()
    st = status
    if st is None and (data_dir / "fetch_status.json").exists():
        st = json.loads((data_dir / "fetch_status.json").read_text())
    s = (st or {}).get("itc") or {}
    rec_f = data_dir / "itc_btc.csv"
    last = pd.Timestamp(pd.read_csv(rec_f)["date"].max()) if rec_f.exists() else None
    end = pd.Timestamp(ITC["end"])
    near_end = today >= end - pd.Timedelta(days=ITC["grace_days"])
    if not s and last is None:
        return dict(state="none", last=None, detail="")
    if s.get("ended") or (near_end and not s.get("ok") and last is not None
                          and (today - last).days > ITC["stale_days"]):
        if near_end:
            why = "ITC no longer accepts the key" if s.get("http") in (401, 402, 403) else "the ITC feed has stopped"
            return dict(state="ended", last=last, detail=f"{why}, as expected when the subscription ends "
                        f"on {end:%d %b %Y}; the ITC section is off the page and the record is kept in data/itc_btc.csv")
        return dict(state="problem", last=last, detail=f"ITC rejected the key (HTTP {s.get('http')}) before the "
                    f"expected end on {end:%d %b %Y}: check the ITC subscription or the ITC_API_KEY secret")
    if s and not s.get("ok"):
        return dict(state="problem", last=last, detail=f"fetch failed: {str(s.get('error', ''))[:140]}")
    if last is not None and (today - last).days > ITC["stale_days"]:
        return dict(state="problem", last=last, detail=f"last reading is {(today - last).days} days old "
                    f"(limit {ITC['stale_days']})")
    return dict(state="live", last=last, detail="")


def itc_check(data_dir, today, status=None):
    """Notes on the ITC data (label, date, detail, info). Empty when fine or never set up."""
    data_dir, today = Path(data_dir), pd.Timestamp(today).normalize()
    label = "ITC BTC risk (Into The Cryptoverse API)"
    f = itc_feed(data_dir, today, status)
    if f["state"] == "none":
        return []
    out = []
    if f["state"] in ("ended", "problem"):
        out.append(dict(label=label, date=f["last"] if f["last"] is not None else today, detail=f["detail"],
                        info=f["state"] == "ended"))
    if f["state"] == "live" and itc_overrun(today):
        out.append(dict(label=label, date=today, info=True, detail=f"the key still works {itc_overrun(today)} days after the "
                        f"expected end ({pd.Timestamp(ITC['end']):%d %b %Y}); the ITC plan may have renewed, check its billing"))
    rec_f = data_dir / "itc_btc.csv"
    if rec_f.exists():
        rec = pd.read_csv(rec_f).sort_values("date")
        if len(rec):
            r = rec.iloc[-1]
            d = pd.Timestamp(r["date"])
            lad = [r[c] for c in sorted(c for c in rec.columns if c.startswith("p_r"))]
            if "risk_at_close" in r and pd.notna(r["risk_at_close"]) and not 0 <= r["risk_at_close"] <= 1:
                out.append(dict(label=label, date=d, detail=f"risk reads {r['risk_at_close']}, outside 0-1", info=False))
            if any(not (b > a > 0) for a, b in zip(lad, lad[1:])):
                out.append(dict(label=label, date=d, detail="ladder prices do not rise with risk; ITC may have "
                                "changed its reply format", info=False))
            if len(rec) > 1 and "p_r100" in rec:
                jump = (r["p_r100"] / rec["p_r100"].iloc[-2] - 1) * 100
                if abs(jump) > ITC["ladder_jump_pct"]:
                    out.append(dict(label=label, date=d, detail=f"the price at risk 1.0 moved {jump:+.0f}% since the "
                                    "previous reading (normal: under 1% a day); ITC may have recalibrated", info=False))
    return out

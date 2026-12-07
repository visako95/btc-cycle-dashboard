"""How old each data source may be before the dashboard treats it as stale.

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
    ("macro.csv", "DEXUSEU", "EUR/USD (FRED, lags about 2 weeks)", 24, False),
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

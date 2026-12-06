"""Fail (so GitHub emails you) if the dashboard data has gone stale."""
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
btc = pd.read_csv(DATA / "btc.csv", index_col="date", parse_dates=True)
today = pd.Timestamp(datetime.now(timezone.utc).date())
problems = []

price_age = (today - btc["PriceUSD"].last_valid_index()).days
if price_age > 3:
    problems.append(f"BTC price is {price_age} days old")
if "CapMVRVCur" in btc:
    chain_age = (today - btc["CapMVRVCur"].last_valid_index()).days
    if chain_age > 10:
        problems.append(f"On-chain data (MVRV) is {chain_age} days old")

if problems:
    print("STALE DATA: " + "; ".join(problems))
    sys.exit(1)
print(f"Data fresh: price {price_age} day(s) old")

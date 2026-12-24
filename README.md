# BTC cycle dashboard

A personal Bitcoin cycle dashboard built from free data. It updates itself every morning. One section, the Into The Cryptoverse (ITC) risk, uses the owner's paid ITC plan and leaves the page when that plan ends (expected 05 Jan 2027).

## What it shows
- Power-law (log regression) bands and distance from fair value
- Own cycle risk score (0-1): distance from fair value, Mayer multiple, 1-year ROI, MVRV Z-score and Puell multiple, each ranked against earlier history
- Bull market support band (20W SMA, 21W EMA); 200-day, 50-week and 200-week averages
- Realised price, MVRV, MVRV Z-score, Puell multiple, balanced price, RHODL ratio
- ROI from each cycle peak, cycle low and halving; midterm-year year-to-date ROI; ROI after September midterm rate hikes; running 1-year ROI; drawdown
- Weekly spot volume, Crypto Fear & Greed Index, US net liquidity and a liquidity tightness gauge
- Into The Cryptoverse (Benjamin Cowen) BTC risk and its risk-to-price ladder, with a daily record from 09 Dec 2026 (context only; not used by the plan or alerts), until the plan ends

## Plan and alerts
The Plan section turns the cycle rules into dated steps: re-entry now, selling at the next top, and buying back after it.
Selling (rule v3.1) starts 365 days after the next halving: 50% at 2.5x and 50% at 3.1x the 20-week average; once 2.2x
has been reached, a close 20% below the high sells the rest; a weekly trend break after day 450 does too; anything left
sells on day 535. Each step fires on its trigger or on its latest date, whichever comes first. `scripts/alerts.py`
opens a GitHub issue for every step that fires, 14 days before each deadline, and when the score
changes zone; GitHub emails the repository owner about each new issue.

## How it works
1. Every day at 06:17 UTC (with a backup run at 07:47 UTC, because GitHub sometimes skips scheduled runs), GitHub Actions runs `scripts/fetch_data.py`, which downloads the data into `data/`.
2. `scripts/build_site.py` calculates the indicators and writes one web page.
3. The page is published with GitHub Pages. If a key source stops updating, the run fails and GitHub emails you.
4. MVRV and the Puell multiple are compared every day with a second source (Bitview). If the two disagree, the page and every alert say so. Bitview going offline never affects the score, the plan or the alerts.

Cycle dates (peaks, lows, halvings) live in `scripts/cycle_dates.py`.

The liquidity charts need a free FRED API key, stored as the repository secret `FRED_API_KEY`
(Settings → Secrets and variables → Actions). Everything else works without it.

## Data and credits
- [Coin Metrics](https://coinmetrics.io/) Community Network Data, licensed CC BY-NC 4.0 (non-commercial use with attribution)
- [Kraken](https://www.kraken.com/) public price feed, only for recent days Coin Metrics has not yet published
- [Bitview (bitview.space)](https://bitview.space/), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): RHODL ratio (shown as a 30-day average), coin days destroyed (used here to calculate the balanced price), and the second-source check
- [alternative.me](https://alternative.me/crypto/fear-and-greed-index/) Crypto Fear & Greed Index
- [FRED](https://fred.stlouisfed.org/), Federal Reserve Bank of St. Louis
- [Into The Cryptoverse](https://intothecryptoverse.com/) developer API, with the owner's Pro plan (repository secret `ITC_API_KEY`). The feed stops when that subscription ends (expected 05 Jan 2027) and the section then leaves the page by itself; the record stays in `data/itc_btc.csv`.

Personal, non-commercial use. Not financial advice.

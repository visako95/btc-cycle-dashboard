"""Build the dashboard: read data/*.csv (and cache/ for licensed data), compute
indicators, write site/index.html."""
import json
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

from freshness import sanity as sanity_check
from freshness import exchange_check
from freshness import ITC, itc_feed, itc_overrun, second_source
from freshness import stale as stale_sources
from cycle_dates import (BOTTOMS, CYCLE_COLOURS, GENESIS, HALVINGS, HEIGHT_BEFORE_DATA, MIDTERM_YEARS,
                         NEXT_HALVING_EST, NEXT_HALVING_HEIGHT, PEAKS, SEPT_MIDTERM_HIKES)

ROOT = Path(__file__).resolve().parent.parent
DATA, SITE, CACHE = ROOT / "data", ROOT / "site", ROOT / "cache"
PLOTLY_JS = "https://cdn.jsdelivr.net/npm/plotly.js-dist-min@2.35.2/plotly.min.js"  # matches plotly==5.24.1

# Dark theme, colour-blind-checked categorical order (blue, orange, aqua, yellow, magenta).
SURF, TEXT, TEXT2, GRID, NEUTRAL = "#191919", "#efefef", "#9c9c9c", "#2c2c2c", "#8a8a8a"
SERIES = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b"]
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = SERIES
RED, GREEN = "#eb6263", "#0aac23"

TZ = ZoneInfo("Europe/Helsinki")
G0 = pd.Timestamp(GENESIS)
def _fmt(v):
    return f"{v / 1e6:g}M" if v >= 1e6 else f"{v / 1e3:g}k" if v >= 1e3 else f"{v:g}"


LOG_TICKS = [m * 10.0 ** e for e in range(-3, 8) for m in (1, 2, 5)]
LOG_TEXT = [_fmt(v) for v in LOG_TICKS]
LOG_TICKS_SPARSE = [10.0 ** e for e in range(-3, 8)]
LOG_TEXT_SPARSE = [_fmt(v) for v in LOG_TICKS_SPARSE]


def log_ticks(values):
    """1-2-5 ticks for short ranges, powers of ten when the data spans many decades."""
    v = np.asarray(pd.Series(np.ravel(values)).dropna(), dtype=float)
    v = v[v > 0]
    if len(v) and v.max() / v.min() > 10 ** 2.5:
        return dict(tickvals=LOG_TICKS_SPARSE, ticktext=LOG_TEXT_SPARSE)
    return dict(tickvals=LOG_TICKS, ticktext=LOG_TEXT)

# Reference turning points used to judge "now" (last three cycles).
REF_LOWS = BOTTOMS[-3:]
REF_TOPS = PEAKS[-3:]
LOW_ZONE, TOP_ZONE = 0.15, 0.50  # score bands: past lows read 0.05-0.10, past tops 0.6-0.95
QS_FINE = [round(q, 2) for q in np.arange(0.01, 1.0, 0.01)]
QS_SHOW = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
BUBBLE_1, BUBBLE_2 = 2.5, 3.1  # blow-off sell steps (50% each): price / 20-week average
SPX_PUBLIC = False  # S&P 500 via FRED: "reproduction ... prohibited" without S&P permission (audit 07 Dec 2026)
CQ_PUBLIC = False  # CryptoQuant free plan is personal-use: data is collected but not published (06 Dec 2026)
# Exchange activity charts (08 Dec 2026, context only: not used by the score, the plan or alerts). Shown once Ben has
# seen a screenshot (approved and published 08 Dec 2026). Data: Coin Metrics exchange balance and flows, checked from 2016 (balance change = net flow on
# 99% of days). EX_JUMP_BTC: a day when the balance moves this much more than the flows explain is Coin Metrics
# labelling new exchange wallets. EX_WINDOW: each day is ranked against the past two years (point in time).
EXCHANGE_PUBLIC = True
# Score: 0 for the ordinary 80% of days, rising to 1 for the most unusual day; 0.75 = more unusual than 95% of days.
EX_START, EX_JUMP_BTC, EX_WINDOW, EX_BIG_Q, EX_FLOOR, EX_UNUSUAL = "2016-01-01", 5_000, 730, 0.99, 0.8, 0.75
BLOWOFF = 2.0    # blow-off watch level on the bubble chart


def qfit(x, y, q):
    """Linear quantile regression y = a + b x. For a fixed slope the best intercept is the
    q-quantile of the residuals, so only the slope needs searching (the loss is convex)."""
    def loss(b):
        r = y - b * x
        a = np.quantile(r, q)
        u = r - a
        return np.sum(np.maximum(q * u, (q - 1) * u)), a
    lo, hi = 1.0, 10.0
    for _ in range(70):
        m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        if loss(m1)[0] < loss(m2)[0]:
            hi = m2
        else:
            lo = m1
    b = (lo + hi) / 2
    return float(loss(b)[1]), float(b)


def cycle_key(date, kind):
    """Which cycle top a line belongs to, for the shared colour key."""
    d = pd.Timestamp(date)
    tops = [pd.Timestamp(x) for x in PEAKS]
    if kind == "peak":
        return d.year
    if kind in ("low", "halving"):  # leads up to the next top
        nxt = [t for t in tops if t > d]
        return nxt[0].year if nxt else max(CYCLE_COLOURS)
    prev = [t for t in tops if t <= d]  # midterm years and hikes follow a top
    return prev[-1].year if prev else min(CYCLE_COLOURS)


# ---------- data ----------
def read(path):
    return pd.read_csv(path, index_col="date", parse_dates=True).sort_index() if path.exists() else None


def read_bitview(path):
    """Bitview file, or None when it is missing or unreadable: an extra source must never stop the page."""
    try:
        v = read(path)
        return v if v is not None and {"rhodl", "cdd"} <= set(v.columns) and v["rhodl"].notna().sum() > 400 else None
    except Exception as e:  # noqa: BLE001
        print(f"Bitview file skipped: {type(e).__name__}")
        return None


def tidy_bg(bg):
    """Older fetches stored per-exchange fields as col__field; keep the all-exchange total as the main column."""
    if bg is None:
        return bg
    if "oi_futures__openInterestFutures" in bg:
        bg["oi_futures"] = bg["oi_futures__openInterestFutures"]
    return bg[[c for c in bg.columns if "__" not in c]]


def load():
    btc = read(DATA / "btc.csv")
    btc = btc[~btc.index.duplicated(keep="last")].asfreq("D")
    status = json.loads((DATA / "fetch_status.json").read_text()) if (DATA / "fetch_status.json").exists() else {}
    return dict(btc=btc, fng=read(DATA / "fear_greed.csv"), macro=read(DATA / "macro.csv"),
                bg=tidy_bg(read(CACHE / "bgeometrics.csv")), lic=read(CACHE / "macro_licensed.csv"),
                cq=read(CACHE / "cryptoquant.csv"), cz=read(CACHE / "coinalyze.csv"), gold=read(DATA / "gold.csv"),
                stables=read(DATA / "stablecoins.csv"), dvol=read(DATA / "dvol.csv"), ohlc=read(DATA / "ohlc.csv"),
                ecb=read(DATA / "eurusd_ecb.csv"), bitview=read_bitview(DATA / "bitview.csv"),
                status=status)


def at(s, date):
    """Value on a date, or the nearest earlier value."""
    s = s.dropna()
    s = s[:pd.Timestamp(date)]
    return float(s.iloc[-1]) if len(s) else np.nan


def exp_pct(s, minp=730):
    """Percentile of each value against all earlier values."""
    s = s.replace([np.inf, -np.inf], np.nan).dropna()
    return s.expanding(min_periods=minp).rank(pct=True)


QFIT_CACHE = "quantile_fits_pit.json"   # in data/: one set of 99 quantile fits per quarter, from data before it


def pit_qpos(p, start="2012-01-01"):
    """Share of the 99 power-law quantile lines below the price, with lines refitted every quarter on weekly closes
    known before that quarter. Fits are cached (they never change once a quarter has started)."""
    w = p.resample("W-SUN").last().dropna()
    w = w[w.index <= p.index[-1]]
    qx, qy = np.log10((w.index - G0).days.values), np.log10(w.values)
    path = DATA / QFIT_CACHE
    cache = json.loads(path.read_text()) if path.exists() else {}
    starts = pd.date_range(start, p.index[-1], freq="QS")
    changed = False
    for t in starts:
        k = str(t.date())
        if k not in cache or len(cache[k]) != len(QS_FINE):   # recompute if missing or made with other quantiles
            m = w.index < t
            cache[k] = [list(qfit(qx[m], qy[m], q)) for q in QS_FINE]
            changed = True
    if changed:
        path.write_text(json.dumps(cache))
    out = pd.Series(np.nan, index=p.index)
    for i, t in enumerate(starts):
        nxt = starts[i + 1] if i + 1 < len(starts) else p.index[-1] + pd.Timedelta(days=1)
        seg = p[(p.index >= t) & (p.index < nxt)]
        if seg.empty:
            continue
        fits = np.array(cache[str(t.date())])
        dx = np.log10((seg.index - G0).days.values)
        lines = fits[:, 0][:, None] + fits[:, 1][:, None] * dx[None, :]
        out[seg.index] = (np.log10(seg.values)[None, :] >= lines).mean(axis=0)
    return out


def compute(btc):
    p = btc["PriceUSD"].dropna()
    last = p.index[-1]
    ind = {"price": p, "last": last}

    # Power-law fit: log price against log days since genesis, all history.
    lx = np.log10((p.index - G0).days.values)
    ind["fit"] = np.polyfit(lx, np.log10(p.values), 1)
    resid = pd.Series(np.log10(p.values) - np.polyval(ind["fit"], lx), index=p.index)
    sd = float(resid.std())
    ext = pd.date_range(p.index[0], last + pd.Timedelta(days=548), freq="D")
    fair = 10 ** np.polyval(ind["fit"], np.log10((ext - G0).days.values))
    ind["reg"] = pd.DataFrame({"fair": fair, "lo2": fair * 10 ** (-2 * sd), "lo1": fair * 10 ** (-sd),
                               "hi1": fair * 10 ** sd, "hi2": fair * 10 ** (2 * sd)}, index=ext)
    ind["resid"] = resid
    ind["vs_fair"] = p / ind["reg"]["fair"].reindex(p.index) - 1

    ind["sma200d"] = p.rolling(200).mean()
    ind["sma50w"] = p.rolling(350).mean()
    ind["sma200w"] = p.rolling(1400).mean()
    ind["mayer"] = p / ind["sma200d"]
    ind["vs_200w"] = p / ind["sma200w"] - 1
    w = p.resample("W-SUN").last()
    ind["weekly"] = pd.DataFrame({"close": w, "sma20w": w.rolling(20).mean(),
                                  "ema21w": w.ewm(span=21, adjust=False).mean()})
    ind["roi1y"] = p / p.shift(365)
    ind["ext20w"] = p / p.rolling(140).mean()  # short-term bubble: price vs 20-week average
    w_ = p.resample("W-SUN").last().dropna()
    qx, qy = np.log10((w_.index - G0).days.values), np.log10(w_.values)
    ind["qfits"] = {q: qfit(qx, qy, q) for q in QS_FINE}
    dx = np.log10((p.index - G0).days.values)
    lines = np.vstack([ind["qfits"][q][0] + ind["qfits"][q][1] * dx for q in QS_FINE])
    ind["qpos_full"] = pd.Series((np.log10(p.values)[None, :] >= lines).mean(axis=0), index=p.index)
    # Point-in-time quantile position (option 2, 07 Dec 2026): each quarter uses fits from data before it only,
    # so the score, every backtest and every past-cycle marker see what was knowable on the day.
    ind["qpos"] = pit_qpos(p)
    qext = pd.date_range(p.index[0], last + pd.Timedelta(days=548), freq="D")
    ex = np.log10((qext - G0).days.values)
    ind["qbands"] = pd.DataFrame({q: 10 ** (ind["qfits"][q][0] + ind["qfits"][q][1] * ex) for q in QS_SHOW}, index=qext)
    ind["ath"] = p.cummax()
    ind["drawdown"] = p / ind["ath"] - 1

    if "CapMVRVCur" in btc and btc["CapMVRVCur"].notna().any():
        mvrv = btc["CapMVRVCur"].dropna()
        mcap = btc["CapMrktCurUSD"].reindex(mvrv.index)
        rcap = mcap / mvrv
        ind["mvrv"] = mvrv
        ind["realised"] = (btc["PriceUSD"] / btc["CapMVRVCur"]).dropna()
        ind["mcap_sd"] = mcap.expanding(min_periods=365).std()
        ind["mvrv_z"] = ((mcap - rcap) / ind["mcap_sd"]).dropna()
        ind["supply"] = btc["SplyCur"].dropna()
    if "IssTotUSD" in btc and btc["IssTotUSD"].notna().any():
        iss = btc["IssTotUSD"].dropna()
        ind["iss"] = iss
        ind["puell"] = (iss / iss.rolling(365).mean()).dropna()
        ind["mined"] = (iss / btc["PriceUSD"]).dropna()  # BTC issued per day
        if "CapMVRVCur" in btc:  # thermocap = all USD paid to miners (issuance only; fee data is paid on Coin Metrics)
            thermo = btc["IssTotUSD"].fillna(0).cumsum()
            mc_ = btc["CapMrktCurUSD"]
            ind["mctc"] = (mc_ / thermo).dropna()["2011-01-01":]
            ind["rctc"] = ((mc_ / btc["CapMVRVCur"]) / thermo).dropna()["2011-01-01":]
    if "volume_reported_spot_usd_1d" in btc and btc["volume_reported_spot_usd_1d"].notna().sum() > 400:
        v = btc["volume_reported_spot_usd_1d"].dropna().resample("W-SUN").sum()
        ind["volume_w"] = pd.DataFrame({"vol": v, "avg52": v.rolling(52).mean()})

    # Scores: each reading ranked against all earlier history (0-1),
    # averaged within its category; overall = mean of the categories.
    pp = pd.DataFrame({"Power-law quantile": ind["qpos"], "Mayer multiple": exp_pct(ind["mayer"]),
                       "1-year ROI": exp_pct(np.log(ind["roi1y"]))})
    ind["price_parts"], ind["price_score"] = pp, pp.mean(axis=1).where(pp.notna().sum(axis=1) >= 2).dropna()
    cp = {}
    if "mvrv" in ind:
        cp["MVRV"] = exp_pct(ind["mvrv"])
        cp["MVRV Z-score"] = exp_pct(ind["mvrv_z"])
    if "puell" in ind:
        cp["Puell multiple"] = exp_pct(ind["puell"])
    if cp:
        cdf = pd.DataFrame(cp)
        ind["chain_parts"], ind["chain_score"] = cdf, cdf.mean(axis=1).where(cdf.notna().sum(axis=1) >= 2).dropna()
        both = pd.concat([ind["price_score"], ind["chain_score"]], axis=1)
        ind["score"] = both.mean(axis=1).where(both.notna().all(axis=1)).dropna()
        # Price runs a day ahead of on-chain data: carry the overall score forward on price alone for that day.
    else:
        ind["score"] = ind["price_score"]

    nh, nh_kind = pd.Timestamp(NEXT_HALVING_EST), "fallback estimate"
    if "BlkCnt" in btc and btc["BlkCnt"].notna().sum() > 1000:
        bc = btc["BlkCnt"].dropna()
        height = HEIGHT_BEFORE_DATA + bc.cumsum()
        reached = height[height >= NEXT_HALVING_HEIGHT]
        if len(reached):
            nh, nh_kind = reached.index[0], "actual"
        else:
            rate = float(bc.iloc[-60:].mean())
            nh = (bc.index[-1] + pd.Timedelta(days=(NEXT_HALVING_HEIGHT - float(height.iloc[-1])) / rate)).normalize()
            nh_kind = f"estimated from block height {int(height.iloc[-1]):,}"
    ind["next_halving"], ind["nh_kind"] = nh, nh_kind

    pk = pd.Timestamp(PEAKS[-1])
    since = p[pk:]
    ind["cycle_low"] = (since.idxmin(), float(since.min()))
    ind["days_since_peak"] = (last - pk).days
    ind["days_since_halving"] = (last - pd.Timestamp(HALVINGS[-1])).days
    ind["days_to_halving"] = (nh - last).days
    return ind


LADDER_LEVELS = (0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60)


def ladder(ind, btc, levels=LADDER_LEVELS, hi=3.5, n=600):
    """Today's BTC price at each overall-score level (all inputs move with price). Grid spans 0.3x to `hi` x price."""
    p = ind["price"]
    last = p.index[-1]
    hist = {"mayer": ind["mayer"].dropna().iloc[:-1].values,
            "roi": np.log(ind["roi1y"]).replace([np.inf, -np.inf], np.nan).dropna().iloc[:-1].values}
    xq = np.log10((last - G0).days)
    qlines = np.array([ind["qfits"][q][0] + ind["qfits"][q][1] * xq for q in QS_FINE])
    sma = float(ind["sma200d"].iloc[-1])
    p365 = at(p, last - pd.Timedelta(days=365))
    grid = np.exp(np.linspace(np.log(p.iloc[-1] * 0.3), np.log(p.iloc[-1] * hi), n))
    pct = lambda h, v: (h <= v).mean()  # noqa: E731
    price_s = np.array([np.mean([(np.log10(g) >= qlines).mean(), pct(hist["mayer"], g / sma),
                                 pct(hist["roi"], np.log(g / p365))]) for g in grid])
    score = price_s
    if "mvrv" in ind and "puell" in ind:
        real = float(ind["realised"].iloc[-1])
        sup = float(ind["supply"].iloc[-1])
        sd = float(ind["mcap_sd"].dropna().iloc[-1])
        iss_btc = float(ind["iss"].iloc[-1] / at(btc["PriceUSD"], ind["iss"].index[-1]))
        iss_avg = float(ind["iss"].rolling(365).mean().iloc[-1])
        hm, hz, hpu = (ind["mvrv"].iloc[:-1].values, ind["mvrv_z"].iloc[:-1].values,
                       ind["puell"].iloc[:-1].values)
        chain_s = np.array([np.mean([pct(hm, g / real), pct(hz, (g - real) * sup / sd),
                                     pct(hpu, iss_btc * g / iss_avg)]) for g in grid])
        score = (price_s + chain_s) / 2
    rows = []
    for lvl in levels:
        hit = np.where(score >= lvl - 1e-9)[0]
        if len(hit) and hit[0] > 0:
            rows.append((lvl, float(grid[hit[0]])))
    return rows


def signals(ind, bg, fng):
    """Each reading now versus its values at the last three cycle lows and tops."""
    defs = [("Overall score", ind.get("score"), "{:.2f}", True),
            ("Price score", ind.get("price_score"), "{:.2f}", True),
            ("On-chain score", ind.get("chain_score"), "{:.2f}", True),
            ("MVRV", ind.get("mvrv"), "{:.2f}", True),
            ("MVRV Z-score", ind.get("mvrv_z"), "{:.2f}", True),
            ("Mayer multiple", ind["mayer"], "{:.2f}", True),
            ("1-year ROI", ind["roi1y"], "{:.2f}x", True),
            ("Vs power-law fair value", ind["vs_fair"], "{:+.0%}", True),
            ("Vs 200-week average", ind["vs_200w"], "{:+.0%}", True),
            ("Drawdown from high", ind["drawdown"], "{:.0%}", True),
            ("Short-term bubble (price / 20W)", ind["ext20w"], "{:.2f}x", True),
            ("Power-law quantile", ind["qpos"], "{:.2f}", True),
            ("Puell multiple", ind.get("puell"), "{:.2f}", True),
            ("Market cap / thermocap", ind.get("mctc"), "{:.1f}", True),
            ("Realised cap / thermocap", ind.get("rctc"), "{:.1f}", True)]
    if bg is not None:
        if "nupl" in bg:
            defs.append(("NUPL", bg["nupl"], "{:.2f}", True))
        if "supply_profit_pct" in bg:
            defs.append(("Supply in profit", bg["supply_profit_pct"], "{:.0f}%", True))
        if "stable_dom" in bg:
            defs.append(("Stablecoin dominance", bg["stable_dom"], "{:.1f}%", False))
        if "sth_sopr" in bg:
            defs.append(("Short-term holder SOPR (30-day)", bg["sth_sopr"].rolling(30, min_periods=20).mean(), "{:.3f}", True))

    if "funding" in ind:
        defs.append(("Funding rate per 8h (30-day)", ind["funding"].rolling(30, min_periods=20).mean(), "{:.3%}", True))
    if "ssr" in ind:
        defs.append(("Stablecoin supply ratio", ind["ssr"], "{:.1f}", True))
    if fng is not None:
        defs.append(("Fear & Greed (30-day avg)", fng["value"].astype(float).rolling(30).mean(), "{:.0f}", True))
    rows = []
    for name, s, fmt, up in defs:
        if s is None or s.dropna().empty:
            continue
        s = s.dropna()
        now = float(s.iloc[-1])
        lows = [at(s, d) for d in REF_LOWS if pd.Timestamp(d) >= s.index[0]]
        tops = [at(s, d) for d in REF_TOPS if pd.Timestamp(d) >= s.index[0]]
        lows, tops = [v for v in lows if not np.isnan(v)], [v for v in tops if not np.isnan(v)]
        zone = "mid"
        if lows and ((up and now <= max(lows)) or (not up and now >= min(lows))):
            zone = "low"
        elif tops and ((up and now >= min(tops)) or (not up and now <= max(tops))):
            zone = "top"
        rng = lambda v: (fmt.format(min(v)) + ("<br>to " + fmt.format(max(v)) if len(v) > 1 else "")) if v else "n/a"  # noqa: E731
        rows.append(dict(name=name, now=fmt.format(now), lows=rng(lows), tops=rng(tops), zone=zone,
                         n_low=len(lows), asof=s.index[-1]))
    return rows


def overlays(p, anchors, ends, label_fmt="%b %Y", max_days=None):
    """ROI paths (price / price on the anchor day) against days since each anchor."""
    out = []
    for i, a in enumerate(anchors):
        a = pd.Timestamp(a)
        e = pd.Timestamp(ends[i]) if i < len(ends) and ends[i] else p.index[-1]
        seg = p[a:e]
        if max_days:
            seg = seg[:a + pd.Timedelta(days=max_days)]
        if seg.empty:
            continue
        out.append((a.strftime(label_fmt), (seg.index - a).days.values, (seg / at(p, a)).values, a))
    return out


def bmsb_break(ind, after):
    """First weekly close below both the 20W SMA and the 21W EMA after a date."""
    wk = ind["weekly"].dropna()
    w = wk[pd.Timestamp(after):]
    br = w[(w["close"] < w["sma20w"]) & (w["close"] < w["ema21w"])]
    return br.index[0] if len(br) else None


BUY_W0, BUY_W1 = 850, 1060          # re-entry window: days after the halving before the top
# Sell day = average day of the last three tops after their halving (525, 546, 534 -> 535).
SELL_DAY = int(round(np.mean([(pd.Timestamp(pk) - pd.Timestamp(h)).days for h, pk in zip(HALVINGS[1:], PEAKS[2:])])))
SELL_W0, SELL_W1, BREAK_FROM = 365, SELL_DAY, 450  # sell window opens at day 365; trend-break exit counts from 450
NET_ARM, NET_DROP = 2.2, 0.20  # v3.1 near-miss net: armed at 2.2x the 20W average, sells the rest on a 20% drop


def _when(cond, start, end, latest, last):
    """First day `cond` holds in [start, end]; else the latest date once it has passed."""
    c = cond[start:min(end, last)] if start <= last else cond.iloc[0:0]
    c = c[c]
    if len(c) and c.index[0] < latest:
        return True, c.index[0], "trigger"
    if latest <= last:
        return True, latest, "date"
    return False, latest, ""


def near_miss_net(ind, halving):
    """v3.1 near-miss net (06 Dec 2026): inside the sell window, once price reaches NET_ARM x its 20-week average,
    everything left sells on the first daily close NET_DROP below the highest close since. Covers a blow-off that
    tops just short of the 2.5x/3.1x steps. Returns the state for this halving's window."""
    p, ext, last = ind["price"], ind["ext20w"], ind["last"]
    h = pd.Timestamp(halving)
    w0, w1 = h + pd.Timedelta(days=SELL_W0), h + pd.Timedelta(days=SELL_DAY)
    e = ext[w0:min(w1, last)]
    hit = e[e >= NET_ARM]
    out = dict(armed=False, armed_on=None, high=None, stop=None, fire=None)
    if hit.empty:
        return out
    a = hit.index[0]
    px = p[a:min(w1, last)]
    hi = px.cummax()
    fired = px[px <= (1 - NET_DROP) * hi]
    out.update(armed=True, armed_on=a, high=float(hi.iloc[-1]), stop=float((1 - NET_DROP) * hi.iloc[-1]),
               fire=fired.index[0] if len(fired) else None)
    return out


def exit_steps(ind, halving):
    """Sell plan v3.1 (06 Dec 2026): 50% when price reaches 2.5x its 20-week average, 50% at 3.1x (blow-off steps,
    from day 365). Whatever has not sold by day SELL_DAY sells that day. A weekly close below the 20W SMA and
    21W EMA after day 450 sells everything left (early-top safety net). Near-miss net: after a 2.2x reading in the
    window, a close 20% below the highest close since sells everything left."""
    p, ext, last = ind["price"], ind["ext20w"], ind["last"]
    h = pd.Timestamp(halving)
    day = lambda k: h + pd.Timedelta(days=k)  # noqa: E731
    avg20 = float((p / ext).dropna().iloc[-1])
    wk = ind["weekly"].dropna()
    brk = ((wk["close"] < wk["sma20w"]) & (wk["close"] < wk["ema21w"])).reindex(p.index, fill_value=False)
    brk = brk & (brk.index >= day(BREAK_FROM))
    sd = day(SELL_DAY)
    nm = near_miss_net(ind, h)
    net = pd.Series(False, index=p.index)
    if nm["fire"] is not None:
        net.loc[nm["fire"]:] = True
    out = []
    for i, thr in enumerate((BUBBLE_1, BUBBLE_2), start=1):
        blow = (ext >= thr).reindex(p.index, fill_value=False)
        fired, when, why = _when(blow | brk | net, day(SELL_W0), sd, sd, last)
        via = ""
        if fired and why == "trigger":
            via = (f"{thr}x blow-off level" if bool(blow.get(when, False)) else
                   "20% drop after a 2.2x reading" if bool(net.get(when, False)) else "weekly trend break")
        out.append(dict(id=f"sell3-{h.year}-{i}", side="sell", step=i, share=50, opens=day(SELL_W0), latest=sd,
                        trigger=(f"Price reaches {thr}x its 20-week average (or, for whatever is left: a close "
                                 f"{NET_DROP:.0%} below the high after a {NET_ARM}x reading, or a weekly trend break "
                                 f"after day {BREAK_FROM})"),
                        level=thr * avg20, fired=fired, when=when, why=why, via=via))
    for st in out:
        st["price"] = at(p, st["when"]) if st["fired"] else None
    return out


def sell_reality(ind):
    """Option 1 findings, computed live: how the sell rule did on time vs with the top up to 60 days early or late,
    the peak 20-week multiples per cycle, and the two sell-date clocks for the next top (halving vs cycle low)."""
    p, ext = ind["price"], ind["ext20w"]
    on, allv = [], []
    for h, pk in zip(HALVINGS, PEAKS[1:]):
        for sh in (-60, -30, 0, 30, 60):
            st = exit_steps(ind, pd.Timestamp(h) + pd.Timedelta(days=sh))
            if not all(x["fired"] for x in st):
                continue
            v = sum(x["share"] * x["price"] for x in st) / 100 / at(p, pk)
            allv.append(v)
            if sh == 0:
                on.append(v)
    mult = [float(ext[pd.Timestamp(h) + pd.Timedelta(days=365):pd.Timestamp(h) + pd.Timedelta(days=600)].max())
            for h in HALVINGS]
    lp = [(pd.Timestamp(pk) - pd.Timestamp(lo)).days for lo, pk in zip(BOTTOMS[1:], PEAKS[2:])]
    low_days = int(round(np.mean(lp)))
    lo_d = ind["cycle_low"][0]
    return dict(on=np.mean(on) if on else np.nan, stress=np.mean(allv) if allv else np.nan,
                worst=min(allv) if allv else np.nan, mult=mult, low_days=low_days, lp=lp,
                low_clock=lo_d + pd.Timedelta(days=low_days), low_date=lo_d,
                halving_clock=ind["next_halving"] + pd.Timedelta(days=SELL_DAY))


def buy_steps(ind, halving, lad):
    """Re-entry plan, window halving+850 to +1060 days: 25% each when the overall score falls to 0.15,
    when price falls below realised price, when the score falls to 0.08, and on the first weekly close back
    above the support band after step 3. Any step not filled by halving+1060 is bought on that date."""
    p, sc, last = ind["price"], ind["score"], ind["last"]
    h = pd.Timestamp(halving)
    day = lambda k: h + pd.Timedelta(days=k)  # noqa: E731
    w0, w1 = day(BUY_W0), day(BUY_W1)
    bshare = 12.5 if h >= V2_FROM else 25  # plan v2: half the money in four signal buys, half as weekly buys
    ladp = dict(lad)
    mv = ind.get("mvrv", pd.Series(dtype=float))
    defs = [(1, sc <= 0.15, BUY_W1, "Overall score falls to 0.15", ladp.get(0.15)),
            (2, mv < 1.0, BUY_W1, "Price falls below realised price", float(ind["realised"].iloc[-1]) if "realised" in ind else None),
            (3, sc <= 0.08, BUY_W1, "Overall score falls to 0.08", ladp.get(0.08))]
    out = []
    for i, cond, tday, text, lvl in defs:
        fired, when, why = _when(cond, w0, w1, day(tday), last)
        out.append(dict(id=f"buy-{h.year}-{i}", side="buy", step=i, share=bshare, opens=w0, latest=day(tday),
                        trigger=text, level=lvl, fired=fired, when=when, why=why))
    wk = ind["weekly"].dropna()
    above = (wk["close"] > wk["sma20w"]) & (wk["close"] > wk["ema21w"])
    s3 = out[2]
    start4 = s3["when"] if s3["fired"] else w1 + pd.Timedelta(days=1)
    fired, when, why = _when(above, start4, w1, w1, last)
    out.append(dict(id=f"buy-{h.year}-4", side="buy", step=4, share=bshare, opens=w0, latest=w1,
                    trigger="Weekly close back above the support band (after step 3)",
                    level=float(wk[["sma20w", "ema21w"]].iloc[-1].max()), fired=fired, when=when, why=why))
    for st in out:
        st["price"] = at(p, st["when"]) if st["fired"] else None
    return out


def plan_backtest(ind):
    """Average sale price vs the peak close, and average buy price vs the following low."""
    p, res = ind["price"], []
    for h, pk in zip(HALVINGS, PEAKS[1:]):
        st = exit_steps(ind, h)
        if all(x["fired"] for x in st):
            res.append(("sell", pd.Timestamp(pk).year, sum(x["share"] * x["price"] for x in st) / 100 / at(p, pk)))
    for h, lo in zip(HALVINGS, BOTTOMS[1:]):
        st = buy_steps(ind, h, [])
        if all(x["fired"] for x in st):
            res.append(("buy", pd.Timestamp(lo).year, sum(x["share"] * x["price"] for x in st) / 100 / at(p, lo)))
    return res


def cycle_windows(ind):
    """Timing of past turns (mature cycles for tops; 2013 was earlier, at day 371) and the windows they imply."""
    d = lambda a, b: (pd.Timestamp(b) - pd.Timestamp(a)).days  # noqa: E731
    top_d = [d(h, pk) for h, pk in zip(HALVINGS[1:], PEAKS[2:])]
    lag = [d(pk, lo) for pk, lo in zip(PEAKS[1:], BOTTOMS[1:])]
    low_d = [d(h, lo) for h, lo in zip(HALVINGS, BOTTOMS[1:])]
    nh = ind["next_halving"]
    t0, t1 = nh + pd.Timedelta(days=min(top_d)), nh + pd.Timedelta(days=max(top_d))
    l0, l1 = t0 + pd.Timedelta(days=min(lag)), t1 + pd.Timedelta(days=max(lag))
    ext = ind["ext20w"]
    ext_max = [float(ext[pd.Timestamp(h) + pd.Timedelta(days=SELL_W0):pd.Timestamp(h) + pd.Timedelta(days=SELL_W1)].max())
               for h in HALVINGS]
    return dict(top_d=top_d, lag=lag, low_d=low_d, top=(t0, t1), low=(l0, l1), ext_max=ext_max)


def plan_table(steps):
    rows = ""
    for st in steps:
        verb = "Sell" if st["side"] == "sell" else "Buy"
        lvl = ""
        if st.get("level") and not st["fired"]:
            later = st["opens"] > pd.Timestamp.today().normalize()
            lvl = (f'<br><span class="dim">Level today ≈ {usd(st["level"])}; it moves '
                   + (f'daily and only counts from {st["opens"]:%b %Y}</span>' if later else "daily</span>"))
        if st["fired"]:
            how = "trigger hit" if st["why"] == "trigger" else "date reached"
            stat = (f'<span class="chip {"top" if st["side"] == "sell" else "low"}">✓ {verb.upper()} TRIGGERED</span><br>'
                    f'<span class="dim">{st["when"]:%d %b %Y}, {how}<br>at {usd(st["price"])}</span>')
        elif st["opens"] > pd.Timestamp.today().normalize():
            stat = f'<span class="chip mid">○ Opens {st["opens"]:%b %Y}</span>'
        else:
            stat = '<span class="chip mid">● Watching</span>'
        rows += (f'<tr><td><b>{verb} {st["share"]}%</b> · step {st["step"]}<br>{st["trigger"]}{lvl}'
                 f'<br><span class="dim">Latest date: {st["latest"]:%d %b %Y}</span></td><td>{stat}</td></tr>')
    return ('<div class="tablewrap"><table class="plan"><thead><tr><th>Step and trigger</th><th>Status</th></tr></thead>'
            f"<tbody>{rows}</tbody></table></div>")


def plan_fig(ind, cur_buy, nxt_sell, nxt_buy):
    """Timeline: price, the 20-week average and its 2.5x/3.1x sell levels, and the dated windows."""
    p = ind["price"]
    avg20 = (p / ind["ext20w"]).dropna()
    start = pd.Timestamp(HALVINGS[-1]) - pd.Timedelta(days=120)
    end = nxt_buy[-1]["latest"] + pd.Timedelta(days=330)
    fig = go.Figure()
    for x0, x1, col, lab in ((cur_buy[0]["opens"], cur_buy[-1]["latest"], "rgba(10,172,35,0.16)", "BUY"),
                             (nxt_sell[0]["opens"], nxt_sell[-1]["latest"], "rgba(235,98,99,0.18)", "SELL"),
                             (nxt_buy[0]["opens"], nxt_buy[-1]["latest"], "rgba(10,172,35,0.16)", "BUY")):
        fig.add_vrect(x0=x0, x1=x1, fillcolor=col, line_width=0, layer="below",
                      annotation_text=(f"<b>{lab}</b><br>{x0:%b}–{x1:%b}<br>{x1:%Y}" if x0.year == x1.year
                                       else f"<b>{lab}</b><br>{x0:%b %Y}–<br>{x1:%b %Y}"), annotation_position="top left",
                      annotation_font=dict(size=10, color="#7fe08f" if lab == "BUY" else "#ff9b9b"))
    cw = cycle_windows(ind)
    for (x0, x1), col in ((cw["top"], "rgba(235,98,99,0.38)"), (cw["low"], "rgba(10,172,35,0.34)")):
        fig.add_vrect(x0=x0, x1=x1, fillcolor=col, line_width=0, layer="below")
    a = avg20[start:]
    fig.add_trace(line(a.index, a * BUBBLE_2, f"Sell 50% at {BUBBLE_2}x 20W avg", RED, 1.1, "dot"))
    fig.add_trace(line(a.index, a * BUBBLE_1, f"Sell 50% at {BUBBLE_1}x 20W avg", RED, 1.1, "dash"))
    fig.add_trace(line(a.index, a, "20-week average", NEUTRAL, 1.2))
    pp = p[start:]
    fig.add_trace(line(pp.index, pp, "Price", BLUE, 2))
    for st in cur_buy + nxt_sell + nxt_buy:  # triangles where steps have fired
        col = RED if st["side"] == "sell" else GREEN
        lab = f'{"Sell" if st["side"] == "sell" else "Buy"} step {st["step"]}'
        if st["fired"]:
            fig.add_trace(go.Scatter(x=[st["when"]], y=[st["price"]], mode="markers",
                                     marker=dict(size=11, color=col, symbol="triangle-down" if st["side"] == "sell" else "triangle-up",
                                                 line=dict(color=SURF, width=2)),
                                     name=f"{lab} done", showlegend=False,
                                     hovertemplate=f"{lab} {st['when']:%d %b %Y}: " + "%{y:$,.0f}<extra></extra>"))
    fig.add_vline(x=ind["next_halving"], line=dict(color=YELLOW, width=1, dash="dash"))
    fig.add_annotation(x=ind["next_halving"], y=0.02, yref="paper", text="halving", showarrow=False,
                       xanchor="left", font=dict(size=10, color=YELLOW))
    style(fig, height=440, log=True, ytitle="USD", dates=False)
    fig.update_layout(legend=dict(y=-0.12, yanchor="top"), margin=dict(b=70, t=20))
    fig.update_xaxes(range=[start, end])
    ymax = max(float(pp.max()) * 3.5, 300000)
    fig.update_yaxes(range=[np.log10(max(float(pp.min()) * 0.6, 10000)), np.log10(ymax)])
    return fig


def replay_fig(ind):
    """The same rules replayed on past cycles: price as a multiple of each cycle's peak, by days since the halving."""
    p = ind["price"]
    fig = go.Figure()
    fig.add_vrect(x0=SELL_W0, x1=SELL_W1, fillcolor="rgba(235,98,99,0.13)", line_width=0, layer="below",
                  annotation_text="SELL window", annotation_position="top left", annotation_font=dict(size=10, color=RED))
    fig.add_vrect(x0=BUY_W0, x1=BUY_W1, fillcolor="rgba(10,172,35,0.12)", line_width=0, layer="below",
                  annotation_text="BUY window", annotation_position="top left", annotation_font=dict(size=10, color=GREEN))
    for h, pk in zip(HALVINGS[1:], PEAKS[2:]):
        h_ = pd.Timestamp(h)
        seg = p[h_:h_ + pd.Timedelta(days=1120)]
        peak = at(p, pk)
        col = CYCLE_COLOURS.get(cycle_key(h, "halving"), NEUTRAL)
        fig.add_trace(go.Scatter(x=(seg.index - h_).days, y=seg / peak, mode="lines", name=f"{h_.year} halving",
                                 line=dict(color=col, width=1.6), hovertemplate=f"{h_.year}: " + "%{y:.2f}x peak<extra></extra>"))
        for st in exit_steps(ind, h) + buy_steps(ind, h, []):
            if st["fired"]:
                fig.add_trace(go.Scatter(x=[(st["when"] - h_).days], y=[st["price"] / peak], mode="markers", showlegend=False,
                                         marker=dict(size=10, color=RED if st["side"] == "sell" else GREEN,
                                                     symbol="triangle-down" if st["side"] == "sell" else "triangle-up",
                                                     line=dict(color=SURF, width=1.5)),
                                         hovertemplate=f"{h_.year} {st['side']} {st['step']}: " + "%{y:.2f}x peak<extra></extra>"))
    style(fig, height=380, log=True, ytitle="x cycle peak", dates=False)
    fig.update_xaxes(title_text="Days after halving", title_font=dict(color=TEXT2, size=11))
    hline(fig, 1)
    return fig


def tops_table(ind, fng, btc):
    p = ind["price"]
    f30 = fng["value"].astype(float).rolling(30).mean() if fng is not None else None
    cols, rows = [], {}
    names = ["Peak close", "Days from halving", "Days from low", "x prior peak", "x cycle low",
             "MVRV", "MVRV Z", "Mayer", "Price / 20W", "Puell", "Quantile", "Score", "Top score, prior year",
             "F&G 30-day", "Days to band break", "Drop by then"]
    for n in names:
        rows[n] = []
    for i, pk in enumerate(PEAKS[1:], start=1):
        t = pd.Timestamp(pk)
        cols.append(str(t.year))
        h = max(pd.Timestamp(x) for x in HALVINGS if pd.Timestamp(x) < t)
        lo = max(pd.Timestamp(x) for x in BOTTOMS if pd.Timestamp(x) < t)
        br = bmsb_break(ind, t)
        g = lambda k, f="{:.2f}": (f.format(at(ind[k], t)) if k in ind and not np.isnan(at(ind[k], t)) else "n/a")  # noqa: E731
        rows["Peak close"].append(usd(at(p, t)))
        rows["Days from halving"].append(str((t - h).days))
        rows["Days from low"].append(str((t - lo).days))
        rows["x prior peak"].append(f"{at(p, t) / at(p, PEAKS[i - 1]):.2f}x")
        rows["x cycle low"].append(f"{at(p, t) / at(p, lo):.1f}x")
        rows["MVRV"].append(g("mvrv"))
        rows["MVRV Z"].append(g("mvrv_z"))
        rows["Mayer"].append(g("mayer"))
        rows["Price / 20W"].append(g("ext20w"))
        rows["Puell"].append(g("puell"))
        rows["Quantile"].append(g("qpos"))
        rows["Score"].append(g("score"))
        yr = ind["score"][t - pd.Timedelta(days=365):t]
        rows["Top score, prior year"].append(f"{yr.max():.2f}<br>{yr.idxmax():%b %y}" if len(yr) else "n/a")
        fv = at(f30, t) if f30 is not None and t >= f30.dropna().index[0] else np.nan
        rows["F&G 30-day"].append("n/a" if np.isnan(fv) else f"{fv:.0f}")
        rows["Days to band break"].append(str((br - t).days) if br is not None else "n/a")
        rows["Drop by then"].append(f"{at(p, br) / at(p, t) - 1:+.0%}" if br is not None else "n/a")
    head = "".join(f"<th>{c}</th>" for c in cols)
    body = "".join(f"<tr><td>{n}</td>" + "".join(f'<td class="num">{v}</td>' for v in rows[n]) + "</tr>" for n in names)
    return f'<div class="tablewrap"><table class="tight"><thead><tr><th></th>{head}</tr></thead><tbody>{body}</tbody></table></div>'


# ---------- chart helpers ----------
def style(fig, height=360, log=False, ytitle=None, dates=True, yfmt=None):
    fig.update_layout(
        paper_bgcolor=SURF, plot_bgcolor=SURF, height=height,
        font=dict(color=TEXT, size=12, family="system-ui,-apple-system,Segoe UI,Roboto,sans-serif"),
        margin=dict(l=52, r=10, t=30, b=34), hovermode="x unified",
        hoverlabel=dict(bgcolor="#262626", bordercolor="#444", font=dict(color=TEXT)),
        legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom", bgcolor="rgba(0,0,0,0)",
                    font=dict(size=11, color=TEXT2)),
    )
    fig.update_xaxes(gridcolor=GRID, linecolor=GRID, zeroline=False, tickfont=dict(color=TEXT2))
    fig.update_yaxes(gridcolor=GRID, linecolor=GRID, zeroline=False, tickfont=dict(color=TEXT2),
                     title_font=dict(color=TEXT2, size=11))
    if log:
        ys = np.concatenate([np.asarray(t.y, dtype=float) for t in fig.data if getattr(t, "y", None) is not None]
                            or [np.array([1.0])])
        fig.update_yaxes(type="log", **log_ticks(ys))
    if ytitle:
        fig.update_yaxes(title_text=ytitle)
    if yfmt:
        fig.update_yaxes(tickformat=yfmt)
    if dates:  # legend under the chart so it never collides with the 1Y/4Y/All buttons
        fig.update_layout(legend=dict(y=-0.1, yanchor="top"), margin=dict(b=56))
        fig.update_layout(xaxis=dict(rangeselector=dict(
            buttons=[dict(count=1, label="1Y", step="year", stepmode="backward"),
                     dict(count=4, label="4Y", step="year", stepmode="backward"),
                     dict(step="all", label="All")],
            bgcolor="#2a2a2a", activecolor="#4a4a4a", font=dict(color=TEXT, size=11),
            x=1, xanchor="right", y=1.02, yanchor="bottom")))
    return fig


def line(x, y, name, color, width=2, dash=None, hover="%{y:,.0f}", **kw):
    return go.Scatter(x=x, y=y, name=name, mode="lines", line=dict(color=color, width=width, dash=dash),
                      hovertemplate=f"{name}: {hover}<extra></extra>", **kw)


def thin(s, keep_days=1100):
    """Daily points for recent history, weekly before that (smaller page on mobile)."""
    if not isinstance(s.index, pd.DatetimeIndex) or len(s) < keep_days:
        return s
    cut = s.index[-1] - pd.Timedelta(days=keep_days)
    return pd.concat([s[:cut].iloc[::7], s[cut:]])


def hline(fig, y, text=None, row=None, pos="top left"):
    kw = dict(row=row, col=1) if row else {}
    if text:
        kw.update(annotation_text=text, annotation_font=dict(color=TEXT2, size=10),
                  annotation_position=pos)
    fig.add_hline(y=y, line=dict(color=NEUTRAL, width=1, dash="dot"), **kw)
    # On a log axis Plotly reads a label's height as a power of ten (the line itself is fine). Without this, a label meant
    # for 2.5x sat at 316x and squashed the chart (found 25 Dec 2026).
    if text and fig.layout["yaxis" + (str(row) if row and row > 1 else "")].type == "log":
        fig.layout.annotations[-1].y = float(np.log10(y))


def two_rows(heights=(0.62, 0.38)):
    return make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=list(heights))


def cycle_overlay_fig(paths, ytitle, kind, suffix="", log=True, ref=1.0, height=360, xmax=None):
    fig = go.Figure()
    n = len(paths)
    for i, (lab, d, r, a) in enumerate(paths):
        cur = i == n - 1
        name = f"{lab} {suffix}".strip() + (" (now)" if cur else "")
        fig.add_trace(go.Scatter(x=d, y=r, name=name, mode="lines",
                                 line=dict(color=CYCLE_COLOURS.get(cycle_key(a, kind), NEUTRAL), width=3.2 if cur else 1.5),
                                 hovertemplate=f"{name}: " + "%{y:.3f}<extra></extra>"))
    style(fig, height=height, log=log, ytitle=ytitle, dates=False)
    fig.update_xaxes(title_text="Days", title_font=dict(color=TEXT2, size=11))
    if xmax:
        fig.update_xaxes(range=[0, xmax])
    if ref is not None:
        hline(fig, ref)
    return fig


def gauges(ind):
    fig = go.Figure()
    steps = [dict(range=[0, LOW_ZONE], color="rgba(10,172,35,0.38)"),
             dict(range=[LOW_ZONE, TOP_ZONE], color="rgba(138,138,138,0.22)"),
             dict(range=[TOP_ZONE, 1], color="rgba(235,98,99,0.38)")]
    items = [("Overall", ind["score"], dict(x=[0.15, 0.85], y=[0.47, 1]), 34),
             ("Price", ind["price_score"], dict(x=[0, 0.46], y=[0, 0.36]), 22)]
    if "chain_score" in ind:
        items.append(("On-chain", ind["chain_score"], dict(x=[0.54, 1], y=[0, 0.36]), 22))
    for name, s, dom, size in items:
        big = name == "Overall"
        fig.add_trace(go.Indicator(
            mode="gauge+number", value=float(s.iloc[-1]), domain=dom,
            number=dict(valueformat=".2f", font=dict(size=size, color=TEXT)),
            title=dict(text=name, font=dict(size=13, color=TEXT2)),
            gauge=dict(axis=dict(range=[0, 1], tickvals=[0, LOW_ZONE, TOP_ZONE, 1], tickcolor=TEXT2,
                                 showticklabels=big, tickfont=dict(size=10, color=TEXT2)),
                       bar=dict(color=TEXT, thickness=0.28), bgcolor=SURF, borderwidth=0, steps=steps)))
    fig.update_layout(paper_bgcolor=SURF, height=340, margin=dict(l=20, r=20, t=20, b=10))
    return fig


def exchange_data(btc):
    """Coin Metrics exchange balance and flows, very large flow days, wallet-labelling jumps and the activity score.
    Everything is point in time: each day is judged only against the days before it."""
    cols = ["SplyExNtv", "FlowInExNtv", "FlowOutExNtv"]
    if not set(cols) <= set(btc.columns):
        return None
    e = btc[cols][EX_START:].dropna()
    if len(e) < 2 * EX_WINDOW:
        return None
    rep, fin, fout = e["SplyExNtv"], e["FlowInExNtv"], e["FlowOutExNtv"]
    net_out = fout - fin  # positive = more coins left exchanges than arrived
    gap = rep.diff() - (fin - fout)
    jumps = gap[gap.abs() > EX_JUMP_BTC]
    # Balance built from the flows (08 Dec 2026): Coin Metrics' reported balance matched its flows to the coin from 2016
    # to 2025, but in 2026 it rose about 460k BTC more than the flows explain (newly labelled wallets, no backfill).
    # The flow-built balance keeps the 2016-2025 history and leaves those labelling steps out.
    bal = rep.iloc[0] - net_out.iloc[1:].cumsum().reindex(rep.index).fillna(0)
    rel = net_out.abs() / bal.shift(1)  # flow size relative to the balance, so 2016 and 2026 compare
    big = rel > rel.rolling(EX_WINDOW, min_periods=365).quantile(EX_BIG_Q).shift(1)
    parts = {"Inflow": fin, "Outflow": fout, "Net flow size": net_out.abs()}
    ranks = {k: v.rolling(EX_WINDOW, min_periods=365).rank(pct=True) for k, v in parts.items()}
    joint = pd.concat(ranks, axis=1).mean(axis=1, skipna=False)
    pct = joint.rolling(EX_WINDOW, min_periods=365).rank(pct=True)
    score = ((pct - EX_FLOOR) / (1 - EX_FLOOR)).clip(0, 1).dropna()
    return dict(bal=bal, rep=rep, fin=fin, fout=fout, net_out=net_out, jumps=jumps, big=big.fillna(False), score=score,
                ranks={k: v.dropna() for k, v in ranks.items()})


def exchange_balance_fig(x, p):
    bal, rep, net_out, big, jumps = x["bal"], x["rep"], x["net_out"], x["big"], x["jumps"]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=[0.62, 0.38],
                        specs=[[{"secondary_y": True}], [{"secondary_y": False}]])
    bt = thin(bal)
    fig.add_trace(go.Scatter(x=bt.index, y=bt / 1e6, name="BTC on exchanges, from flows", mode="lines",
                             line=dict(color=ORANGE, width=2), fill="tozeroy", fillcolor="rgba(231,102,36,0.16)",
                             hovertemplate="From flows: %{y:.3f}M BTC<extra></extra>"), row=1, col=1)
    rt = thin(rep)
    fig.add_trace(line(rt.index, rt / 1e6, "Reported by Coin Metrics (incl. newly labelled wallets)", "#cfcfcf", width=1.6,
                       dash="dash", hover="%{y:.3f}M BTC"), row=1, col=1)
    for side, mask, sym, col in (("withdrawal", big & (net_out > 0), "triangle-down", GREEN),
                                 ("deposit", big & (net_out < 0), "triangle-up", RED)):
        d = mask[mask].index
        if len(d):
            fig.add_trace(go.Scatter(x=d, y=bal[d] / 1e6, mode="markers", name=f"Very large {side} day",
                                     marker=dict(symbol=sym, size=8, color=col, line=dict(width=0)),
                                     customdata=np.abs(net_out[d]) / 1e3,
                                     hovertemplate=f"Very large {side}: " + "%{customdata:,.1f}k BTC net<extra></extra>"),
                          row=1, col=1)
    if len(jumps):
        fig.add_trace(go.Scatter(x=jumps.index, y=rep[jumps.index] / 1e6, mode="markers",
                                 name="Coin Metrics labelled new wallets", customdata=jumps / 1e3,
                                 marker=dict(symbol="diamond-open", size=9, color=TEXT, line=dict(width=1.5)),
                                 hovertemplate="New wallets labelled: %{customdata:+,.1f}k BTC with no flow<extra></extra>"),
                      row=1, col=1)
    pp = thin(p[bal.index[0]:].dropna())
    fig.add_trace(line(pp.index, pp, "BTC price (right, log)", BLUE, width=1.5), row=1, col=1, secondary_y=True)
    n30 = net_out.rolling(30, min_periods=25).sum().resample("W-SUN").last().dropna()
    fig.add_trace(go.Bar(x=n30.index, y=n30 / 1e3, name="Net withdrawals, 30 days",
                         marker=dict(color=[GREEN if v >= 0 else RED for v in n30], line=dict(width=0)),
                         hovertemplate="30 days: %{y:+,.0f}k BTC (+ = left exchanges)<extra></extra>"), row=2, col=1)
    style(fig, height=480)
    fig.update_layout(bargap=0.1)
    lo, hi = float(min(bal.min(), rep.min())) / 1e6, float(max(bal.max(), rep.max())) / 1e6
    pad = (hi - lo) * 0.08
    fig.update_yaxes(title_text="million BTC", range=[lo - pad, hi + pad], tickformat=".1f", row=1, col=1, secondary_y=False)
    fig.update_yaxes(type="log", showgrid=False, title_text="BTC price", row=1, col=1, secondary_y=True,
                     **log_ticks(pp.values))
    fig.update_yaxes(title_text="thousand BTC", row=2, col=1)
    hline(fig, 0, row=2)
    # Marker-only traces pad Plotly's automatic x range by months (1Y then showed an empty future year), so the range
    # is fixed to the data and "All" counts back whole years instead of switching autorange on.
    x0, x1 = bal.index[0], bal.index[-1] + pd.Timedelta(days=7)
    fig.update_xaxes(range=[f"{x0:%Y-%m-%d}", f"{x1:%Y-%m-%d}"])
    span = int(np.ceil((x1 - x0).days / 365.25))
    fig.layout.xaxis.rangeselector.buttons = [b_ if b_.label != "All" else dict(count=span, label="All", step="year",
                                              stepmode="backward") for b_ in fig.layout.xaxis.rangeselector.buttons]
    return fig


def exchange_score_fig(x, p):
    sc, net_out = x["score"], x["net_out"]
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=sc.index, y=sc, name="Exchange activity score",
                         marker=dict(color=[GREEN if v > 0 else RED for v in net_out.reindex(sc.index).fillna(0)],
                                     line=dict(width=0)),
                         customdata=net_out.reindex(sc.index).fillna(0) / 1e3,
                         hovertemplate="Score %{y:.2f} (net %{customdata:+,.1f}k BTC; + = left exchanges)<extra></extra>"))
    for (k, v), c in zip(x["ranks"].items(), (YELLOW, AQUA, MAGENTA)):
        vt = v.resample("W-SUN").mean().dropna()
        fig.add_trace(line(vt.index, vt, f"{k} rank (weekly)", c, width=1.2, hover="%{y:.2f}", visible="legendonly"))
    pp = thin(p[sc.index[0]:].dropna())
    fig.add_trace(line(pp.index, pp, "BTC price (right, log)", BLUE, width=1.5), secondary_y=True)
    style(fig, height=400)
    fig.update_layout(bargap=0)
    fig.update_yaxes(title_text="score", range=[0, 1.02], tickvals=[0, 0.25, 0.5, EX_UNUSUAL, 1], secondary_y=False)
    fig.update_yaxes(type="log", showgrid=False, title_text="BTC price", secondary_y=True, **log_ticks(pp.values))
    hline(fig, EX_UNUSUAL, "top 5%")
    return fig


def exchange_now(x, notes):
    bal, rep, net_out, big, sc = x["bal"], x["rep"], x["net_out"], x["big"], x["score"]
    ld = bal.index[-1]
    m30 = bal.index > ld - pd.Timedelta(days=30)
    k = lambda v: f"{v / 1e3:+,.0f}k"  # noqa: E731
    n30 = float(net_out[m30].sum())
    days = [f"{d:%d %b} ({'off' if net_out[d] > 0 else 'onto'} exchanges, {abs(net_out[d]) / 1e3:,.0f}k)"
            for d in big[m30][big[m30]].index]
    r30 = float(rep.iloc[-1] - at(rep, ld - pd.Timedelta(days=30)))
    g30 = r30 + n30  # reported change the flows do not explain: newly labelled wallets
    gy = float(rep.iloc[-1] - at(rep, pd.Timestamp(ld.year - 1, 12, 31))) + float(net_out[net_out.index.year == ld.year].sum())
    bal_txt = (f"Now ({ld:%d %b %Y}): last 30 days {abs(n30) / 1e3:,.0f}k BTC net "
               f"{'withdrawn from' if n30 > 0 else 'deposited on'} exchanges; balance from flows {bal.iloc[-1] / 1e6:.2f}M BTC. "
               f"Coin Metrics reports {rep.iloc[-1] / 1e6:.2f}M ({k(r30)} in 30 days"
               + (f", of which {k(g30)} is newly labelled wallets" if abs(g30) >= EX_JUMP_BTC else "") + ")"
               + (f"; newly labelled wallets add {k(gy)} since 1 Jan" if abs(gy) >= 10 * EX_JUMP_BTC else "") + ". "
               + (f"Very large flow days in the last 30: {', '.join(days)}." if days else "No very large flow days in the last 30."))
    s30 = sc[sc.index > sc.index[-1] - pd.Timedelta(days=30)]
    hi_d = s30.idxmax()
    sc_txt = (f"Now ({sc.index[-1]:%d %b %Y}): {sc.iloc[-1]:.2f}. Last 30 days: highest {s30.max():.2f} on {hi_d:%d %b} "
              f"({'more left' if net_out.get(hi_d, 0) > 0 else 'more arrived'}); {int((s30 >= EX_UNUSUAL).sum())} day(s) at or "
              f"above {EX_UNUSUAL}.")
    for r in notes:
        bal_txt += f" ⚠ Data check: {r['detail']} ({r['date']:%d %b %Y})."
    return bal_txt, sc_txt


# ---------- Into The Cryptoverse BTC risk (09 Dec 2026) ----------
# Ben's ITC developer API (his Pro plan). Ben confirmed on 24 Dec 2026 that ITC's admin allows personal use and a public
# page as long as it is not commercial. Context only: not used by the score, any plan step or any alert. The section, its
# tile, menu link and mentions leave the page by themselves when the feed ends with the subscription (Ben's choice, 24 Dec
# 2026); if he renews, they come back. Readings Ben captured from the ITC app on 06 Dec 2026
# (claude/itc-capture-checklist-v1.md), shown as hollow markers so the record starts before the API did.
ITC_APP_RISK = [("2026-12-06 10:15", 0.284, 44900), ("2026-12-06 16:55", 0.300, 46800)]   # UTC, risk, BTC price then
ITC_APP_LADDER = {"2026-12-06 19:14": {0.5: 79750, 0.7: 127808, 1.0: 226992}}             # exit-calculator "current"


def itc_html(ind, d, status):
    """ITC section (table, chart, status line) and an overview tile; (None, None) when the feed was never set up or has
    ended with the subscription."""
    rec = read(DATA / "itc_btc.csv") if (DATA / "itc_btc.csv").exists() else None
    if rec is None or rec.empty:
        return None, None
    rec = rec.sort_index()
    feed = itc_feed(DATA, datetime.now(timezone.utc).date(), status)
    if feed["state"] == "ended":
        return None, None
    r = rec.iloc[-1]
    risk, close, cd = float(r["risk_at_close"]), float(r["close_usd"]), pd.Timestamp(r["close_date"])
    ecb = d.get("ecb")
    eur = float(ecb["usd_per_eur"].dropna().iloc[-1]) if ecb is not None and "usd_per_eur" in ecb else None
    eu = (lambda x: f"€{x / eur:,.0f}") if eur else (lambda x: "")  # noqa: E731
    p_now = float(ind["price"].iloc[-1])
    levels = sorted(c for c in rec.columns if c.startswith("p_r"))
    rows = [(int(c[3:]) / 100, float(r[c])) for c in levels]
    tr = []
    body_rows = sorted([(lv, px, False) for lv, px in rows] + [(risk, close, True)], key=lambda x: x[1])
    for lv, px, is_now in body_rows:
        if is_now:
            tr.append(f'<tr><td class="num"><b>{lv:.2f} now</b><br><span class="dim">{cd:%d %b} close</span></td>'
                      f'<td class="num"><b>{usd(px)}</b></td><td class="num"><b>{eu(px)}</b></td><td class="num"></td></tr>')
        else:
            tr.append(f'<tr><td class="num">{lv:.1f}</td><td class="num">{usd(px)}</td><td class="num">{eu(px)}</td>'
                      f'<td class="num">{px / p_now - 1:+.0%}</td></tr>')
    table = ('<div class="tablewrap"><table class="narrow"><thead><tr><th>ITC risk</th><th>BTC (USD)</th>'
             f'<th>BTC (EUR)</th><th>vs price now</th></tr></thead><tbody>{"".join(tr)}</tbody></table></div>')
    end = pd.Timestamp(ITC["end"])
    if feed["state"] == "live":
        if len(rec) > 1:
            r0 = rec.iloc[0]
            chg = (f"Since the first API reading ({rec.index[0]:%d %b}): risk {r0['risk_at_close']:.2f} → {risk:.2f}; "
                   f"price at risk 1.0 {usd(r0['p_r100'])} → {usd(r['p_r100'])} ({r['p_r100'] / r0['p_r100'] - 1:+.1%}).")
        else:
            app1 = ITC_APP_LADDER["2026-12-06 19:14"][1.0]
            chg = (f"Same model as the ITC app: on 06 Dec the app put risk 1.0 at {usd(app1)}; the API now says "
                   f"{usd(r['p_r100'])} ({r['p_r100'] / app1 - 1:+.1%}, the ladder moves a little every day).")
        now_txt = (f"ITC risk <b>{risk:.2f}</b> at the {cd:%d %b %Y} close ({usd(close)}{', ' + eu(close) if eur else ''}). "
                   f"Ladder fetched {r['fetched_utc']} UTC. {chg}"
                   + (f" Feed expected to end on {end:%d %b %Y} with the ITC subscription." if cd < end else ""))
        late = itc_overrun(datetime.now(timezone.utc).date())
        if late:
            now_txt += (f" ⚠ The key still works {late} days after the expected end, so the ITC plan may have renewed: "
                        "check its billing.")
        tile = ("ITC risk (Cowen)", f"{risk:.2f}", f"at {cd:%d %b} close")
    else:
        now_txt = (f"⚠ ITC feed problem: {feed['detail']}. Showing the last reading: risk {risk:.2f} at the "
                   f"{cd:%d %b %Y} close.")
        tile = ("ITC risk (Cowen)", f"{risk:.2f}", f"at {cd:%d %b} close (feed problem)")
    # Chart: top = risk record vs this dashboard's score; bottom = the ladder over time vs the BTC close.
    fig = two_rows((0.5, 0.5))
    x0 = pd.Timestamp("2026-12-04")
    x1 = max(end + pd.Timedelta(days=4), rec.index[-1] + pd.Timedelta(days=4))
    rx = pd.to_datetime(rec["close_date"])
    fig.add_trace(go.Scatter(x=rx, y=rec["risk_at_close"], name="ITC risk at daily close", mode="lines+markers",
                             line=dict(color=YELLOW, width=2), marker=dict(size=6),
                             hovertemplate="ITC risk: %{y:.3f}<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(x=[pd.Timestamp(t) for t, _, _ in ITC_APP_RISK], y=[v for _, v, _ in ITC_APP_RISK],
                             name="ITC app (Ben's screenshots)", mode="markers",
                             marker=dict(color=YELLOW, size=8, symbol="circle-open", line=dict(width=2)),
                             customdata=[px for _, _, px in ITC_APP_RISK],
                             hovertemplate="ITC app: %{y:.3f} at $%{customdata:,.0f}<extra></extra>"), row=1, col=1)
    sc = ind["score"][x0:]
    fig.add_trace(line(sc.index, sc, "This dashboard's score (own formula)", NEUTRAL, 1.4, "dash", hover="%{y:.2f}"),
                  row=1, col=1)
    for lv, col in ((1.0, RED), (0.7, ORANGE), (0.5, AQUA), (0.3, GREEN)):
        c = f"p_r{int(lv * 100):03d}"
        fig.add_trace(go.Scatter(x=rx, y=rec[c], name=f"Price at ITC risk {lv:.1f}", mode="lines+markers",
                                 line=dict(color=col, width=1.6), marker=dict(size=5), legendgroup=f"l{lv}",
                                 hovertemplate=f"Risk {lv:.1f}: $%{{y:,.0f}}<extra></extra>"), row=2, col=1)
        app = [(pd.Timestamp(t), v[lv]) for t, v in ITC_APP_LADDER.items() if lv in v]
        if app:
            fig.add_trace(go.Scatter(x=[a for a, _ in app], y=[b for _, b in app], mode="markers", showlegend=False,
                                     legendgroup=f"l{lv}", marker=dict(color=col, size=8, symbol="circle-open",
                                                                       line=dict(width=2)),
                                     hovertemplate=f"ITC app, risk {lv:.1f}: $%{{y:,.0f}}<extra></extra>"), row=2, col=1)
    pc = ind["price"][x0:]
    fig.add_trace(line(pc.index, pc, "BTC close", BLUE, 2), row=2, col=1)
    style(fig, height=520, dates=False)
    fig.update_layout(legend=dict(y=-0.08, yanchor="top"), margin=dict(b=90))
    fig.update_xaxes(range=[x0, x1])
    fig.update_yaxes(range=[0, 1], title_text="risk 0-1", row=1, col=1)
    ys = np.concatenate([rec[[f"p_r{int(v * 100):03d}" for v in (0.3, 1.0)]].values.ravel(), pc.values])
    fig.update_yaxes(type="log", title_text="USD", row=2, col=1, **log_ticks(ys))
    if end < x1:
        fig.add_vline(x=end, line=dict(color=NEUTRAL, width=1, dash="dot"))
        fig.add_annotation(x=end, y=1, yref="y domain", text="ITC subscription ends (expected)", showarrow=False,
                           xanchor="right", font=dict(color=TEXT2, size=10))
    how = ("Benjamin Cowen's price-based BTC risk (0 to 1) from his Into The Cryptoverse (ITC) developer API, fetched "
           "with every update; this replaces the weekly ladder screenshots. ITC sends today's ladder (the BTC price "
           "at each risk level); the risk shown is the latest daily close placed on that ladder, so it can differ a "
           "little from the app, which uses the live price. The page keeps a daily record of his live readings, "
           "because ITC recalculates its history: today his chart shows the 2021 top at 0.534, but he says it read "
           "about 0.92 at the time, so past values on his chart are not what you would have seen then. Context only: "
           "no plan rule uses it. On 07 Dec 2026 his risk-based buying and selling was tested against this plan, and "
           "the plan was kept. This section leaves the page when the ITC subscription ends (expected "
           f"{end:%d %b %Y}); the dashboard's own score, the plan and the alerts carry on unchanged.")
    cap = ("Top: ITC risk at each daily close (yellow); hollow circles are Ben's readings from the ITC app on 06 Dec. "
           "Grey dashed: this dashboard's own overall score, a different formula that reads lower since 2022. Bottom: "
           "the ladder over time, the BTC price ITC puts at risk 0.3, 0.5, 0.7 and 1.0 (log scale), with the BTC close "
           "in blue; hollow circles are the ITC app's exit calculator on 06 Dec. Dotted line: expected end of the feed. "
           "Data: Into The Cryptoverse (ITC), shown with Ben's Pro plan, personal and non-commercial.")
    sec = (f'<section id="itc"><h3>Into The Cryptoverse BTC risk (Cowen)</h3><p class="how">{how}</p>'
           f'<p class="now">{now_txt}</p>{table}{html_fig(fig, "itc-fig")}<p class="how">{cap}</p></section>')
    return sec, tile


# ---------- Bitview charts (24 Dec 2026, context only: not used by the score, the plan or alerts) ----------
def balanced_price(ind, btc, bv):
    """Realised price minus transferred price. Transferred price = the USD value of all coin days destroyed so far (coin
    days destroyed x that day's price), divided by the supply and by the days since the first block. Checked on 24 Dec
    2026 against five values published by CoinGlass, Glassnode and CryptoQuant (2022 to 2026): within 0.5%."""
    usd_days = (bv["cdd"] * btc["PriceUSD"].reindex(bv.index)).fillna(0).cumsum()
    age = pd.Series((bv.index - G0).days, index=bv.index)
    transferred = usd_days / (ind["supply"].reindex(bv.index) * age)
    return (ind["realised"] - transferred).dropna()


def balanced_parts(ind, btc, bv):
    """Figure and "now" text for the balanced price section."""
    p, rp = ind["price"], ind["realised"]
    bal = balanced_price(ind, btc, bv)
    ratio = (p / bal).dropna()
    fig = two_rows()
    for s, name, color in ((rp, "Realised price", ORANGE), (bal, "Balanced price", AQUA), (p, "Price", BLUE)):
        s = s["2011-01-01":]
        fig.add_trace(line(thin(s).index, thin(s), name, color, 2 if name == "Price" else 1.6), row=1, col=1)
    r = ratio["2011-01-01":]
    fig.add_trace(line(thin(r).index, thin(r), "Price / balanced price", TEXT, 1.4, hover="%{y:.2f}x"), row=2, col=1)
    style(fig, height=440)
    fig.update_yaxes(type="log", **log_ticks(p["2011-01-01":].values), row=1, col=1)
    fig.update_yaxes(type="log", tickvals=[0.5, 1, 2, 5, 10, 20], ticktext=["0.5x", "1x", "2x", "5x", "10x", "20x"], row=2, col=1)
    hline(fig, 1, "1x = at the balanced price", row=2, pos="bottom right")
    lows = [(pd.Timestamp(x), at(ratio, x)) for x in BOTTOMS]
    since = ratio[pd.Timestamp(PEAKS[-1]):]
    m, md = float(since.min()), since.idxmin()
    reached = (f"This bear market's lowest reading is {m:.2f}x ({md:%d %b %Y}), so "
               + ("the line has not been reached." if m > 1 else "the line has been reached."))
    now = (f"Balanced price {usd(bal.iloc[-1])} on {bal.index[-1]:%d %b %Y}; the price is "
           f"{abs(ratio.iloc[-1] - 1):.0%} {'above' if ratio.iloc[-1] >= 1 else 'below'} it. At the last "
           f"{len(lows)} bear market lows the price stood at " + ", ".join(f"{x:.2f}x ({d:%Y})" for d, x in lows)
           + f" of it. {reached}")
    return fig, now


def rhodl_parts(ind, bv):
    """Figure and "now" text for the RHODL section (30-day average; daily values move about 8% a day)."""
    p, raw = ind["price"], bv["rhodl"].dropna()
    s = raw.rolling(30).mean().dropna()["2012-01-01":]
    tops, lows = [pd.Timestamp(x) for x in PEAKS], [pd.Timestamp(x) for x in BOTTOMS]
    past = []   # lowest 30-day average between two cycle tops, and how long after that cycle's price low it came
    for a, z, lo in zip(tops[1:], tops[2:], lows[1:]):
        w = s[a:z]
        past.append((lo, float(w.min()), (w.idxmin() - lo).days))
    cur = s[tops[-1]:]
    fig = two_rows()
    pp = p["2012-01-01":]
    fig.add_trace(line(thin(pp).index, thin(pp), "Price", BLUE), row=1, col=1)
    fig.add_trace(line(thin(s).index, thin(s), "RHODL ratio, 30-day average", MAGENTA, 1.8), row=2, col=1)
    style(fig, height=440)
    fig.update_yaxes(type="log", **log_ticks(pp.values), row=1, col=1)
    fig.update_yaxes(type="log", tickvals=[100, 1000, 10000, 100000], ticktext=["100", "1k", "10k", "100k"], row=2, col=1)
    top_low = max(v for _, v, _ in past)
    hline(fig, top_low, f"past cycles bottomed at {top_low:,.0f} or lower", row=2, pos="bottom right")
    lag = [n for _, _, n in past]
    now = (f"30-day average {s.iloc[-1]:,.0f} on {s.index[-1]:%d %b %Y} (that day alone: {raw.iloc[-1]:,.0f}). After the "
           f"last {len(past)} tops it bottomed at " + ", ".join(f"{v:,.0f} ({d:%Y} low)" for d, v, _ in past)
           + (f", {min(lag)} to {max(lag)} days after the price low, so it confirms a low late instead of calling it. "
              if min(lag) > 0 else ". ")
           + f"Lowest since the {tops[-1]:%Y} top: {cur.min():,.0f} ({cur.idxmin():%d %b %Y})"
           + (", still above those levels." if cur.min() > top_low else ", inside those levels."))
    return fig, now


def html_fig(fig, div_id):
    """Lazy chart (page speed, 07 Dec 2026): the figure is stored as JSON next to an empty box of the right height and
    drawn by LAZY_JS only when it scrolls near the screen, so a phone draws a few charts at load instead of 30."""
    spec = pio.to_json(fig, validate=False).replace("</", "<\\/")
    h = int(fig.layout.height or 450)
    return (f'<div id="{div_id}" class="lazy-plot" style="min-height:{h}px"></div>'
            f'<script type="application/json" id="{div_id}-spec">{spec}</script>')


# Draws each chart when it comes within ~1 screen of view. window.whenPlot(id, fn, force) runs fn(gd) once the
# chart is drawn (force=true draws it now), for scripts that work on a chart (price action, profile buttons).
LAZY_JS = """(function () {
  var CFG = { displayModeBar: false, responsive: true, scrollZoom: false };
  var state = {}, waiters = {};
  function render(el) {
    if (state[el.id] || !window.Plotly) return;
    state[el.id] = 1;
    var spec = JSON.parse(document.getElementById(el.id + "-spec").textContent);
    Plotly.newPlot(el, spec.data, spec.layout, CFG).then(function (gd) {
      state[el.id] = 2; el.style.minHeight = "";
      (waiters[el.id] || []).forEach(function (fn) { try { fn(gd); } catch (e) {} });
      waiters[el.id] = [];
    });
  }
  window.whenPlot = function (id, fn, force) {
    var el = document.getElementById(id);
    if (!el) return;
    if (state[id] === 2) { fn(el); return; }
    (waiters[id] = waiters[id] || []).push(fn);
    if (force) { if (window.Plotly) render(el); else document.addEventListener("DOMContentLoaded", function () { render(el); }); }
  };
  function start() {
    var els = Array.prototype.slice.call(document.querySelectorAll(".lazy-plot"));
    if (!("IntersectionObserver" in window)) { els.forEach(render); return; }
    var io = new IntersectionObserver(function (ents) {
      ents.forEach(function (e) { if (e.isIntersecting) { io.unobserve(e.target); render(e.target); } });
    }, { rootMargin: "900px 0px" });
    els.forEach(function (el) { io.observe(el); });
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start); else start();
})();"""


def usd(x):
    return f"${x:,.0f}"


# ---------- cycle-break monitor ----------
STATUS_CHIP = {"info": '<span class="chip mid">i Context</span>',
               "ok": '<span class="chip low">✓ Intact</span>', "watch": '<span class="chip warn">! Watch</span>',
               "break": '<span class="chip top">✕ Break</span>', "pending": '<span class="chip mid">… Pending</span>'}


def path_corr(ind, n):
    """Correlation of this cycle's log return since its halving with the average of the two cycles before."""
    p = ind["price"]

    def path(h):
        s_ = p[pd.Timestamp(h):pd.Timestamp(h) + pd.Timedelta(days=n)]
        return np.log(s_.values / s_.iloc[0])
    cur, prev = path(HALVINGS[-1]), [path(h) for h in HALVINGS[-3:-1]]
    k = min(len(cur), *[len(x) for x in prev])
    return float(np.corrcoef(cur[:k], np.mean([x[:k] for x in prev], axis=0))[0, 1])


BREAK_CORE, BREAK_VALUE = 0.25, 0.08   # cycle-break mode rule (07 Dec 2026)


def break_rule(W, start="2013-01-01"):
    """Cycle-break mode rule: 25% core held; the other 75% follows the 50-week average. Sell on a fresh weekly close
    below the 50W (after a close above), buy back on a weekly close above the 50W or when the score falls to 0.08.
    Replayed on all history from `start` (point-in-time score): BTC vs holding, trades, per 4-year period, plus the
    rule's position today and its latest event."""
    w = W.dropna(subset=["s50"])
    w = w[w.index >= pd.Timestamp(start)]
    above = w["c"] > w["s50"]
    prev = above.shift(1, fill_value=True)
    periods = [("2013", "2017"), ("2017", "2021"), ("2021", "2025"), ("2025", None)]

    def run(a, b=None):
        x = w[a:b] if b is None else w[(w.index >= pd.Timestamp(a)) & (w.index < pd.Timestamp(b))]
        btc, cash, inpos, trades, ev = 1 - BREAK_CORE, 0.0, True, 0, []
        for t in x.index:
            px = float(x.at[t, "c"])
            if inpos and (not above[t]) and prev[t]:
                cash, btc, inpos = btc * px, 0.0, False
                trades += 1
                ev.append(("sell", t, px, "first weekly close below the 50W"))
            elif not inpos and (above[t] or x.at[t, "score"] <= BREAK_VALUE):
                btc, cash, inpos = cash / px, 0.0, True
                trades += 1
                ev.append(("buy", t, px, "weekly close above the 50W" if above[t] else
                           f"deep-value signal, score {BREAK_VALUE} or lower"))
        end = float(x["c"].iloc[-1])
        return BREAK_CORE + btc + cash / end, trades, inpos, ev

    total, trades, inpos, ev = run(start)
    per = [run(a, b)[0] for a, b in periods]
    last = w.iloc[-1]
    return dict(total=total, trades=trades, per=per, inpos=inpos, ev=ev, close=float(last["c"]), ma=float(last["s50"]),
                date=w.index[-1], value=bool(last["score"] <= BREAK_VALUE))


def cycle_monitor(ind, fng, bg=None):
    """Tests of whether the four-year cycle is still behaving as before. Each returns ok / watch / break / pending."""
    p, last = ind["price"], ind["last"]
    pk = pd.Timestamp(PEAKS[-1])
    peak = at(p, pk)
    since = (last - pk).days
    lo_d, lo_v = ind["cycle_low"]
    L = (lo_d - pk).days
    cw = cycle_windows(ind)
    lag0, lag1 = min(cw["lag"]), max(cw["lag"])
    rows = []

    def add(tid, name, now, rule, st):
        rows.append(dict(id=tid, name=name, now=now, rule=rule, status=st))

    st = "ok" if L <= lag1 else "watch" if L <= 540 else "break"
    add("bottom", "Bottom timing", f"Low so far {usd(lo_v)} ({lo_d:%d %b %Y}), day {L} after the top",
        f"Past lows: day {lag0}-{lag1}. Break: a new low after day 540 ({pk + pd.Timedelta(days=540):%d %b %Y})", st)

    dd = lo_v / peak - 1
    past_dd = [at(p, lo) / at(p, pk_) - 1 for pk_, lo in zip(PEAKS[1:], BOTTOMS[1:])]
    if since < lag0 and dd > -0.5:
        st = "pending"
    else:
        st = "ok" if -0.85 <= dd <= -0.5 else "break" if (dd > -0.4 or dd < -0.9) else "watch"
    add("depth", "Bear market depth", f"{dd:.0%} from the top",
        "Past bears " + ", ".join(f"{x:.0%}" for x in past_dd) + ". Break: shallower than -40% or deeper than -90%", st)

    if "mvrv" in ind:
        mv = float(ind["mvrv"][pk:].min())
        past = [at(ind["mvrv"], lo) for lo in BOTTOMS[1:]]
        st = "ok" if mv < 1 else ("pending" if since < lag0 else "watch" if mv < 1.2 else "break")
        add("capitulation", "Capitulation (price under realised price)", f"Lowest MVRV {mv:.2f}",
            "Past lows " + ", ".join(f"{x:.2f}" for x in past) + ". Break: MVRV never under 1.2 in the bear", st)

    if fng is not None and not fng.empty:
        f30 = fng["value"].astype(float).rolling(30).mean()
        fm = float(f30[pk:].min())
        st = "ok" if fm <= 25 else ("pending" if since < lag0 else "watch" if fm <= 40 else "break")
        add("sentiment", "Fear at the low", f"Lowest 30-day Fear & Greed {fm:.0f}",
            "Past lows sat in extreme fear (under 25). Break: never below 40", st)

    q = ind["qpos"].dropna()
    q = q[q.index > last - pd.Timedelta(days=365)]
    nb = int((q < 0.01).sum())
    st = "ok" if nb == 0 else "watch" if nb <= 180 else "break"
    add("trend", "Long-term trend (power law)", f"{nb} days below the 1% band in the last year",
        "Never below it before 2026. Break: below it more than 180 of 365 days", st)

    n = (last - pd.Timestamp(HALVINGS[-1])).days
    r = path_corr(ind, n)
    st = "ok" if r >= 0.6 else "watch" if r >= 0.4 else "break"
    add("path", "Same shape as past cycles", f"Correlation {r:.2f} over {n} days since the halving",
        "Past cycles scored 0.63-0.76 at this stage. Break: under 0.40", st)

    top_d = (pk - pd.Timestamp(HALVINGS[-1])).days
    newhi = p[pk + pd.Timedelta(days=1):]
    newhi = newhi[newhi > peak]
    nh = ind["next_halving"]
    if len(newhi) and newhi.index[0] < nh:
        add("top", "Top timing", f"New high {newhi.index[0]:%d %b %Y}, before the next halving",
            "New high before the halving (like Mar 2024). Break: next top outside day 365-700", "watch")
    else:
        add("top", "Top timing", f"2025 top on day {top_d} after the halving",
            f"Past tops: day {min(cw['top_d'])}-{max(cw['top_d'])}. Break: a top outside day 365-700", "ok")

    ref = lo_d + pd.Timedelta(days=365)
    past_rec = [at(p, pd.Timestamp(lo) + pd.Timedelta(days=365)) / at(p, lo) for lo in BOTTOMS[1:]]
    if last < ref:
        add("recovery", "Recovery a year after the low", f"Checked from {ref:%b %Y}",
            "Past: " + ", ".join(f"{x:.1f}x" for x in past_rec) + " the low. Break: below the low", "pending")
    else:
        x = at(p, ref) / lo_v
        add("recovery", "Recovery a year after the low", f"{x:.1f}x the low",
            "Past: " + ", ".join(f"{v:.1f}x" for v in past_rec) + ". Break: below the low",
            "ok" if x >= 1.5 else "watch" if x >= 1 else "break")

    if bg is not None and "etf_btc_total" in bg and bg["etf_btc_total"].notna().sum() > 40 and "mined" in ind:
        etf = bg["etf_btc_total"].dropna()
        f30, m30 = float(etf.diff(30).iloc[-1]), float(ind["mined"].rolling(30).sum().iloc[-1])
        add("supply", "Supply shock (not scored)", f"30-day ETF flow {f30 / 1e3:+,.1f}k BTC vs {m30 / 1e3:,.1f}k mined "
            f"({abs(f30) / m30:.1f}x)", "If ETF and treasury flows keep dwarfing new supply, the halving matters less. "
            "Shown for context; it was already true through the on-time 2025 top", "info")

    nbrk = sum(r_["status"] == "break" for r_ in rows)
    nw = sum(r_["status"] == "watch" for r_ in rows)
    mode = "break" if nbrk >= 3 else "caution" if nbrk else "intact"
    return rows, dict(mode=mode, breaks=nbrk, watch=nw, tests=len(rows))


def monitor_history(ind, fng, start="2015-06-01"):
    """Replay the scored tests weekly with only the data known each week (running all-time high as the top).
    Thresholds match cycle_monitor. Returns a DataFrame of red and amber counts."""
    p, last = ind["price"], ind["last"]
    mv = ind.get("mvrv")
    f30 = fng["value"].astype(float).rolling(30).mean() if fng is not None and not fng.empty else None
    q = ind["qpos"].dropna()
    hv = [pd.Timestamp(h) for h in HALVINGS]
    logp = np.log(p)
    lag = [(pd.Timestamp(lo) - pd.Timestamp(pk)).days for pk, lo in zip(PEAKS[1:], BOTTOMS[1:])]
    lag0, lag1 = min(lag), max(lag)
    out = []
    for t in pd.date_range(start, last, freq="W-SUN"):
        pt = p[:t]
        pk, peak = pt.idxmax(), float(pt.max())
        since = (t - pk).days
        aft = pt[pk:]
        lo_d, lo_v = aft.idxmin(), float(aft.min())
        L = (lo_d - pk).days
        st = {"bottom": "ok" if L <= lag1 else "watch" if L <= 540 else "break"}
        dd = lo_v / peak - 1
        st["depth"] = ("pending" if since < lag0 and dd > -0.5 else "ok" if -0.85 <= dd <= -0.5
                       else "break" if (dd > -0.4 or dd < -0.9) else "watch")
        if mv is not None:
            m = float(mv[pk:t].min())
            st["capitulation"] = "ok" if m < 1 else "pending" if since < lag0 else "watch" if m < 1.2 else "break"
        if f30 is not None and pk >= f30.dropna().index[0]:
            fm = float(f30[pk:t].min())
            st["sentiment"] = "ok" if fm <= 25 else "pending" if since < lag0 else "watch" if fm <= 40 else "break"
        nb = int((q[t - pd.Timedelta(days=365):t] < 0.01).sum())
        st["trend"] = "ok" if nb == 0 else "watch" if nb <= 180 else "break"
        h = max(x for x in hv if x <= t)
        n = (t - h).days
        prev = [x for x in hv if x < h][-2:]
        if n >= 180 and prev:
            cur = (logp[h:t] - logp[h]).values
            paths = [(logp[x:x + pd.Timedelta(days=n)] - logp[x]).values for x in prev]
            k = min(len(cur), *[len(x) for x in paths])
            r = float(np.corrcoef(cur[:k], np.mean([x[:k] for x in paths], axis=0))[0, 1])
            st["path"] = "ok" if r >= 0.6 else "watch" if r >= 0.4 else "break"
        ref = lo_d + pd.Timedelta(days=365)
        if t >= ref and since >= lag0:
            x = at(p, ref) / lo_v
            st["recovery"] = "ok" if x >= 1.5 else "watch" if x >= 1 else "break"
        v = list(st.values())
        out.append(dict(date=t, breaks=v.count("break"), watch=v.count("watch"),
                        red=",".join(k for k, s_ in st.items() if s_ == "break")))
    return pd.DataFrame(out).set_index("date")


MODE_TEXT = {"intact": "Cycle intact: follow the plan. Dates and triggers both act.",
             "caution": "Caution: 1-2 tests broken. The plan still runs; check the red tests monthly and add no money "
                        "outside the plan.",
             "break": "CYCLE-BREAK MODE: 3 or more tests broken. Dates no longer act on their own. Keep 25% of your BTC "
                      "as a core you never sell. The other 75% follows the 50-week average: sell it on the first weekly "
                      "close below the 50W, buy it back on a weekly close above the 50W or earlier if the score falls "
                      "to 0.08 (deep value). Blow-off levels may still sell into a spike."}


def blowoff_trades(ind, hi, lo):
    """Trim after a blow-off fades (price back under `lo` x its 20W average after reaching `hi` x), buy back at the
    20W average. Only trims outside the sell windows. Returns BTC change per trade."""
    p, ext = ind["price"], ind["ext20w"].dropna()["2012-01-01":]
    wins = [(pd.Timestamp(h) + pd.Timedelta(days=SELL_W0), pd.Timestamp(h) + pd.Timedelta(days=600)) for h in HALVINGS]
    out, armed, sold = [], False, None
    for t, v in ext.items():
        if sold is None and v >= hi:
            armed = True
        if armed and sold is None and v < lo:
            armed = False
            if not any(a <= t <= b for a, b in wins):
                sold = t
        if sold is not None and v <= 1.0:
            out.append((sold, t, float(p[sold] / p[t] - 1)))
            sold = None
    return out



# ---------- price action (weekly candles, BMSB, long SMAs) and buy plan v2 ----------
PA_JS = Path(__file__).with_name("price_action.js")
PA_LINES = (50, 100, 200, 300, 400)
DCA_LINES = (200, 300, 400)      # buy plan v2: +1 unit for each of these averages above the weekly close
DCA_SHARE, DCA_WEEKS = 0.5, 30   # half the buy money as weekly buys, one unit = that half / 30
V2_FROM = pd.Timestamp("2028-01-01")  # buy plan v2 applies from the 2028 halving


def wilder_rsi(s, n=14):
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def weekly_pa(ind, ohlc=None):
    """Weekly frame (weeks end Sunday): candles (Bitstamp OHLC where available, else built from daily closes),
    BMSB (20W SMA + 21W EMA), 50/100/200/300/400W SMAs on weekly closes, weekly RSI, crosses."""
    p = ind["price"]
    cm = pd.DataFrame({"open": p.shift(1), "close": p})
    cm["high"], cm["low"], cm["volume"] = cm[["open", "close"]].max(axis=1), cm[["open", "close"]].min(axis=1), np.nan
    d = cm
    if ohlc is not None and not ohlc.empty and {"open", "high", "low", "close"} <= set(ohlc.columns):
        o = ohlc[["open", "high", "low", "close"] + (["volume"] if "volume" in ohlc else [])].astype(float)
        d = o.combine_first(cm)
    wk = d.resample("W-SUN").agg({"open": "first", "high": "max", "low": "min", "close": "last",
                                  "volume": lambda x: x.sum(min_count=1)}).dropna(subset=["close"])
    wc = p.resample("W-SUN").last().dropna()   # rules use Coin Metrics closes, same as the rest of the plan
    W = pd.DataFrame({"c": wc, "s20": wc.rolling(20).mean(), "e21": wc.ewm(span=21, adjust=False).mean()})
    for n in PA_LINES:
        W[f"s{n}"] = wc.rolling(n).mean()
    W["bh"], W["bl"] = W[["s20", "e21"]].max(axis=1), W[["s20", "e21"]].min(axis=1)
    W["bull"] = (W["s20"] > W["s50"]) & (W["e21"] > W["s50"])
    W["bear"] = (W["s20"] < W["s50"]) & (W["e21"] < W["s50"])
    W["rsi"] = wilder_rsi(wc)
    W["score"] = ind["score"].resample("W-SUN").last().reindex(W.index)
    W["mvrv"] = ind["mvrv"].resample("W-SUN").last().reindex(W.index) if "mvrv" in ind else np.nan
    g = (p.rolling(50).mean() > ind["sma200d"])
    W["golden"] = g.resample("W-SUN").last().reindex(W.index).fillna(False).astype(bool)
    wk = wk.reindex(wk.index.union(W.index))
    return W, wk


def bmsb_crosses(W):
    W = W[W.index >= "2013-01-01"]  # earlier crosses sit on a handful of weekly closes
    st = np.where(W["bull"], 1, np.where(W["bear"], -1, 0))
    prev, ev = 0, []
    for d, s in zip(W.index, st):
        if s != 0 and prev != 0 and s != prev:
            ev.append((d, "bull" if s == 1 else "death", float(W.at[d, "c"]), float(W.at[d, "s50"])))
        if s != 0:
            prev = s
    return ev


def _first(mask, a, b=None):
    m = mask[a:b] if b is not None else mask[a:]
    m = m[m.fillna(False).astype(bool)]
    return m.index[0] if len(m) else None


def dca_units(row):
    """Buy plan v2 weekly units: 1, +1 per 200W/300W/400W average above the close, +1 if the score is 0.08 or less."""
    u = 1 + sum(1 for n in DCA_LINES if not np.isnan(row[f"s{n}"]) and row["c"] < row[f"s{n}"])
    return u + (1 if row["score"] <= 0.08 else 0)


def buy_sim(W, h, low_v, plan, peak=None, ind=None):
    """Average price paid / cycle low for one buy window. Signal buys use the real daily step fills; weekly buys use
    weekly closes. Unfired steps and unspent cash buy at the window's last close (running cycle: the latest close)."""
    h = pd.Timestamp(h)
    s, e = h + pd.Timedelta(days=BUY_W0), min(h + pd.Timedelta(days=BUY_W1), W.index[-1])
    weeks = W[s:e].index
    if not len(weeks):
        return None
    last_px, btc = float(W.at[weeks[-1], "c"]), 0.0
    if plan in ("v2", "dca"):
        a = DCA_SHARE if plan == "v2" else 1.0
        cash, unit = a, a / DCA_WEEKS
        for d in weeks:
            amt = min(cash, unit * dca_units(W.loc[d]))
            btc += amt / W.at[d, "c"]
            cash -= amt
        btc += cash / last_px
    if plan in ("v1", "v2"):
        share = 0.25 if plan == "v1" else (1 - DCA_SHARE) / 4
        end_px = float(ind["price"][:h + pd.Timedelta(days=BUY_W1)].iloc[-1])
        btc += sum(share / (st["price"] if st["fired"] else end_px) for st in buy_steps(ind, h, []))
    if plan == "tele":   # Telegram approach: 50% DCA below the 200W (heavier lower), 50% on four confirmations
        e2 = min(e + pd.Timedelta(days=365), W.index[-1])
        bw = W[peak:e2]
        ph1 = list(bw[bw["c"] < bw["s200"]].index)[:20]
        rest = 0.5
        if ph1:
            cash, unit = 0.5, 0.5 / 20
            for d in ph1:
                amt = min(cash, unit * (1 + sum(1 for n in DCA_LINES if W.at[d, "c"] < W.at[d, f"s{n}"])))
                btc += amt / W.at[d, "c"]
                cash -= amt
            btc += cash / W.at[ph1[-1], "c"]
            rest = 0
        dc = _first(W["bear"], peak)
        for mask in (W["c"] > W["bh"], W["golden"], W["c"] > W["s50"], W["bull"]):
            d = _first(mask, dc + pd.Timedelta(days=1)) if dc is not None else None
            btc += (0.125 + rest / 4) / (W.at[d, "c"] if d is not None else float(W["c"].iloc[-1]))
    return (1.0 / btc) / low_v if btc > 0 else None


def fakeouts(W, ind):
    """Weekly closes back above the band or the 50W SMA between the BMSB/50W death cross and the cycle low
    (or before buy step 3 in the running cycle), and how far price fell afterwards."""
    p, out = ind["price"], []
    lows = BOTTOMS[1:] + [None]
    for pk, lo in zip(PEAKS[1:], lows):
        dc = _first(W["bear"], pk)
        if dc is None:
            continue
        end = pd.Timestamp(lo) if lo else W.index[-1]
        seg = W[dc:end]
        for name, mask in (("band", seg["c"] > seg["bh"]), ("50W", seg["c"] > seg["s50"])):
            starts = mask & ~mask.shift(1, fill_value=False)
            for d in starts[starts].index:
                after = p[d:end] if lo else p[d:]
                out.append((d, name, float(W.at[d, "c"]), float(after.min())))
    return out


def price_action_fig(W, wk):
    last = W.index[-1]
    view0 = last - pd.Timedelta(days=2 * 365)
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=[0.64, 0.14, 0.22])
    c = wk.dropna(subset=["open", "high", "low", "close"])
    fig.add_trace(go.Candlestick(x=c.index, open=c["open"], high=c["high"], low=c["low"], close=c["close"],
                                 name="BTC weekly", increasing=dict(line=dict(color=GREEN, width=1), fillcolor=GREEN),
                                 decreasing=dict(line=dict(color=RED, width=1), fillcolor=RED), showlegend=False),
                  row=1, col=1)
    fig.add_trace(line(W.index, W["s20"], "20W SMA", ORANGE, 1.2), row=1, col=1)
    fig.add_trace(line(W.index, W["e21"], "21W EMA", "#7fd16b", 1.2, fill="tonexty",
                       fillcolor="rgba(160,150,40,0.35)"), row=1, col=1)
    for n, col, dash, vis in ((50, BLUE, None, True), (100, YELLOW, "dash", "legendonly"), (200, "#e6e6e6", None, True),
                              (300, MAGENTA, "dash", True), (400, AQUA, "dot", True)):
        fig.add_trace(line(W.index, W[f"s{n}"], f"{n}W SMA", col, 1.5, dash=dash, visible=vis), row=1, col=1)
    ev = bmsb_crosses(W)
    for kind, sym, col, name in (("bull", "triangle-up", GREEN, "Bullish cross (band over 50W)"),
                                 ("death", "triangle-down", RED, "Death cross (band under 50W)")):
        pts = [x for x in ev if x[1] == kind]
        if pts:
            fig.add_trace(go.Scatter(x=[x[0] for x in pts], y=[x[3] for x in pts], mode="markers", name=name,
                                     marker=dict(symbol=sym, size=11, color=col, line=dict(color="#000", width=1)),
                                     hovertemplate=name + ": %{y:,.0f}<extra></extra>"), row=1, col=1)
    v = c["volume"].dropna()
    if len(v):
        up = (c.loc[v.index, "close"] >= c.loc[v.index, "open"])
        fig.add_trace(go.Bar(x=v.index, y=v, name="Weekly volume (Bitstamp, BTC)", showlegend=False,
                             marker=dict(color=np.where(up, "rgba(10,172,35,0.55)", "rgba(235,98,99,0.55)"), line_width=0),
                             hovertemplate="Volume: %{y:,.0f} BTC<extra></extra>"), row=2, col=1)
        fig.add_trace(line(v.index, v.rolling(20).mean(), "20W avg volume", TEXT2, 1, hover="%{y:,.0f} BTC",
                           showlegend=False), row=2, col=1)
    fig.add_trace(line(W.index, W["rsi"], "Weekly RSI", MAGENTA, 1.4, hover="%{y:.0f}", showlegend=False), row=3, col=1)
    style(fig, height=700)
    for y, col in ((30, GREEN), (50, NEUTRAL), (70, RED)):
        fig.add_hline(y=y, line=dict(color=col, width=1, dash="dot"), row=3, col=1)
    fig.update_xaxes(rangeslider_visible=False, range=[view0, last + pd.Timedelta(days=21)])
    vis = c[view0:]
    lo_ = min(float(vis["low"].min()), float(W.loc[view0:, ["s400"]].min().min()) if W["s400"].notna().any() else 1e12)
    hi_ = float(vis["high"].max())
    tv = [m * 10 ** e for e in range(0, 7) for m in (1, 1.5, 2, 3, 4, 5, 6, 8)]
    tt = [(f"${v / 1e6:g}M" if v >= 1e6 else f"${v / 1e3:g}k" if v >= 1e3 else f"${v:g}") for v in tv]
    fig.update_yaxes(type="log", row=1, col=1, tickvals=tv, ticktext=tt)
    fig.update_yaxes(range=[np.log10(lo_ * 0.9), np.log10(hi_ * 1.1)], row=1, col=1)
    vv = c.loc[view0:, "volume"].dropna()
    if len(vv):
        fig.update_yaxes(range=[0, float(vv.max()) * 1.15], row=2, col=1)
    fig.update_yaxes(title_text="USD", row=1, col=1)
    fig.update_yaxes(title_text="Vol", row=2, col=1, tickformat="~s")
    fig.update_yaxes(title_text="RSI", row=3, col=1, range=[10, 95], tickvals=[30, 50, 70])
    fig.update_layout(legend=dict(y=-0.06), margin=dict(b=70))
    return fig


def pa_js(W, wk):
    c = wk.dropna(subset=["open", "high", "low", "close"])
    lines = W.reindex(c.index)
    data = dict(x=[f"{d:%Y-%m-%d}" for d in c.index], lo=[round(float(v), 2) for v in c["low"]],
                hi=[round(float(v), 2) for v in c["high"]], op=[round(float(v), 2) for v in c["open"]],
                cl=[round(float(v), 2) for v in c["close"]],
                vol=[None if pd.isna(v) else round(float(v), 1) for v in c["volume"]],
                mas=[[None if pd.isna(v) else round(float(v), 2) for v in lines[f"s{n}"]] for n in (50, 200, 300, 400)]
                + [[None if pd.isna(v) else round(float(v), 2) for v in lines[k]] for k in ("s20", "e21")])
    return PA_JS.read_text().replace("__DATA__", json.dumps(data, separators=(",", ":")))



def price_action_html(ind, W, wk, last):
    p = ind["price"]
    lw = W.dropna(subset=["s20", "e21", "s50"]).iloc[-1]
    px = float(lw["c"])
    band = ("above" if px > lw["bh"] else "below" if px < lw["bl"] else "inside")
    ev = bmsb_crosses(W)
    deaths = [x for x in ev if x[1] == "death"]
    last_ev = ev[-1] if ev else None
    # drawdown after each past death cross (to the low before the next bullish cross)
    dd = []
    for d0, k, c0, _ in deaths:
        nxt = [x for x in ev if x[0] > d0 and x[1] == "bull"]
        seg = p[d0:nxt[0][0]] if nxt else p[d0:]
        dd.append((d0, c0, float(seg.min()), not nxt))
    past_dd = [lo / c0 - 1 for d0, c0, lo, open_ in dd if not open_]
    if last_ev and last_ev[1] == "death":
        cur = [x for x in dd if x[0] == last_ev[0]][0]
        cross_txt = (f"Death cross since {last_ev[0]:%d %b %Y} at {usd(last_ev[2])}; low since then "
                     f"{usd(cur[2])} ({cur[2] / cur[1] - 1:+.0%}). Past death crosses fell "
                     + ", ".join(f"{x:+.0%}" for x in past_dd) + " before the next bullish cross.")
    elif last_ev:
        cross_txt = (f"Bullish cross since {last_ev[0]:%d %b %Y} at {usd(last_ev[2])}. After past bullish crosses "
                     "price usually came back to test the band as support weeks later.")
    else:
        cross_txt = "n/a"
    s50d, s200d = p.rolling(50).mean(), ind["sma200d"]
    g = (s50d > s200d).dropna()
    gch = g[g != g.shift()].index[-1] if len(g) else None
    gold_txt = (f"{'Golden cross (50D above 200D)' if g.iloc[-1] else 'Death cross (50D below 200D)'} since "
                f"{gch:%d %b %Y}: 50D {usd(s50d.iloc[-1])}, 200D {usd(s200d.iloc[-1])}")
    rsi = float(W["rsi"].dropna().iloc[-1])
    v = wk["volume"].dropna()
    vol_txt = (f"{v.iloc[-1] / v.rolling(20).mean().iloc[-1]:.1f}x the 20-week average (Bitstamp; the current week "
               "is still open)" if len(v) > 20 else "n/a (volume data builds from the next update)")
    rows = [("Weekly close vs bull market support band", f"{band.title()}: {usd(px)} vs {usd(lw['bl'])}-{usd(lw['bh'])}",
             "Bear rallies tend to fail at the band; bull markets hold above it"),
            ("Band vs 50W SMA", cross_txt, "Death cross = band under the 50W; bullish cross = band back over it"),
            ("50-day vs 200-day average", gold_txt, "Second confirmation in the Telegram sequence"),
            ("Weekly RSI (14)", f"{rsi:.0f}", "Under 30 = oversold; a durable break above 50 helped confirm the 2023 bottom "
             "and was a false start in Aug 2026")]
    for n, note in ((50, "Reclaim = third confirmation"),
                    (100, "Every top so far: after reaching the 100W, price went on to the 200W"),
                    (200, "2018 low sat on it; 2022 low 34% under"),
                    (300, "2022 low about 12% under on a daily close"),
                    (400, "Deepest long average; a weekly close under it is new this cycle")):
        val = lw[f"s{n}"]
        if not np.isnan(val):
            first_below = _first(W["c"] < W[f"s{n}"], PEAKS[-1])
            fb = f"; first weekly close under it this cycle {first_below:%d %b %Y}" if first_below is not None else ""
            rows.append((f"{n}-week SMA", f"{usd(val)} ({px / val - 1:+.0%}){fb}", note))
    rows.append(("Weekly volume", vol_txt, "Capitulation lows came on volume spikes"))
    fo = fakeouts(W, ind)
    fig = price_action_fig(W, wk)
    src = ("Candles: Bitstamp daily OHLC grouped into weeks (Monday-Sunday); averages and RSI use Coin Metrics weekly "
           "closes, the same data as the plan's rules.") if wk["volume"].notna().any() else (
           "Candles are built from daily closes until the Bitstamp OHLC history arrives (next daily update).")
    return f"""<section id="pa-sec"><h3>Weekly price action</h3>
<p class="how">Weekly candles with the bull market support band (20-week SMA + 21-week EMA, the shaded band), the 50,
200, 300 and 400-week SMAs (tap 100W in the legend to add it), weekly volume and weekly RSI. Triangles mark when the band
crosses the 50-week SMA. Drag or pinch to zoom; the price axis rescales to the weeks shown. {src}</p>
{html_fig(fig, "pa-fig")}
<p class="now" id="pa-live">Live price loading...</p>
<div class="tablewrap"><table class="pa"><thead><tr><th>Price-action check</th><th>Now (weekly close {W.index[-1]:%d %b})</th>
<th>Why it matters</th></tr></thead><tbody>
{"".join(f'<tr><td>{a}</td><td class="now">{b_}</td><td class="dim">{c}</td></tr>' for a, b_, c in rows)}
</tbody></table></div>
{guard_html(ind, W, fo)}
<script>{pa_js(W, wk)}</script></section>"""


def buy_plan_html(ind, W, nh, nxt_buy):
    p = ind["price"]
    rows, cyc = [], []
    for h, pk, lo in zip(HALVINGS, PEAKS[1:], BOTTOMS[1:] + [None]):
        lo_v = at(p, lo) if lo else float(p[pk:].min())
        cyc.append((pd.Timestamp(lo).year if lo else f"{pd.Timestamp(pk).year + 1} so far", h, pk, lo_v, lo is None))
    names = (("v1", "Plan v1 (this cycle): four signal buys, 25% each"),
             ("v2", "<b>Plan v2 (from 2030): half weekly buys, half signal buys</b>"),
             ("dca", "Weekly buys only (same 1-5 units)"),
             ("tele", "Telegram approach: buy under the 200W, then on four confirmations"))
    res = {}
    for key, label in names:
        vals = [buy_sim(W, h, lo_v, key, peak=pk, ind=ind) for _, h, pk, lo_v, _ in cyc]
        past = [x for x, c in zip(vals, cyc) if x is not None and not c[4]]
        res[key] = vals
        rows.append(f"<tr><td>{label}</td>" + "".join(f'<td class="num">{x:.2f}x</td>' if x else "<td>-</td>" for x in vals)
                    + f'<td class="num now">{np.mean(past):.2f}x</td><td class="num">{max(past):.2f}x</td></tr>')
    head = "".join(f"<th>{c[0]}</th>" for c in cyc)
    w0, w1 = nxt_buy[0]["opens"], nxt_buy[-1]["latest"]
    lw = W.dropna(subset=["s200"]).iloc[-1]
    u_now = dca_units(lw)
    why = [f"{n}W" for n in DCA_LINES if not np.isnan(lw[f"s{n}"]) and lw["c"] < lw[f"s{n}"]]
    why_txt = (("under the " + ", ".join(why) + " SMA") if why else "above the 200W SMA") + (
        "; score 0.08 or lower" if lw["score"] <= 0.08 else "")
    return f"""<section id="buyplan"><h3>Buy plan v2: accumulating the 2030 low</h3>
<p class="how">Built from what has worked at past lows, Ben Cowen's habit of buying in the second half of the bear-market
year and weighting buys to lower risk, and the Telegram channel's two-part approach (buy under the 200-week SMA, heavier
near the 300 and 400-week, keep half for confirmations). Window {w0:%d %b %Y} to {w1:%d %b %Y} (days {BUY_W0}-{BUY_W1}
after the ~{nh:%b %Y} halving). Spot only, never borrowed money.</p>
<div class="tablewrap"><table class="rules"><tbody>
<tr><td><b>Half A: weekly buys</b></td><td>Every Monday in the window, after the Sunday close. One unit = half A divided by
{DCA_WEEKS}. Units that week: 1, plus 1 for each of the 200, 300 and 400-week SMAs above the weekly close, plus 1 if the
overall score is 0.08 or lower (1 to 5). When half A runs out, stop; anything left buys in the last week.</td></tr>
<tr><td><b>Half B: signal buys</b></td><td>12.5% each at B1 (score 0.15), B2 (price under the realised price), B3 (score
0.08) and B4 (first weekly close back above the support band after B3). Any not fired by {w1:%d %b %Y} buy that day.</td></tr>
<tr><td><b>Ignore</b></td><td>Band and 50W reclaims before B3 (every one failed since 2018), the first sweep of the
early-year low, and any single indicator that "has to" print before the bottom.</td></tr>
</tbody></table></div>
<h3>Back-test: average price paid against the cycle low</h3>
<div class="tablewrap"><table class="tight"><thead><tr><th>Plan (same buy window)</th>{head}<th>Average</th>
<th>Worst</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>
<p class="how">1.00x would be buying exactly at the low. Average and worst cover 2015, 2018 and 2022 only; the current
cycle is still open, so its column treats unbought steps and unspent cash as bought at today's price. The Telegram approach bought nothing
under the 200-week line in 2015 and 2018 (no weekly close below it) and paid up on confirmations. Weekly buys alone won in
2018 and 2022 but would have bought heavily into this year's August-September rally; v2 keeps half on signals to
limit that.</p>
<p class="now">If v2 were running this week: {u_now} unit{"s" if u_now != 1 else ""} ({why_txt}). This cycle stays on plan
v1 (step 4 pending).</p></section>"""



def dca_state(W, nxt_buy, last):
    """Buy plan v2 weekly buy for the alert job: active only inside the next buy window."""
    w0, w1 = nxt_buy[0]["opens"], nxt_buy[-1]["latest"]
    lw = W.dropna(subset=["c"]).iloc[-1]
    active = bool(w0 <= last <= w1)
    why = [f"under the {n}W SMA" for n in DCA_LINES if not np.isnan(lw[f"s{n}"]) and lw["c"] < lw[f"s{n}"]]
    if lw["score"] <= 0.08:
        why.append("overall score 0.08 or lower")
    return {"id": f"dca-{W.index[-1]:%Y-%m-%d}", "active": active, "week_end": f"{W.index[-1]:%Y-%m-%d}",
            "units": int(dca_units(lw)), "why": why, "window": [f"{w0:%Y-%m-%d}", f"{w1:%Y-%m-%d}"],
            "weeks": DCA_WEEKS, "share": DCA_SHARE, "close": float(lw["c"])}



def tap_profile(ohlc, start, r=1.025):
    """Time and volume at price from daily candles since `start`: each day counts once in every log-spaced price bin
    its low-high range touches; its volume is spread over that range."""
    d = ohlc[start:].dropna(subset=["low", "high"])
    d = d[(d["low"] > 0) & (d["high"] >= d["low"])]
    le = np.arange(np.log(d["low"].min()) - 1e-9, np.log(d["high"].max()) + np.log(r), np.log(r))
    days, vol = np.zeros(len(le) - 1), np.zeros(len(le) - 1)
    vols = d["volume"].fillna(0).values if "volume" in d else np.zeros(len(d))
    for l, h, v in zip(np.log(d["low"].values), np.log(d["high"].values), vols):
        i0 = max(int(np.searchsorted(le, l, side="right")) - 1, 0)
        i1 = min(int(np.searchsorted(le, h, side="right")) - 1, len(days) - 1)
        days[i0:i1 + 1] += 1
        if h > l:
            ov = np.clip(np.minimum(le[i0 + 1:i1 + 2], h) - np.maximum(le[i0:i1 + 1], l), 0, None)
            vol[i0:i1 + 1] += v * ov / (h - l)
        else:
            vol[i0] += v
    return np.exp(le), days, vol


def _zone(edges, vals, px, below=True, q=0.7):
    """Nearest run of heavy bins (at or above the q-quantile of the profile) below or above the price."""
    thr = np.quantile(vals[vals > 0], q)
    heavy = vals >= thr
    idx = range(len(vals) - 1, -1, -1) if below else range(len(vals))
    run = []
    for i in idx:
        mid = (edges[i] * edges[i + 1]) ** 0.5
        if (below and mid >= px) or (not below and mid <= px):
            continue
        if heavy[i]:
            run.append(i)
        elif run:
            if len(run) >= 2:
                break
            run = []
    if len(run) < 2:
        return None
    return float(edges[min(run)]), float(edges[max(run) + 1])


def profile_html(ohlc, W, wk, p):
    if ohlc is None or ohlc.empty or "volume" not in ohlc:
        return ""
    lo_d = pd.Timestamp(BOTTOMS[-1])
    px, px_d = float(ohlc["close"].iloc[-1]), ohlc.index[-1]
    e22, d22, v22 = tap_profile(ohlc, lo_d)
    e11, d11, _ = tap_profile(ohlc, "2011-08-18")
    f11e, f11d, _ = tap_profile(ohlc, "2011-08-18", r=1.01)   # narrow bins for the single most-visited price
    f22e, f22d, f22v = tap_profile(ohlc, lo_d, r=1.01)
    poc11, poc22, vpoc = int(f11d.argmax()), int(f22d.argmax()), int(f22v.argmax())
    below = _zone(e22, v22, px, True)
    above = _zone(e22, v22, px, False)
    i_now = int(np.clip(np.searchsorted(e22, px) - 1, 0, len(d22) - 1))
    rng = (e22[:-1] >= W["c"][lo_d:].min() * 0.95)
    pct_now = float((d22[rng] <= d22[i_now]).mean())
    thin = pct_now < 0.35
    c = wk.dropna(subset=["open", "high", "low", "close"])[lo_d - pd.Timedelta(days=7):]
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, column_widths=[0.6, 0.4], horizontal_spacing=0.02)
    fig.add_trace(go.Candlestick(x=c.index, open=c["open"], high=c["high"], low=c["low"], close=c["close"],
                                 name="BTC weekly", showlegend=False,
                                 increasing=dict(line=dict(color=GREEN, width=1), fillcolor=GREEN),
                                 decreasing=dict(line=dict(color=RED, width=1), fillcolor=RED)), row=1, col=1)

    def step(edges, vals, name, col, vis, fmt):
        y = np.repeat(edges, 2)[1:-1]
        x = np.repeat(vals, 2)
        return go.Scatter(x=x, y=y, mode="lines", line=dict(color=col, width=1), fill="tozerox",
                          fillcolor=col.replace("rgb", "rgba").replace(")", ",0.45)") if col.startswith("rgb") else col,
                          name=name, visible=vis, showlegend=False, hovertemplate=fmt + "<extra></extra>")
    fig.add_trace(step(e22, d22, "Days since 2022 low", "rgb(106,171,241)", True, "%{x:.0f} days at %{y:$,.0f}"), row=1, col=2)
    fig.add_trace(step(e11, d11, "Days since 2011", "rgb(214,170,60)", False, "%{x:.0f} days at %{y:$,.0f}"), row=1, col=2)
    fig.add_trace(step(e22, v22, "Volume since 2022 low", "rgb(180,120,220)", False, "%{x:,.0f} BTC at %{y:$,.0f}"), row=1, col=2)
    for y0, y1, col, lab in ((below or (None, None)) + ("rgba(10,172,35,0.18)", "Heavy zone below"),
                             (above or (None, None)) + ("rgba(235,98,99,0.16)", "Heavy zone above")):
        if y0:
            fig.add_hrect(y0=y0, y1=y1, fillcolor=col, line_width=0, layer="below", row="all", col="all")
    fig.add_hline(y=px, line=dict(color=TEXT, width=1, dash="dash"), row="all", col="all")
    poc_y = float((f11e[poc11] * f11e[poc11 + 1]) ** 0.5)
    fig.add_hline(y=poc_y, line=dict(color=YELLOW, width=1, dash="dot"), row="all", col="all")
    style(fig, height=460, dates=False)
    tv = [m * 10 ** e for e in range(3, 7) for m in (1, 1.5, 2, 3, 4, 5, 6, 8)]
    tt = [(f"${v / 1e3:g}k") for v in tv]
    fig.update_yaxes(type="log", tickvals=tv, ticktext=tt, range=[np.log10(float(c["low"].min()) * 0.92),
                                                                  np.log10(float(c["high"].max()) * 1.06)])
    fig.update_xaxes(rangeslider_visible=False)
    fig.update_xaxes(title_text="days", row=1, col=2, title_font=dict(size=11, color=TEXT2))
    fig.update_layout(margin=dict(t=16))
    z = lambda t: f"{usd(t[0])}-{usd(t[1])}" if t else "none found"  # noqa: E731
    rows = [("Most-visited price since 2011", f"{usd(f11e[poc11])}-{usd(f11e[poc11 + 1])}: {int(f11d[poc11])} days",
             "The yellow dotted line. Big clusters of time tend to act as support or resistance"),
            ("Most-visited price since the 2022 low", f"{usd(f22e[poc22])}-{usd(f22e[poc22 + 1])}: {int(f22d[poc22])} days", ""),
            ("Most traded since the 2022 low (volume)", f"{usd(f22e[vpoc])}-{usd(f22e[vpoc + 1])}", "Bitstamp volume"),
            ("Where price is now", f"{usd(px)} ({px_d:%d %b}): {int(d22[i_now])} days since the 2022 low"
             + (" - a thin zone" if thin else ""),
             "Thin zones rarely hold: price tends to move through them fast, both ways" if thin else
             "Price is inside a well-traded zone"),
            ("Nearest heavy volume zone below", z(below), "Green band: the next likely support if price keeps falling"),
            ("Nearest heavy volume zone above", z(above), "Red band: likely resistance on the way back up")]
    return f"""<section id="tpo"><h3>Time and volume at price</h3>
<p class="how">How many days Bitcoin's daily range has spent at each price, and how much traded there (Bitstamp
volume, spread over each day's range). Left: weekly candles since the 2022 low; right: the profile in 2.5% price steps
(the buttons switch between days since the 2022 low, days since 2011, and volume since the 2022 low). White dashed line = price now.</p>
<div class="seg" id="tpo-seg"><button type="button" class="on" data-i="1">Days since 2022 low</button><button
type="button" data-i="2">Days since 2011</button><button type="button" data-i="3">Volume</button></div>
{html_fig(fig, "tpo-fig")}
<script>(function () {{
  var seg = document.getElementById("tpo-seg");
  seg.addEventListener("click", function (e) {{
    var b = e.target.closest("button"); if (!b) return;
    var i = +b.dataset.i, vis = [true, i === 1, i === 2, i === 3];
    seg.querySelectorAll("button").forEach(function (x) {{ x.classList.toggle("on", x === b); }});
    window.whenPlot("tpo-fig", function () {{
      Plotly.update("tpo-fig", {{ visible: vis }}, {{ "xaxis2.title.text": i === 3 ? "BTC (Bitstamp)" : "days" }});
    }}, true);
  }});
}})();</script>
<div class="tablewrap"><table class="pa"><thead><tr><th>Level</th><th>Now</th><th>What it means</th></tr></thead><tbody>
{"".join(f'<tr><td>{a}</td><td class="now">{b_}</td><td class="dim">{c_}</td></tr>' for a, b_, c_ in rows)}
</tbody></table></div>
<p class="how">Zones are context, not triggers: the plan's rules do not use them. A day counts once in every price step
its high-low range touched, so wide days count in many steps.</p></section>"""


def guard_html(ind, W, fo):
    p = ind["price"]
    lw = W.dropna(subset=["bh"]).iloc[-1]
    s3 = {}
    s4 = {}
    for h in HALVINGS:
        st = buy_steps(ind, h, [])
        if st[2]["fired"] and st[2]["why"] == "trigger":
            s3[h] = (st[2]["when"], st[2]["price"])
        if st[3]["fired"] and st[3]["why"] == "trigger":
            s4[h] = (st[3]["when"], st[3]["price"], float(p[st[3]["when"]:].min()))
    cur3 = s3.get(HALVINGS[-1])
    need = float(lw["bh"])
    now_txt = (f"Step 3 fired on {cur3[0]:%d %b %Y} at {usd(cur3[1])}. So from now on, the next weekly close above the band "
               f"counts: today that means above {usd(need)} ({need / float(lw['c']) - 1:+.0%} from the last weekly close). "
               "That would be buy step 4." if cur3 else
               f"Step 3 has not fired yet, so a weekly close above the band ({usd(need)}) would be treated as a likely trap.")
    s4_txt = "; ".join(f"{d:%b %Y} at {usd(v)}, price never closed below {usd(m)} again" for d, v, m in s4.values())
    view0 = pd.Timestamp("2017-10-01")
    w = W[view0:]
    fig = go.Figure()
    fig.add_trace(line(w.index, w["bl"], "Band low", "rgba(0,0,0,0)", 0.1, showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=w.index, y=w["bh"], mode="lines", line=dict(width=0.1, color="rgba(0,0,0,0)"),
                             fill="tonexty", fillcolor="rgba(160,150,40,0.35)", name="Support band", hoverinfo="skip"))
    fig.add_trace(line(w.index, w["c"], "Weekly close", TEXT, 1.4))
    tr = [x for x in fo if x[0] >= view0]
    fig.add_trace(go.Scatter(x=[x[0] for x in tr], y=[x[2] for x in tr], mode="markers", name="Trap (before step 3)",
                             customdata=[f"{x[3] / x[2] - 1:.0%}" for x in tr],
                             marker=dict(symbol="x", size=11, color=RED, line=dict(color=RED, width=1)),
                             hovertemplate="Trap at %{y:$,.0f}, then %{customdata}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[v[0] for v in s3.values()], y=[v[1] for v in s3.values()], mode="markers+text",
                             name="Step 3 (score 0.08)", text=["3"] * len(s3), textposition="bottom center",
                             textfont=dict(color=YELLOW, size=11),
                             marker=dict(symbol="circle", size=10, color=YELLOW, line=dict(color="#000", width=1)),
                             hovertemplate="Step 3: %{y:$,.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[v[0] for v in s4.values()], y=[v[1] for v in s4.values()], mode="markers+text",
                             name="Step 4 (real reclaim)", text=["4 ✓"] * len(s4), textposition="top center",
                             textfont=dict(color=GREEN, size=11),
                             marker=dict(symbol="triangle-up", size=12, color=GREEN, line=dict(color="#000", width=1)),
                             hovertemplate="Step 4: %{y:$,.0f}<extra></extra>"))
    fig.add_shape(type="line", x0=W.index[-1] - pd.Timedelta(days=200), x1=W.index[-1] + pd.Timedelta(days=60),
                  y0=need, y1=need, line=dict(color=GREEN, width=1.5, dash="dash"))
    style(fig, height=380, ytitle="USD")
    tv = [m * 10 ** e for e in range(3, 7) for m in (1, 2, 3, 5)]
    fig.update_yaxes(type="log", tickvals=tv, ticktext=[f"${v / 1e3:g}k" for v in tv])
    fig.update_xaxes(range=[view0, W.index[-1] + pd.Timedelta(days=60)])
    falls = [x[3] / x[2] - 1 for x in fo]
    return f"""<div class="guard"><h3>Fakeout guard: when does a move back above the band count?</h3>
<div class="flow">
<div class="fbox red"><b>1. Bear market: price under the band</b><br>A weekly close back above the band or the 50W average
is usually a trap. Since 2018, {len(fo)} of {len(fo)} failed and price then fell another {-max(falls):.0%} to {-min(falls):.0%}.</div>
<div class="farrow">↓</div>
<div class="fbox yellow"><b>2. Buy step 3 fires</b><br>The overall score drops to 0.08 or lower: the deep-value signal
that came at or near the last lows.</div>
<div class="farrow">↓</div>
<div class="fbox green"><b>3. Now a weekly close above the band counts</b><br>That is buy step 4. It fired in
{s4_txt}.</div>
</div>
<p class="verdict plan">{now_txt}</p>
{html_fig(fig, "guard-fig")}
<p class="how">Red ✕ = traps (tap one to see the drop that followed), yellow 3 = buy step 3, green 4 ✓ = buy step 4.
Dashed green line = the level a weekly close must beat now ({usd(need)}).</p></div>"""


# ---------- bottom checklist ----------
BC_CLASS = ((1.0, "hit"), (0.8, "close"), (0.5, "way"), (0.0, "far"))
# Four-week trend on live cells: (change that counts as "flat", short formatter for the old reading).
# tol None = no trend (cycle timing only moves forward).
BC_TREND = {
    "Weekly RSI": (1.0, None),
    "200-week average": (0.01, lambda v: _neg(f"{v - 1:+.0%}")),
    "Capitulation volume": (0.1, None),
    "Cycle timing": (None, None),
    "Realized price (MVRV)": (0.01, lambda v: f"{v:.2f}"),
    "Balanced price": (0.01, lambda v: _neg(f"{v - 1:+.0%}")),
    "Puell multiple (miner income)": (0.01, None),
    "Hash ribbon (miner capitulation)": (0.005, None),
    "Risk score (ours, not Cowen's)": (0.003, None),
    "Fear &amp; Greed": (1.0, None),
    "US dollar (broad index)": (0.1, None),
    "10-year yield": (0.03, None),
    "2-year yield (peak Fed rates)": (0.03, None),
    "Gold turned up first": (0.25, None),
    "Weekly close above the band": (0.01, None),
    "Golden cross": (0.003, None),
    "Back above realized price": (0.01, None),
    "Stablecoin supply rising": (0.2, None),
}


def bc_trend(r, dt, v, hit):
    """Live cells: is the reading moving towards the target (or deeper past it) compared with 4 weeks earlier?"""
    if r["tol"] is None:
        return None, ""
    d0, v0 = bc_value(r, dt - pd.Timedelta(days=28))
    if d0 is None or np.isnan(v0) or d0 >= dt:
        return None, ""
    move = (v0 - v) if r["op"] == "le" else (v - v0)
    if abs(move) < r["tol"]:
        cls, txt = "flat", "■ flat"
    elif move > 0:
        cls, txt = "up", "▲ stronger" if hit else "▲ nearer"
    else:
        cls, txt = "down", "▼ weakening" if hit else "▼ further away"
    return cls, f'<span class="bc-t {cls}">{txt}, 4 wk earlier {r["sfmt"](v0)}</span>'


def _neg(txt):
    return txt.replace("-", "−")


def bc_rows(ind, W, wk, d):
    """Rows of the bottom checklist. Each row: a reading series in its native frequency (W = week-end labels),
    a test against a fixed target, and a proximity (target ÷ reading, capped at 100%)."""
    p, btc, macro = ind["price"], d["btc"], d.get("macro")
    rows = []

    def add(group, name, target, s, op, tgt, fmt, freq="D", stale=7, kind="cond", start=None):
        if s is None:
            s = pd.Series(dtype=float)
        s = s.replace([np.inf, -np.inf], np.nan).dropna()
        if start is not None:
            s = s[start:]
        rows.append(dict(group=group, name=name, target=target, s=s, op=op, tgt=tgt, fmt=fmt, freq=freq,
                         stale=stale, kind=kind))

    def ok(r, v):
        if np.isnan(v):
            return False
        return v <= r["tgt"] if r["op"] == "le" else v >= r["tgt"]

    def prox(r, v):
        if np.isnan(v):
            return np.nan
        if r["op"] == "le":
            return 1.0 if v <= r["tgt"] else max(0.0, r["tgt"] / v) if v > 0 else 1.0
        return 1.0 if v >= r["tgt"] else max(0.0, v / r["tgt"])

    # Price and momentum
    add("Price and momentum", "Weekly RSI", "≤ 30", W["rsi"], "le", 30, lambda v: f"{v:.0f}", "W")
    add("Price and momentum", "200-week average", "weekly close below it", W["c"] / W["s200"], "le", 1.0,
        lambda v: _neg(f"{v - 1:+.1%}" if abs(v - 1) < 0.01 else f"{v - 1:+.0%}") + (" below" if v < 1 else " above"), "W")
    vol = wk["volume"].dropna()
    vr = (vol / vol.rolling(20).mean().shift(1)).rolling(8).max()
    add("Price and momentum", "Capitulation volume", "a week ≥ 2x its 20-week average, last 8 weeks", vr, "ge", 2.0,
        lambda v: f"{v:.1f}x", "W")
    hdays = pd.Series(np.nan, index=pd.date_range(HALVINGS[0], p.index[-1], freq="D"))
    for h in HALVINGS:
        m = hdays.index >= pd.Timestamp(h)
        hdays[m] = (hdays.index[m] - pd.Timestamp(h)).days
    add("Price and momentum", "Cycle timing", "day 850-1060 after the halving", hdays, "ge", 850,
        lambda v: f"day {v:.0f}" + (" (window passed)" if v > 1060 else ""))
    # On-chain
    if "mvrv" in ind:
        add("On-chain", "Realized price (MVRV)", "price below it, MVRV ≤ 1", ind["mvrv"], "le", 1.0,
            lambda v: f"{v:.2f}" + _neg(f" ({v - 1:+.0%})"))
    # Balanced price (25 Dec 2026, Ben's yes in chat): needs Bitview, so without it the row shows "no data". A stricter
    # test than MVRV <= 1 built from the same realised price, so the two rows are related.
    bv = d.get("bitview")
    bal = p / balanced_price(ind, btc, bv) if bv is not None and {"realised", "supply"} <= set(ind) else None
    add("On-chain", "Balanced price", "close at or below it", bal, "le", 1.0,
        lambda v: _neg(f"{v - 1:+.1%}" if abs(v - 1) < 0.01 else f"{v - 1:+.0%}") + (" below" if v < 1 else " above"))
    if "puell" in ind:
        add("On-chain", "Puell multiple (miner income)", "≤ 0.5", ind["puell"], "le", 0.5, lambda v: f"{v:.2f}")
    if "HashRate" in btc and btc["HashRate"].notna().sum() > 400:
        hr = btc["HashRate"].dropna()
        rib = (hr.rolling(30).mean() / hr.rolling(60).mean()).rolling(60).min()
        add("On-chain", "Hash ribbon (miner capitulation)", "30-day hashrate below 60-day, last 60 days", rib, "le",
            1.0, lambda v: f"{v:.2f}", stale=6)
    else:
        add("On-chain", "Hash ribbon (miner capitulation)", "30-day hashrate below 60-day, last 60 days", None, "le",
            1.0, lambda v: f"{v:.2f}")
    add("On-chain", "Risk score (ours, not Cowen's)", "≤ 0.08 (buy step 3)", ind["score"], "le", 0.08, lambda v: f"{v:.3f}")
    # Sentiment
    fng = d.get("fng")
    add("Sentiment", "Fear &amp; Greed", "≤ 12", fng["value"] if fng is not None else None, "le", 12,
        lambda v: f"{v:.0f}")
    # Macro
    if macro is not None:
        def off_high(col, pct):
            s = macro[col].dropna() if col in macro else pd.Series(dtype=float)
            if s.empty:
                return s
            return (1 - s / s.rolling("182D").max()) * 100 if pct else s.rolling("182D").max() - s
        add("Macro", "US dollar (broad index)", "≥ 2% off its 6-month high", off_high("DTWEXBGS", True), "ge", 2.0,
            lambda v: _neg(f"-{v:.1f}%"), stale=16)
        add("Macro", "10-year yield", "≥ 0.25 pp off its 6-month high", off_high("DGS10", False), "ge", 0.25,
            lambda v: _neg(f"-{v:.2f} pp"), stale=10)
        add("Macro", "2-year yield (peak Fed rates)", "≥ 0.25 pp off its 6-month high", off_high("DGS2", False), "ge",
            0.25, lambda v: _neg(f"-{v:.2f} pp"), stale=10)
    gold = d.get("gold")
    gm = read(DATA / "gold_monthly.csv")
    parts = []
    if gm is not None:
        parts.append(gm["gold_usd_monthly_avg"])
    if gold is not None:
        parts.append(gold["paxg_usd"])
        if parts and gm is not None:
            parts[0] = parts[0][:gold["paxg_usd"].dropna().index[0] - pd.Timedelta(days=1)]
    if parts:
        g = pd.concat(parts).sort_index()
        g = g[~g.index.duplicated(keep="last")]
        add("Macro", "Gold turned up first", "≥ 5% above its 6-month low", (g / g.rolling("182D").min() - 1) * 100,
            "ge", 5.0, lambda v: f"+{v:.1f}%")
    # Recovery confirmations (usually after the low)
    add("Recovery confirmations", "Weekly close above the band", "close above the support band", W["c"] / W["bh"],
        "ge", 1.0, lambda v: _neg(f"{v - 1:+.0%}"), "W", kind="conf")
    add("Recovery confirmations", "Golden cross", "50-day average above 200-day",
        p.rolling(50).mean() / ind["sma200d"], "ge", 1.0, lambda v: _neg(f"{v - 1:+.1%}"), kind="conf")
    if "mvrv" in ind:
        add("Recovery confirmations", "Back above realized price", "MVRV ≥ 1", ind["mvrv"], "ge", 1.0,
            lambda v: f"{v:.2f}", kind="conf")
    st = d.get("stables")
    if st is not None:
        s = st["stable_usd"].dropna()["2019-01-01":]
        add("Recovery confirmations", "Stablecoin supply rising", "≥ 1% above its 8-week low",
            (s / s.rolling("56D").min() - 1) * 100, "ge", 1.0, lambda v: f"+{v:.1f}%", kind="conf")
    for r in rows:
        r["ok"], r["prox"] = (lambda v, r=r: ok(r, v)), (lambda v, r=r: prox(r, v))
        r["tol"], r["sfmt"] = BC_TREND.get(r["name"], (abs(r["tgt"]) * 0.02, None))
        r["sfmt"] = r["sfmt"] or r["fmt"]
    return rows


def bc_value(r, t=None):
    """Reading on day t (the week containing t for weekly rows); t=None means the latest reading."""
    s = r["s"]
    if s.empty:
        return None, np.nan
    if t is None:
        return s.index[-1], float(s.iloc[-1])
    t = pd.Timestamp(t)
    if r["freq"] == "W":
        nxt = s[s.index >= t]
        if len(nxt) and (nxt.index[0] - t).days <= 6:
            return nxt.index[0], float(nxt.iloc[0])
    s = s[:t]
    if s.empty or (t - s.index[-1]).days > 45:
        return None, np.nan
    return s.index[-1], float(s.iloc[-1])


def bc_first(r, a, b):
    b = pd.Timestamp(b) + pd.Timedelta(days=6 if r["freq"] == "W" else 0)  # weekly: include the week containing b
    s = r["s"][pd.Timestamp(a):b]
    hit = s[s <= r["tgt"]] if r["op"] == "le" else s[s >= r["tgt"]]
    return hit.index[0] if len(hit) else None


def bc_streak(r):
    """Start of the current run of hits (latest reading hit)."""
    s = r["s"]
    h = (s <= r["tgt"]) if r["op"] == "le" else (s >= r["tgt"])
    if h.empty or not h.iloc[-1]:
        return None
    miss = h[~h]
    return h.index[0] if miss.empty else h[miss.index[-1]:].index[1]


def _d(x, today):
    return f"{x:%d %b}" if x.year == today.year else f"{x:%d %b %Y}"


def bc_weekly_hits(rows, start):
    """Bottom conditions hit at each week end (data up to that day only: no look-ahead)."""
    idx = pd.date_range(pd.Timestamp(start), rows[0]["s"].index.max(), freq="W-SUN")
    tot = pd.Series(0, index=idx)
    avail = pd.Series(0, index=idx)
    for r in rows:
        if r["kind"] != "cond" or r["s"].empty:
            continue
        s = r["s"]
        v = s.reindex(idx) if r["freq"] == "W" else s.reindex(s.index.union(idx)).ffill(limit=45).reindex(idx)
        h = (v <= r["tgt"]) if r["op"] == "le" else (v >= r["tgt"])
        tot += h.fillna(False).astype(int)
        avail += v.notna().astype(int)
    return tot, avail


def _cls(px):
    if px is None or np.isnan(px):
        return "na"
    return next(c for lim, c in BC_CLASS if px >= lim - 1e-9)


def _mo(a, b):
    return int(round(abs((pd.Timestamp(b) - pd.Timestamp(a)).days) / 30.44))


def bottom_checklist_html(ind, W, wk, d, itc_shown=True):
    p = ind["price"]
    rows = bc_rows(ind, W, wk, d)
    today = pd.Timestamp(datetime.now(TZ).date())
    lo_live_d, lo_live_v = ind["cycle_low"]
    cols = []
    for pk, lo in zip(PEAKS[-3:-1], BOTTOMS[-2:]):
        lo = pd.Timestamp(lo)
        cols.append(dict(head=f"{lo:%b %Y}", sub=f"lowest close {usd(at(p, lo))}, {lo:%d %b}", t=lo, peak=pd.Timestamp(pk),
                         low=lo, live=False))
    cols.append(dict(head="Now (live)", sub=f"cycle low so far {usd(lo_live_v)}, {lo_live_d:%d %b}", t=None,
                     peak=pd.Timestamp(PEAKS[-1]), low=lo_live_d, live=True))
    for c in cols:
        c["mom"] = {"up": 0, "down": 0, "flat": 0}

    def cell(r, c):
        dt, v = bc_value(r, c["t"])
        stale = c["live"] and dt is not None and (today - dt).days > r["stale"]
        if dt is None or np.isnan(v) or stale:
            why = f"stale since {dt:%d %b}" if stale else ("no data" if r["s"].empty else "no data that far back")
            return "na", f'<div class="bc-cell na"><span class="bc-v">n/a</span><span class="bc-f">{why}</span></div>'
        px = r["prox"](v)
        cl = _cls(px)
        mark = "✓" if cl == "hit" else f"{int(px * 100)}%"
        if r["kind"] == "cond":
            fh = bc_first(r, c["peak"], c["t"] or today)
            if fh is None:
                tag = "not hit this bear yet" if c["live"] else "not hit before the low"
            elif c["live"]:
                tag = f"first {_d(fh, today)}"
                if cl == "hit":
                    st = bc_streak(r)
                    if st is not None and st > fh + pd.Timedelta(days=7):
                        tag = f"since {_d(st, today)}, first {_d(fh, today)}"
            else:
                m = _mo(fh, c["low"])
                tag = f"first {fh:%d %b %Y}" + (f", {m} mo before" if m else ", same month")
        elif not c["live"] and cl == "hit":
            tag = "already at the low"
        else:
            fh = bc_first(r, c["low"] + pd.Timedelta(days=1), (c["low"] + pd.Timedelta(days=400)) if not c["live"] else today)
            if fh is None:
                tag = "not yet since the low" if c["live"] else "none within 13 months"
            else:
                tag = (f"since {fh:%d %b}" if c["live"] else f"first {fh:%b %Y}, {_mo(c['low'], fh)} mo after")
        when = f" ({dt:%d %b})" if c["live"] and (today - dt).days > 2 and r["freq"] == "D" else ""
        if c["live"] and r["freq"] == "W" and dt > ind["last"]:
            when = " (week so far)"
        tcls, trend = bc_trend(r, dt, v, cl == "hit")
        if r["kind"] == "cond" and tcls:
            c["mom"][tcls] += 1
        return cl, (f'<div class="bc-cell {cl}"><span class="bc-v">{r["fmt"](v)}{when}</span>'
                    f'<span class="bc-p">{mark}</span><span class="bc-f">{tag}</span>{trend}</div>')

    has_bal = any(r["name"] == "Balanced price" and not r["s"].empty for r in rows)   # its chart needs Bitview data too
    bal_txt = '<a href="#balanced">balanced price</a>' if has_bal else "balanced price"
    out, group, counts = [], None, [{k: 0 for k in ("hit", "close", "way", "far", "na", "conf")} for _ in cols]
    ncond = sum(r["kind"] == "cond" for r in rows)
    nconf = len(rows) - ncond
    for r in rows:
        if r["group"] != group:
            group = r["group"]
            hint = " (these usually come after the low)" if r["kind"] == "conf" else ""
            out.append(f'<div class="bc-grp">{group}{hint}</div>')
        cells = []
        for i, c in enumerate(cols):
            cl, h = cell(r, c)
            cells.append(h)
            if r["kind"] == "cond":
                counts[i][cl] += 1
            elif cl == "hit":
                counts[i]["conf"] += 1
        out.append(f'<div class="bc-row"><div class="bc-name"><b>{r["name"]}</b><small>target: {r["target"]}</small></div>'
                   + "".join(cells) + "</div>")
    sums = "".join(f'<div class="bc-sum"><b>{k["hit"]} / {ncond}</b><small>{k["close"]} close · {k["way"]} on the way'
                   f'{f" · {k_na} n/a" if (k_na := k["na"]) else ""}<br>recovery: {k["conf"]} / {nconf}</small>'
                   f'<span class="bc-mom">4-week trend<br><span class="up">▲ {c["mom"]["up"]}</span> · '
                   f'<span class="down">▼ {c["mom"]["down"]}</span> · <span class="flat">■ {c["mom"]["flat"]}</span></span></div>'
                   for k, c in zip(counts, cols))
    head = "".join(f'<div class="bc-col"><b>{c["head"]}</b><small>{c["sub"]}</small></div>' for c in cols)

    tot, avail = bc_weekly_hits(rows, "2018-02-04")
    now_n = counts[-1]["hit"]
    def gap(a, b):
        dd = abs((pd.Timestamp(b) - pd.Timestamp(a)).days)
        return f"{dd} days" if dd < 14 else f"{dd // 7} weeks" if dd < 45 else f"{_mo(a, b)} months"

    lead = []
    for c in cols[:-1]:
        lw_ = c["low"] + pd.Timedelta(days=(6 - c["low"].weekday()))   # week end (Sunday) containing the low
        n = int(tot.get(lw_, 0))
        seg = tot[c["peak"]:lw_]
        txt = f"{c['low']:%Y}: {n} in the week of the low"
        early = seg[seg >= n - 1]
        if n > 1 and len(early) and early.index[0] < lw_:
            e0 = early.index[0]
            txt += (f"; {n - 1} already on {e0:%d %b %Y}, {gap(e0, c['low'])} earlier, at {usd(at(p, e0))} "
                    f"({at(p, e0) / at(p, c['low']) - 1:+.0%} vs the low)")
        after = tot[lw_:lw_ + pd.Timedelta(days=120)]
        if after.max() > n:
            txt += f"; it peaked at {int(after.max())} on {after.idxmax():%d %b %Y}, {gap(c['low'], after.idxmax())} after the low"
        lead.append(txt)
    conf_mo = []
    for c in cols[:-1]:
        for r in rows:
            if r["kind"] == "conf":
                fh = bc_first(r, c["low"] + pd.Timedelta(days=1), c["low"] + pd.Timedelta(days=400))
                _, v0 = bc_value(r, c["low"])
                if fh is not None and not r["ok"](v0):
                    conf_mo.append(_mo(c["low"], fh))
    wclose = p.resample("W-SUN").last()["2018-01-01":]
    fig = two_rows((0.55, 0.45))
    fig.add_trace(line(wclose.index, wclose, "Weekly close", TEXT, 1.4, hover="$%{y:,.0f}"), row=1, col=1)
    lows = [c["low"] for c in cols[:-1]]
    fig.add_trace(go.Scatter(x=lows, y=[at(p, x) for x in lows], mode="markers", name="Cycle low",
                             marker=dict(symbol="triangle-up", size=11, color=GREEN, line=dict(color="#000", width=1)),
                             hovertemplate="Low %{y:$,.0f}<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(x=tot.index, y=tot, mode="lines", line=dict(color=BLUE, width=2, shape="hv"),
                             name="Bottom conditions hit", customdata=avail,
                             hovertemplate="Hit: %{y} of %{customdata}<extra></extra>"), row=2, col=1)
    fig.add_hline(y=now_n, row=2, col=1, line=dict(color=TEXT2, width=1, dash="dot"))
    for x in lows:
        fig.add_vline(x=x, line=dict(color=GREEN, width=1, dash="dot"))
    style(fig, height=430)
    tv = [m * 10 ** e for e in range(3, 6) for m in (1, 2, 5)]
    fig.update_yaxes(type="log", tickvals=tv, ticktext=[f"${v / 1e3:g}k" for v in tv], row=1, col=1)
    fig.update_yaxes(range=[0, ncond + 0.5], dtick=2, title_text="rows hit", row=2, col=1)
    k = counts[-1]
    verdict = (f"Today {k['hit']} of {ncond} bottom conditions are hit and {k['close']} more "
               f"{'is' if k['close'] == 1 else 'are'} close. "
               f"At the 2018 low it was {counts[0]['hit']}, at the 2022 low {counts[1]['hit']}. "
               f"Recovery confirmations: {k['conf']} of {nconf}; in 2018 and 2022 they arrived "
               f"{min(conf_mo)}-{max(conf_mo)} months after the low. "
               f"Over the last 4 weeks, {cols[-1]['mom']['up']} conditions moved towards their targets and "
               f"{cols[-1]['mom']['down']} away; in the 4 weeks before the 2018 low it was {cols[0]['mom']['up']} and "
               f"{cols[0]['mom']['down']}, before the 2022 low {cols[1]['mom']['up']} and {cols[1]['mom']['down']}.")
    return f"""<section id="bottom"><h3>Bottom checklist: this bear market next to the 2018 and 2022 lows</h3>
<p class="how">Each cell is the reading <b>on that day</b>: the day of the low for 2018 and 2022, today for the live column.
The percentage is how close it is to the target (100% = hit ✓). "First" is when the row was first hit in that bear market.
Most rows hit months before the actual low, so a high count says "deep bear", not "the low is today".
Every cell also shows the direction against 4 weeks earlier: ▲ moving towards the target (or deeper past it), ▼ moving away
(or weakening after a hit), ■ about the same. Under each total, the 4-week trend counts those arrows for the {ncond} conditions.</p>
<div class="bc-legend"><span class="bc-cell hit">hit</span><span class="bc-cell close">80-99%</span><span class="bc-cell way">50-79%</span><span class="bc-cell far">under 50%</span><span class="bc-cell na">no data</span></div>
<div class="bc"><div class="bc-row bc-headrow"><div class="bc-name"></div>{head}</div>
{''.join(out)}
<div class="bc-row bc-total"><div class="bc-name"><b>Bottom conditions hit</b><small>on that day</small></div>{sums}</div></div>
<p class="verdict plan">{verdict}</p>
<h3>How the count built up before past lows</h3>
{html_fig(fig, "bottom-fig")}
<p class="how">Top: weekly close, green triangles at the 2018 and 2022 lows. Bottom: how many bottom conditions were hit each
week, using only data known that week. Dotted line: today's count. {". ".join(lead)}.</p>
<p class="how">Sources: Coin Metrics (price, MVRV, miner income, hashrate), Bitstamp (volume), alternative.me (Fear &amp; Greed),
FRED (dollar, yields), gold from PAXG on Kraken and, before Oct 2019, monthly averages (so the 2018 gold cell is approximate),
DefiLlama (stablecoins), Bitview (coin days destroyed, for the {bal_txt}). Every row updates
daily; a reading older than its limit shows "stale" instead of a value. Balanced price and MVRV both start from the realised
price: balanced price is the stricter test, not an independent one.
{'Cowen&#39;s ITC risk is shown in its own section (<a href="#itc">ITC risk</a>, from Ben&#39;s ITC plan) and is not one of these rows. ' if itc_shown else ''}The "risk score" row is our own formula from Coin Metrics data (power-law position, Mayer multiple, 1-year return, MVRV,
MVRV Z-score, Puell), not Cowen's, and its values differ from his. Google search interest is left out (no reliable free feed).
Context only: none of these rows triggers a buy or a sell.</p></section>"""


EXIT_JS = Path(__file__).with_name("exit_planner.js")


def exit_planner(ind, btc, macro, low_v, ecb=None):
    """Exit planner: sell in steps through risk bands (0.4-1.0) with a chosen profile and weighting, plus a replay on
    past cycles. Two risk scales: (1) projected - log-even ladder from the cycle low (risk 0) to the peak you type
    (risk 1.0); (2) today - the overall score's price ladder at today's inputs."""
    p = ind["price"]
    lv = [round(x, 2) for x in np.arange(0.40, 1.0001, 0.05)]
    cur = {f"{x:.2f}": None for x in lv}
    for lvl, px in ladder(ind, btc, levels=lv, hi=30, n=1500):
        cur[f"{lvl:.2f}"] = round(px, 2)
    v3 = {y: r for k, y, r in plan_backtest(ind) if k == "sell"}
    cycles = []
    for h, pk, lo in zip(HALVINGS, PEAKS[1:], BOTTOMS):
        h = pd.Timestamp(h)
        days = pd.date_range(h + pd.Timedelta(days=SELL_W0), h + pd.Timedelta(days=SELL_DAY))
        cl = p.reindex(days).ffill()
        sc = ind["score"].reindex(days).ffill()
        brk = bmsb_break(ind, h + pd.Timedelta(days=BREAK_FROM))
        bdate = h + pd.Timedelta(days=SELL_DAY)
        for alt in (brk, near_miss_net(ind, h)["fire"]):
            if alt is not None and alt < bdate:
                bdate = alt
        yr = pd.Timestamp(pk).year
        if cl.isna().any() or yr not in v3:
            continue
        cycles.append(dict(year=yr, low=round(at(p, lo), 4), peak=round(at(p, pk), 2), backstop=round(at(p, bdate), 2),
                           v3=round(v3[yr], 4), close=[round(float(x), 2) for x in cl.values],
                           score=[None if pd.isna(x) else round(float(x), 3) for x in sc.values]))
    eur = None   # ECB reference rate (daily); FRED's copy (about two weeks behind) only if it is fresher
    cands = []
    if ecb is not None and "usd_per_eur" in ecb and ecb["usd_per_eur"].notna().any():
        cands.append((ecb["usd_per_eur"].dropna(), "ECB reference rate"))
    if macro is not None and "DEXUSEU" in macro and macro["DEXUSEU"].notna().any():
        cands.append((macro["DEXUSEU"].dropna(), "FRED copy of the ECB rate (ECB feed behind)"))
    if cands:
        e, src = max(cands, key=lambda c: c[0].index[-1])   # ties keep the ECB feed (listed first)
        eur = dict(rate=round(float(e.iloc[-1]), 4), date=f"{e.index[-1]:%d %b %Y}", src=src)
    data = dict(price=round(float(p.iloc[-1]), 2), low=round(low_v, 2), peak_default=int(round(at(p, PEAKS[-1]), -3)),
                prev_peak=round(at(p, PEAKS[-1]), 2),
                multiples=[round(at(p, pk) / at(p, lo), 1) for lo, pk in zip(BOTTOMS, PEAKS[1:])],
                score_now=round(float(ind["score"].iloc[-1]), 3),
                tops_score=[round(at(ind["score"], pk), 2) for pk in PEAKS[1:]],
                cur=cur, cycles=cycles, eurusd=eur["rate"] if eur else None)
    js = EXIT_JS.read_text().replace("__DATA__", json.dumps(data, separators=(",", ":")))
    seg = lambda k, opts: (f'<div class="seg" data-k="{k}">'  # noqa: E731
                           + "".join(f'<button type="button" data-v="{v}">{t}</button>' for v, t in opts) + "</div>")
    eur_txt = (f"Euro amounts use the {eur['src']} ({eur['rate']:.4f} USD per EUR, {eur['date']}; source: ECB statistics), "
               "so they are today's euros, not 2029's." if eur else "Euro view turns on once the EUR/USD rate is fetched.")
    return f"""<section id="exit"><h3>Exit planner: sell in steps on the way up</h3>
<p class="how">A what-if calculator, not a new rule. Pick how much BTC to sell, a risk profile (where you start selling)
and how to spread the sales. Each profile sells a slice at every risk band from its starting band up to the top band;
the strategy sets the slice sizes. Your actual plan above stays the sell rule.</p>
<div class="xt-controls">
<label>Amount of BTC<input id="xt-amt" type="number" inputmode="decimal" min="0" step="any"></label>
<div class="xt-k">Risk scale</div>{seg("mode", [("proj", "Projected peak"), ("cur", "Today's score bands")])}
<div id="xt-proj-inputs" class="xt-row">
<label>Projected peak ($)<input id="xt-peak" type="number" inputmode="decimal" min="0" step="any"></label>
<label>Cycle low ($) = risk 0<input id="xt-low" type="number" inputmode="decimal" min="0" step="any"></label>
</div>
<div id="xt-helper" class="xt-helper"></div>
<div class="xt-k">Sell at each band's</div>{seg("pos", [("beg", "Beginning"), ("mid", "Middle"), ("top", "Top")])}
<div class="xt-k">Strategy</div>{seg("strat", [("con", "Constant"), ("lin", "Linear"), ("exp", "Exponential")])}
<div class="dim" id="xt-formula"></div>
<div class="xt-k">Show values as</div>{seg("unit", [("usd", "$"), ("eur", "&euro;"), ("pct", "% of coins")])}
</div>
<p class="now" id="xt-summary"></p>
<div class="tablewrap"><table id="xt-table" class="tight xt"></table></div>
<h3>Price at each risk band</h3>
<div class="tablewrap"><table id="xt-bands" class="narrow"></table></div>
<h3>Would it have worked? Past cycles</h3>
<div class="tablewrap"><table id="xt-bt" class="tight xt"></table></div>
<p class="how" id="xt-bt-note"></p>
<p class="dim">Default peak = the 2025 peak close; type your own. {eur_txt} Your inputs are saved only in this
browser on this device and are never sent anywhere. <button type="button" id="xt-reset" class="xt-link">Reset</button></p>
<script>{js}</script></section>"""


# ---------- page ----------
def build():
    d = load()
    btc, fng, macro, bg, lic, status = d["btc"], d["fng"], d["macro"], d["bg"], d["lic"], d["status"]
    cq = d["cq"]
    ind = compute(btc)
    p, last, reg = ind["price"], ind["last"], ind["reg"]
    cz, gold, stables, dvol = d["cz"], d["gold"], d["stables"], d["dvol"]
    PW, PWK = weekly_pa(ind, d.get("ohlc"))
    # Leverage: Coinalyze (summed across the main exchanges, longest history) if present, else BGeometrics.
    lev = {}
    if cz is not None and not cz.empty and "cz_funding" in cz and cz["cz_funding"].notna().sum() > 60:
        fz = (cz["cz_funding"].combine_first(cz["cz_funding_mean"]) if "cz_funding_mean" in cz else cz["cz_funding"]).dropna()
        if fz.abs().median() > 0.002:  # Coinalyze reports percent; keep fractions per 8 hours
            fz = fz / 100
        oi_all = bg["oi_futures"].dropna() if bg is not None and "oi_futures" in bg else None  # all exchanges
        lev = dict(funding=fz, oi=oi_all if oi_all is not None and len(oi_all) > 60 else
                   (cz["cz_oi_usd"].dropna() if "cz_oi_usd" in cz else None),
                   liq_long=cz["cz_liq_long"].dropna() if "cz_liq_long" in cz else None,
                   liq_short=cz["cz_liq_short"].dropna() if "cz_liq_short" in cz else None,
                   src='<a href="https://coinalyze.net/">Coinalyze</a> (funding and liquidations, main exchanges)'
                    + (', BGeometrics (open interest, all exchanges)' if oi_all is not None and len(oi_all) > 60 else ''))
    elif bg is not None and "funding_rate" in bg:
        lev = dict(funding=bg["funding_rate"].dropna(), oi=bg["oi_futures"].dropna() if "oi_futures" in bg else None,
                   liq_long=None, liq_short=None, src="BGeometrics (last 4 years)")
    if lev:
        ind["funding"] = lev["funding"]
    if gold is not None and "paxg_usd" in gold:
        g = gold["paxg_usd"].dropna()
        ind["btc_gold"] = (p / g.reindex(p.index).ffill(limit=7)).dropna()
    if stables is not None and "stable_usd" in stables and "CapMrktCurUSD" in btc:
        st_ = stables["stable_usd"].dropna()
        st_ = st_[st_ > 1e9]  # skip the early years when stablecoins were negligible
        ind["ssr"] = (btc["CapMrktCurUSD"].reindex(st_.index) / st_).dropna()
    body, notes = [], []
    pk = pd.Timestamp(PEAKS[-1])
    low_d, low_v = ind["cycle_low"]

    # Derived BGeometrics series (percent units, stablecoin dominance).
    if bg is not None and not bg.empty:
        if "supply_profit" in bg:
            sp = bg["supply_profit"]
            if sp.median() > 100:  # BTC units: convert to % of supply
                sp = sp / btc["SplyCur"].reindex(bg.index).ffill() * 100
            bg["supply_profit_pct"] = sp
        if "btc_dominance" in bg:
            dom = bg["btc_dominance"] * (100 if bg["btc_dominance"].median() < 1 else 1)
            bg["btc_dom"] = dom
            if "stablecoin_supply" in bg:
                total = btc["CapMrktCurUSD"].reindex(bg.index).ffill() / (dom / 100)
                bg["stable_dom"] = bg["stablecoin_supply"] / total * 100

    def group(gid, title, blurb):
        body.append(f'<h2 class="group" id="{gid}">{title}</h2><p class="gblurb">{blurb}</p>')

    def section(sid, title, how, fig, now=""):
        body.append(f'<section id="{sid}"><h3>{title}</h3><p class="how">{how}</p>{html_fig(fig, sid + "-fig")}'
                    + (f'<p class="now">{now}</p>' if now else "") + "</section>")

    # ===== Overview =====
    sig = signals(ind, bg, fng)
    n_low = sum(r["zone"] == "low" for r in sig)
    n_top = sum(r["zone"] == "top" for r in sig)
    sc = float(ind["score"].iloc[-1])
    lows_sc = [at(ind["score"], x) for x in REF_LOWS]
    tops_sc = [at(ind["score"], x) for x in REF_TOPS]
    zone_txt = ("in the zone where the last three cycle lows formed" if sc <= LOW_ZONE else
                "in the zone where the last three cycle tops formed" if sc >= TOP_ZONE else "between past lows and tops")
    prev_sc = float(ind["score"].iloc[-2]) if len(ind["score"]) > 1 else sc
    chg = f"Since the previous day: price {p.iloc[-1] / p.iloc[-2] - 1:+.1%}, overall score {prev_sc:.2f} → {sc:.2f}."
    verdict = (f"Overall score {sc:.2f}: {zone_txt} (lows {min(lows_sc):.2f}-{max(lows_sc):.2f}, "
               f"tops {min(tops_sc):.2f}-{max(tops_sc):.2f}). {(ind['score'] < sc).mean():.0%} of days since "
               f"{ind['score'].index[0]:%Y} scored lower. {n_low} of {len(sig)} readings are at or below "
               f"their past-low levels; {n_top} at past-top levels.")
    tiles = [("Price", usd(p.iloc[-1]), f"close {last:%d %b %Y}"),
             ("From all-time high", f"{ind['drawdown'].iloc[-1]:.0%}", f"peak {usd(at(p, pk))}, {pk:%d %b %Y}"),
             ("Days since peak", f"{ind['days_since_peak']}", "past lows: day " + ", ".join(map(str, cycle_windows(ind)["lag"]))),
             ("Days since halving", f"{ind['days_since_halving']}", "past lows: day " + ", ".join(map(str, cycle_windows(ind)["low_d"]))),
             ("Low since peak", usd(low_v), f"close {low_d:%d %b %Y}"),
             ("Next halving (est.)", f"{ind['days_to_halving']} days", f"~{ind['next_halving']:%d %b %Y}")]
    mon_rows0, mon0 = cycle_monitor(ind, fng, bg)
    tiles.append(("Cycle-break monitor", f"{mon0['breaks']} broken", f"{mon0['watch']} on watch, mode {mon0['mode']}"))
    if fng is not None and not fng.empty:
        tiles.append(("Fear & Greed", f"{int(fng['value'].iloc[-1])}", f"{fng['value_classification'].iloc[-1]}"))
    if "realised" in ind:
        tiles.append(("Realised price", usd(ind["realised"].iloc[-1]), f"MVRV {ind['mvrv'].iloc[-1]:.2f}"))
    itc_sec, itc_tile = itc_html(ind, d, status)   # Into The Cryptoverse BTC risk (context only)
    second = second_source(DATA, datetime.now(timezone.utc).date())   # Coin Metrics' MVRV and Puell against Bitview
    if itc_tile:
        tiles.append(itc_tile)

    chip = {"low": '<span class="chip low">● Past-low zone</span>',
            "top": '<span class="chip top">▲ Past-top zone</span>',
            "mid": '<span class="chip mid">– Between</span>'}
    sig_rows = "".join(f'<tr><td>{r["name"]}<br>{chip[r["zone"]]}</td><td class="num now">{r["now"]}</td>'
                       f'<td class="num">{r["lows"]}</td><td class="num">{r["tops"]}</td></tr>' for r in sig)
    lad = ladder(ind, btc)
    lad_rows = "".join(f'<tr><td class="num">{lvl:.2f}</td><td class="num">{usd(px)}</td>'
                       f'<td class="num">{px / p.iloc[-1] - 1:+.0%}</td></tr>' for lvl, px in lad)
    nh = ind["next_halving"]
    cur_buy = buy_steps(ind, HALVINGS[-1], lad)
    nxt_sell = exit_steps(ind, nh)
    nxt_buy = buy_steps(ind, nh, lad)
    bt = plan_backtest(ind)
    sells_bt = ", ".join(f"{y} {r:.0%}" for k, y, r in bt if k == "sell")
    buys_bt = ", ".join(f"{y} {r:.2f}x" for k, y, r in bt if k == "buy")
    sr = sell_reality(ind)
    gap = (sr["low_clock"] - sr["halving_clock"]).days
    reality_html = f"""<div class="verdict plan"><b>Reality check (audit, Dec 2026).</b> The price levels have stopped firing:
the peak 20-week multiple fell from {sr['mult'][0]:.1f}x (2013) to {sr['mult'][1]:.1f}x, {sr['mult'][2]:.2f}x and
{sr['mult'][3]:.2f}x (2025), so 2021 and 2025 sold on the date. In practice this is a date rule. On past cycles it got
{sr['on']:.0%} of the peak close with the top on time, but about {sr['stress']:.0%} on average if the top came up to 60 days
early or late (worst {sr['worst']:.0%}). Two clocks for the next top: <b>halving clock</b> (halving + {SELL_DAY} days, what
the rule uses) {sr['halving_clock']:%d %b %Y}; <b>low clock</b> (cycle low + {sr['low_days']:,} days; the last three tops
came {', '.join(f'{x:,}' for x in sr['lp'])} days after their lows) {sr['low_clock']:%d %b %Y}, from the low so far on
{sr['low_date']:%d %b %Y}. Gap: {abs(gap)} days. Decision point at the 2028 halving: if the low still holds and the
clocks still differ by more than about 3 weeks, split the date sale between them.</div>"""
    wkl = ind["weekly"].dropna().iloc[-1]
    band_txt = "above" if wkl["close"] > max(wkl["sma20w"], wkl["ema21w"]) else (
        "below" if wkl["close"] < min(wkl["sma20w"], wkl["ema21w"]) else "inside")
    done_buy = sum(st["share"] for st in cur_buy if st["fired"])
    nxt_open = nxt_sell[0]["opens"]
    cw = cycle_windows(ind)
    fmt = lambda xs: ", ".join(str(x) for x in xs)  # noqa: E731
    lag_now = (low_d - pk).days
    cur_low_txt = (f"This cycle's low so far ({usd(low_v)}, {low_d:%d %b %Y}) came {lag_now} days after the top, "
                   + ("later than any past low, so lows are less punctual than tops."
                      if lag_now > max(cw["lag"]) else "inside the past range."))
    t0, t1 = cw["top"]
    l0, l1 = cw["low"]
    sl = nxt_sell
    timing = f"""<div class="tablewrap"><table class="plan timing"><thead><tr><th>Next cycle</th><th>Past cycles point to</th><th>The plan acts</th></tr></thead><tbody>
<tr><td><b>Top</b></td><td>{t0:%d %b} to {t1:%d %b %Y}<br><span class="dim">{fmt(cw["top_d"])} days after the last three halvings</span></td>
<td>50% at {BUBBLE_1}x and 50% at {BUBBLE_2}x the 20-week average; after a {NET_ARM}x reading, a {NET_DROP:.0%} drop
sells the rest; anything unsold goes on {sl[-1]["latest"]:%d %b %Y} (day {SELL_DAY})</td></tr>
<tr><td><b>Low</b></td><td>{l0:%d %b} to {l1:%d %b %Y}<br><span class="dim">{fmt(cw["lag"])} days after the last three tops</span></td>
<td>Buy plan v2: weekly buys (1-5 units) plus four signal buys from {nxt_buy[0]["opens"]:%d %b %Y}; anything
unbought on {nxt_buy[-1]["latest"]:%d %b %Y}</td></tr>
</tbody></table></div>
<p class="how">Dates count from the next halving (~{nh:%d %b %Y}, {ind["nh_kind"]}) and update daily. The sell day is
the plan's main action; the buy-back last date is only a backstop.</p>"""
    e = cw["ext_max"]
    ext_txt = (f"Blow-offs reached {e[0]:.1f}x and {e[1]:.1f}x the 20-week average in the 2013 and 2017 sell windows; "
               f"2021 and 2025 only reached {e[2]:.1f}x and {e[3]:.1f}x, so the date is the likely seller next time.")
    mon_rows, mon = cycle_monitor(ind, fng, bg)
    mode_banner = (f'<p class="verdict{"" if mon["mode"] == "intact" else " alarm"}">Cycle-break monitor: '
                   f'{MODE_TEXT[mon["mode"]]} ({mon["breaks"]} broken, {mon["watch"]} on watch of {mon["tests"]} tests; '
                   '<a href="#monitor">details</a>)</p>')
    nm_next = near_miss_net(ind, nh)
    net_txt = (f"Armed on {nm_next['armed_on']:%d %b %Y}: sells the rest at or below {usd(nm_next['stop'])} "
               f"({NET_DROP:.0%} under the high of {usd(nm_next['high'])})." if nm_next["armed"] and nm_next["fire"] is None
               else f"Fired on {nm_next['fire']:%d %b %Y}." if nm_next["fire"] is not None else "Not armed.")
    plan_html = f"""<section id="plan-top">
<p class="verdict plan">Rule of the plan: when a step's trigger hits <b>or</b> its latest date arrives, act on that
step. No waiting for a better price. You get an email for each step.</p>
{mode_banner}
<h3>When: past cycles versus the plan</h3>
{timing}
<h3>Now: re-entry after the 2025 top ({done_buy}% of the buy plan triggered)</h3>
{plan_table(cur_buy)}
<h3>Next: sell all BTC at the top (blow-off levels, else day {SELL_DAY})</h3>
<p class="how">Half sells if price reaches {BUBBLE_1}x its 20-week average and half at {BUBBLE_2}x, from
{nxt_open:%b %Y}. Whatever is left sells on day {SELL_DAY} (~{nxt_sell[-1]["latest"]:%d %b %Y}), the average of the last
three tops ({fmt(cw["top_d"])} days after their halvings). A weekly trend break after day {BREAK_FROM} sells everything
left, in case the top comes early (2013 topped on day 371). Near-miss net (rule v3.1): once price reaches
{NET_ARM}x its 20-week average inside the window, a daily close {NET_DROP:.0%} below the highest close since sells
everything left, in case a blow-off tops just short of {BUBBLE_1}x. {net_txt} {ext_txt}
A price target may bring a step forward, never hold it back.</p>
{reality_html}
{plan_table(nxt_sell)}
<h3>Then: buy back at the following bear market low (buy plan v2)</h3>
<p class="how">Buy window {nxt_buy[0]["opens"]:%d %b %Y} to {nxt_buy[-1]["latest"]:%d %b %Y} (the second half of the
2030 midterm year into early 2031). Past lows came {fmt(cw["low_d"])} days after a halving. {cur_low_txt}
Half the buy money goes in weekly buys, half in the four signal buys below (12.5% each). Details and the
back-test: <a href="#buyplan">buy plan v2</a>.</p>
{plan_table(nxt_buy)}
</section>"""
    plan_status = (f"Price is {ind['ext20w'].iloc[-1]:.2f}x its 20-week average; the last weekly close is {band_txt} "
                   f"the support band. Replayed on past cycles, the sell steps averaged {sells_bt} of the peak close "
                   f"(top on time; about {sr['stress']:.0%} on average if the top came up to 60 days early or late) "
                   f"and the buy steps {buys_bt} the cycle low.")
    zone_note = (f"Green zone (score up to {LOW_ZONE}): where the last three lows formed. Red zone (from {TOP_ZONE}): "
                 "where the last three tops formed.")
    overview = f"""
<section id="overview">
<div class="gauges">{html_fig(gauges(ind), "gauges-fig")}</div>
<p class="verdict">{verdict}</p>
<p class="now">{chg}</p>
<p class="how">{zone_note}</p>
<div class="tiles">{''.join(f'<div class="tile"><div class="k">{k}</div><div class="v">{v}</div><div class="s">{s}</div></div>' for k, v, s in tiles)}</div>
<h3>Signals versus past cycles</h3>
<p class="how">Each reading now, and its values on the days of the last three cycle lows (Jan 2015, Dec 2018,
Nov 2022) and tops (Dec 2017, Nov 2021, Oct 2025). Supply in profit, NUPL and stablecoin dominance only
cover the 2022 low and 2025 top.</p>
<div class="tablewrap"><table><thead><tr><th>Reading</th><th>Now</th><th>Past lows</th><th>Past tops</th></tr></thead>
<tbody>{sig_rows}</tbody></table></div>
<h3>Price at each score level today</h3>
<p class="how">What BTC would need to trade at today for the overall score to reach each level (every input moves
with price). Levels drift as time passes. For planning limit orders, not a forecast.</p>
<div class="tablewrap"><table class="narrow"><thead><tr><th>Score</th><th>BTC price</th><th>vs now</th></tr></thead>
<tbody>{lad_rows}</tbody></table></div>
</section>"""
    body.append(overview)

    # ===== Plan =====
    group("plan", "Plan: sell the top, buy the low", "Dated, rule-based steps so the decision is made in advance. "
          "Each step fires on its trigger or on its latest date, whichever comes first.")
    body.append(plan_html)
    section("planchart", "Plan timeline",
            "Blue: price. Grey: 20-week average. Red lines: the two blow-off sell levels (2.5x and 3.1x the 20-week "
            "average); they move with the average. Light shading: the buy windows "
            "(green) and the sell window (red). Darker bands: where the last three tops and lows landed, timed from "
            "the next halving. Triangles: steps already triggered.",
            plan_fig(ind, cur_buy, nxt_sell, nxt_buy), plan_status)
    section("replay", "The same rules on past cycles",
            "Each line is a past cycle, as a multiple of its peak close, by days after its halving. Red triangles: "
            "where the sell steps fired. Green triangles: where the buy steps fired. This is what following the "
            "plan mechanically would have done.", replay_fig(ind),
            f"Sell steps averaged {sells_bt} of the peak close; buy steps averaged {buys_bt} the cycle low.")
    body.append(exit_planner(ind, btc, macro, low_v, d.get("ecb")))
    body.append(buy_plan_html(ind, PW, nh, nxt_buy))
    body.append(bottom_checklist_html(ind, PW, PWK, d, itc_shown=bool(itc_sec)))
    group("pa", "Price action", "Weekly candles with the bull market support band and the long weekly averages: "
          "what price itself is doing, next to the valuation and on-chain readings.")
    body.append(price_action_html(ind, PW, PWK, last))
    body.append(profile_html(d.get("ohlc"), PW, PWK, p))

    # ===== Cycle-break monitor =====
    group("monitor", "Cycle-break monitor", "Is the four-year cycle still behaving as it did? Each test compares this "
          "cycle with the last three. You get an email when a test turns red or the mode changes.")
    mrows = "".join(f'<tr><td><b>{r["name"]}</b><br>{STATUS_CHIP[r["status"]]}</td><td>{r["now"]}<br>'
                    f'<span class="dim">{r["rule"]}</span></td></tr>' for r in mon_rows)
    br = break_rule(PW)
    br_last = br["ev"][-1] if br["ev"] else None
    br_pos = ("in BTC" if br["inpos"] else "in cash") + (f" since {br_last[1]:%d %b %Y} ({br_last[0]} at {usd(br_last[2])}, "
                                                         f"{br_last[3]})" if br_last else "")
    break_html = f"""<div class="verdict plan"><b>If break mode turns on: the 50-week rule.</b> Keep a 25% core. The other
75% sells on the first weekly close below the 50-week average and buys back on a weekly close above it, or earlier if the
score falls to {BREAK_VALUE}. Now: weekly close {usd(br['close'])}, {_neg(f"{br['close'] / br['ma'] - 1:+.0%}")} vs the 50W
({usd(br['ma'])}); the rule's position: {br_pos}. Replayed on 2013-{br['date']:%Y} with the point-in-time score, it ended
with {br['total']:.1f}x the BTC of just holding ({br['trades']} trades; each 4-year period
{min(br['per']):.2f}-{max(br['per']):.2f}x). Only used in break mode: while the cycle holds, the date plan above does
better (about 3.5x per cycle).</div>"""
    body.append(f"""<section id="monitor-table">{mode_banner}
{break_html}
<div class="tablewrap"><table class="plan timing"><thead><tr><th>Test</th><th>Now, and what counts as a break</th></tr></thead>
<tbody>{mrows}</tbody></table></div>
<h3>What to do</h3>
<div class="tablewrap"><table class="plan timing"><tbody>
<tr><td><b>0 broken</b><br>{STATUS_CHIP["ok"]}</td><td>{MODE_TEXT["intact"]} Amber tests are early warnings only.</td></tr>
<tr><td><b>1-2 broken</b><br>{STATUS_CHIP["watch"]}</td><td>Caution. The plan still runs; check the red tests
monthly and add no money outside the plan.</td></tr>
<tr><td><b>3+ broken</b><br>{STATUS_CHIP["break"]}</td><td>Cycle-break mode. Dates no longer act on their own: sell only
on the blow-off or trend-break triggers, buy only on valuation triggers, keep 25% of your BTC as a core you don't sell,
and spread any buying over at least four months.</td></tr>
<tr><td><b>Broke upwards</b></td><td>Shallow bear, early new high, no capitulation: follow the trend. Hold while the weekly close
stays above the 20W/21W band; sell on the first close below it.</td></tr>
<tr><td><b>Broke downwards</b></td><td>New lows after day 540, price stuck under the power-law bands: buy in small, equal
monthly amounts; never average down with borrowed money.</td></tr>
<tr><td><b>Always</b></td><td>Spot only. No leverage, no loans against BTC, in any mode.</td></tr>
</tbody></table></div>
<p class="how">Not automated (check quarterly): whether liquidity rather than the halving is leading price.</p></section>""")
    mh = monitor_history(ind, fng)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05, row_heights=[0.55, 0.45])
    pw = p.resample("W-SUN").last()[mh.index[0]:]
    fig.add_trace(line(pw.index, pw, "BTC price", BLUE, 1.6), row=1, col=1)
    fig.add_trace(go.Bar(x=mh.index, y=mh["breaks"], name="Broken (red)", marker=dict(color=RED, line=dict(width=0)),
                         hovertemplate="Red tests: %{y}<extra></extra>"), row=2, col=1)
    fig.add_trace(go.Bar(x=mh.index, y=mh["watch"], name="On watch (amber)", marker=dict(color="#d28e05", line=dict(width=0)),
                         hovertemplate="Amber tests: %{y}<extra></extra>"), row=2, col=1)
    style(fig, height=460)
    fig.update_layout(barmode="stack", bargap=0)
    fig.update_yaxes(type="log", row=1, col=1, **log_ticks(pw))
    fig.update_yaxes(title_text="tests", row=2, col=1, dtick=1)
    hline(fig, 3, "3 red = cycle-break mode", row=2)
    for pk_ in PEAKS[2:]:
        fig.add_vline(x=pd.Timestamp(pk_), line=dict(color=NEUTRAL, width=1, dash="dot"))
    n3, n1 = int((mh["breaks"] >= 3).sum()), int((mh["breaks"] >= 1).sum())
    section("monitor-history", "The monitor replayed on past cycles",
            "Each week since mid-2015, the same tests using only data known that week (the all-time high so far stands "
            "in for the top). Bottom: how many tests were red and amber. Few red weeks in normal cycles means the tests "
            "don't cry wolf. Dotted lines: cycle tops.", fig,
            f"{len(mh)} weeks replayed: {n3} with 3 or more red (cycle-break mode), {n1} with any red test. "
            f"Now: {int(mh['breaks'].iloc[-1])} red, {int(mh['watch'].iloc[-1])} amber.")

    # ===== Valuation =====
    group("valuation", "Valuation", "Where price sits against its long-term trend and averages.")
    if not ind["score"].empty:
        fig = two_rows()
        fig.add_trace(line(thin(p).index, thin(p), "Price", BLUE), row=1, col=1)
        for s, n, c in ((ind["price_score"], "Price score", ORANGE), (ind.get("chain_score"), "On-chain score", AQUA)):
            if s is not None:
                fig.add_trace(line(thin(s).index, thin(s), n, c, 1.4, hover="%{y:.2f}"), row=2, col=1)
        style(fig, height=460)
        fig.update_yaxes(type="log", **log_ticks(p.values), row=1, col=1)
        fig.update_yaxes(range=[0, 1], row=2, col=1)
        hline(fig, LOW_ZONE, f"{LOW_ZONE}", row=2)
        hline(fig, TOP_ZONE, f"{TOP_ZONE}", row=2)
        parts = pd.concat([ind["price_parts"].iloc[-1], ind["chain_parts"].iloc[-1] if "chain_parts" in ind
                           else pd.Series(dtype=float)]).dropna()
        section("scores", "Price and on-chain scores (0-1)",
                "Each input ranked against all earlier history, then averaged. Price: power-law quantile, Mayer "
                "multiple, 1-year ROI. On-chain: MVRV, MVRV Z-score, Puell multiple. Past cycle lows read 0.05-0.10 "
                "and tops 0.6-0.95 (this dashboard's own formula). Cowen's risk uses another formula and scale, so "
                "compare each number only with its own past.",
                fig, "Inputs now: " + ", ".join(f"{k} {v:.2f}" for k, v in parts.items()) + ".")
    if itc_sec:
        body.append(itc_sec)

    fig = go.Figure()
    for col, name, color, dash in (("hi2", "+2 SD", RED, "dot"), ("hi1", "+1 SD", RED, "dash"),
                                   ("fair", "Fair value", NEUTRAL, None), ("lo1", "-1 SD", GREEN, "dash"),
                                   ("lo2", "-2 SD", GREEN, "dot")):
        fig.add_trace(line(thin(reg[col]).index, thin(reg[col]), name, color, 1.3, dash))
    fig.add_trace(line(thin(p).index, thin(p), "Price", BLUE, 2))
    style(fig, height=400, log=True, ytitle="USD")
    zz = ind["resid"] / ind["resid"].std()
    z_tops = ", ".join(f"{at(zz, x):+.1f}" for x in PEAKS[1:])
    z_lows = ", ".join(f"{at(zz, x):+.1f}" for x in BOTTOMS[1:])
    section("regression", "Power-law (log regression) bands",
            "Log price against log time since 2009, fitted to all history, with bands one and two standard deviations "
            f"away, extended 18 months ahead. Distance from the line in standard deviations: tops {z_tops}; lows "
            f"{z_lows}; now {zz.iloc[-1]:+.1f}. Tops shrink and lows sit deeper, so the line may be too steep for "
            "today's market: a reading far below it means the model is stretched as much as that BTC is cheap.",
            fig, f"Now {usd(p.iloc[-1])} ({ind['vs_fair'].iloc[-1]:+.0%} vs fair value {usd(reg['fair'][last])}); "
                 f"-1 SD {usd(reg['lo1'][last])}, -2 SD {usd(reg['lo2'][last])}.")

    qb = ind["qbands"]
    fig = go.Figure()
    qcol = {0.01: GREEN, 0.05: GREEN, 0.25: NEUTRAL, 0.5: NEUTRAL, 0.75: NEUTRAL, 0.95: RED, 0.99: RED}
    qdash = {0.01: "dot", 0.05: "dash", 0.25: "dot", 0.5: None, 0.75: "dot", 0.95: "dash", 0.99: "dot"}
    for q in QS_SHOW:
        fig.add_trace(line(thin(qb[q]).index, thin(qb[q]), f"{int(q * 100)}% band", qcol[q], 1.2, qdash[q]))
    fig.add_trace(line(thin(p).index, thin(p), "Price", BLUE, 2))
    style(fig, height=420, log=True, ytitle="USD")
    fig.update_layout(showlegend=False, margin=dict(r=38))
    for q in (0.01, 0.5, 0.99):  # label key bands at their right end instead of a long legend
        fig.add_annotation(x=qb.index[-1], y=np.log10(qb[q].iloc[-1]), text=f"{int(q * 100)}%", showarrow=False,
                           xanchor="left", font=dict(size=10, color=TEXT2))
    qnow = ind["qpos"].iloc[-1]
    section("quantiles", "Power-law quantile bands",
            "Quantile regression of log price on log time: each band is the line that a given share of weekly closes "
            "sits below (1% to 99%). Upper bands rise more slowly than lower ones, which is diminishing returns. "
            "Bands shown: 1, 5, 25, 50, 75, 95 and 99%. Tops reached the 99%, 99%, 95% and 75% bands.", fig,
            f"Now at quantile {qnow:.2f}" + (" (below the 1% band, lower than any past low by this measure)."
                                             if qnow < 0.01 else ".") +
            f" 1% band {usd(qb[0.01][last])}, 50% band {usd(qb[0.5][last])}.")

    ex = ind["ext20w"].dropna()
    ex = ex[ex.index >= "2012-01-01"]
    fig = go.Figure()
    fig.add_trace(line(thin(ex).index, thin(ex), "Price / 20-week average", ORANGE, hover="%{y:.2f}x"))
    style(fig, log=True, ytitle="x 20W average")
    hline(fig, 1, "1x")
    hline(fig, BLOWOFF, f"{BLOWOFF}x blow-off", pos="top right")
    hline(fig, BUBBLE_1, f"{BUBBLE_1}x sell 50%", pos="top right")
    hline(fig, BUBBLE_2, f"{BUBBLE_2}x sell 50%", pos="top right")
    section("bubble", "Short-term bubble risk",
            "Price divided by its 20-week (140-day) average. Blow-off tops stretched far above it (4.7x in 2013, 3.1x "
            "in 2017); the 2021 and 2025 tops only reached 1.46x and 1.11x.", fig,
            f"Now {ex.iloc[-1]:.2f}x.")
    # Blow-off check: what a blow-off looks like now vs past tops, and what the plan does about it.
    r30 = p / p.shift(30) - 1
    tops = [pd.Timestamp(x) for x in PEAKS[1:]]
    f30 = fng["value"].astype(float).rolling(30).mean() if fng is not None and not fng.empty else None
    avg20_now = float(p.iloc[-1] / ex.iloc[-1])
    net_past = [(pd.Timestamp(pk).year, near_miss_net(ind, h)["armed"]) for h, pk in zip(HALVINGS, PEAKS[1:])]
    win_open = nh + pd.Timedelta(days=SELL_W0)
    net_now = (f'FIRED<br><span class="dim">{nm_next["fire"]:%d %b %Y}: sell the rest</span>' if nm_next["fire"] is not None else
               f'SET: sell below {usd(nm_next["stop"])}<br><span class="dim">since {nm_next["armed_on"]:%d %b %Y}</span>'
               if nm_next["armed"] else
               f'Not set<br><span class="dim">window opens {win_open:%b %Y}</span>' if last < win_open else "Not set")
    brow = [("Price vs 20-week average", f"{ex.iloc[-1]:.2f}x", ", ".join(f"{at(ind['ext20w'], t):.1f}x" for t in tops)),
            ('Sell levels today: 2.2x / 2.5x / 3.1x<br><span class="dim">move with the 20-week average</span>',
             " / ".join(f"${x * avg20_now / 1000:,.0f}k" for x in (NET_ARM, BUBBLE_1, BUBBLE_2))
             + f'<br><span class="dim">{NET_ARM * avg20_now / p.iloc[-1] - 1:+.0%} to 2.2x</span>',
             "window highs: " + ", ".join(f"{x:.1f}x" for x in cycle_windows(ind)["ext_max"])),
            ('Near-miss net<br><span class="dim">2.2x, then a 20% drop</span>', net_now,
             "set in " + (", ".join(str(y) for y, s in net_past if s) or "none")),
            ("Price change over 30 days", f"{r30.iloc[-1]:+.0%}", ", ".join(f"{at(r30, t):+.0%}" for t in tops)),
            ("Mayer multiple", f"{ind['mayer'].iloc[-1]:.2f}", ", ".join(f"{at(ind['mayer'], t):.1f}" for t in tops))]
    if f30 is not None:
        brow.append(("Fear & Greed, 30-day", f"{f30.iloc[-1]:.0f}",
                     ", ".join("n/a" if np.isnan(at(f30, t)) else f"{at(f30, t):.0f}" for t in tops)))
    if lev:
        fr7 = lev["funding"].rolling(7).mean()
        brow.append(("Funding rate per 8h, 7-day avg", f"{fr7.iloc[-1]:.3%}",
                     ", ".join("n/a" if t < fr7.dropna().index[0] else f"{at(fr7, t):.3%}" for t in tops)))
    if dvol is not None and "dvol" in dvol:
        dv = dvol["dvol"].dropna()
        brow.append(("Options implied volatility (DVOL)", f"{dv.iloc[-1]:.0f}",
                     ", ".join("n/a" if t < dv.index[0] else f"{at(dv, t):.0f}" for t in tops)))
    elif CQ_PUBLIC and cq is not None and not cq.empty and "cq_funding_funding_rates" in cq:
        fr7 = cq["cq_funding_funding_rates"].dropna().rolling(7).mean()
        brow.append(("Funding rate, 7-day avg (CryptoQuant)", f"{fr7.iloc[-1]:.4f}", "history builds from Dec 2026"))
    today_ = pd.Timestamp(datetime.now(timezone.utc).date())
    in_win = any(pd.Timestamp(h) + pd.Timedelta(days=SELL_W0) <= today_ <= pd.Timestamp(h) + pd.Timedelta(days=SELL_DAY)
                 for h in HALVINGS + [nh])
    trades = blowoff_trades(ind, 2.0, 1.6) + blowoff_trades(ind, 1.6, 1.3)
    wins = [x for _, _, x in trades if x > 0]
    losses = [x for _, _, x in trades if x <= 0]
    state_txt = ("Blow-off under way" if ex.iloc[-1] >= BLOWOFF else "Heating up" if ex.iloc[-1] >= 1.6 else "No blow-off")
    act = (f"Inside the sell window: 50% sells at {BUBBLE_1}x and 50% at {BUBBLE_2}x; after a {NET_ARM}x reading a "
           f"{NET_DROP:.0%} drop from the high sells the rest; anything left goes on day {SELL_DAY} or on a trend break."
           if in_win else
           f"Outside the sell window: hold, don't trade it. Trimming past blow-offs outside the window and buying back at "
           f"the 20-week average gained BTC in {len(wins)} of {len(trades)} tests (+{min(wins):.0%} to +{max(wins):.0%}) "
           f"and lost in {len(losses)} ({max(losses):.0%} to {min(losses):.0%}), before Finnish tax on each sale.")
    body.append(f"""<section id="blowoff"><h3>Blow-off check: {state_txt}</h3>
<p class="how">A blow-off is a near-vertical final run: price far above its averages, a big 30-day gain and extreme
greed. Past tops shown in order 2013, 2017, 2021, 2025.</p>
<div class="tablewrap"><table><thead><tr><th>Reading</th><th>Now</th><th>At past tops</th></tr></thead><tbody>
{"".join(f'<tr><td>{a}</td><td class="num now">{b_}</td><td class="num">{c}</td></tr>' for a, b_, c in brow)}
</tbody></table></div><p class="now">{act}</p></section>""")

    cut = last - pd.Timedelta(days=8 * 365)
    fig = go.Figure()
    for s, n, c in ((ind["sma200d"], "200D SMA", ORANGE), (ind["sma50w"], "50W SMA", AQUA),
                    (ind["sma200w"], "200W SMA", YELLOW), (p, "Price", BLUE)):
        s = s[cut:]
        fig.add_trace(line(s.index, s, n, c, 2 if n == "Price" else 1.6))
    style(fig, log=True, ytitle="USD")
    section("ma", "Long moving averages",
            "200-day, 50-week and 200-week averages. Cycle lows have usually come near or below the 200-week line.",
            fig, f"200D {usd(ind['sma200d'].iloc[-1])}, 50W {usd(ind['sma50w'].iloc[-1])}, 200W "
                 f"{usd(ind['sma200w'].iloc[-1])} (price {ind['vs_200w'].iloc[-1]:+.0%} vs 200W).")

    if SPX_PUBLIC and lic is not None and "SP500" in lic:
        spx = lic["SP500"].dropna()
        ratio = (p.reindex(spx.index) / spx).dropna()
        fig = go.Figure()
        fig.add_trace(line(ratio.index, ratio, "BTC / S&P 500", MAGENTA, hover="%{y:.2f}"))
        style(fig, log=True, ytitle="BTC in S&P 500 units")
        section("btcspx", "Bitcoin against the S&P 500",
                "BTC price divided by the S&P 500 index. Rising means Bitcoin is outperforming US stocks. "
                "Data: FRED (S&P Dow Jones Indices).", fig,
                f"Now {ratio.iloc[-1]:.2f} ({ratio.iloc[-1] / at(ratio, ratio.index[-1] - pd.Timedelta(days=365)) - 1:+.0%} "
                f"over a year).")

    if "btc_gold" in ind:
        bgd = ind["btc_gold"]
        fig = go.Figure()
        fig.add_trace(line(bgd.index, bgd, "BTC in ounces of gold", YELLOW, hover="%{y:,.1f} oz"))
        style(fig, log=True, ytitle="ounces of gold per BTC")
        pts = [(f"{pd.Timestamp(x):%b %Y} {'top' if x in PEAKS else 'low'}", at(bgd, x)) for x in sorted(PEAKS[-2:] + BOTTOMS[-1:])
               if pd.Timestamp(x) >= bgd.index[0]]
        section("btcgold", "Bitcoin priced in gold",
                "How many troy ounces of gold one BTC buys. Rising means Bitcoin is beating gold. Gold price: PAXG "
                "(a token backed by one ounce of gold) on Kraken, weekly before the last two years.", fig,
                f"Now {bgd.iloc[-1]:,.1f} oz" + ("; " + ", ".join(f"{a} {v:,.1f} oz" for a, v in pts) if pts else "")
                + f" (data from {bgd.index[0]:%b %Y}).")

    # ===== On-chain =====
    group("onchain", "On-chain", "What holders paid for their coins, and how much of the market is in profit.")
    if "mvrv" in ind:
        rp, mv, z = ind["realised"], ind["mvrv"], ind["mvrv_z"]
        fig = two_rows()
        fig.add_trace(line(thin(rp).index, thin(rp), "Realised price", ORANGE), row=1, col=1)
        fig.add_trace(line(thin(p).index, thin(p), "Price", BLUE), row=1, col=1)
        fig.add_trace(line(thin(mv).index, thin(mv), "MVRV", AQUA, hover="%{y:.2f}"), row=2, col=1)
        style(fig, height=440)
        fig.update_yaxes(type="log", **log_ticks(p.values), row=1, col=1)
        hline(fig, 1, "MVRV 1", row=2)
        section("realised", "Realised price and MVRV",
                "Realised price is the average price at which every coin last moved: the market's cost basis. MVRV is "
                "price divided by it; below 1 the average holder is at a loss. Past lows came at 0.7-0.8.",
                fig, f"Realised price {usd(rp.iloc[-1])}, MVRV {mv.iloc[-1]:.2f} ({mv.index[-1]:%d %b %Y})."
                + (f" Second source (Bitview) {second['text']}." if second["state"] == "ok" else ""))
        fig = go.Figure()
        fig.add_trace(line(thin(z).index, thin(z), "MVRV Z-score", MAGENTA, hover="%{y:.2f}"))
        style(fig, ytitle="Z")
        hline(fig, 0, "0")
        section("mvrvz", "MVRV Z-score",
                "How far market value sits above realised value, in standard deviations. Cycle lows came below 0.",
                fig, f"Now {z.iloc[-1]:.2f}.")

    bv = d.get("bitview")
    if bv is not None and {"realised", "supply"} <= set(ind):
        fig, now_ = balanced_parts(ind, btc, bv)
        section("balanced", "Balanced price",
                "Realised price minus transferred price: what holders paid for their coins, less what they have already "
                "spent, weighted by how long coins were held. Bear markets have ended at or below this line. It is a slow "
                "model, not a floor. Context only: a row in the <a href=\"#bottom\">bottom checklist</a>, not used by the "
                "score, the plan or alerts. Data: coin days destroyed "
                "from Bitview, price and supply from Coin Metrics.", fig, now_)
    if bg is not None and not bg.empty:
        cols = set(bg.columns)
        if {"sth_realized_price", "lth_realized_price", "terminal_price"} & cols:
            start = bg.index.min()
            fig = go.Figure()
            for col, name, color, dash in (("terminal_price", "Terminal price (top model)", RED, "dash"),
                                           ("lth_realized_price", "Long-term holder cost", AQUA, None),
                                           ("sth_realized_price", "Short-term holder cost", YELLOW, None)):
                if col in cols:
                    s = bg[col].dropna()
                    fig.add_trace(line(s.index, s, name, color, 1.6, dash))
            if "realised" in ind:
                rp = ind["realised"][start:]
                fig.add_trace(line(rp.index, rp, "Realised price (all)", ORANGE, 1.6))
            pp = p[start:]
            fig.add_trace(line(pp.index, pp, "Price", BLUE, 2))
            style(fig, log=True, ytitle="USD")
            bits = []
            for col, lab in (("sth_realized_price", "short-term holder cost"), ("lth_realized_price", "long-term holder cost"),
                             ("terminal_price", "terminal price")):
                if col in cols and bg[col].notna().any():
                    s = bg[col].dropna()
                    bits.append(f"{lab} {usd(s.iloc[-1])}")
            section("holders", "Holder cost bases and terminal price",
                    "Average purchase price of short-term holders (coins moved in the last ~155 days), long-term holders "
                    "and all coins, with terminal price, a model of where cycle tops cap out. Bear markets often bottom "
                    "near or below the long-term holder line. Data: BGeometrics, Coin Metrics.", fig,
                    "Now: " + ", ".join(bits) + ".")
        if "supply_profit_pct" in cols:
            sp = bg["supply_profit_pct"].dropna()
            fig = go.Figure()
            fig.add_trace(line(sp.index, sp, "Supply in profit", GREEN, hover="%{y:.1f}%"))
            style(fig, ytitle="% of supply")
            fig.update_yaxes(range=[0, 100])
            hline(fig, 50, "50%")
            section("supplyprofit", "Supply in profit",
                    "Share of coins whose price when they last moved is below today's price. Cycle lows have come after "
                    "this fell below 50%. Data: BGeometrics.", fig, f"{sp.iloc[-1]:.1f}% on {sp.index[-1]:%d %b %Y}.")
        if "nupl" in cols:
            nu = bg["nupl"].dropna()
            fig = go.Figure()
            fig.add_trace(line(nu.index, nu, "NUPL", MAGENTA, hover="%{y:.2f}"))
            style(fig, ytitle="NUPL")
            for y_, t_ in ((0, "0 capitulation"), (0.25, "0.25"), (0.5, "0.5"), (0.75, "0.75 euphoria")):
                hline(fig, y_, t_)
            section("nupl", "Net unrealised profit/loss (NUPL)",
                    "Unrealised profit minus loss as a share of market value. Below 0 the market as a whole is under "
                    "water, which has marked cycle lows. Data: BGeometrics.", fig,
                    f"{nu.iloc[-1]:.2f} on {nu.index[-1]:%d %b %Y}.")
    if bv is not None:
        fig, now_ = rhodl_parts(ind, bv)
        section("rhodl", "RHODL ratio",
                "Money in coins that moved in the past week against money in coins last moved one to two years ago, scaled "
                "by Bitcoin's age. High means new buyers dominate, as near tops; low means patient holders do, as near "
                "cycle lows. Daily values jump, so this is the 30-day average. Tops have come lower each cycle. Context "
                "only: not used by the score, the plan or alerts. Data: Bitview.", fig, now_)
    if "puell" in ind:
        pu = ind["puell"]
        fig = go.Figure()
        fig.add_trace(line(thin(pu).index, thin(pu), "Puell multiple", YELLOW, hover="%{y:.2f}"))
        style(fig, log=True, ytitle="Multiple")
        hline(fig, 0.5, "0.5")
        section("puell", "Puell multiple",
                "Daily miner issuance in USD against its 1-year average. Low readings mean miners are under pressure, "
                "which has lined up with cycle lows.", fig, f"Now {pu.iloc[-1]:.2f}.")

    if "mctc" in ind:
        fig = two_rows((0.5, 0.5))
        fig.add_trace(line(thin(ind["mctc"]).index, thin(ind["mctc"]), "Market cap / thermocap", ORANGE, hover="%{y:.1f}"), row=1, col=1)
        fig.add_trace(line(thin(ind["rctc"]).index, thin(ind["rctc"]), "Realised cap / thermocap", AQUA, hover="%{y:.1f}"), row=2, col=1)
        style(fig, height=440)
        fig.update_yaxes(type="log", row=1, col=1)
        fig.update_yaxes(type="log", row=2, col=1)
        lo_ = ", ".join(f"{at(ind['mctc'], x):.1f}" for x in BOTTOMS[1:])
        section("thermocap", "Market value against miner revenue (thermocap)",
                "Thermocap is every dollar ever paid to miners (block rewards; fees are left out because Coin Metrics no "
                "longer gives them free). Top: market cap / thermocap. Bottom: realised cap / thermocap. Both have made "
                f"higher lows each cycle (market cap / thermocap at lows: {lo_}), so compare with the trend, not a fixed level.",
                fig, f"Now {ind['mctc'].iloc[-1]:.1f} and {ind['rctc'].iloc[-1]:.1f}.")

    # Exchange activity (08 Dec 2026): context only, not used by the score, the plan or alerts.
    exd = exchange_data(btc) if EXCHANGE_PUBLIC else None
    if exd is not None:
        ex_bal_txt, ex_sc_txt = exchange_now(exd, exchange_check(DATA, datetime.now(timezone.utc).date(), status))
        section("exflows", "Exchange balance and flows: are coins leaving exchanges?",
                "BTC held in the exchange wallets Coin Metrics has identified, against the price (blue, log scale, right). "
                "Orange is built from the daily flows in and out; dashed grey is the balance Coin Metrics reports. The two "
                "matched to the coin from 2016 to 2025; in 2026 the reported balance also counts wallets newly labelled as "
                "exchange wallets, which are not coins arriving, so the orange line leaves them out. Falling means coins are being withdrawn to private wallets, which is usually read as buyers "
                "holding; rising means coins are moving onto exchanges, usually read as preparing to sell. Triangles "
                "mark very large one-day net flows (bigger, relative to the balance, than 99% of days in the past two "
                "years): only large holders move that much in a day. \u25c7 marks days when Coin Metrics labelled new "
                "exchange wallets (the reported balance jumps with no flow behind it). Bottom: net withdrawals over 30 days "
                "(green = coins left exchanges, red = coins arrived). Not whales only: everyone's coins are in it, and "
                "Coin Metrics does not see every exchange wallet. Context only: not used by the score, the plan or "
                "alerts. Data: Coin Metrics Community, from 2016.", exchange_balance_fig(exd, p), ex_bal_txt)
        section("exscore", "Exchange activity score",
                "How unusual exchange activity is, from 0 to 1, built like Into the Cryptoverse's Whale Activity Score "
                "but from free data. Each day the inflow, the outflow and the size of the net flow are each ranked "
                "against the past two years; the score is high only when they are unusual together. 0 = an ordinary "
                "day (the quieter 80%), 0.5 = more unusual than 90% of days, 0.75 = than 95%, 1 = the most unusual in "
                "two years. Bar colour: green = more coins "
                "left exchanges than arrived that day, red = more arrived. It measures how unusual, not whether it is "
                "bullish or bearish. Gross inflows and outflows can include moves between exchanges; the net flow "
                "cannot. Tap the legend to show the three parts. Context only. Data: Coin Metrics Community.",
                exchange_score_fig(exd, p), ex_sc_txt)

    # ===== Cycle timing =====
    group("timing", "Cycle timing", "How this cycle compares with past ones. Colours mark the cycle top each line "
          "belongs to: blue 2013, orange 2017, aqua 2021, pink 2025, yellow next.")
    body.append('<section id="tops"><h3>What past cycle tops looked like</h3><p class="how">Readings on the day of '
                "each peak close. Every on-chain extreme was lower than the cycle before; timing was the most "
                "consistent feature.</p>" + tops_table(ind, fng, btc) + "</section>")
    pk_paths = overlays(p, PEAKS, PEAKS[1:] + [None], "%Y")
    section("peakroi", "ROI from each cycle peak",
            "Price divided by the price at each cycle peak, by days since that peak. The thick line is now.",
            cycle_overlay_fig(pk_paths, "x peak price", "peak", "peak", xmax=1500),
            f"Now {pk_paths[-1][2][-1]:.3f} on day {pk_paths[-1][1][-1]}. Past lows: "
            + ", ".join(f"{lab} {r.min():.3f}" for lab, _, r, _ in pk_paths[:-1]) + ".")
    lows = list(BOTTOMS)
    prov = (last - low_d).days >= 14 and low_d > pd.Timestamp(PEAKS[-1])
    if prov:
        lows.append(str(low_d.date()))
    bt_paths = overlays(p, lows, lows[1:] + [None])
    if prov:
        lab, d_, r_, a_ = bt_paths[-1]
        bt_paths[-1] = (lab + " (provisional)", d_, r_, a_)
    section("bottomroi", "ROI from each cycle low", "Price divided by the price at each cycle low, by days since it. "
            "A new cycle low is added automatically, marked provisional, once the lowest close since the last top "
            "is two weeks old.",
            cycle_overlay_fig(bt_paths, "x low price", "low", "low"),
            f"Now {bt_paths[-1][2][-1]:.3f} on day {bt_paths[-1][1][-1]}; this cycle peaked at {bt_paths[-1][2].max():.2f}x.")
    hv_paths = overlays(p, HALVINGS, HALVINGS[1:] + [None])
    section("halvingroi", "ROI from each halving",
            "Price divided by the price on each halving day. Each cycle has returned less from its halving.",
            cycle_overlay_fig(hv_paths, "x halving price", "halving", "halving"),
            f"Now {hv_paths[-1][2][-1]:.3f} on day {hv_paths[-1][1][-1]}. Peaks: "
            + ", ".join(f"{lab} {r.max():.1f}x" for lab, _, r, _ in hv_paths) + ".")

    fig = go.Figure()
    curves = {}
    for y in MIDTERM_YEARS:
        seg = p[f"{y}-01-01":f"{y}-12-31"]
        if not seg.empty:
            curves[y] = pd.Series(seg.values / seg.iloc[0], index=seg.index.dayofyear)
    past = pd.DataFrame({y: c for y, c in curves.items() if y != MIDTERM_YEARS[-1]})
    if len(past.columns) >= 2:
        mu, sdv = past.mean(axis=1), past.std(axis=1)
        fig.add_trace(go.Scatter(x=list(mu.index) + list(mu.index[::-1]), y=list(mu + sdv) + list((mu - sdv)[::-1]),
                                 fill="toself", fillcolor="rgba(138,138,138,0.18)", line=dict(width=0),
                                 name="±1 SD", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=mu.index, y=mu, name="Past mean", mode="lines",
                                 line=dict(color=NEUTRAL, width=1.5, dash="dash"),
                                 hovertemplate="Mean: %{y:.2f}<extra></extra>"))
    for i, (y, c) in enumerate(curves.items()):
        fig.add_trace(go.Scatter(x=c.index, y=c.values, name=str(y), mode="lines",
                                 line=dict(color=CYCLE_COLOURS.get(cycle_key(f"{y}-06-30", "midterm"), NEUTRAL),
                                           width=3.2 if y == MIDTERM_YEARS[-1] else 1.5),
                                 hovertemplate=f"{y}: " + "%{y:.2f}<extra></extra>"))
    style(fig, ytitle="x 1 Jan price", dates=False)
    fig.update_yaxes(dtick=0.2)
    fig.update_xaxes(title_text="Day of year", title_font=dict(color=TEXT2, size=11), tickvals=[1, 91, 182, 274, 365],
                     ticktext=["Jan", "Apr", "Jul", "Oct", "Dec"])
    hline(fig, 1)
    yc = curves.get(MIDTERM_YEARS[-1])
    section("midterm", "Midterm years: year-to-date ROI",
            "Each midterm year's price divided by its 1 January price, with the mean and spread of past midterm years.",
            fig, (f"{MIDTERM_YEARS[-1]} now {yc.iloc[-1]:.3f}. Past years ended: "
                  + ", ".join(f"{y} {c.iloc[-1]:.2f}" for y, c in curves.items() if y != MIDTERM_YEARS[-1]) + ".")
            if yc is not None else "")
    hk_paths = overlays(p, SEPT_MIDTERM_HIKES, [None] * len(SEPT_MIDTERM_HIKES), max_days=365)
    section("hike", "After the September midterm rate hike",
            "Price divided by the price on the day of each September Fed hike in a midterm year.",
            cycle_overlay_fig(hk_paths, "x hike-day price", "hike", "hike"),
            f"Now {hk_paths[-1][2][-1]:.3f} on day {hk_paths[-1][1][-1]}. Past lows: "
            + ", ".join(f"{lab} {r.min():.2f}" for lab, _, r, _ in hk_paths[:-1]) + ".")
    r1 = ind["roi1y"].dropna()[last - pd.Timedelta(days=12 * 365):]
    fig = go.Figure()
    fig.add_trace(line(r1.index, r1, "1-year ROI", AQUA, hover="%{y:.2f}x"))
    style(fig, log=True, ytitle="x")
    hline(fig, 1, "1x")
    section("roi1y", "Running 1-year ROI", "Price divided by the price 365 days earlier.", fig,
            f"Now {ind['roi1y'].iloc[-1]:.2f}x.")
    dd = ind["drawdown"][last - pd.Timedelta(days=12 * 365):]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dd.index, y=dd, name="Drawdown", mode="lines", fill="tozeroy",
                             line=dict(color=RED, width=1.5), fillcolor="rgba(235,98,99,0.15)",
                             hovertemplate="Drawdown: %{y:.1%}<extra></extra>"))
    style(fig, ytitle="From high", yfmt=".0%")
    section("drawdown", "Drawdown from all-time high", "How far price sits below its previous peak.", fig,
            f"Now {ind['drawdown'].iloc[-1]:.1%}; deepest this cycle {low_v / at(p, pk) - 1:.1%}.")

    # ===== Macro and sentiment =====
    group("macro", "Macro and sentiment", "Liquidity, market share and mood.")
    if bg is not None and "btc_dom" in bg:
        dom = bg["btc_dom"].dropna()
        stab = bg["stable_dom"].dropna() if "stable_dom" in bg else None
        fig = two_rows((0.5, 0.5))
        fig.add_trace(line(dom.index, dom, "BTC dominance", ORANGE, hover="%{y:.1f}%"), row=1, col=1)
        if stab is not None and not stab.empty:
            fig.add_trace(line(stab.index, stab, "Stablecoin dominance", AQUA, hover="%{y:.1f}%"), row=2, col=1)
        style(fig, height=440)
        fig.update_yaxes(ticksuffix="%")
        section("dominance", "BTC and stablecoin dominance",
                "BTC's share of total crypto market value, and stablecoins' share. High stablecoin dominance means "
                "money waiting on the sidelines; it has peaked near market lows. Data: BGeometrics, Coin Metrics.", fig,
                f"BTC {dom.iloc[-1]:.1f}%" + (f", stablecoins {stab.iloc[-1]:.1f}%" if stab is not None and not stab.empty
                                             else "") + f" ({dom.index[-1]:%d %b %Y}).")
    if fng is not None and not fng.empty:
        f = fng["value"].astype(float)[last - pd.Timedelta(days=3 * 365):]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=f.index, y=f, name="Daily", mode="lines", line=dict(color=BLUE, width=1),
                                 opacity=0.6, hovertemplate="Daily: %{y:.0f}<extra></extra>"))
        fig.add_trace(line(f.index, f.rolling(30).mean(), "30-day average", ORANGE, hover="%{y:.0f}"))
        style(fig, ytitle="0-100")
        fig.update_yaxes(range=[0, 100])
        hline(fig, 25, "Extreme fear")
        hline(fig, 75, "Extreme greed")
        section("fng", "Crypto Fear & Greed Index", "Sentiment from 0 (extreme fear) to 100 (extreme greed). "
                "Data: alternative.me.", fig,
                f"Now {int(fng['value'].iloc[-1])} ({fng['value_classification'].iloc[-1]}); 30-day average "
                f"{f.rolling(30).mean().iloc[-1]:.0f}.")
    if "ssr" in ind:
        ssr = ind["ssr"]
        fig = go.Figure()
        fig.add_trace(line(ssr.index, ssr, "Stablecoin supply ratio", AQUA, hover="%{y:.1f}"))
        style(fig, log=True, ytitle="BTC value / stablecoin supply")
        pts = [(f"{pd.Timestamp(x):%b %Y}", at(ssr, x)) for x in sorted(PEAKS[-2:] + BOTTOMS[-2:]) if pd.Timestamp(x) >= ssr.index[0]]
        section("ssr", "Stablecoin supply ratio",
                "Bitcoin's market value divided by all stablecoins in circulation. Low means a lot of dry powder relative "
                "to Bitcoin, which has come near cycle lows; high means little left to buy with. Data: DefiLlama, Coin Metrics.",
                fig, f"Now {ssr.iloc[-1]:.1f}; " + ", ".join(f"{a} {v:.1f}" for a, v in pts) + ".")
    if dvol is not None and "dvol" in dvol:
        dv = dvol["dvol"].dropna()
        fig = go.Figure()
        fig.add_trace(line(dv.index, dv, "DVOL", MAGENTA, hover="%{y:.0f}"))
        style(fig, ytitle="annualised %")
        section("dvol", "Options implied volatility (DVOL)",
                "Deribit's 30-day implied volatility index for BTC, the crypto equivalent of the VIX. Spikes come with "
                "panics; very low readings often come before big moves either way. Data: Deribit.", fig,
                f"Now {dv.iloc[-1]:.0f}; 1-year range {dv[dv.index[-1] - pd.Timedelta(days=365):].min():.0f}-"
                f"{dv[dv.index[-1] - pd.Timedelta(days=365):].max():.0f}.")
    if macro is not None and {"WALCL", "RRPONTSYD", "WTREGEN"} <= set(macro.columns):
        m = macro.asfreq("D").ffill()
        nl = (m["WALCL"] / 1000 - m["RRPONTSYD"] - m["WTREGEN"] / 1000).dropna()
        nl = nl[nl.index >= "2015-01-01"]
        mm = macro.resample("ME").last().ffill()
        parts = {c: mm[c].rolling(120, min_periods=60).rank(pct=True) for c in ("DFF", "DGS2", "DTWEXBGS") if c in mm}
        if "M2SL" in mm:
            parts["M2"] = (-mm["M2SL"].pct_change(12)).rolling(120, min_periods=60).rank(pct=True)
        parts["FedBS"] = (-mm["WALCL"].pct_change(12)).rolling(120, min_periods=60).rank(pct=True)
        tight = pd.DataFrame(parts).mean(axis=1).dropna()
        tight = tight[tight.index >= "2015-01-01"]
        fig = two_rows((0.55, 0.45))
        fig.add_trace(line(nl.index, nl, "Net liquidity ($bn)", AQUA, hover="$%{y:,.0f}bn"), row=1, col=1)
        fig.add_trace(line(tight.index, tight, "Tightness (0-1)", ORANGE, hover="%{y:.2f}"), row=2, col=1)
        style(fig, height=440)
        fig.update_yaxes(range=[0, 1], row=2, col=1)
        hline(fig, 0.75, "Tight", row=2)
        yoy = nl.iloc[-1] / at(nl, nl.index[-1] - pd.Timedelta(days=365)) - 1
        section("liquidity", "US liquidity",
                "Top: Fed balance sheet minus reverse repo minus the Treasury account. Bottom: tightness gauge, the "
                "average 10-year percentile of policy rate, 2-year yield, dollar index and falling M2 and Fed balance "
                "sheet growth (higher = tighter). Past BTC lows came while this was tight. Data: FRED.", fig,
                f"Net liquidity ${nl.iloc[-1]:,.0f}bn ({yoy:+.1%} over a year); tightness {tight.iloc[-1]:.2f} "
                f"({tight.index[-1]:%b %Y}).")
    if "volume_w" in ind:
        vw = ind["volume_w"].dropna()[last - pd.Timedelta(days=4 * 365):]
        fig = go.Figure()
        fig.add_trace(go.Bar(x=vw.index, y=vw["vol"] / 1e9, name="Weekly spot volume", marker_color=BLUE,
                             hovertemplate="Volume: $%{y:,.0f}bn<extra></extra>"))
        fig.add_trace(line(vw.index, vw["avg52"] / 1e9, "52-week average", ORANGE, hover="$%{y:,.0f}bn"))
        style(fig, ytitle="$bn")
        section("volume", "Weekly spot volume", "Reported spot volume by week. Capitulation weeks stand well above the "
                "52-week average.", fig,
                f"Last week ${vw['vol'].iloc[-1] / 1e9:,.0f}bn vs average ${vw['avg52'].iloc[-1] / 1e9:,.0f}bn.")

    # Leverage: BGeometrics funding rate and futures open interest (4 years of history on the free plan).
    if lev:
        rows_ = [("funding", 0.36)] + ([("oi", 0.32)] if lev.get("oi") is not None else []) + \
                ([("liq", 0.32)] if lev.get("liq_long") is not None else [])
        hts = [h for _, h in rows_]
        fig = make_subplots(rows=len(rows_), cols=1, shared_xaxes=True, vertical_spacing=0.05,
                            row_heights=[h / sum(hts) for h in hts])
        fr = lev["funding"]
        fig.add_trace(go.Scatter(x=fr.index, y=fr, mode="lines", name="Funding, daily", line=dict(color=ORANGE, width=1),
                                 opacity=0.4, hovertemplate="Funding: %{y:.3%}<extra></extra>"), row=1, col=1)
        fig.add_trace(line(fr.index, fr.rolling(30).mean(), "Funding per 8h, 30-day avg", ORANGE, hover="%{y:.3%}"), row=1, col=1)
        fig.update_yaxes(tickformat=".2%", row=1, col=1)
        hline(fig, 0, row=1)
        r_ = 1
        if lev.get("oi") is not None:
            r_ += 1
            oi = lev["oi"]
            fig.add_trace(line(oi.index, oi / 1e9, "Open interest ($bn)", BLUE, hover="$%{y:,.1f}bn"), row=r_, col=1)
        if lev.get("liq_long") is not None:
            r_ += 1
            ll = lev["liq_long"].resample("W-SUN").sum() / 1e9
            ls = lev["liq_short"].resample("W-SUN").sum() / 1e9 if lev.get("liq_short") is not None else None
            fig.add_trace(go.Bar(x=ll.index, y=ll, name="Longs liquidated ($bn/week)", marker=dict(color=RED, line=dict(width=0)),
                                 hovertemplate="Longs liquidated: $%{y:,.2f}bn<extra></extra>"), row=r_, col=1)
            if ls is not None:
                fig.add_trace(go.Bar(x=ls.index, y=-ls, name="Shorts liquidated (below 0)", marker=dict(color=GREEN, line=dict(width=0)),
                                     hovertemplate="Shorts liquidated: $%{y:,.2f}bn<extra></extra>"), row=r_, col=1)
        style(fig, height=200 + 150 * len(rows_))
        fig.update_layout(barmode="relative", bargap=0)
        pk_ = pd.Timestamp(PEAKS[-1])
        f30 = fr.rolling(30).mean()
        txt = [f"funding {f30.iloc[-1]:.3%} per 8h, 30-day avg (2025 top {at(f30, pk_):.3%}"
               + (f", 2021 top {at(f30, pd.Timestamp(PEAKS[-2])):.3%}" if fr.index[0] < pd.Timestamp(PEAKS[-2]) else "") + ")"]
        if lev.get("oi") is not None:
            txt.append(f"open interest ${oi.iloc[-1] / 1e9:,.1f}bn (2025 top ${at(oi, pk_) / 1e9:,.1f}bn)")
        section("leverage", "Leverage: funding, open interest and liquidations",
                "Funding rate: what long futures traders pay shorts; high and rising means crowded leverage, typical of "
                "blow-offs, and deeply negative readings come with capitulation. Open interest: money in BTC futures. "
                "Liquidations: forced closes by week; long wipe-outs mark capitulation. Data: " + lev["src"] + ".",
                fig, "Now: " + "; ".join(txt) + f" (from {fr.index[0]:%b %Y}).")
    # Spot ETFs vs new supply: does the halving still matter to flows?
    if bg is not None and "etf_btc_total" in bg and bg["etf_btc_total"].notna().any():
        etf = bg["etf_btc_total"].dropna()
        mined = (btc["IssTotUSD"] / btc["PriceUSD"]).dropna() if "IssTotUSD" in btc else None
        flow30 = etf.diff(30).dropna()
        fig = two_rows((0.5, 0.5))
        fig.add_trace(line(etf.index, etf / 1e3, "ETF holdings (thousand BTC)", AQUA, hover="%{y:,.0f}k BTC"), row=1, col=1)
        fw = flow30.resample("W-SUN").last().dropna()
        fig.add_trace(go.Bar(x=fw.index, y=fw / 1e3, name="ETF net flow, 30 days", marker=dict(color=BLUE, line=dict(width=0)),
                             hovertemplate="30-day ETF flow: %{y:,.1f}k BTC<extra></extra>"), row=2, col=1)
        if mined is not None:
            m30 = mined.rolling(30).sum()[flow30.index[0]:]
            fig.add_trace(line(m30.index, m30 / 1e3, "Mined, 30 days", ORANGE, hover="%{y:,.1f}k BTC"), row=2, col=1)
        style(fig, height=440)
        fig.update_yaxes(title_text="thousand BTC", title_font=dict(color=TEXT2, size=11))
        ratio = abs(flow30.iloc[-1]) / float(mined.rolling(30).sum().iloc[-1]) if mined is not None else np.nan
        section("etf", "Spot ETF holdings and flows vs new supply",
                "Top: BTC held by US spot ETFs. Bottom: their net buying or selling over 30 days against the BTC mined "
                "in the same 30 days. When ETF flows dwarf new supply, the halving's supply cut matters less to price. "
                "Data: BGeometrics, Coin Metrics.", fig,
                f"ETFs hold {etf.iloc[-1] / 1e3:,.0f}k BTC; 30-day net flow {flow30.iloc[-1] / 1e3:+,.1f}k BTC vs "
                f"{float(mined.rolling(30).sum().iloc[-1]) / 1e3:,.1f}k mined ({ratio:.1f}x).")
    if CQ_PUBLIC and cq is not None and not cq.empty:
        def pick(prefix, prefer):
            cols = [c for c in cq.columns if c.startswith(prefix)]
            for want in prefer:
                for c in cols:
                    if c.endswith(want):
                        return cq[c].dropna()
            return cq[cols[0]].dropna() if cols else None
        panels = [(pick("cq_funding_", ["funding_rates"]), "Funding rate", "%{y:.4f}"),
                  (pick("cq_oi_", ["open_interest"]), "Open interest ($bn)", "$%{y:,.1f}bn"),
                  (pick("cq_cbprem_", ["coinbase_premium_index"]), "Coinbase premium", "%{y:.3f}")]
        panels = [(sr / 1e9 if "Open" in t else sr, t, h) for sr, t, h in panels if sr is not None and len(sr)]
        if panels:
            fig = make_subplots(rows=len(panels), cols=1, shared_xaxes=True, vertical_spacing=0.08,
                                subplot_titles=[t for _, t, _ in panels])
            for i, (sr, t, h) in enumerate(panels, start=1):
                fig.add_trace(line(sr.index, sr, t, (ORANGE, BLUE, AQUA)[i - 1], hover=h), row=i, col=1)
            style(fig, height=170 + 120 * len(panels), dates=False)
            fig.update_layout(showlegend=False)
            fig.update_annotations(font=dict(size=11, color=TEXT2))
            fmt_ = {"Funding rate": "{:.4f}", "Open interest ($bn)": "${:,.1f}bn", "Coinbase premium": "{:.3f}"}
            now_txt = "; ".join(f"{t.split(' (')[0]} {fmt_[t].format(sr.iloc[-1])}" for sr, t, _ in panels)
            section("derivs", "Leverage and US demand",
                    "Funding rate: what long futures traders pay shorts (high and rising = crowded leverage, typical of "
                    "blow-offs). Open interest: money in BTC futures. Coinbase premium: US exchange price vs offshore "
                    "(positive = US buyers leading). Data: CryptoQuant free plan, daily; it only gives the last 30 days, "
                    "so history builds up from Dec 2026.", fig, f"Latest ({cq.index.max():%d %b %Y}): {now_txt}.")

    # ===== notes =====
    price_age = (pd.Timestamp(datetime.now(timezone.utc).date()) - last).days
    onchain_last = ind["mvrv"].index[-1] if "mvrv" in ind else None
    # Stale-data guard (07 Dec 2026): every source checked against its own age limit (scripts/freshness.py).
    for r in sorted(stale_sources(DATA, datetime.now(timezone.utc).date()), key=lambda r: not r["critical"]):
        when = "no data" if r["last"] is None else f"last value {r['last']:%d %b %Y}, {r['age']} days old"
        notes.append(f"{'⚠ Stale data' if r['critical'] else 'Behind'}: {r['label']} ({when}; limit {r['limit']} days). "
                     "Readings that use it may be out of date.")
    sanity_now = sanity_check(DATA, datetime.now(timezone.utc).date(), status)
    for r in sorted(sanity_now, key=lambda r: not r["critical"]):
        notes.append(f"{'⚠ Implausible data' if r['critical'] else 'Data check'}: {r['label']} on {r['date']:%d %b %Y}: "
                     f"{r['detail']}. Readings that use it may be wrong until the source corrects it.")
    if second["state"] == "differs":
        notes.append(f"⚠ Second-source check: {second['text']}. Verify before acting on the score or a buy step.")
    sc_last = ind["score"].index[-1]
    if (last - sc_last).days > 1:
        notes.append(f"The risk score is from {sc_last:%d %b %Y} because on-chain data is behind the price.")
    if any(k.startswith("fred_") and isinstance(v, dict) and not v.get("ok") for k, v in status.items()):
        notes.append("Macro data (FRED) did not update; liquidity charts may be old.")
    for k, v in status.items():
        # Bitview is only a second source with no uptime promise: its state is in the Data status table instead.
        if not k.startswith("fred_") and k != "bitview" and isinstance(v, dict) and v.get("ok") is False:
            notes.append(f"Source failed on last update: {k}.")

    pc = status.get("price_check")
    if pc and pc.get("max_diff_pct", 0) > 2:
        notes.append(f"Price check: Coin Metrics and Kraken closes differed by {pc['max_diff_pct']}% on {pc['worst_day']}.")

    # Machine-readable plan state for the alert job, and a daily log of what the page showed.
    ser = lambda st: {k: (v.strftime("%Y-%m-%d") if isinstance(v, pd.Timestamp) else v) for k, v in st.items()}  # noqa: E731
    stale_now = [r["label"] + (" (no data)" if r["last"] is None else f" ({r['age']} days old)")
                 for r in stale_sources(DATA, datetime.now(timezone.utc).date())]
    plan_state = {"date": str(last.date()), "price": float(p.iloc[-1]), "score": round(sc, 3),
                  "data_check": {"stale": stale_now, "price_diff_pct": (pc or {}).get("max_diff_pct"),
                                 "second": {"state": second["state"], "text": second["text"]},
                                 "sanity": [f"{r['label']} on {r['date']:%d %b %Y}: {r['detail']}"
                                            + (" (implausible)" if r["critical"] else "") for r in sanity_now]},
                  "zone": "low" if sc <= LOW_ZONE else "top" if sc >= TOP_ZONE else "mid",
                  "next_halving": str(nh.date()), "steps": [ser(st) for st in cur_buy + nxt_sell + nxt_buy],
                  "dca": dca_state(PW, nxt_buy, last),
                  "net": {"id": f"net-{nh.year}", "armed": nm_next["armed"], "fired": nm_next["fire"] is not None,
                          "armed_on": str(nm_next["armed_on"].date()) if nm_next["armed_on"] is not None else None,
                          "high": nm_next["high"], "stop": nm_next["stop"], "arm": NET_ARM, "drop": NET_DROP},
                  "break_rule": {"inpos": br["inpos"], "close": br["close"], "ma50": br["ma"],
                                 "event": ({"id": f"break50-{br['ev'][-1][1]:%Y-%m-%d}", "side": br["ev"][-1][0],
                                            "date": f"{br['ev'][-1][1]:%Y-%m-%d}", "price": br["ev"][-1][2],
                                            "why": br["ev"][-1][3]} if br["ev"] else None)},
                  "monitor": {"mode": mon["mode"], "breaks": mon["breaks"], "watch": mon["watch"], "tests": {r["id"]: {"status": r["status"], "name": r["name"], "now": r["now"],
                                                          "rule": r["rule"]} for r in mon_rows}}}
    SITE.mkdir(exist_ok=True)
    (SITE / "plan.json").write_text(json.dumps(plan_state, indent=1))
    log_f = DATA / "daily_log.csv"
    row = pd.DataFrame([{"date": str(last.date()), "price": round(float(p.iloc[-1]), 2), "score": round(sc, 3),
                         "price_score": round(float(ind["price_score"].iloc[-1]), 3),
                         "chain_score": round(float(ind["chain_score"].iloc[-1]), 3) if "chain_score" in ind else None,
                         "zone": plan_state["zone"], "monitor_breaks": mon["breaks"],
                         "monitor_watch": mon["watch"]}]).set_index("date")
    log = pd.read_csv(log_f, index_col="date") if log_f.exists() else pd.DataFrame()
    log = pd.concat([log[~log.index.isin(row.index)] if not log.empty else log, row]).sort_index()
    log.to_csv(log_f)

    src = []
    cm = status.get("coinmetrics_api", {})
    src.append(("Coin Metrics (price, on-chain)", cm.get("last_date") or "n/a"))
    src.append(("Kraken (price gap fill)", f"{status.get('kraken', {}).get('days_filled', 0)} day(s) filled"))
    bgs = status.get("bgeometrics", {})
    src.append(("BGeometrics", str(bg.index.max().date()) if bg is not None and not bg.empty else "n/a"))
    cqs = status.get("cryptoquant", {})
    src.append(("CryptoQuant (free plan, collected, not shown)" if not CQ_PUBLIC else "CryptoQuant (free plan)",
                str(cq.index.max().date()) if cq is not None and not cq.empty
                else ("n/a: " + str(cqs.get("error", ""))[:60] if cqs else "n/a")))
    for lab, key_ in (("Coinalyze (funding, OI, liquidations)", "coinalyze"), ("Kraken PAXG (gold)", "gold_paxg"),
                      ("DefiLlama (stablecoins)", "stablecoins_defillama"), ("Deribit (DVOL)", "dvol_deribit"),
                      ("ECB euro reference rate", "ecb_eurusd"), ("Bitstamp (daily candles)", "ohlc_bitstamp")):
        v = status.get(key_, {})
        src.append((lab, v.get("last_date") or ("n/a: " + str(v.get("error", ""))[:60] if v else "n/a")))
    src.append(("alternative.me Fear & Greed", status.get("fear_greed", {}).get("last_date", "n/a")))
    fred = [v.get("last_date") for k, v in status.items() if k.startswith("fred_") and isinstance(v, dict) and v.get("ok")]
    src.append(("FRED macro", f"{min(fred)} to {max(fred)}" if fred else "n/a"))
    if pc:
        src.append(("Price check vs Kraken", f"max {pc['max_diff_pct']}% over {pc['days']} days"))
    src.append(("Bitview (second source, RHODL, balanced price)", str(bv.index.max().date()) if bv is not None else "n/a"))
    src.append(("MVRV and Puell check vs Bitview", {"ok": "✓ ", "differs": "⚠ ", "none": ""}[second["state"]]
                + second["text"]))
    body.append('<h2 class="group" id="status">Data status</h2><div class="tablewrap"><table class="narrow"><thead>'
                "<tr><th>Source</th><th>Latest data</th></tr></thead><tbody>"
                + "".join(f'<tr><td>{a}</td><td{"" if len(str(b_)) > 45 else " class=" + chr(34) + "num" + chr(34)}>{b_}</td></tr>'
                          for a, b_ in src) + "</tbody></table></div>")

    now = datetime.now(timezone.utc).astimezone(TZ)
    SITE.mkdir(exist_ok=True)
    (SITE / "index.html").write_text(render(body, notes, now, last), encoding="utf-8")
    summary = {"built": now.strftime("%Y-%m-%d %H:%M %Z"), "price_last": str(last.date()),
               "price": round(float(p.iloc[-1]), 2), "price_age_days": price_age,
               "onchain_last": str(onchain_last.date()) if onchain_last is not None else None,
               "score": round(sc, 3), "low_zone_signals": f"{n_low}/{len(sig)}", "notes": notes}
    (SITE / "status.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return ind


REFERENCES = [
    ("Bitbo panels", "https://charts.bitbo.io/panels/", "one-page summary: MVRV, NUPL, SOPR, STH MVRV and more"),
    ("Bitbo charts index", "https://charts.bitbo.io/index/", "free chart library"),
    ("checkonchain: MVRV pricing bands", "https://charts.checkonchain.com/btconchain/pricing/pricing_mvrv_bands/pricing_mvrv_bands_dark.html", ""),
    ("checkonchain: mean reversion index", "https://charts.checkonchain.com/btconchain/pricing/meanreversion_index/meanreversion_index_light.html", ""),
    ("BlockHorizon dashboard", "https://charts.blockhorizon.io/dashboard", ""),
    ("Look Into Bitcoin charts", "https://www.lookintobitcoin.com/charts/", "Pi Cycle, 200W heatmap, Puell"),
]


def render(body, notes, now, last):
    note_html = "".join(f'<div class="note">{n}</div>' for n in notes)
    has_itc = any('<section id="itc"' in b for b in body)   # the ITC section leaves the page when its feed ends
    nav = "".join(f'<a href="#{sid}">{t}</a>' for sid, t in (("overview", "Overview"), ("plan", "Plan"), ("pa", "Price action"), ("buyplan", "Buy plan"), ("bottom", "Bottom checklist"), ("exit", "Exit planner"), ("monitor", "Cycle break"), ("valuation", "Valuation"), ("itc", "ITC risk"),
                                                              ("onchain", "On-chain"), ("timing", "Cycle timing"),
                                                              ("macro", "Macro"), ("refs", "Links")) if sid != "itc" or has_itc)
    refs = "".join(f'<li><a href="{u}" rel="noopener">{n}</a>{" - " + d if d else ""}</li>' for n, u, d in REFERENCES)
    return f"""<!DOCTYPE html>
<html lang="en-GB"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex">
<title>BTC cycle dashboard</title>
<script src="{PLOTLY_JS}" charset="utf-8" defer></script>
<script>{LAZY_JS}</script>
<style>
:root {{ color-scheme: dark; }}
body {{ margin:0; background:{SURF}; color:{TEXT}; font:15px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif; }}
main {{ max-width:960px; margin:0 auto; padding:12px 12px 40px; }}
h1 {{ font-size:20px; margin:4px 0 2px; }}
h2.group {{ font-size:19px; margin:26px 0 2px; padding-top:10px; border-top:2px solid #333; scroll-margin-top:52px; }}
.gblurb {{ color:{TEXT2}; font-size:13px; margin:0 0 4px; }}
h3 {{ font-size:16px; margin:14px 0 4px; }}
.sub {{ color:{TEXT2}; font-size:13px; margin:0 0 6px; }}
nav {{ display:flex; gap:6px; overflow-x:auto; padding:8px 0; position:sticky; top:0; background:{SURF}; z-index:5; }}
nav a {{ flex:none; color:{TEXT}; background:#262626; border-radius:14px; padding:5px 12px; font-size:13px; text-decoration:none; }}
.verdict {{ background:#1f2a1f; border:1px solid #2f4a2f; border-radius:10px; padding:10px 12px; font-size:14.5px; margin:6px 0 12px; }}
.tiles {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(150px,1fr)); gap:8px; margin:8px 0 6px; }}
.tile {{ background:#222; border:1px solid #2e2e2e; border-radius:10px; padding:9px 10px; }}
.tile .k {{ color:{TEXT2}; font-size:12px; }}
.tile .v {{ font-size:21px; font-weight:600; margin:2px 0; font-variant-numeric:tabular-nums; }}
.tile .s {{ color:{TEXT2}; font-size:11.5px; }}
.tablewrap {{ overflow-x:auto; }}
table {{ border-collapse:collapse; width:100%; font-size:13px; }}
table.narrow {{ width:auto; min-width:260px; }}
th {{ text-align:left; color:{TEXT2}; font-weight:500; border-bottom:1px solid #333; padding:6px 8px 6px 0; white-space:nowrap; }}
td {{ border-bottom:1px solid #262626; padding:6px 8px 6px 0; vertical-align:top; }}
td.num {{ font-variant-numeric:tabular-nums; white-space:nowrap; }}
td.now {{ font-weight:600; }}
table.tight {{ font-size:12px; }}
table.tight td, table.tight th {{ padding:5px 6px 5px 0; }}
table.tight td:first-child {{ color:{TEXT2}; min-width:78px; }}
table.plan td {{ padding:8px 8px 8px 0; font-size:13px; }}
table.plan td:last-child {{ white-space:nowrap; }}
table.timing td:last-child {{ white-space:normal; }}
.chip {{ display:inline-block; border-radius:10px; padding:1px 8px; font-size:11.5px; white-space:nowrap; margin-top:3px; }}
.chip.low {{ background:rgba(10,172,35,0.18); color:#7fe08f; }}
.chip.top {{ background:rgba(235,98,99,0.18); color:#ff9b9b; }}
.chip.mid {{ background:#2a2a2a; color:{TEXT2}; }}
.chip.warn {{ background:rgba(210,142,5,0.2); color:#f0b84a; }}
.verdict.alarm {{ background:#2f1a1a; border-color:#6a2a2a; }}
.dim {{ color:{TEXT2}; font-size:11.5px; }}
.verdict.plan {{ background:#2a2412; border-color:#5a4a1a; }}
.xt-controls {{ margin:6px 0 4px; }}
.xt-controls label, .xt-k {{ display:block; color:{TEXT2}; font-size:13px; margin:6px 0 3px; }}
.xt-controls input {{ display:block; margin-top:3px; width:170px; background:#111; color:{TEXT}; border:1px solid #3a3a3a;
  border-radius:8px; padding:8px 10px; font-size:16px; }}
.xt-row {{ display:flex; flex-wrap:wrap; gap:0 16px; }}
.seg {{ display:inline-flex; border:1px solid #3a3a3a; border-radius:8px; overflow:hidden; }}
.bc {{ margin:8px 0 10px; }}
.bc-row {{ display:grid; grid-template-columns:minmax(112px,1.15fr) repeat(3,1fr); gap:4px; margin-bottom:4px; }}
.bc-headrow {{ position:sticky; top:46px; z-index:3; background:{SURF}; padding:3px 0; }}
.bc-name {{ font-size:13px; padding:4px 2px; line-height:1.25; }}
.bc-name small, .bc-col small, .bc-sum small {{ display:block; color:{TEXT2}; font-size:11px; font-weight:normal; line-height:1.25; }}
.bc-col {{ background:#262626; border-radius:8px; padding:5px 6px; font-size:12.5px; text-align:center; }}
.bc-grp {{ color:{TEXT2}; font-size:11.5px; text-transform:uppercase; letter-spacing:.04em; margin:12px 0 4px; }}
.bc-cell {{ position:relative; border-radius:8px; padding:5px 24px 5px 7px; color:#fff; font-size:12.5px; line-height:1.25; min-height:38px; }}
.bc-cell .bc-v {{ display:block; font-weight:600; }}
.bc-cell .bc-p {{ position:absolute; top:5px; right:6px; font-size:11px; font-weight:700; }}
.bc-cell .bc-f {{ display:block; font-size:10.5px; opacity:.9; margin-top:2px; }}
.bc-t {{ display:inline-block; margin-top:4px; font-size:10.5px; font-weight:600; background:rgba(0,0,0,0.34);
  border-radius:6px; padding:1px 6px; }}
.bc-t.up, .bc-mom .up {{ color:#b4f5c0; }}
.bc-t.down, .bc-mom .down {{ color:#ffc0c0; }}
.bc-mom {{ display:block; margin-top:5px; padding-top:4px; border-top:1px solid #3a3a3a; font-size:12px; color:{TEXT2}; }}
.bc-mom .flat {{ color:#e0e0e0; }}
.bc-t.flat {{ color:#e0e0e0; }}
.bc-cell.hit {{ background:#1e7a34; }}
.bc-cell.close {{ background:#2c66ad; }}
.bc-cell.way {{ background:#8a5f0a; }}
.bc-cell.far {{ background:#9c3535; }}
.bc-cell.na {{ background:#2e2e2e; color:{TEXT2}; }}
.bc-sum {{ background:#262626; border-radius:8px; padding:6px; text-align:center; font-size:15px; }}
.bc-legend {{ display:flex; flex-wrap:wrap; gap:6px; margin:6px 0; }}
.bc-legend .bc-cell {{ min-height:0; padding:2px 8px; font-size:11.5px; }}
@media (max-width:560px) {{ .bc-row {{ grid-template-columns:repeat(3,1fr); }} .bc-name {{ grid-column:1/-1; padding:6px 2px 0; }}
  .bc-headrow .bc-name {{ display:none; }} .bc-cell {{ font-size:12px; padding-right:7px; }} .bc-cell .bc-p {{ position:static; display:block; }} }}
.seg button {{ background:#1c1c1c; color:{TEXT2}; border:0; border-right:1px solid #3a3a3a; padding:8px 12px; font-size:13.5px; }}
.seg button:last-child {{ border-right:0; }}
.seg button.on {{ background:#13304f; color:#8cc4ff; }}
.seg button:disabled {{ opacity:0.4; }}
table.xt td.sell {{ color:#7fe08f; }}
#blowoff td:first-child {{ min-width:130px; }}
table.rules td, table.pa td {{ white-space:normal; vertical-align:top; }}
.guard {{ margin-top:14px; }}
.flow {{ display:flex; flex-direction:column; gap:2px; margin:8px 0 10px; }}
.fbox {{ border-radius:10px; padding:9px 12px; font-size:13.5px; line-height:1.45; border:1px solid #333; }}
.fbox.red {{ background:#2a1717; border-color:#5a2a2a; }}
.fbox.yellow {{ background:#2a2512; border-color:#5a4a1a; }}
.fbox.green {{ background:#132a17; border-color:#245a2c; }}
.farrow {{ text-align:center; color:{TEXT2}; font-size:16px; line-height:1.1; }}
table.rules td:first-child {{ min-width:96px; }}
table.pa td:first-child {{ min-width:120px; }}
table.pa td:nth-child(2) {{ min-width:170px; }}
table.pa td:nth-child(3) {{ min-width:150px; font-size:12.5px; }}
.xt-helper .seg {{ margin-bottom:4px; }}
.xt-helper .dim {{ max-width:620px; }}
.xt-link {{ background:none; border:0; color:#6aabf1; padding:0; font-size:12px; text-decoration:underline; }}
section {{ padding:6px 0 4px; scroll-margin-top:52px; }}
.how {{ color:{TEXT2}; font-size:13px; margin:0 0 4px; }}
.now {{ font-size:13.5px; margin:4px 0 10px; }}
.note {{ background:#3a2a12; border:1px solid #6b4a12; color:#ffd9a0; border-radius:8px; padding:8px 10px; margin:6px 0; font-size:13px; }}
a {{ color:#6aabf1; }}
footer {{ color:{TEXT2}; font-size:12px; border-top:1px solid #2a2a2a; margin-top:18px; padding-top:10px; }}
</style></head>
<body><main>
<h1>BTC cycle dashboard</h1>
<p class="sub">Daily data to {last:%d %b %Y}. Built {now:%d %b %Y %H:%M} Helsinki time. Personal, non-commercial; not financial advice.</p>
<nav>{nav}</nav>
{note_html}
{''.join(body)}
<h2 class="group" id="refs">Cross-check elsewhere</h2><p class="gblurb">Free sites with charts this dashboard does not have. Links only.</p><ul>{refs}</ul>
<footer>Data: <a href="https://coinmetrics.io/">Coin Metrics</a> Community Network Data (CC BY-NC 4.0; also exchange balances and flows), with Kraken public prices for days not yet published;
supply in profit, NUPL, holder cost bases, terminal price, dominance, stablecoin supply, short-term holder SOPR, funding
rate, futures open interest and spot ETF holdings: <a href="https://bgeometrics.com/">BGeometrics</a> (free tier, personal non-commercial use);
RHODL ratio, coin days destroyed (used for the balanced price) and the second-source check: <a href="https://bitview.space/">Bitview (bitview.space)</a>,
<a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>, averaged and combined here;
Fear &amp; Greed Index: <a href="https://alternative.me/crypto/fear-and-greed-index/">alternative.me</a>;
funding, open interest and liquidations: <a href="https://coinalyze.net/">Coinalyze</a>; stablecoin supply:
<a href="https://defillama.com/stablecoins">DefiLlama</a>; implied volatility: <a href="https://www.deribit.com/">Deribit</a> DVOL;
euro rate: ECB euro reference rate (source: ECB statistics); gold: PAXG on Kraken, with monthly averages before Oct 2019 from <a href="https://github.com/datasets/gold-prices">datasets/gold-prices</a>;
{'funding rate, open interest and Coinbase premium: <a href="https://cryptoquant.com/">CryptoQuant</a> (free plan, personal use);' if CQ_PUBLIC else ''}
macro and S&amp;P 500: <a href="https://fred.stlouisfed.org/">FRED, Federal Reserve Bank of St. Louis</a>.
Scores, power-law bands and liquidity gauge are this dashboard's own formulas.</footer>
</main></body></html>"""


if __name__ == "__main__":
    build()

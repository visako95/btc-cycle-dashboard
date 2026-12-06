"""Build the dashboard: read data/*.csv, compute indicators, write site/index.html."""
import json
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

from cycle_dates import (BOTTOMS, GENESIS, HALVINGS, MIDTERM_YEARS, NEXT_HALVING_EST,
                         PEAKS, SEPT_MIDTERM_HIKES)

ROOT = Path(__file__).resolve().parent.parent
DATA, SITE, CACHE = ROOT / "data", ROOT / "site", ROOT / "cache"
PLOTLY_JS = "https://cdn.jsdelivr.net/npm/plotly.js-dist-min@2.35.2/plotly.min.js"  # matches plotly==5.24.1

# Dark theme, colour-blind-checked categorical order (blue, orange, aqua, yellow, magenta).
SURF, TEXT, TEXT2, GRID, NEUTRAL = "#191919", "#efefef", "#9c9c9c", "#2c2c2c", "#8a8a8a"
SERIES = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b"]
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = SERIES
RED, GREEN = "#eb6263", "#0aac23"

TZ = ZoneInfo("Europe/Helsinki")
LOG_TICKS = [m * 10.0 ** e for e in range(-3, 8) for m in (1, 2, 5)]
LOG_TEXT = [f"{v / 1e6:g}M" if v >= 1e6 else f"{v / 1e3:g}k" if v >= 1e3 else f"{v:g}" for v in LOG_TICKS]
G0 = pd.Timestamp(GENESIS)


# ---------- data ----------
def load():
    btc = pd.read_csv(DATA / "btc.csv", index_col="date", parse_dates=True).sort_index()
    btc = btc[~btc.index.duplicated(keep="last")].asfreq("D")
    fng = macro = None
    if (DATA / "fear_greed.csv").exists():
        fng = pd.read_csv(DATA / "fear_greed.csv", index_col="date", parse_dates=True).sort_index()
    if (DATA / "macro.csv").exists():
        macro = pd.read_csv(DATA / "macro.csv", index_col="date", parse_dates=True).sort_index()
    status = {}
    if (DATA / "fetch_status.json").exists():
        status = json.loads((DATA / "fetch_status.json").read_text())
    bg = None
    if (CACHE / "bgeometrics.csv").exists():
        bg = pd.read_csv(CACHE / "bgeometrics.csv", index_col="date", parse_dates=True).sort_index()
    return btc, fng, macro, status, bg


def at(s, date):
    """Value on a date, or the nearest earlier value."""
    s = s.dropna()
    return float(s[:pd.Timestamp(date)].iloc[-1])


def exp_pct(s, minp=730):
    """Percentile of each value against all earlier values."""
    s = s.replace([np.inf, -np.inf], np.nan).dropna()
    return s.expanding(min_periods=minp).rank(pct=True)


def compute(btc):
    p = btc["PriceUSD"].dropna()
    last = p.index[-1]
    ind = {"price": p, "last": last}

    # Log regression (power law): log price against log days since genesis, fitted
    # to all history. Bands sit 1 and 2 standard deviations of the fit's errors away.
    lx_hist = np.log10((p.index - G0).days.values)
    ind["fit"] = np.polyfit(lx_hist, np.log10(p.values), 1)
    resid = pd.Series(np.log10(p.values) - np.polyval(ind["fit"], lx_hist), index=p.index)
    ind["resid"], sd = resid, float(resid.std())
    ext = pd.date_range(p.index[0], last + pd.Timedelta(days=548), freq="D")
    fair = 10 ** np.polyval(ind["fit"], np.log10((ext - G0).days.values))
    ind["reg"] = pd.DataFrame({"fair": fair, "lo2": fair * 10 ** (-2 * sd), "lo1": fair * 10 ** (-sd),
                               "hi1": fair * 10 ** sd, "hi2": fair * 10 ** (2 * sd)}, index=ext)
    ind["vs_fair"] = p / ind["reg"]["fair"].reindex(p.index) - 1

    # Moving averages (weekly ones approximated as 7 x daily).
    ind["sma200d"] = p.rolling(200).mean()
    ind["sma50w"] = p.rolling(350).mean()
    ind["sma200w"] = p.rolling(1400).mean()
    ind["mayer"] = p / ind["sma200d"]
    w = p.resample("W-SUN").last()
    ind["weekly"] = pd.DataFrame({"close": w, "sma20w": w.rolling(20).mean(),
                                  "ema21w": w.ewm(span=21, adjust=False).mean()})

    ind["roi1y"] = p / p.shift(365)
    ind["ath"] = p.cummax()
    ind["drawdown"] = p / ind["ath"] - 1

    # On-chain.
    if "CapMVRVCur" in btc and btc["CapMVRVCur"].notna().any():
        mvrv = btc["CapMVRVCur"].dropna()
        mcap = btc["CapMrktCurUSD"].reindex(mvrv.index)
        rcap = mcap / mvrv
        ind["mvrv"] = mvrv
        ind["realised"] = (btc["PriceUSD"] / btc["CapMVRVCur"]).dropna()
        ind["mvrv_z"] = ((mcap - rcap) / mcap.expanding(min_periods=365).std()).dropna()
    if "IssTotUSD" in btc and btc["IssTotUSD"].notna().any():
        iss = btc["IssTotUSD"].dropna()
        ind["puell"] = (iss / iss.rolling(365).mean()).dropna()
    if "volume_reported_spot_usd_1d" in btc and btc["volume_reported_spot_usd_1d"].notna().sum() > 400:
        v = btc["volume_reported_spot_usd_1d"].dropna().resample("W-SUN").sum()
        ind["volume_w"] = pd.DataFrame({"vol": v, "avg52": v.rolling(52).mean()})

    # Own cycle risk score: average of five readings, each ranked against all
    # earlier history (0 = cheapest ever seen at that time, 1 = most expensive).
    comps = {"Distance from fair value": exp_pct(resid),
             "Mayer multiple": exp_pct(ind["mayer"]),
             "1-year ROI": exp_pct(np.log(ind["roi1y"]))}
    if "mvrv_z" in ind:
        comps["MVRV Z-score"] = exp_pct(ind["mvrv_z"])
    if "puell" in ind:
        comps["Puell multiple"] = exp_pct(ind["puell"])
    cdf = pd.DataFrame(comps)
    ind["risk_parts"] = cdf
    ind["risk"] = cdf.mean(axis=1, skipna=True).where(cdf.notna().sum(axis=1) >= 3).dropna()

    # Current cycle position.
    pk = pd.Timestamp(PEAKS[-1])
    since = p[pk:]
    ind["cycle_low"] = (since.idxmin(), float(since.min()))
    ind["days_since_peak"] = (last - pk).days
    ind["days_since_halving"] = (last - pd.Timestamp(HALVINGS[-1])).days
    ind["days_to_halving"] = (pd.Timestamp(NEXT_HALVING_EST) - last).days
    return ind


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
        roi = seg / at(p, a)
        out.append((a.strftime(label_fmt), (seg.index - a).days.values, roi.values))
    return out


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
        fig.update_yaxes(type="log", tickvals=LOG_TICKS, ticktext=LOG_TEXT)
    if ytitle:
        fig.update_yaxes(title_text=ytitle)
    if yfmt:
        fig.update_yaxes(tickformat=yfmt)
    if dates:  # legend moves under the chart so it never collides with the 1Y/4Y/All buttons
        fig.update_layout(legend=dict(y=-0.1, yanchor="top"), margin=dict(b=56))
        fig.update_layout(xaxis=dict(rangeselector=dict(
            buttons=[dict(count=1, label="1Y", step="year", stepmode="backward"),
                     dict(count=4, label="4Y", step="year", stepmode="backward"),
                     dict(step="all", label="All")],
            bgcolor="#2a2a2a", activecolor="#4a4a4a", font=dict(color=TEXT, size=11),
            x=1, xanchor="right", y=1.02, yanchor="bottom")))
    return fig


def line(x, y, name, color, width=2, dash=None, hover="%{y:,.0f}", **kw):
    return go.Scatter(x=x, y=y, name=name, mode="lines",
                      line=dict(color=color, width=width, dash=dash),
                      hovertemplate=f"{name}: {hover}<extra></extra>", **kw)


def thin(s, keep_days=1100):
    """Daily points for recent history, weekly before that (smaller page on mobile)."""
    if not isinstance(s.index, pd.DatetimeIndex) or len(s) < keep_days:
        return s
    cut = s.index[-1] - pd.Timedelta(days=keep_days)
    return pd.concat([s[:cut].iloc[::7], s[cut:]])


def hline(fig, y, text=None, row=None):
    kw = dict(row=row, col=1) if row else {}
    if text:
        kw.update(annotation_text=text, annotation_font=dict(color=TEXT2, size=10),
                  annotation_position="top left")
    fig.add_hline(y=y, line=dict(color=NEUTRAL, width=1, dash="dot"), **kw)


def two_rows(heights=(0.62, 0.38)):
    return make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=list(heights))


def cycle_overlay_fig(paths, ytitle, log=True, ref=1.0, height=360, xmax=None):
    fig = go.Figure()
    n = len(paths)
    for i, (lab, d, r) in enumerate(paths):
        cur = i == n - 1
        fig.add_trace(go.Scatter(x=d, y=r, name=lab + (" (now)" if cur else ""), mode="lines",
                                 line=dict(color=SERIES[i % len(SERIES)], width=3 if cur else 1.6),
                                 opacity=1 if cur else 0.85,
                                 hovertemplate=f"{lab}: " + "%{y:.3f}<extra></extra>"))
    style(fig, height=height, log=log, ytitle=ytitle, dates=False)
    fig.update_xaxes(title_text="Days", title_font=dict(color=TEXT2, size=11))
    if xmax:
        fig.update_xaxes(range=[0, xmax])
    if ref is not None:
        hline(fig, ref)
    return fig


def html_fig(fig, div_id):
    return pio.to_html(fig, include_plotlyjs=False, full_html=False, div_id=div_id,
                       config={"displayModeBar": False, "responsive": True, "scrollZoom": False})


# ---------- page ----------
def usd(x):
    return f"${x:,.0f}"


def build():
    btc, fng, macro, status, bg = load()
    ind = compute(btc)
    p, last = ind["price"], ind["last"]
    reg = ind["reg"]
    sections, tiles, notes = [], [], []

    def section(sid, title, how, fig, now=""):
        sections.append(f'<section id="{sid}"><h2>{title}</h2><p class="how">{how}</p>'
                        f'{html_fig(fig, sid + "-fig")}'
                        + (f'<p class="now">{now}</p>' if now else "") + "</section>")

    # --- tiles ---
    low_d, low_v = ind["cycle_low"]
    pk = pd.Timestamp(PEAKS[-1])
    tiles.append(("Price", usd(p.iloc[-1]), f"close {last:%d %b %Y}"))
    tiles.append(("From all-time high", f"{ind['drawdown'].iloc[-1]:.1%}",
                  f"peak {usd(at(p, pk))} on {pk:%d %b %Y}"))
    tiles.append(("Low since peak", usd(low_v), f"daily close {low_d:%d %b %Y} ({low_v / at(p, pk) - 1:.1%})"))
    tiles.append(("Days since peak", f"{ind['days_since_peak']}", "past lows: day 164, 406, 363, 377"))
    tiles.append(("Days since halving", f"{ind['days_since_halving']}", "past lows: day 777, 889, 924"))
    tiles.append(("Next halving (est.)", f"{ind['days_to_halving']} days", f"~{pd.Timestamp(NEXT_HALVING_EST):%b %Y}"))
    if not ind["risk"].empty:
        tiles.append(("Own cycle risk (0-1)", f"{ind['risk'].iloc[-1]:.2f}", f"as of {ind['risk'].index[-1]:%d %b}"))
    if "mvrv" in ind:
        tiles.append(("MVRV", f"{ind['mvrv'].iloc[-1]:.2f}",
                      f"realised price {usd(ind['realised'].iloc[-1])} ({ind['mvrv'].index[-1]:%d %b})"))
        tiles.append(("MVRV Z-score", f"{ind['mvrv_z'].iloc[-1]:.2f}", f"on-chain as of {ind['mvrv'].index[-1]:%d %b}"))
    tiles.append(("Mayer multiple", f"{ind['mayer'].iloc[-1]:.2f}", "price / 200-day average"))
    tiles.append(("1-year ROI", f"{ind['roi1y'].iloc[-1]:.2f}x", "price / price a year ago"))
    tiles.append(("Vs power-law fair value", f"{ind['vs_fair'].iloc[-1]:+.0%}",
                  f"fair value {usd(reg['fair'][last])}"))
    if fng is not None and not fng.empty:
        tiles.append(("Fear & Greed", f"{int(fng['value'].iloc[-1])}",
                      f"{fng['value_classification'].iloc[-1]} ({fng.index[-1]:%d %b})"))

    # --- 1. Price and log regression ---
    fig = go.Figure()
    for col, name, color, dash in (("hi2", "+2 SD", RED, "dot"), ("hi1", "+1 SD", RED, "dash"),
                                   ("fair", "Fair value", NEUTRAL, None), ("lo1", "-1 SD", GREEN, "dash"),
                                   ("lo2", "-2 SD", GREEN, "dot")):
        fig.add_trace(line(thin(reg[col]).index, thin(reg[col]), name, color, 1.3, dash))
    fig.add_trace(line(thin(p).index, thin(p), "Price", BLUE, 2))
    style(fig, height=400, log=True, ytitle="USD")
    section("regression", "Power-law (log regression) bands",
            "Log price against log time since 2009, fitted to all history, with bands one and two standard "
            "deviations away. Extends 18 months ahead. Each cycle's top has reached a lower band than the last.",
            fig, f"Now {usd(p.iloc[-1])} ({ind['vs_fair'].iloc[-1]:+.0%} vs fair value {usd(reg['fair'][last])}); "
                 f"-1 SD {usd(reg['lo1'][last])}, -2 SD {usd(reg['lo2'][last])}.")

    # --- 2. Own risk score ---
    if not ind["risk"].empty:
        r = ind["risk"]
        fig = two_rows()
        fig.add_trace(line(thin(p).index, thin(p), "Price", BLUE), row=1, col=1)
        fig.add_trace(line(thin(r).index, thin(r), "Cycle risk", ORANGE, hover="%{y:.2f}"), row=2, col=1)
        style(fig, height=440)
        fig.update_yaxes(type="log", tickvals=LOG_TICKS, ticktext=LOG_TEXT, row=1, col=1)
        fig.update_yaxes(range=[0, 1], row=2, col=1)
        hline(fig, 0.2, "0.2", row=2)
        hline(fig, 0.8, "0.8", row=2)
        parts = ind["risk_parts"].iloc[-1].dropna()
        section("risk", "Own cycle risk score (0-1)",
                "Average of five readings, each ranked against all earlier history: distance from power-law fair "
                "value, Mayer multiple, 1-year ROI, MVRV Z-score and Puell multiple. Past cycle lows read about "
                "0.05; the 2021 and 2025 tops read about 0.75 and 0.6. This dashboard's own formula.",
                fig, "Parts now: " + ", ".join(f"{k} {v:.2f}" for k, v in parts.items()) + ".")

    # --- 3. Bull market support band ---
    wk = ind["weekly"].dropna()
    wk = wk[wk.index >= wk.index[-1] - pd.Timedelta(days=4 * 365)]
    fig = go.Figure()
    fig.add_trace(line(wk.index, wk["sma20w"], "20W SMA", ORANGE, 1.6))
    fig.add_trace(line(wk.index, wk["ema21w"], "21W EMA", AQUA, 1.6))
    fig.add_trace(line(wk.index, wk["close"], "Weekly close", BLUE, 2))
    style(fig, log=True, ytitle="USD")
    lw = wk.iloc[-1]
    section("bmsb", "Bull market support band",
            "Weekly close against the 20-week simple and 21-week exponential averages. Bull markets tend to hold "
            "above the band; bear market rallies tend to fail at it.",
            fig, f"Last weekly close {usd(lw['close'])}; band {usd(min(lw['sma20w'], lw['ema21w']))}-"
                 f"{usd(max(lw['sma20w'], lw['ema21w']))} ({lw['close'] / lw['sma20w'] - 1:+.0%} vs 20W SMA).")

    # --- 4. Long moving averages ---
    cut = last - pd.Timedelta(days=8 * 365)
    fig = go.Figure()
    for s, n, c in ((ind["sma200d"], "200D SMA", ORANGE), (ind["sma50w"], "50W SMA", AQUA),
                    (ind["sma200w"], "200W SMA", YELLOW), (p, "Price", BLUE)):
        s = s[cut:]
        fig.add_trace(line(s.index, s, n, c, 2 if n == "Price" else 1.6))
    style(fig, log=True, ytitle="USD")
    section("ma", "Long moving averages",
            "200-day, 50-week and 200-week averages. Cycle lows have usually come near or below the 200-week line.",
            fig, f"200D {usd(ind['sma200d'].iloc[-1])}, 50W {usd(ind['sma50w'].iloc[-1])}, "
                 f"200W {usd(ind['sma200w'].iloc[-1])}.")

    # --- 5. Realised price and MVRV ---
    if "mvrv" in ind:
        rp, mv, z = ind["realised"], ind["mvrv"], ind["mvrv_z"]
        fig = two_rows()
        fig.add_trace(line(thin(rp).index, thin(rp), "Realised price", ORANGE), row=1, col=1)
        fig.add_trace(line(thin(p).index, thin(p), "Price", BLUE), row=1, col=1)
        fig.add_trace(line(thin(mv).index, thin(mv), "MVRV", AQUA, hover="%{y:.2f}"), row=2, col=1)
        style(fig, height=440)
        fig.update_yaxes(type="log", tickvals=LOG_TICKS, ticktext=LOG_TEXT, row=1, col=1)
        hline(fig, 1, "MVRV 1", row=2)
        section("realised", "Realised price and MVRV",
                "Realised price is the average price at which every coin last moved: the market's cost basis. "
                "MVRV is price divided by it. Below 1, the average holder is at a loss; past lows came at 0.7-0.8.",
                fig, f"Realised price {usd(rp.iloc[-1])}, MVRV {mv.iloc[-1]:.2f} ({mv.index[-1]:%d %b %Y}).")

        fig = go.Figure()
        fig.add_trace(line(thin(z).index, thin(z), "MVRV Z-score", MAGENTA, hover="%{y:.2f}"))
        style(fig, ytitle="Z")
        hline(fig, 0, "0")
        section("mvrvz", "MVRV Z-score",
                "How far market value sits above realised value, in standard deviations. Cycle lows have come "
                "below 0; tops have come lower each cycle.", fig, f"Now {z.iloc[-1]:.2f}.")

    if "puell" in ind:
        pu = ind["puell"]
        fig = go.Figure()
        fig.add_trace(line(thin(pu).index, thin(pu), "Puell multiple", YELLOW, hover="%{y:.2f}"))
        style(fig, log=True, ytitle="Multiple")
        hline(fig, 0.5, "0.5")
        section("puell", "Puell multiple",
                "Daily miner issuance in USD against its 1-year average. Low readings mean miners are under "
                "pressure, which has lined up with cycle lows.", fig, f"Now {pu.iloc[-1]:.2f}.")

    # --- 6. Cycle overlays ---
    pk_paths = overlays(p, PEAKS, PEAKS[1:] + [None])
    section("peakroi", "ROI from each cycle peak",
            "Price divided by the price at each cycle peak, by days since that peak. The thick line is now.",
            cycle_overlay_fig(pk_paths, "ROI (x peak price)", xmax=1500),
            f"Now {pk_paths[-1][2][-1]:.3f} on day {pk_paths[-1][1][-1]}. Past lows: "
            + ", ".join(f"{lab} {r.min():.3f}" for lab, _, r in pk_paths[:-1]) + ".")

    bt = BOTTOMS + [None]
    bt_paths = overlays(p, BOTTOMS, BOTTOMS[1:] + [None])
    section("bottomroi", "ROI from each cycle low",
            "Price divided by the price at each cycle low, by days since that low.",
            cycle_overlay_fig(bt_paths, "ROI (x low price)"),
            f"Now {bt_paths[-1][2][-1]:.3f} on day {bt_paths[-1][1][-1]}; this cycle peaked at "
            f"{bt_paths[-1][2].max():.2f}x.")

    hv_paths = overlays(p, HALVINGS, HALVINGS[1:] + [None])
    section("halvingroi", "ROI from each halving",
            "Price divided by the price on each halving day. Each cycle has returned less from its halving.",
            cycle_overlay_fig(hv_paths, "ROI (x halving price)"),
            f"Now {hv_paths[-1][2][-1]:.3f} on day {hv_paths[-1][1][-1]}. Peaks: "
            + ", ".join(f"{lab} {r.max():.1f}x" for lab, _, r in hv_paths) + ".")

    # --- 7. Midterm-year YTD ---
    fig = go.Figure()
    curves = {}
    for y in MIDTERM_YEARS:
        seg = p[f"{y}-01-01":f"{y}-12-31"]
        if seg.empty:
            continue
        curves[y] = pd.Series(seg.values / seg.iloc[0], index=seg.index.dayofyear)
    past = pd.DataFrame({y: c for y, c in curves.items() if y != MIDTERM_YEARS[-1]})
    if len(past.columns) >= 2:
        mu, sd = past.mean(axis=1), past.std(axis=1)
        fig.add_trace(go.Scatter(x=list(mu.index) + list(mu.index[::-1]),
                                 y=list(mu + sd) + list((mu - sd)[::-1]), fill="toself",
                                 fillcolor="rgba(138,138,138,0.18)", line=dict(width=0),
                                 name="Mean ± 1 SD", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=mu.index, y=mu, name="Mean of past midterms", mode="lines",
                                 line=dict(color=NEUTRAL, width=1.5, dash="dash"),
                                 hovertemplate="Mean: %{y:.2f}<extra></extra>"))
    for i, (y, c) in enumerate(curves.items()):
        cur = y == MIDTERM_YEARS[-1]
        fig.add_trace(go.Scatter(x=c.index, y=c.values, name=str(y), mode="lines",
                                 line=dict(color=SERIES[i], width=3 if cur else 1.5),
                                 hovertemplate=f"{y}: " + "%{y:.2f}<extra></extra>"))
    style(fig, log=True, ytitle="x 1 Jan price", dates=False)
    fig.update_xaxes(title_text="Day of year", title_font=dict(color=TEXT2, size=11))
    hline(fig, 1)
    yc = curves.get(MIDTERM_YEARS[-1])
    section("midterm", "Midterm years: year-to-date ROI",
            "Each midterm year's price divided by its 1 January price, with the mean and spread of past midterm "
            "years.", fig,
            (f"{MIDTERM_YEARS[-1]} now {yc.iloc[-1]:.3f}. Past years ended: "
             + ", ".join(f"{y} {c.iloc[-1]:.2f}" for y, c in curves.items() if y != MIDTERM_YEARS[-1]) + ".")
            if yc is not None else "")

    hk_paths = overlays(p, SEPT_MIDTERM_HIKES, [None] * len(SEPT_MIDTERM_HIKES), "%b %Y", max_days=365)
    section("hike", "After the September midterm rate hike",
            "Price divided by the price on the day of each September Fed hike in a midterm year.",
            cycle_overlay_fig(hk_paths, "ROI (x hike-day price)"),
            f"Now {hk_paths[-1][2][-1]:.3f} on day {hk_paths[-1][1][-1]}. Past lows: "
            + ", ".join(f"{lab} {r.min():.2f}" for lab, _, r in hk_paths[:-1]) + ".")

    # --- 8. Running ROI and drawdown ---
    r1 = ind["roi1y"].dropna()
    r1 = r1[last - pd.Timedelta(days=12 * 365):]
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
    style(fig, ytitle="From ATH", yfmt=".0%")
    section("drawdown", "Drawdown from all-time high", "How far price sits below its previous peak.", fig,
            f"Now {ind['drawdown'].iloc[-1]:.1%}; deepest this cycle {low_v / at(p, pk) - 1:.1%}.")

    # --- 9. Volume ---
    if "volume_w" in ind:
        vw = ind["volume_w"].dropna()[last - pd.Timedelta(days=4 * 365):]
        fig = go.Figure()
        fig.add_trace(go.Bar(x=vw.index, y=vw["vol"] / 1e9, name="Weekly spot volume", marker_color=BLUE,
                             hovertemplate="Volume: $%{y:,.0f}bn<extra></extra>"))
        fig.add_trace(line(vw.index, vw["avg52"] / 1e9, "52-week average", ORANGE, hover="$%{y:,.0f}bn"))
        style(fig, ytitle="$bn")
        section("volume", "Weekly spot volume", "Reported spot volume by week. Capitulation weeks stand out "
                "well above the 52-week average.", fig,
                f"Last week ${vw['vol'].iloc[-1] / 1e9:,.0f}bn vs average ${vw['avg52'].iloc[-1] / 1e9:,.0f}bn.")

    # --- 9b. Holder profitability and cohorts (BGeometrics) ---
    if bg is not None and not bg.empty:
        def last_of(col):
            s_ = bg[col].dropna() if col in bg else pd.Series(dtype=float)
            return (s_.index[-1], float(s_.iloc[-1])) if not s_.empty else (None, None)

        if "supply_profit" in bg:
            sp = bg["supply_profit"].dropna()
            if sp.median() > 100:  # reported in BTC: convert to % of supply
                sply = btc["SplyCur"].reindex(sp.index).ffill()
                sp = (sp / sply * 100).dropna()
            fig = go.Figure()
            fig.add_trace(line(sp.index, sp, "Supply in profit", GREEN, hover="%{y:.1f}%"))
            style(fig, ytitle="% of supply")
            fig.update_yaxes(range=[0, 100])
            hline(fig, 50, "50%")
            section("supplyprofit", "Supply in profit",
                    "Share of all coins whose price when they last moved is below today's price. Cycle lows have "
                    "come after this fell below 50% (more coins in loss than in profit). Data: BGeometrics.",
                    fig, f"{sp.iloc[-1]:.1f}% on {sp.index[-1]:%d %b %Y}.")
            tiles.append(("Supply in profit", f"{sp.iloc[-1]:.0f}%", f"as of {sp.index[-1]:%d %b}"))

        if "nupl" in bg:
            nu = bg["nupl"].dropna()
            fig = go.Figure()
            fig.add_trace(line(nu.index, nu, "NUPL", MAGENTA, hover="%{y:.2f}"))
            style(fig, ytitle="NUPL")
            for y_, t_ in ((0, "0 capitulation"), (0.25, "0.25"), (0.5, "0.5"), (0.75, "0.75 euphoria")):
                hline(fig, y_, t_)
            section("nupl", "Net unrealised profit/loss (NUPL)",
                    "Unrealised profit minus loss as a share of market value. Below 0 the market as a whole is "
                    "under water, which has marked cycle lows. Data: BGeometrics.",
                    fig, f"{nu.iloc[-1]:.2f} on {nu.index[-1]:%d %b %Y}.")
            tiles.append(("NUPL", f"{nu.iloc[-1]:.2f}", f"as of {nu.index[-1]:%d %b}"))

        if {"sth_realized_price", "lth_realized_price"} & set(bg.columns):
            start = bg.index.min()
            fig = go.Figure()
            if "lth_realized_price" in bg:
                lt = bg["lth_realized_price"].dropna()
                fig.add_trace(line(lt.index, lt, "Long-term holder cost", AQUA, 1.6))
            if "realised" in ind:
                rp = ind["realised"][start:]
                fig.add_trace(line(rp.index, rp, "Realised price (all)", ORANGE, 1.6))
            if "sth_realized_price" in bg:
                st_ = bg["sth_realized_price"].dropna()
                fig.add_trace(line(st_.index, st_, "Short-term holder cost", YELLOW, 1.6))
            pp = p[start:]
            fig.add_trace(line(pp.index, pp, "Price", BLUE, 2))
            style(fig, log=True, ytitle="USD")
            d_, sth = last_of("sth_realized_price")
            _, lth = last_of("lth_realized_price")
            section("holders", "Holder cost bases",
                    "Average purchase price of short-term holders (coins moved in the last ~155 days), long-term "
                    "holders and all coins. Bear markets often bottom near or below the long-term holder line. "
                    "Data: BGeometrics, Coin Metrics.", fig,
                    (f"Short-term holder cost {usd(sth)}" if sth else "")
                    + (f", long-term holder cost {usd(lth)}" if lth else "")
                    + (f" ({d_:%d %b %Y})." if d_ is not None else "."))
            if sth:
                tiles.append(("Short-term holder cost", usd(sth), f"as of {d_:%d %b}"))

        if "btc_dominance" in bg:
            dom = bg["btc_dominance"].dropna()
            if dom.median() < 1:
                dom = dom * 100
            stab = None
            if "stablecoin_supply" in bg:
                mc = btc["CapMrktCurUSD"].reindex(dom.index).ffill()
                total = mc / (dom / 100)
                stab = (bg["stablecoin_supply"].reindex(dom.index) / total * 100).dropna()
            fig = two_rows((0.5, 0.5)) if stab is not None and not stab.empty else go.Figure()
            if stab is not None and not stab.empty:
                fig.add_trace(line(dom.index, dom, "BTC dominance", ORANGE, hover="%{y:.1f}%"), row=1, col=1)
                fig.add_trace(line(stab.index, stab, "Stablecoin dominance", AQUA, hover="%{y:.1f}%"), row=2, col=1)
                style(fig, height=440)
                fig.update_yaxes(ticksuffix="%")
                now_txt = (f"BTC dominance {dom.iloc[-1]:.1f}%, stablecoin dominance {stab.iloc[-1]:.1f}% "
                           f"({dom.index[-1]:%d %b %Y}).")
                tiles.append(("Stablecoin dominance", f"{stab.iloc[-1]:.1f}%", f"as of {stab.index[-1]:%d %b}"))
            else:
                fig.add_trace(line(dom.index, dom, "BTC dominance", ORANGE, hover="%{y:.1f}%"))
                style(fig, ytitle="%")
                now_txt = f"BTC dominance {dom.iloc[-1]:.1f}% ({dom.index[-1]:%d %b %Y})."
            tiles.append(("BTC dominance", f"{dom.iloc[-1]:.1f}%", f"as of {dom.index[-1]:%d %b}"))
            section("dominance", "Dominance",
                    "BTC's share of total crypto market value, and stablecoins' share (stablecoin supply divided by "
                    "total crypto market value). Rising stablecoin dominance means money waiting on the sidelines; "
                    "it peaks near market lows. Data: BGeometrics, Coin Metrics.", fig, now_txt)

    # --- 10. Fear and greed ---
    if fng is not None and not fng.empty:
        f = fng["value"].astype(float)
        f = f[last - pd.Timedelta(days=3 * 365):]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=f.index, y=f, name="Daily", mode="lines",
                                 line=dict(color=BLUE, width=1), opacity=0.6,
                                 hovertemplate="Daily: %{y:.0f}<extra></extra>"))
        fig.add_trace(line(f.index, f.rolling(30).mean(), "30-day average", ORANGE, hover="%{y:.0f}"))
        style(fig, ytitle="0-100")
        fig.update_yaxes(range=[0, 100])
        hline(fig, 25, "Extreme fear")
        hline(fig, 75, "Extreme greed")
        section("fng", "Crypto Fear & Greed Index", "Sentiment from 0 (extreme fear) to 100 (extreme greed). "
                "Data: alternative.me.", fig,
                f"Now {int(fng['value'].iloc[-1])} ({fng['value_classification'].iloc[-1]}); "
                f"30-day average {f.rolling(30).mean().iloc[-1]:.0f}.")

    # --- 11. Liquidity ---
    if macro is not None and {"WALCL", "RRPONTSYD", "WTREGEN"} <= set(macro.columns):
        m = macro.asfreq("D").ffill()
        nl = (m["WALCL"] / 1000 - m["RRPONTSYD"] - m["WTREGEN"] / 1000).dropna()
        nl = nl[nl.index >= "2015-01-01"]
        mm = macro.resample("ME").last().ffill()
        parts = {}
        for col, sign in (("DFF", 1), ("DGS2", 1), ("DTWEXBGS", 1)):
            if col in mm:
                parts[col] = mm[col].rolling(120, min_periods=60).rank(pct=True)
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
                "Top: Fed balance sheet minus reverse repo minus the Treasury account. Bottom: our tightness gauge, "
                "the average 10-year percentile of policy rate, 2-year yield, dollar index and falling M2 and Fed "
                "balance sheet growth (higher = tighter). Data: FRED.", fig,
                f"Net liquidity ${nl.iloc[-1]:,.0f}bn ({yoy:+.1%} over a year); tightness {tight.iloc[-1]:.2f} "
                f"({tight.index[-1]:%b %Y}).")

    # --- freshness ---
    price_age = (pd.Timestamp(datetime.now(timezone.utc).date()) - last).days
    onchain_last = ind["mvrv"].index[-1] if "mvrv" in ind else None
    if price_age > 3:
        notes.append(f"Price data is {price_age} days old. Check the Actions tab on GitHub.")
    if onchain_last is not None and (last - onchain_last).days > 7:
        notes.append(f"On-chain data (MVRV, realised price) ends {onchain_last:%d %b %Y}; "
                     "Coin Metrics has not published newer values.")
    fred_fail = [k for k, v in status.items() if k.startswith("fred_") and isinstance(v, dict) and not v.get("ok")]
    if fred_fail:
        notes.append("Macro data (FRED) did not update; liquidity charts may be missing or old. "
                     "Add the free FRED key described in the README.")
    for k, v in status.items():
        if not k.startswith("fred_") and isinstance(v, dict) and v.get("ok") is False:
            notes.append(f"Source failed on last update: {k}.")
        if isinstance(v, dict) and v.get("metrics_missing"):
            notes.append("Coin Metrics no longer serves: " + ", ".join(v["metrics_missing"]) + ".")

    now = datetime.now(timezone.utc).astimezone(TZ)
    page = render(tiles, sections, notes, now, last)
    SITE.mkdir(exist_ok=True)
    (SITE / "index.html").write_text(page, encoding="utf-8")
    summary = {"built": now.strftime("%Y-%m-%d %H:%M %Z"), "price_last": str(last.date()),
               "price": round(float(p.iloc[-1]), 2), "price_age_days": price_age,
               "onchain_last": str(onchain_last.date()) if onchain_last is not None else None,
               "risk": round(float(ind["risk"].iloc[-1]), 3) if not ind["risk"].empty else None,
               "notes": notes}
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


def render(tiles, sections, notes, now, last):
    tile_html = "".join(f'<div class="tile"><div class="k">{k}</div><div class="v">{v}</div>'
                        f'<div class="s">{s}</div></div>' for k, v, s in tiles)
    note_html = "".join(f'<div class="note">{n}</div>' for n in notes)
    toc = "".join(f'<a href="#{sid}">{t}</a>' for sid, t in
                  (("regression", "Regression"), ("risk", "Risk"), ("bmsb", "Support band"), ("ma", "MAs"),
                   ("realised", "Realised"), ("mvrvz", "MVRV Z"), ("puell", "Puell"), ("peakroi", "From peak"),
                   ("bottomroi", "From low"), ("halvingroi", "Halving"), ("midterm", "Midterm"),
                   ("hike", "Rate hike"), ("roi1y", "1Y ROI"), ("drawdown", "Drawdown"), ("volume", "Volume"),
                   ("supplyprofit", "In profit"), ("nupl", "NUPL"), ("holders", "Holder cost"),
                   ("dominance", "Dominance"), ("fng", "Fear & Greed"), ("liquidity", "Liquidity"),
                   ("refs", "Links")))
    refs = "".join(f'<li><a href="{u}" rel="noopener">{n}</a>{" - " + d if d else ""}</li>' for n, u, d in REFERENCES)
    return f"""<!DOCTYPE html>
<html lang="en-GB"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex">
<title>BTC cycle dashboard</title>
<script src="{PLOTLY_JS}" charset="utf-8"></script>
<style>
:root {{ color-scheme: dark; }}
body {{ margin:0; background:{SURF}; color:{TEXT}; font:15px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif; }}
main {{ max-width:960px; margin:0 auto; padding:14px 12px 40px; }}
h1 {{ font-size:20px; margin:4px 0 2px; }}
h2 {{ font-size:17px; margin:0 0 4px; }}
.sub {{ color:{TEXT2}; font-size:13px; margin:0 0 12px; }}
.tiles {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(150px,1fr)); gap:8px; margin:10px 0 14px; }}
.tile {{ background:#222; border:1px solid #2e2e2e; border-radius:10px; padding:9px 10px; }}
.tile .k {{ color:{TEXT2}; font-size:12px; }}
.tile .v {{ font-size:21px; font-weight:600; margin:2px 0; font-variant-numeric:tabular-nums; }}
.tile .s {{ color:{TEXT2}; font-size:11.5px; }}
nav {{ display:flex; gap:6px; overflow-x:auto; padding:6px 0 10px; position:sticky; top:0; background:{SURF}; z-index:5; }}
nav a {{ flex:none; color:{TEXT}; background:#262626; border-radius:14px; padding:4px 10px; font-size:12.5px; text-decoration:none; }}
section {{ border-top:1px solid #2a2a2a; padding:14px 0 6px; }}
.how {{ color:{TEXT2}; font-size:13px; margin:0 0 4px; }}
.now {{ font-size:13.5px; margin:4px 0 0; }}
.note {{ background:#3a2a12; border:1px solid #6b4a12; color:#ffd9a0; border-radius:8px; padding:8px 10px; margin:6px 0; font-size:13px; }}
a {{ color:#6aabf1; }}
footer {{ color:{TEXT2}; font-size:12px; border-top:1px solid #2a2a2a; margin-top:18px; padding-top:10px; }}
</style></head>
<body><main>
<h1>BTC cycle dashboard</h1>
<p class="sub">Daily data to {last:%d %b %Y}. Built {now:%d %b %Y %H:%M} Helsinki time. Personal, non-commercial; not financial advice.</p>
{note_html}
<div class="tiles">{tile_html}</div>
<nav>{toc}</nav>
{''.join(sections)}
<section id="refs"><h2>Cross-check elsewhere</h2><p class="how">Free sites with charts this dashboard does not have. Links only; no data is copied from them.</p><ul>{refs}</ul></section>
<footer>Data: <a href="https://coinmetrics.io/">Coin Metrics</a> Community Network Data (CC BY-NC 4.0), with Kraken public prices for days not yet published;
Fear &amp; Greed Index: <a href="https://alternative.me/crypto/fear-and-greed-index/">alternative.me</a>;
supply in profit, NUPL, holder cost bases, dominance and stablecoin supply: <a href="https://bgeometrics.com/">BGeometrics</a> (free tier; recent days can lag about a week);
macro: <a href="https://fred.stlouisfed.org/">FRED, Federal Reserve Bank of St. Louis</a>.
Risk score, regression lines and liquidity gauge are this dashboard's own formulas.</footer>
</main></body></html>"""


if __name__ == "__main__":
    build()

"""Fixed dates the dashboard uses. Edit here if a new cycle peak, low or halving is confirmed."""

GENESIS = "2009-01-03"

# Market cycle peaks: highest daily close in Coin Metrics data (dates are the UTC
# day the close belongs to; sites using next-day timestamps show one day later).
PEAKS = ["2011-06-08", "2013-12-04", "2017-12-16", "2021-11-08", "2025-10-06"]

# Market cycle lows that followed each peak (2022: the final low on 21 Nov; the
# 9 Nov FTX close was $20 lower). The current cycle's low is found automatically
# (lowest close since the last peak) and shown as provisional.
BOTTOMS = ["2011-11-18", "2015-01-14", "2018-12-15", "2022-11-09"]

HALVINGS = ["2012-11-28", "2016-07-09", "2020-05-11", "2024-04-20"]
NEXT_HALVING_EST = "2028-04-15"  # fallback only; the dashboard estimates it from block height
NEXT_HALVING_HEIGHT = 1_050_000
HEIGHT_BEFORE_DATA = 68_784  # blocks mined up to 17 Jul 2010, where the daily data starts

MIDTERM_YEARS = [2014, 2018, 2022, 2026]

# Federal Reserve rate hikes delivered in September of US midterm years.
SEPT_MIDTERM_HIKES = ["2018-09-26", "2022-09-21", "2026-09-16"]

# Cycle colour key, shared by every chart: each line is coloured by the cycle top
# it belongs to (the bear market after a top keeps that top's colour).
CYCLE_COLOURS = {2011: "#8a8a8a", 2013: "#338ced", 2017: "#e76624", 2021: "#00a888", 2025: "#e24d8b", 2029: "#d28e05"}

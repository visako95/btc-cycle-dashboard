"""Fixed dates the dashboard uses. Edit here if a new cycle peak, low or halving is confirmed."""

GENESIS = "2009-01-03"

# Market cycle peaks (daily close basis).
PEAKS = ["2011-06-10", "2013-12-04", "2017-12-17", "2021-11-09", "2025-10-06"]

# Market cycle lows that followed each peak. The current cycle's low is found
# automatically (lowest price since the last peak) and marked "provisional".
BOTTOMS = ["2011-11-21", "2015-01-14", "2018-12-15", "2022-11-21"]

HALVINGS = ["2012-11-28", "2016-07-09", "2020-05-11", "2024-04-20"]
NEXT_HALVING_EST = "2028-04-15"  # block 1,050,000; estimate, moves with hash rate

MIDTERM_YEARS = [2014, 2018, 2022, 2026]

# Federal Reserve rate hikes delivered in September of US midterm years.
SEPT_MIDTERM_HIKES = ["2018-09-26", "2022-09-21", "2026-09-16"]

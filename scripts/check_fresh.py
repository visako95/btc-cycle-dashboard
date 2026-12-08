"""Fail (so GitHub emails you) if critical dashboard data has gone stale. Non-critical stale sources are
listed in the log and shown as a warning at the top of the page, but do not fail the run."""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from freshness import sanity, stale, whale_check

DATA = Path(__file__).resolve().parent.parent / "data"
today = datetime.now(timezone.utc).date()
bad = stale(DATA, today)
crit = [r for r in bad if r["critical"]]
for r in bad:
    when = "missing" if r["last"] is None else f"last value {r['last']:%Y-%m-%d} ({r['age']} days old, limit {r['limit']})"
    print(f"{'CRITICAL' if r['critical'] else 'warning'}: {r['label']}: {when}")
san = sanity(DATA, today)
for r in san:
    print(f"{'CRITICAL' if r['critical'] else 'check'}: {r['label']} on {r['date']:%Y-%m-%d}: {r['detail']}")
crit_s = [r for r in san if r["critical"]]
# Whale chart data (context only): listed, never fails the run.
st_f = DATA / "fetch_status.json"
wh = whale_check(json.loads(st_f.read_text()) if st_f.exists() else {}, today)
for r in wh:
    print(f"check (whale chart, context only): {r['label']} on {r['date']:%Y-%m-%d}: {r['detail']}")
if crit or crit_s:
    print("DATA PROBLEM: " + "; ".join([r["label"] for r in crit] + [r["label"] + " (implausible value)" for r in crit_s]))
    sys.exit(1)
print(f"Data fresh: {len(bad)} non-critical source(s) behind, 0 critical; {len(san)} sanity note(s)"
      + (f"; {len(wh)} whale-chart note(s)" if wh else ""))

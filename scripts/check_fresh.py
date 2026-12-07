"""Fail (so GitHub emails you) if critical dashboard data has gone stale. Non-critical stale sources are
listed in the log and shown as a warning at the top of the page, but do not fail the run."""
import sys
from datetime import datetime, timezone
from pathlib import Path

from freshness import stale

DATA = Path(__file__).resolve().parent.parent / "data"
today = datetime.now(timezone.utc).date()
bad = stale(DATA, today)
crit = [r for r in bad if r["critical"]]
for r in bad:
    when = "missing" if r["last"] is None else f"last value {r['last']:%Y-%m-%d} ({r['age']} days old, limit {r['limit']})"
    print(f"{'CRITICAL' if r['critical'] else 'warning'}: {r['label']}: {when}")
if crit:
    print("STALE DATA: " + "; ".join(r["label"] for r in crit))
    sys.exit(1)
print(f"Data fresh: {len(bad)} non-critical source(s) behind, 0 critical")

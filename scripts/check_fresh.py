"""Fail (so GitHub emails you) if critical dashboard data has gone stale. Non-critical stale sources are
listed in the log and shown as a warning at the top of the page, but do not fail the run."""
import sys
from datetime import datetime, timezone
from pathlib import Path

from freshness import exchange_check, itc_check, sanity, second_source, stale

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
# Exchange activity charts (context only): listed, never fails the run.
ex = exchange_check(DATA, today)
for r in ex:
    print(f"check (exchange charts, context only): {r['label']} on {r['date']:%Y-%m-%d}: {r['detail']}")
# Into The Cryptoverse BTC risk (context only): listed, never fails the run. "info" = the feed ended as expected
# when the ITC subscription ends (about 05 Jan 2027).
itc = itc_check(DATA, today)
for r in itc:
    kind = "info (ITC, context only)" if r["info"] else "check (ITC, context only)"
    print(f"{kind}: {r['label']} on {r['date']:%Y-%m-%d}: {r['detail']}")
# Second source (Bitview) for MVRV and Puell: listed, never fails the run. "check" = the two sources disagree, so
# verify before acting on an alert; "info" = they agree, or Bitview could not be compared today.
sec = second_source(DATA, today)
for r in sec["issues"]:
    print(f"check (second source): {r['label']} on {r['date']:%Y-%m-%d}: {r['detail']}")
if not sec["issues"]:
    print(f"info (second source): Bitview {sec['text']}")
if crit or crit_s:
    print("DATA PROBLEM: " + "; ".join([r["label"] for r in crit] + [r["label"] + " (implausible value)" for r in crit_s]))
    sys.exit(1)
print(f"Data fresh: {len(bad)} non-critical source(s) behind, 0 critical; {len(san)} sanity note(s)"
      + (f"; {len(ex)} exchange-chart note(s)" if ex else "")
      + (f"; {len(sec['issues'])} second-source mismatch(es)" if sec["issues"] else "")
      + (f"; {sum(not r['info'] for r in itc)} ITC note(s)" if any(not r["info"] for r in itc) else ""))

"""Self-test of the built dashboard (07 Dec 2026). Runs after the build and before the page is published.
If anything here fails, the workflow stops before deploying, so the last good page stays online and GitHub emails you.
Checks the page structure, every chart's data, the plan data the alert emails use, and that key readings are plausible.
"""
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "site"
problems, notes = [], []


def check(ok, msg):
    if not ok:
        problems.append(msg)


page_f, plan_f = SITE / "index.html", SITE / "plan.json"
check(page_f.exists(), "site/index.html is missing")
check(plan_f.exists(), "site/plan.json is missing")
if problems:
    print("SELF-TEST FAILED: " + "; ".join(problems))
    sys.exit(1)

html = page_f.read_text()
size_mb = len(html.encode()) / 1e6
check(1.0 < size_mb < 20, f"page size {size_mb:.1f} MB is outside 1-20 MB")

# Sections the plan and the menu rely on.
ids = set(re.findall(r'\sid="([^"]+)"', html))
for sid in ("overview", "plan", "buyplan", "bottom", "pa", "exit", "monitor", "monitor-table"):
    check(sid in ids, f"section #{sid} is missing")
nav = re.search(r"<nav>(.*?)</nav>", html, flags=re.S)
check(nav is not None, "menu (nav) is missing")
if nav:
    for h in re.findall(r'href="#([^"]+)"', nav.group(1)):
        check(h in ids, f"menu link #{h} has no target")
dead = sorted({h for h in re.findall(r'href="#([^"]+)"', html) if h not in ids})
if dead:   # a dead link in the text is a flaw, not a reason to hold the page back
    notes.append(f"in-page links without a target: {dead[:5]}")
dup = [k for k in ids if html.count(f' id="{k}"') > 1]
check(not dup, f"duplicate element ids: {dup[:5]}")

def check_labels(cid, spec):
    """On a log axis Plotly reads a label's height as a power of ten, and a label far outside the data squashes the whole
    chart (bubble risk chart, found 25 Dec 2026). Labels must sit within a factor of 20 of the plotted values."""
    lay = spec.get("layout") or {}
    for a in lay.get("annotations") or []:
        ref, y = str(a.get("yref") or "y"), a.get("y")
        if ref == "paper" or "domain" in ref or (lay.get("yaxis" + ref[1:]) or {}).get("type") != "log" or not isinstance(y, (int, float)):
            continue
        ys = [v for tr in spec["data"] if (tr.get("yaxis") or "y") == ref for v in (tr.get("y") or [])
              if isinstance(v, (int, float)) and v > 0]
        if ys:
            check(math.log10(min(ys)) - 1.3 <= y <= math.log10(max(ys)) + 1.3,
                  f"chart {cid}: label '{a.get('text')}' sits far outside its data and squashes the chart")


# Every chart: a placeholder and valid JSON data with no NaN or Infinity.
specs = re.findall(r'<script type="application/json" id="([^"]+)-spec">(.*?)</script>', html, flags=re.S)
boxes = re.findall(r'<div id="([^"]+)" class="lazy-plot"', html)
check(len(specs) >= 25, f"only {len(specs)} charts on the page (expected about 30)")
check(set(boxes) == {i for i, _ in specs}, "chart boxes and chart data do not match")
for cid, js in specs:
    try:
        spec = json.loads(js)
        check(isinstance(spec.get("data"), list) and spec["data"], f"chart {cid} has no traces")
        check_labels(cid, spec)
    except ValueError as e:
        check(False, f"chart {cid} data is not valid JSON ({e})")
    check("NaN" not in js.replace('"NaN"', "") and "Infinity" not in js, f"chart {cid} contains NaN or Infinity")

# Scripts the page needs, and their syntax when Node is available (it is on GitHub's runners).
check("window.whenPlot" in html, "chart loader script is missing")
check("__DATA__" not in html, "a script template was not filled in (__DATA__ left on the page)")
blocks = re.findall(r"<script(?![^>]*(?:src=|application/json))[^>]*>(.*?)</script>", html, flags=re.S)
check(len(blocks) >= 3, f"only {len(blocks)} inline scripts (expected the chart loader, price action and exit planner)")
if shutil.which("node"):
    for i, b in enumerate(blocks):
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as fh:
            fh.write(b)
        r = subprocess.run(["node", "--check", fh.name], capture_output=True, text=True)
        check(r.returncode == 0, f"inline script {i} has a syntax error: {r.stderr.strip()[:160]}")
else:
    notes.append("node not found: script syntax not checked")

# Plan data used by the alert emails.
try:
    plan = json.loads(plan_f.read_text())
except ValueError as e:
    plan = {}
    check(False, f"plan.json is not valid JSON ({e})")
check("NaN" not in plan_f.read_text(), "plan.json contains NaN")
for k in ("date", "price", "score", "steps", "monitor", "data_check", "break_rule", "next_halving"):
    check(k in plan, f"plan.json lacks '{k}'")
if plan:
    check(isinstance(plan.get("price"), (int, float)) and plan["price"] > 0, "BTC price in plan.json is not positive")
    check(isinstance(plan.get("score"), (int, float)) and 0 <= plan["score"] <= 1, f"score {plan.get('score')} is outside 0-1")
    check(len(plan.get("steps", [])) >= 6, "plan.json has fewer plan steps than expected")
    check(plan.get("monitor", {}).get("mode") in ("intact", "caution", "break"), "monitor mode is missing or unknown")
    for st in plan.get("steps", []):
        check(st.get("side") in ("buy", "sell") and st.get("id"), f"malformed plan step: {str(st)[:80]}")

# Checklist: three columns, whose totals add up to the rows listed (bottom conditions + recovery confirmations).
bottom = html[html.find('<section id="bottom">'):]
bottom = bottom[:bottom.find("</section>")]
n_rows = bottom.count('<div class="bc-row"><div class="bc-name">')
totals = re.findall(r'<div class="bc-sum"><b>\d+ / (\d+)</b>.*?recovery: \d+ / (\d+)', bottom, flags=re.S)
check(n_rows >= 15, "bottom checklist rows are missing")
check(len(totals) == 3 and all(int(c) >= 13 and int(c) + int(r) == n_rows for c, r in totals),
      f"bottom checklist totals are missing or do not match its {n_rows} rows")

if problems:
    print("SELF-TEST FAILED:")
    for p in problems:
        print(" - " + p)
    sys.exit(1)
print(f"Self-test passed: {len(specs)} charts, {len(blocks)} scripts, {size_mb:.1f} MB page" +
      (f" ({'; '.join(notes)})" if notes else ""))

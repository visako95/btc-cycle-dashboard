"""Email alerts through GitHub issues.

GitHub emails the repository owner about every new issue. This script opens:
- one issue when a plan step fires (its trigger hit or its latest date arrived): act on it, then close it;
- a heads-up 14 days before a step's latest date, while the step is still open;
- a note when the overall score moves into or out of the past-low or past-top zone;
- on the first run, one issue confirming alerts are on, with the current status.
Already-sent alerts are remembered in data/alerts_state.json so nothing is sent twice.
"""
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
PLAN = ROOT / "site" / "plan.json"
STATE = ROOT / "data" / "alerts_state.json"
HEADS_UP_DAYS = 14


def money(x):
    return f"${x:,.0f}" if x else "n/a"


def main():
    repo = os.environ.get("GITHUB_REPOSITORY", "")
    token = os.environ.get("GITHUB_TOKEN", "")
    owner, name = (repo.split("/") + [""])[:2]
    site = f"https://{owner}.github.io/{name}/#plan"
    plan = json.loads(PLAN.read_text())
    state = json.loads(STATE.read_text()) if STATE.exists() else {"setup": False, "notified": [], "zone": None}
    today = datetime.now(timezone.utc).date()
    events = []  # (id, title, body)

    def step_line(st):
        verb = "Sell" if st["side"] == "sell" else "Buy"
        if st["fired"]:
            how = "trigger hit" if st["why"] == "trigger" else "latest date reached"
            return f"- ✅ {verb} {st['share']}% (step {st['step']}): {st['trigger']}. Fired {st['when']} ({how}) at {money(st['price'])}."
        return (f"- ⏳ {verb} {st['share']}% (step {st['step']}): {st['trigger']} (today ≈ {money(st.get('level'))}). "
                f"Latest date {st['latest']}.")

    if not state.get("setup"):
        lines = "\n".join(step_line(st) for st in plan["steps"])
        body = (f"@{owner} Plan alerts are on. You'll get an issue like this (and an email) whenever a step fires, "
                f"{HEADS_UP_DAYS} days before a step's latest date, and when the score changes zone.\n\n"
                f"**Status on {plan['date']}** (BTC {money(plan['price'])}, overall score {plan['score']}):\n{lines}\n\n"
                "Steps marked ✅ had already fired before alerts were switched on, so they won't be sent again.\n\n"
                f"Dashboard: {site}\n\nClose this issue once read.")
        events.append(("setup", "✅ BTC plan alerts are on", body))
        state["notified"] = sorted(set(state.get("notified", [])) | {st["id"] for st in plan["steps"] if st["fired"]})
        state["zone"] = plan["zone"]
    else:
        for st in plan["steps"]:
            verb = "SELL" if st["side"] == "sell" else "BUY"
            of_what = ("of the BTC you held when the sell window opened" if st["side"] == "sell"
                       else "of the cash set aside for buying back")
            if st["fired"] and st["id"] not in state["notified"]:
                how = "trigger hit" if st["why"] == "trigger" else "latest date reached"
                body = (f"@{owner} **{verb} {st['share']}% {of_what}.**\n\n"
                        f"- Step {st['step']}: {st['trigger']}\n- Fired: {st['when']} ({how})\n"
                        f"- Price then: {money(st['price'])}\n\n"
                        "The rule was set in advance: act on this step now, without waiting for a better price. "
                        "Spot only, no leverage. Close this issue when done.\n\n"
                        f"Dashboard: {site}")
                events.append((st["id"], f"{'🔴' if verb == 'SELL' else '🟢'} {verb} {st['share']}% now: step {st['step']} ({how})", body))
            elif not st["fired"]:
                latest = datetime.strptime(st["latest"], "%Y-%m-%d").date()
                opens = datetime.strptime(st["opens"], "%Y-%m-%d").date()
                left = (latest - today).days
                key = f"{st['id']}:heads-up"
                if opens <= today and 0 <= left <= HEADS_UP_DAYS and key not in state["notified"]:
                    body = (f"@{owner} Step {st['step']} ({verb.lower()} {st['share']}%) has not triggered yet. "
                            f"Its latest date is **{st['latest']}** ({left} days). If the trigger "
                            f"({st['trigger']}, today ≈ {money(st.get('level'))}) doesn't hit first, you {verb.lower()} on "
                            f"that date.\n\nDashboard: {site}")
                    events.append((key, f"⏰ {left} days to {verb.lower()} step {st['step']} deadline ({st['latest']})", body))
        if plan["zone"] != state.get("zone"):
            names = {"low": "the past-low zone (where the last three cycle lows formed)",
                     "top": "the past-top zone (where the last three cycle tops formed)", "mid": "between past lows and tops"}
            body = (f"@{owner} The overall score is now {plan['score']}, {names[plan['zone']]}. This is information, "
                    f"not a plan step.\n\nDashboard: {site}")
            events.append((f"zone:{plan['date']}", f"ℹ️ Score moved to {plan['zone']} zone ({plan['score']})", body))
            state["zone"] = plan["zone"]

    failed = 0
    for eid, title, body in events:
        if not token or not repo:
            print(f"[dry run] {title}")
            continue
        r = requests.post(f"https://api.github.com/repos/{repo}/issues", timeout=30,
                          headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
                          json={"title": title, "body": body})
        if r.status_code == 201:
            print(f"Alert sent: {title}")
            if eid == "setup":
                state["setup"] = True
            elif not eid.startswith("zone:"):
                state["notified"] = sorted(set(state["notified"]) | {eid})
        else:
            failed += 1
            print(f"FAILED to send alert '{title}': HTTP {r.status_code} {r.text[:200]}")
    STATE.write_text(json.dumps(state, indent=1))
    if not events:
        print("No new alerts.")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

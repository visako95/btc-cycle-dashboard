"""Email alerts through GitHub issues.

GitHub emails the repository owner about every new issue. This script opens:
- one issue when a plan step fires (its trigger hit or its latest date arrived): act on it, then close it;
- a heads-up 14 days before a step's latest date, while the step is still open;
- a note when the overall score moves into or out of the past-low or past-top zone;
- on the first run, one issue confirming alerts are on, with the current status;
- cycle-break monitor: one issue when a test turns red (broken) or back, and when the monitor's mode changes.
  In cycle-break mode, a step that fires only because its date arrived says to wait for a trigger instead.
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
    mon = plan.get("monitor") or {}
    break_mode = mon.get("mode") == "break"
    mon_site = site.replace("#plan", "#monitor")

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
                hold = break_mode and st["why"] == "date"
                action = ("⚠️ **Cycle-break mode is ON**: the date alone no longer acts. Do NOT act on this step until "
                          "its trigger hits; check the cycle-break monitor on the dashboard." if hold else
                          "The rule was set in advance: act on this step now, without waiting for a better price.")
                via = f", {st['via']}" if st.get("via") else ""
                body = (f"@{owner} **{verb} {st['share']}% {of_what}.**\n\n"
                        f"- Step {st['step']}: {st['trigger']}\n- Fired: {st['when']} ({how}{via})\n"
                        f"- Price then: {money(st['price'])}\n\n"
                        f"{action} Spot only, no leverage. Close this issue when done.\n\n"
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
        dca = plan.get("dca") or {}
        if dca.get("active") and dca["id"] not in state["notified"]:
            why = "; ".join(dca.get("why") or []) or "price above the 200-week SMA, score above 0.08"
            body = (f"@{owner} **Weekly buy (buy plan v2): {dca['units']} unit{'s' if dca['units'] != 1 else ''} this week.**"
                    f"\n\n- Week closing {dca['week_end']}: weekly close {money(dca['close'])}\n- Why: {why}\n"
                    f"- One unit = half A of your buy money divided by {dca['weeks']}. Stop when half A is used up.\n"
                    f"- Window {dca['window'][0]} to {dca['window'][1]}. The four signal buys (12.5% each) come as "
                    f"separate emails.\n\nSpot only, no leverage.\n\nDashboard: {site}#buyplan")
            events.append((dca["id"], f"🟢 Weekly buy: {dca['units']} unit{'s' if dca['units'] != 1 else ''} (buy plan v2)", body))
        net = plan.get("net") or {}
        if net.get("armed") and not net.get("fired") and net["id"] not in state["notified"]:
            body = (f"@{owner} **Near-miss net armed (sell rule v3.1).** BTC reached {net['arm']}x its 20-week average "
                    f"on {net['armed_on']}. From now on, if BTC closes at or below **{money(net['stop'])}** "
                    f"({net['drop']:.0%} under the highest close since, {money(net['high'])}), sell everything not yet "
                    f"sold. The stop level rises as the high rises; the dashboard shows the current level. The "
                    f"2.5x and 3.1x steps still act first if they come.\n\nSpot only, no leverage.\n\nDashboard: {site}")
            events.append((net["id"], f"🟠 Near-miss net armed: sell the rest below {money(net['stop'])}", body))
        if plan["zone"] != state.get("zone"):
            names = {"low": "the past-low zone (where the last three cycle lows formed)",
                     "top": "the past-top zone (where the last three cycle tops formed)", "mid": "between past lows and tops"}
            body = (f"@{owner} The overall score is now {plan['score']}, {names[plan['zone']]}. This is information, "
                    f"not a plan step.\n\nDashboard: {site}")
            events.append((f"zone:{plan['date']}", f"ℹ️ Score moved to {plan['zone']} zone ({plan['score']})", body))
            state["zone"] = plan["zone"]

    # Cycle-break monitor: email on red tests and mode changes (amber is shown on the page only).
    if mon:
        tests = mon.get("tests", {})
        modes = {"intact": "Cycle intact", "caution": "Caution (1-2 tests broken)", "break": "CYCLE-BREAK MODE (3+ broken)"}
        lines = "\n".join(f"- {v['status'].upper()}: {v['name']}: {v['now']}" for v in tests.values())
        if "monitor" not in state:
            body = (f"@{owner} The cycle-break monitor is on: {len(tests)} tests of whether the four-year cycle still "
                    f"behaves as before. You'll get an issue when a test turns red or the mode changes.\n\n"
                    f"**Now: {modes.get(mon.get('mode'), mon.get('mode'))}** ({mon.get('breaks')} broken, "
                    f"{mon.get('watch')} on watch)\n{lines}\n\nDashboard: {mon_site}")
            events.append(("monitor:setup", "🧭 Cycle-break monitor is on", body))
        else:
            old = state["monitor"]
            for tid, v in tests.items():
                was = old.get(tid)
                if v["status"] == "break" and was != "break":
                    events.append((f"monitor:{tid}:{plan['date']}", f"🚨 Cycle-break test turned red: {v['name']}",
                                   f"@{owner} **{v['name']}** is now broken.\n\n- Now: {v['now']}\n- Rule: {v['rule']}\n\n"
                                   f"Mode: {modes.get(mon.get('mode'))} ({mon.get('breaks')} broken).\n\nDashboard: {mon_site}"))
                elif was == "break" and v["status"] != "break":
                    events.append((f"monitor:{tid}:{plan['date']}", f"✅ Cycle-break test no longer red: {v['name']}",
                                   f"@{owner} {v['name']} is now {v['status']}: {v['now']}.\n\nDashboard: {mon_site}"))
            if state.get("mode") and mon.get("mode") != state.get("mode"):
                events.append((f"monitor:mode:{plan['date']}", f"🧭 Cycle-break monitor: {modes.get(mon.get('mode'))}",
                               f"@{owner} The monitor moved from {modes.get(state['mode'])} to "
                               f"**{modes.get(mon.get('mode'))}**.\n\n{lines}\n\nDashboard: {mon_site}"))
        state["monitor"] = {k: v["status"] for k, v in tests.items()}
        state["mode"] = mon.get("mode")

    # Cycle-break mode rule (07 Dec 2026): in break mode, 75% follows the 50-week average, 25% core is never sold.
    br = plan.get("break_rule") or {}
    bev = br.get("event")
    if break_mode and bev and bev["id"] not in state.get("notified", []):
        recent = (today - datetime.strptime(bev["date"], "%Y-%m-%d").date()).days <= 14
        if recent:
            verb = "SELL 75% (keep your 25% core)" if bev["side"] == "sell" else "BUY BACK the 75%"
            events.append((bev["id"], f"{'🔴' if bev['side'] == 'sell' else '🟢'} Break mode: {verb}",
                           f"@{owner} Cycle-break mode is on, so the 50-week rule acts.\n\n- Signal: {bev['why']} "
                           f"on {bev['date']} at {money(bev['price'])}\n- 50-week average now: {money(br.get('ma50'))}\n\n"
                           "Spot only, no leverage. Act on this signal now, then close this issue.\n\n"
                           f"Dashboard: {mon_site}"))
        state.setdefault("notified", []).append(bev["id"])

    failed = 0
    # Data check (07 Dec 2026): every alert says whether the data behind it is fresh and cross-checked,
    # so a stalled or wrong feed can never produce an unflagged buy or sell email.
    dc = plan.get("data_check") or {}
    warn = []
    if dc.get("stale"):
        warn.append("stale data: " + "; ".join(dc["stale"]))
    if dc.get("sanity"):
        warn.append("data that looks wrong: " + "; ".join(dc["sanity"]))
    if (dc.get("price_diff_pct") or 0) > 2:
        warn.append(f"Coin Metrics and Kraken closes differ by {dc['price_diff_pct']}%")
    sec = dc.get("second") or {}   # Bitview, second source for MVRV and Puell (24 Dec 2026)
    if sec.get("state") == "differs":
        warn.append("a second source disagrees: " + str(sec.get("text", "")))
    second = (", MVRV and Puell match a second source (Bitview)." if sec.get("state") == "ok" else
              ". The second source for MVRV and Puell (Bitview) was not available.")
    check = ("\n\n⚠️ **Data check failed** (" + "; ".join(warn) + "). Check the price on an exchange and the "
             "dashboard warnings before acting." if warn else
             "\n\n✔️ Data check: all sources fresh, no implausible jumps, price matches Kraken within 2%" + second +
             " Still confirm the price on your exchange before acting.")
    events = [(eid, title, body + check) for eid, title, body in events]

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
            elif not eid.startswith(("zone:", "monitor:")):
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

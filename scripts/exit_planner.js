(function () {
  // Exit planner. Data is built by build_site.py; inputs stay in this browser (localStorage) and are never sent anywhere.
  var D = __DATA__;
  var KEY = "btcExitPlanner.v1";
  var STARTS = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9];
  var PROFILES = [["Conservative", 0], ["Moderate", 1], ["Aggressive", 2], ["Patient", 3], ["Late", 4], ["Top band only", 5]];
  var OFF = { beg: 0, mid: 0.05, top: 0.1 };
  var FORMULA = { con: "y + y + y + y ... (equal amounts)", lin: "y + 2y + 3y + 4y ... (more at each higher band)",
                  exp: "y + 2y + 4y + 8y ... (doubles at each higher band)" };
  var ST = { mode: "proj", pos: "mid", strat: "lin", unit: "usd", amt: 1, peak: D.peak_default, low: Math.round(D.low), lowSet: false };
  try { var saved = JSON.parse(localStorage.getItem(KEY) || "{}"); for (var k in saved) { if (k in ST) ST[k] = saved[k]; } } catch (e) {}
  if (ST.unit === "eur" && !D.eurusd) ST.unit = "usd";
  if (!ST.lowSet) ST.low = Math.round(D.low);  // follow the dashboard's cycle low unless you typed your own

  function $(id) { return document.getElementById(id); }
  function save() { try { localStorage.setItem(KEY, JSON.stringify(ST)); } catch (e) {} }
  function r2(x) { return Math.round(x * 100) / 100; }
  function levels() { return STARTS.map(function (a) { return r2(a + OFF[ST.pos]); }); }
  function weights(n) {
    var w = [], s = 0, i;
    for (i = 0; i < n; i++) { w.push(ST.strat === "con" ? 1 : ST.strat === "lin" ? i + 1 : Math.pow(2, i)); s += w[i]; }
    return w.map(function (x) { return x / s; });
  }
  function priceAt(r) {
    if (ST.mode === "proj") {
      var L = +ST.low, G = +ST.peak;
      if (!(L > 0 && G > L)) return null;
      return L * Math.pow(G / L, r);
    }
    var v = D.cur[r.toFixed(2)];
    return v == null ? null : v;
  }
  function money(usd, compact) {
    if (usd == null || isNaN(usd)) return "n/a";
    var v = usd, sym = "$";
    if (ST.unit === "eur" && D.eurusd) { v = usd / D.eurusd; sym = "€"; }
    if (compact) {
      if (v >= 1e6) return sym + (v / 1e6).toFixed(2) + "M";
      if (v >= 1e3) return sym + (v / 1e3).toFixed(1) + "K";
      return sym + v.toFixed(0);
    }
    return sym + Math.round(v).toLocaleString("en-GB");
  }
  function pct(x, d) { return (x * 100).toFixed(d == null ? 0 : d) + "%"; }

  function drawControls() {
    document.querySelectorAll("#exit .seg").forEach(function (g) {
      g.querySelectorAll("button").forEach(function (b) {
        b.classList.toggle("on", ST[g.dataset.k] === b.dataset.v);
        if (g.dataset.k === "unit" && b.dataset.v === "eur") b.disabled = !D.eurusd;
      });
    });
    $("xt-amt").value = ST.amt;
    $("xt-peak").value = ST.peak;
    $("xt-low").value = ST.low;
    $("xt-proj-inputs").style.display = ST.mode === "proj" ? "" : "none";
    $("xt-formula").textContent = FORMULA[ST.strat];
  }

  // Peak-range helper: extrapolate the shrinking low-to-peak multiples of the last three cycles (log scale).
  function peakRange() {
    var m = D.multiples.slice(-3).map(Math.log), L = +ST.low;
    if (m.length < 3 || !(L > 0)) return [];
    var slope = (m[2] - m[0]) / 2, mean = (m[0] + m[1] + m[2]) / 3, step = m[2] - m[1];
    return [["Low", "straight-line trend through the last three cycles", Math.exp(mean + 2 * slope)],
            ["Middle", "shrinks as much as last time", Math.exp(m[2] + step)],
            ["High", "shrinks half as much as last time", Math.exp(m[2] + step / 2)]].map(function (x) {
      return { name: x[0], how: x[1], mult: x[2], peak: Math.round(L * x[2] / 1000) * 1000 };
    });
  }

  function drawHelper() {
    var pr = peakRange(), el = $("xt-helper");
    if (!pr.length) { el.innerHTML = ""; return; }
    var last = D.prev_peak;
    el.innerHTML = '<div class="xt-k">Peak-range helper (tap to use)</div><div class="seg">' + pr.map(function (x) {
      return '<button type="button" data-peak="' + x.peak + '"' + (+ST.peak === x.peak ? ' class="on"' : "") + ">" + x.name + " " +
             money(x.peak, true) + "</button>";
    }).join("") + '</div><div class="dim">' + pr.map(function (x) {
      return x.name + ": " + x.mult.toFixed(1) + "x the low (" + x.how + "), " + (x.peak / last).toFixed(2) + "x the 2025 peak";
    }).join(". ") + ". Low-to-peak multiples were " + D.multiples.slice(-3).map(function (v) { return v + "x"; }).join(", ") +
      ". Three data points, so treat these as a range, not a forecast; they move with the cycle low.</div>";
  }

  function drawSummary() {
    var t;
    if (ST.mode === "proj") {
      var L = +ST.low, G = +ST.peak;
      if (!(L > 0 && G > L)) { $("xt-summary").textContent = "Enter a projected peak above the cycle low."; return; }
      var rNow = Math.log(D.price / L) / Math.log(G / L);
      t = "Risk 0 = the cycle low (" + money(L) + "), risk 1.0 = your projected peak (" + money(G) + "), evenly spaced on a log scale. " +
          "Today's price (" + money(D.price) + ") sits at risk " + Math.max(rNow, 0).toFixed(2) + ". " +
          "Your peak is " + (G / L).toFixed(1) + "x the low; past cycles went " + D.multiples.map(function (m) { return m + "x"; }).join(", ") +
          " from low to peak, shrinking each time.";
    } else {
      t = "Bands = the price BTC would need today for the dashboard's overall score to reach each level (score now " +
          D.score_now.toFixed(2) + "). Past tops reached " + D.tops_score.join(", ") + " (2013, 2017, 2021, 2025), so the high bands " +
          "may never come. n/a = not reachable at today's inputs. The levels drift as time passes.";
    }
    $("xt-summary").textContent = t;
  }

  function drawTable() {
    var lv = levels(), px = lv.map(priceAt), amt = Math.max(+ST.amt || 0, 0);
    var h = "<thead><tr><th>Profile</th>" + lv.map(function (r) { return '<th class="num">' + r.toFixed(2) + "</th>"; }).join("") +
            '<th class="num">Total</th></tr></thead><tbody>';
    PROFILES.forEach(function (pr) {
      var s = pr[1], w = weights(6 - s), tot = 0, unsold = 0, cells = "";
      for (var k = 0; k < 6; k++) {
        if (k < s) { cells += '<td class="num dim">–</td>'; continue; }
        var wk = w[k - s];
        if (ST.unit === "pct") { cells += '<td class="num sell">' + pct(wk, 1) + "</td>"; continue; }
        if (px[k] == null) { unsold += wk; cells += '<td class="num dim">n/a</td>'; continue; }
        var v = amt * wk * px[k]; tot += v;
        cells += '<td class="num sell">' + money(v, true) + "</td>";
      }
      var totTxt;
      if (ST.unit === "pct") totTxt = "100%";
      else {
        totTxt = money(tot, true);
        if (unsold > 0) totTxt += '<br><span class="dim">' + pct(unsold) + " unsold</span>";
        else if (amt > 0) totTxt += '<br><span class="dim">avg ' + money(tot / amt, true) + "/BTC</span>";
      }
      h += "<tr><td>" + pr[0] + "</td>" + cells + '<td class="num now">' + totTxt + "</td></tr>";
    });
    $("xt-table").innerHTML = h + "</tbody>";
  }

  function drawBands() {
    var h = '<thead><tr><th>Risk band</th><th class="num">Start</th><th class="num">Middle</th><th class="num">Top</th></tr></thead><tbody>';
    STARTS.forEach(function (a) {
      h += "<tr><td>" + a.toFixed(1) + "–" + (a + 0.1).toFixed(1) + '</td><td class="num">' + money(priceAt(a)) +
           '</td><td class="num">' + money(priceAt(r2(a + 0.05))) + '</td><td class="num">' + money(priceAt(r2(a + 0.1))) + "</td></tr>";
    });
    h += '<tr><td>1.0</td><td class="num">' + money(priceAt(1.0)) + "</td><td></td><td></td></tr>";
    $("xt-bands").innerHTML = h + "</tbody>";
  }

  // Replay: sales only inside the plan's sell window (day 365 to 535 after the halving), at the first daily close at or
  // above a band; whatever is unsold goes the way the plan does (trend break after day 450, else day 535).
  function capture(c, s, guess) {
    var lv = levels().slice(s), w = weights(lv.length), got = 0, left = 0;
    for (var k = 0; k < lv.length; k++) {
      var hit = -1, i;
      if (ST.mode === "proj") {
        var G = c.peak * guess, band = c.low * Math.pow(G / c.low, lv[k]);
        for (i = 0; i < c.close.length; i++) { if (c.close[i] >= band) { hit = i; break; } }
      } else {
        for (i = 0; i < c.score.length; i++) { if (c.score[i] != null && c.score[i] >= lv[k] - 1e-9) { hit = i; break; } }
      }
      if (hit >= 0) got += w[k] * c.close[hit]; else left += w[k];
    }
    return (got + left * c.backstop) / c.peak;
  }

  function drawReplay() {
    var cy = D.cycles, h, note;
    function avg(f) { var s = 0; cy.forEach(function (c) { s += f(c); }); return s / cy.length; }
    function mn(f) { return Math.min.apply(null, cy.map(f)); }
    if (ST.mode === "proj") {
      var guesses = [0.75, 1.0, 1.25, 1.5];
      h = "<thead><tr><th>Profile</th>" + guesses.map(function (g) {
        return '<th class="num">' + (g === 1 ? "Exact peak" : "Peak guess " + (g > 1 ? "+" : "") + Math.round((g - 1) * 100) + "%") + "</th>";
      }).join("") + "</tr></thead><tbody>";
      PROFILES.forEach(function (pr) {
        h += "<tr><td>" + pr[0] + "</td>" + guesses.map(function (g) {
          return '<td class="num">' + pct(avg(function (c) { return capture(c, pr[1], g); })) +
                 '<br><span class="dim">worst ' + pct(mn(function (c) { return capture(c, pr[1], g); })) + "</span></td>";
        }).join("") + "</tr>";
      });
      var v3 = avg(function (c) { return c.v3; });
      h += '<tr><td><b>Your sell rule v3.1</b></td><td class="num now" colspan="4">' + pct(v3) + ' avg, worst ' +
           pct(mn(function (c) { return c.v3; })) + "<br><span class=\"dim\">needs no peak guess</span></td></tr>";
      note = "Average share of each cycle's peak close collected (2013, 2017, 2021, 2025), if you had set the peak exactly, " +
             "25% too low, or 25% / 50% too high. A guess that is a bit too high can score better than an exact one: fewer coins " +
             "sell early and the rest goes on day 535, which landed near the last three tops. Uses the real cycle lows, so it " +
             "flatters the planner: live, you won't know either number.";
    } else {
      h = "<thead><tr><th>Profile</th>" + cy.map(function (c) { return '<th class="num">' + c.year + "</th>"; }).join("") +
          '<th class="num">Average</th></tr></thead><tbody>';
      PROFILES.forEach(function (pr) {
        var vals = cy.map(function (c) { return capture(c, pr[1], 1); });
        h += "<tr><td>" + pr[0] + "</td>" + vals.map(function (v) { return '<td class="num">' + pct(v) + "</td>"; }).join("") +
             '<td class="num now">' + pct(vals.reduce(function (a, b) { return a + b; }, 0) / vals.length) + "</td></tr>";
      });
      h += "<tr><td><b>Your sell rule v3.1</b></td>" + cy.map(function (c) { return '<td class="num">' + pct(c.v3) + "</td>"; }).join("") +
           '<td class="num now">' + pct(avg(function (c) { return c.v3; })) + "</td></tr>";
      note = "Share of each cycle's peak close collected when sales follow the overall score as it was on each day " +
             "(no hindsight on the score itself).";
    }
    $("xt-bt").innerHTML = h + "</tbody>";
    $("xt-bt-note").textContent = note + " Sales only count from day 365 to 535 after the halving, like your plan; " +
      "anything unsold is sold the way your plan does (20% drop after a 2.2x reading, trend break after day 450, " +
      "else day 535). Before Finnish tax.";
  }

  function draw() { drawControls(); drawHelper(); drawSummary(); drawTable(); drawBands(); drawReplay(); }

  document.querySelectorAll("#exit .seg").forEach(function (g) {
    g.addEventListener("click", function (e) {
      var b = e.target.closest("button");
      if (!b || b.disabled) return;
      ST[g.dataset.k] = b.dataset.v; save(); draw();
    });
  });
  [["xt-amt", "amt"], ["xt-peak", "peak"], ["xt-low", "low"]].forEach(function (p) {
    $(p[0]).addEventListener("input", function (e) {
      var v = parseFloat(e.target.value);
      if (!isNaN(v) && v >= 0) { ST[p[1]] = v; if (p[1] === "low") ST.lowSet = true; save(); drawHelper(); drawSummary(); drawTable(); drawBands(); drawReplay(); }
    });
  });
  $("xt-helper").addEventListener("click", function (e) {
    var b = e.target.closest("button");
    if (!b) return;
    ST.peak = +b.dataset.peak; save(); draw();
  });
  $("xt-reset").addEventListener("click", function () {
    ST = { mode: "proj", pos: "mid", strat: "lin", unit: "usd", amt: 1, peak: D.peak_default, low: Math.round(D.low), lowSet: false };
    try { localStorage.removeItem(KEY); } catch (e) {}
    draw();
  });
  draw();
})();

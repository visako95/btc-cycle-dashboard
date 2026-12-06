(function () {
  // Price-action chart helpers: rescale the price axis to the visible weeks, and update the current weekly candle
  // with a live spot price (public APIs, no key). Rules on the page still use daily closes.
  var D = __DATA__;
  var T = D.x.map(function (s) { return Date.parse(s + "T23:59:59Z"); });
  function ready(fn) { if (document.readyState === "complete") fn(); else window.addEventListener("load", fn); }
  ready(function () {
    var gd = document.getElementById("pa-fig");
    if (!gd || !window.Plotly || !gd.on) return;
    var busy = false;
    function rescale() {
      var fl = gd._fullLayout && gd._fullLayout.xaxis;
      if (!fl || !fl.range) return;
      var a = new Date(fl.range[0]).getTime(), b = new Date(fl.range[1]).getTime(), lo = Infinity, hi = -Infinity;
      for (var i = 0; i < T.length; i++) {
        if (T[i] < a || T[i] > b + 7 * 864e5) continue;
        if (D.lo[i] < lo) lo = D.lo[i];
        if (D.hi[i] > hi) hi = D.hi[i];
        for (var k = 0; k < D.mas.length; k++) {
          var v = D.mas[k][i];
          if (v != null && v > 0) { if (v < lo) lo = v; if (v > hi) hi = v; }
        }
      }
      if (!(lo > 0 && hi > lo)) return;
      var vmax = 0;
      for (var j = 0; j < T.length; j++) {
        if (T[j] >= a && T[j] <= b + 7 * 864e5 && D.vol[j] != null && D.vol[j] > vmax) vmax = D.vol[j];
      }
      var upd = { "yaxis.range": [Math.log10(lo * 0.9), Math.log10(hi * 1.1)], "yaxis.autorange": false };
      if (vmax > 0) { upd["yaxis2.range"] = [0, vmax * 1.15]; upd["yaxis2.autorange"] = false; }
      busy = true;
      Plotly.relayout(gd, upd)
        .then(function () { busy = false; }, function () { busy = false; });
    }
    gd.on("plotly_relayout", function (e) {
      if (busy || !e) return;
      if ("xaxis.range[0]" in e || "xaxis.range" in e || "xaxis.autorange" in e) setTimeout(rescale, 0);
    });

    // Live price: Coinbase, then CoinGecko. Only touches the current week's candle.
    var el = document.getElementById("pa-live"), n = D.x.length - 1;
    var weekEnd = T[n], op = D.op.slice(), hi = D.hi.slice(), lo = D.lo.slice(), cl = D.cl.slice();
    function show(px, src) {
      if (!(px > 0)) return;
      var now = Date.now(), t = new Date(now);
      var hh = ("0" + t.getHours()).slice(-2) + ":" + ("0" + t.getMinutes()).slice(-2);
      if (el) el.textContent = "Live: $" + Math.round(px).toLocaleString("en-GB") + " (" + src + ", " + hh +
        " your time). The candle for the current week updates with it; the plan's rules use daily closes.";
      if (now <= weekEnd) {
        cl[n] = px; if (px > hi[n]) hi[n] = px; if (px < lo[n]) lo[n] = px;
        try { Plotly.restyle(gd, { close: [cl], high: [hi], low: [lo], open: [op] }, [0]); } catch (e) {}
      }
    }
    function tick() {
      if (document.hidden) return;
      fetch("https://api.coinbase.com/v2/prices/BTC-USD/spot", { cache: "no-store" })
        .then(function (r) { return r.json(); })
        .then(function (j) { show(parseFloat(j.data.amount), "Coinbase"); })
        .catch(function () {
          fetch("https://api.coingecko.com/api/v3/simple/price?ids=bitcoin&vs_currencies=usd", { cache: "no-store" })
            .then(function (r) { return r.json(); })
            .then(function (j) { show(parseFloat(j.bitcoin.usd), "CoinGecko"); })
            .catch(function () { if (el) el.textContent = "Live price unavailable right now; chart shows the last daily update."; });
        });
    }
    tick();
    setInterval(tick, 60000);
    document.addEventListener("visibilitychange", function () { if (!document.hidden) tick(); });
  });
})();

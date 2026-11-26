// Results page: fetches /api/results and draws everything.
var $ = function (id) { return document.getElementById(id); };
var C = Charts;
var data = null;

function metricRows(obj, keys) {
  return Object.keys(obj).map(function (name) {
    return [C.esc(name)].concat(keys.map(function (k) { return C.num(obj[name][k]); }));
  });
}

function showCurrent() {
  var cur = data.current;
  $("regime").textContent = cur.regime;
  $("regime").className = "big-regime " + cur.regime;
  $("regime-date").textContent = "Based on market data up to " + cur.date + ".";
  $("probs").innerHTML = C.probBars(cur.probabilities);
  $("allocation").innerHTML = "Hold <b>" + C.pct(cur.spy_weight, 0) + " SPY</b> and <b>" +
    C.pct(1 - cur.spy_weight, 0) + "</b> in a defensive asset.";
  $("weights").innerHTML = C.table(["Regime", "SPY", "Defensive"],
    Object.keys(data.weights).map(function (r) {
      return ['<span class="' + r + '">' + r + "</span>", C.pct(data.weights[r], 0), C.pct(1 - data.weights[r], 0)];
    }));

  $("recent").innerHTML = C.table(["Date", "Predicted", "P(Bull)", "P(Bear)", "P(Stress)"],
    data.recent.map(function (r) {
      return [r.date, '<span class="' + r.predicted + '"><b>' + r.predicted + "</b></span>",
        C.pct(r.Bull), C.pct(r.Bear), C.pct(r.Stress)];
    }));
}

function showHistory() {
  var h = data.history;
  $("chart-pred").innerHTML = C.regimeChart(h.dates, h.spy, h.predicted);
  $("chart-actual").innerHTML = C.regimeChart(h.dates, h.spy, h.actual);
}

function showAccuracy() {
  var m = data.test_metrics, a = data.accuracy;
  var box = function (num, name) { return '<div class="stat"><div class="num">' + num + '</div><div class="name">' + name + "</div></div>"; };
  $("stats").innerHTML = box(C.num(m["Macro F1"]), "Macro F1") +
    box(C.num(m["Balanced accuracy"]), "Balanced accuracy") +
    box(C.num(m["Stress recall"]), "Stress recall") +
    box(C.pct(a.accuracy), "Plain accuracy");
  var beats = a.accuracy > a.largest_class_share;
  $("accuracy-note").textContent = "Plain accuracy is " + C.pct(a.accuracy) + " (" + a.correct + " of " + a.total + " test days correct). " +
    "Always predicting the most common regime would score " + C.pct(a.largest_class_share) + ", so " +
    (beats ? "the model does beat that simple rule on plain accuracy too. "
           : "plain accuracy is misleading here: the model is below that simple rule. ") +
    "Macro F1 and balanced accuracy treat all three regimes equally, so they are the main scores. Recall per regime: Bull " +
    C.num(m["Bull recall"], 2) + ", Bear " + C.num(m["Bear recall"], 2) + ", Stress " + C.num(m["Stress recall"], 2) + ".";
  $("confusion").innerHTML = C.confusionTable(a.labels, a.matrix);

  var names = Object.keys(data.baselines);
  var ours = names.length - 1;
  $("baselines").innerHTML = C.table(["Model", "Macro F1", "Balanced acc.", "Stress recall"],
    metricRows(data.baselines, ["Macro F1", "Balanced accuracy", "Stress recall"]), ours);

  var cols = ["Macro F1", "Balanced accuracy", "Stress recall"];
  $("ablation").innerHTML = C.table(["Components", "Macro F1", "Balanced acc.", "Stress recall"], metricRows(data.ablation, cols));
  var s = data.sensitivity;
  $("sensitivity").innerHTML = s
    ? "<h3>Label horizon</h3>" + C.table(["Horizon", "Macro F1", "Balanced acc.", "Stress recall"], metricRows(s.horizon, cols)) +
      "<h3>Stress cut-off (volatility percentile)</h3>" + C.table(["Cut-off", "Macro F1", "Balanced acc.", "Stress recall"], metricRows(s.cutoff, cols))
    : "";
}

function showBacktest() {
  var b = data.backtest[$("defensive").value];
  $("equity").innerHTML = C.lineChart(b.dates, b.curves);
  var rows = b.table.map(function (r) {
    return [C.esc(r.name), C.pct(r["CAGR"]), C.pct(r["Ann. volatility"]), C.num(r["Sharpe (rf=0)"], 2),
      C.pct(r["Max drawdown"]), C.pct(r["VaR 95% (1-day)"], 2), C.pct(r["CVaR 95% (1-day)"], 2)];
  });
  var hi = b.table.findIndex(function (r) { return r.name.indexOf("Regime strategy") === 0; });
  $("backtest-table").innerHTML = C.table(["Portfolio", "CAGR", "Ann. volatility", "Sharpe", "Max drawdown", "VaR 95%", "CVaR 95%"], rows, hi);
}

function start() {
  fetch("/api/results")
    .then(function (res) {
      if (res.status === 404) { return null; }
      if (!res.ok) { throw new Error("Server error " + res.status); }
      return res.json();
    })
    .then(function (d) {
      if (!d) {
        $("subtitle").textContent = "";
        $("empty").hidden = false;
        return;
      }
      data = d;
      var i = d.info;
      $("subtitle").textContent = "Model trained on " + i.trained_at.replace("T", " ") + ". Market data up to " + i.data_end + ".";
      showCurrent(); showHistory(); showAccuracy(); showBacktest();
      $("defensive").addEventListener("change", showBacktest);
      $("content").hidden = false;
    })
    .catch(function (e) {
      $("subtitle").textContent = "";
      $("empty").hidden = false;
      $("empty").textContent = "Could not load results: " + e.message;
    });
}
start();

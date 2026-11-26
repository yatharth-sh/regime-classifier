// Train page: shows the current model, starts training and polls the log.
var $ = function (id) { return document.getElementById(id); };
var C = Charts;
var timer = null;

function showModel() {
  fetch("/api/model").then(function (r) { return r.json(); }).then(function (m) {
    var s = m.settings;
    $("settings").innerHTML = C.table(["Setting", "Value"], [
      ["Training period", s.data_start + " to " + s.train_end],
      ["Test period", s.test_start + " onward"],
      ["Prediction horizon", s.horizon_days + " trading days"],
      ["Stress = forward volatility above the", s.stress_percentile + "th percentile of training data"],
      ["PCA components", s.pca_components],
      ["Extra volatility indicators", s.extra_features ? "on" : "off"],
      ["Probability smoothing", s.smooth_days > 1 ? s.smooth_days + " days" : "off"],
      ["Class-weight tuning", s.class_weight_tuning ? "on" : "off"],
      ["Tickers downloaded", s.n_tickers]
    ]);
    if (!m.trained) {
      $("current").innerHTML = "No model trained yet. Use the form below to train one.";
      return;
    }
    var t = m.test_metrics;
    $("current").innerHTML = C.table(["Item", "Value"], [
      ["Trained on", m.trained_at.replace("T", " ") + (m.quick ? " (quick grid)" : " (full grid)")],
      ["Market data", m.data_start + " to " + m.data_end],
      ["Train / test rows", m.n_train + " / " + m.n_test],
      ["Best C / gamma", m.best_params.C + " / " + m.best_params.gamma],
      ["Cross-validated macro F1 (training data)", C.num(m.cv_macro_f1)],
      ["Test macro F1", C.num(t["Macro F1"])],
      ["Test balanced accuracy", C.num(t["Balanced accuracy"])],
      ["Test Stress recall", C.num(t["Stress recall"])]
    ]);
  }).catch(function () { $("current").textContent = "Could not load model information."; });
}

function poll() {
  fetch("/api/train/status").then(function (r) { return r.json(); }).then(function (s) {
    var log = $("log");
    var atBottom = log.scrollTop + log.clientHeight >= log.scrollHeight - 5;
    log.textContent = s.log.length ? s.log.join("\n") : "Nothing running.";
    if (atBottom) { log.scrollTop = log.scrollHeight; }

    var st = $("status");
    if (s.state === "running") {
      var secs = Math.max(0, Math.round(Date.now() / 1000 - s.started));
      st.textContent = "Training... " + secs + "s";
      st.className = "status running";
      $("train-btn").disabled = true;
      if (!timer) { timer = setInterval(poll, 1000); }
      return;
    }
    clearInterval(timer); timer = null;
    $("train-btn").disabled = false;
    if (s.state === "done") {
      st.textContent = "Finished";
      st.className = "status done";
      $("done-link").hidden = false;
      showModel();
    } else if (s.state === "error") {
      st.textContent = "Failed: " + s.error;
      st.className = "status error";
    }
  });
}

$("train-btn").addEventListener("click", function () {
  var quick = document.querySelector('input[name="grid"]:checked').value === "quick";
  $("done-link").hidden = true;
  fetch("/api/train", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ quick: quick, refresh: $("refresh").checked })
  }).then(function (r) {
    if (r.status === 409) { $("status").textContent = "Already running."; }
    poll();
  });
});

showModel();
poll();      // picks up a job that is already running (e.g. after a page refresh)

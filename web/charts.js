// Small helpers that build HTML / SVG strings. Used by results.js and train.js (no libraries).
var Charts = (function () {
  var COLORS = { 0: "#2e8b57", 1: "#e08a1e", 2: "#c0392b" };   // Bull, Bear, Stress
  var LINE_COLORS = ["#1f3a5f", "#222222", "#e08a1e", "#2e8b57"];

  function esc(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }
  function pct(x, d) {
    if (x === null || x === undefined) return "-";
    return (x * 100).toFixed(d === undefined ? 1 : d) + "%";
  }
  function num(x, d) {
    if (x === null || x === undefined) return "-";
    return Number(x).toFixed(d === undefined ? 3 : d);
  }

  // ---- tables ----
  function table(headers, rows, highlightRow) {
    var h = "<tr>" + headers.map(function (t) { return "<th>" + esc(t) + "</th>"; }).join("") + "</tr>";
    var body = rows.map(function (r, i) {
      var cls = highlightRow === i ? ' class="highlight"' : "";
      return "<tr" + cls + ">" + r.map(function (c) { return "<td>" + c + "</td>"; }).join("") + "</tr>";
    }).join("");
    return '<div class="table-wrap"><table>' + h + body + "</table></div>";
  }

  function confusionTable(labels, matrix) {
    var max = 0;
    matrix.forEach(function (r) { r.forEach(function (v) { max = Math.max(max, v); }); });
    var head = "<tr><th>True \\ Predicted</th>" +
      labels.map(function (l) { return "<th>" + esc(l) + "</th>"; }).join("") + "</tr>";
    var body = matrix.map(function (row, i) {
      var cells = row.map(function (v, j) {
        var a = (0.08 + 0.6 * v / max).toFixed(2);
        var bg = i === j ? "rgba(46,139,87," + a + ")" : "rgba(192,57,43," + (a * 0.6).toFixed(2) + ")";
        return '<td class="cell" style="background:' + bg + '">' + v + "</td>";
      }).join("");
      return "<tr><td><b>" + esc(labels[i]) + "</b></td>" + cells + "</tr>";
    }).join("");
    return '<div class="table-wrap"><table class="confusion">' + head + body + "</table></div>";
  }

  // ---- probability bars ----
  function probBars(probs) {
    return Object.keys(probs).map(function (k) {
      var w = (probs[k] * 100).toFixed(1);
      return '<div class="bar-row"><span class="label">' + esc(k) + '</span>' +
        '<span class="track"><span class="fill ' + esc(k) + '" style="display:block;width:' + w + '%"></span></span>' +
        '<span class="value">' + w + "%</span></div>";
    }).join("");
  }

  // ---- SVG charts ----
  var W = 900, ML = 52, MR = 10, MT = 10, MB = 24;

  function frame(height, n, dates, lo, hi, fmtY) {
    var iw = W - ML - MR, ih = height - MT - MB;
    var x = function (i) { return ML + iw * i / Math.max(n - 1, 1); };
    var y = function (v) { return MT + ih * (1 - (v - lo) / ((hi - lo) || 1)); };
    var g = "";
    for (var t = 0; t <= 4; t++) {                                  // horizontal grid + y labels
      var v = lo + (hi - lo) * t / 4, yy = y(v).toFixed(1);
      g += '<line x1="' + ML + '" x2="' + (W - MR) + '" y1="' + yy + '" y2="' + yy + '" stroke="#e3e6ea"/>' +
        '<text x="' + (ML - 6) + '" y="' + (Number(yy) + 4) + '" font-size="11" text-anchor="end" fill="#5f6b7a">' + fmtY(v) + "</text>";
    }
    var lastYear = null;                                            // x labels: one per year
    dates.forEach(function (d, i) {
      var yr = d.slice(0, 4);
      if (yr !== lastYear) {
        lastYear = yr;
        g += '<text x="' + x(i).toFixed(1) + '" y="' + (height - 6) + '" font-size="11" fill="#5f6b7a">' + yr + "</text>";
      }
    });
    return { x: x, y: y, grid: g };
  }

  function path(values, x, y) {
    var d = "";
    values.forEach(function (v, i) { d += (i ? "L" : "M") + x(i).toFixed(1) + " " + y(v).toFixed(1); });
    return d;
  }

  // SPY line with the background shaded by regime (codes: 0 Bull, 1 Bear, 2 Stress, -1 no label)
  function regimeChart(dates, values, codes) {
    var H = 230, lo = Math.min.apply(null, values), hi = Math.max.apply(null, values);
    var f = frame(H, values.length, dates, lo, hi, function (v) { return Math.round(v); });
    var bands = "", start = 0, step = (W - ML - MR) / Math.max(values.length - 1, 1);
    for (var i = 1; i <= codes.length; i++) {
      if (i === codes.length || codes[i] !== codes[start]) {
        if (codes[start] >= 0) {
          var x0 = f.x(start) - step / 2, x1 = f.x(i - 1) + step / 2;
          bands += '<rect x="' + Math.max(x0, ML).toFixed(1) + '" y="' + MT + '" width="' + (Math.min(x1, W - MR) - Math.max(x0, ML)).toFixed(1) +
            '" height="' + (H - MT - MB) + '" fill="' + COLORS[codes[start]] + '" opacity="0.28"/>';
        }
        start = i;
      }
    }
    return '<svg viewBox="0 0 ' + W + " " + H + '" role="img" aria-label="SPY price shaded by regime">' + f.grid + bands +
      '<path d="' + path(values, f.x, f.y) + '" fill="none" stroke="#111" stroke-width="1.3"/></svg>';
  }

  // Several lines on one chart: series = {name: [values]}
  function lineChart(dates, series) {
    var names = Object.keys(series), H = 260, lo = Infinity, hi = -Infinity;
    names.forEach(function (n) { series[n].forEach(function (v) { lo = Math.min(lo, v); hi = Math.max(hi, v); }); });
    var f = frame(H, dates.length, dates, lo, hi, function (v) { return v.toFixed(2); });
    var lines = names.map(function (n, k) {
      return '<path d="' + path(series[n], f.x, f.y) + '" fill="none" stroke="' + LINE_COLORS[k % LINE_COLORS.length] + '" stroke-width="1.6"/>';
    }).join("");
    var legend = names.map(function (n, k) {
      return '<span><span class="swatch" style="background:' + LINE_COLORS[k % LINE_COLORS.length] + '"></span>' + esc(n) + "</span>";
    }).join("");
    return '<div class="legend">' + legend + '</div><svg viewBox="0 0 ' + W + " " + H + '" role="img" aria-label="Growth of 1 unit">' + f.grid + lines + "</svg>";
  }

  var api = { esc: esc, pct: pct, num: num, table: table, confusionTable: confusionTable,
              probBars: probBars, regimeChart: regimeChart, lineChart: lineChart };
  if (typeof module !== "undefined") module.exports = api;       // lets us test it with Node
  return api;
})();

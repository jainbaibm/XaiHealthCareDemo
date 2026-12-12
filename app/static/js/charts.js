// D:\PHD_NIT\XAI_HEALTHCARE_DATASET\app\static\js\charts.js
// Chart.js builders. Colours are role tokens; the diverging pair and the 4-model palette were
// checked with a colour-vision-deficiency validator against the white chart panels. Chart totals use
// --brand-deep (#0b4f4a): ΔE 21.5 from the blue "lowers" bar (deutan), 18.0 (tritan).
/* global Chart */

const css = getComputedStyle(document.documentElement);
const token = (name) => css.getPropertyValue(name).trim();

export const COLORS = {
  increase: token("--increase") || "#dc3c3d",
  decrease: token("--decrease") || "#2370cd",
  neutral: token("--neutral") || "#b4b4b4",
  brand: token("--brand-deep") || "#0b4f4a",
  ink: token("--ink") || "#16201f",
  ink2: token("--ink-2") || "#55625f",
  grid: "#e3eae8",
  // Fixed order, one colour per model (never re-assigned when a model is hidden).
  models: { logistic_regression: "#257de0", decision_tree: "#f47230", random_forest: "#00b894", svm: "#f2a600" },
};
const RAMP = ["#84b9f3", "#2370cd", "#0e3d7e"]; // sequential: low -> high feature value

Chart.defaults.font.family = '"Segoe UI", system-ui, sans-serif';
Chart.defaults.font.size = 12;
Chart.defaults.color = COLORS.ink2;
Chart.defaults.borderColor = COLORS.grid;
Chart.defaults.animation.duration = 350;
Chart.defaults.plugins.tooltip.backgroundColor = "rgba(22,32,31,.92)";
Chart.defaults.plugins.tooltip.padding = 10;
Chart.defaults.plugins.tooltip.titleFont = { weight: "600" };
Chart.defaults.maintainAspectRatio = false;

const registry = new Map();
function draw(canvas, config) {
  registry.get(canvas)?.destroy();
  const chart = new Chart(canvas, config);
  registry.set(canvas, chart);
  return chart;
}
export function destroyAll() {
  registry.forEach((c) => c.destroy());
  registry.clear();
}

export const pp = (v) => `${v >= 0 ? "+" : "−"}${Math.abs(v * 100).toFixed(1)} pp`;
/** Axis ticks: whole percentage points, no rotation. */
const axisPp = (v) => `${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(Math.round(v * 100))}`;
export const pct = (v, digits = 0) => `${(v * 100).toFixed(digits)}%`;
export function fmtValue(value, unit) {
  if (value === null || value === undefined) return "—";
  const text = Math.abs(value) >= 1 || value === 0 ? String(+value.toFixed(1)) : value.toFixed(3);
  return ["count", "score"].includes(unit) ? text : `${text} ${unit}`;
}

function mix(a, b, t) {
  const p = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
  const [x, y] = [p(a), p(b)];
  return `rgb(${x.map((v, i) => Math.round(v + (y[i] - v) * t)).join(",")})`;
}
function ramp(t) {
  t = Math.min(1, Math.max(0, t));
  return t < 0.5 ? mix(RAMP[0], RAMP[1], t * 2) : mix(RAMP[1], RAMP[2], (t - 0.5) * 2);
}

/** Text labels at the end of horizontal bars (selective: only charts that pass `labels`). */
const endLabels = {
  id: "endLabels",
  afterDatasetsDraw(chart, _args, opts) {
    if (!opts || !opts.labels) return;
    const { ctx } = chart;
    const meta = chart.getDatasetMeta(0);
    ctx.save();
    ctx.font = "600 11.5px Segoe UI, system-ui, sans-serif";
    ctx.textBaseline = "middle";
    meta.data.forEach((bar, i) => {
      const text = opts.labels[i];
      if (!text) return;
      const { x, base, y } = bar.getProps(["x", "base", "y"], true);
      const right = Math.max(x, base);
      const left = Math.min(x, base);
      const width = ctx.measureText(text).width;
      const fitsRight = right + 6 + width < chart.chartArea.right;
      const fitsInside = right - left > width + 14;
      if (fitsRight) {
        ctx.fillStyle = COLORS.ink; ctx.textAlign = "left"; ctx.fillText(text, right + 6, y);
      } else if (fitsInside) {
        ctx.fillStyle = "#ffffff"; ctx.textAlign = "right"; ctx.fillText(text, right - 7, y);
      } else {
        ctx.fillStyle = COLORS.ink; ctx.textAlign = "right"; ctx.fillText(text, left - 6, y);
      }
    });
    ctx.restore();
  },
};

/** SD whiskers on vertical grouped bars: dataset.sd holds one SD per bar. */
const errorBars = {
  id: "errorBars",
  afterDatasetsDraw(chart) {
    const { ctx } = chart;
    const yScale = chart.scales.y;
    const area = chart.chartArea;
    ctx.save();
    ctx.beginPath();
    ctx.rect(area.left, area.top, area.right - area.left, area.bottom - area.top);
    ctx.clip();
    ctx.strokeStyle = COLORS.ink;
    ctx.lineWidth = 1.2;
    chart.data.datasets.forEach((ds, di) => {
      if (!ds.sd || !chart.isDatasetVisible(di)) return;
      chart.getDatasetMeta(di).data.forEach((bar, i) => {
        const sd = ds.sd[i];
        if (sd == null) return;
        const v = ds.data[i];
        const [top, bottom] = [yScale.getPixelForValue(v + sd), yScale.getPixelForValue(v - sd)];
        ctx.beginPath();
        ctx.moveTo(bar.x, top); ctx.lineTo(bar.x, bottom);
        ctx.moveTo(bar.x - 3, top); ctx.lineTo(bar.x + 3, top);
        ctx.moveTo(bar.x - 3, bottom); ctx.lineTo(bar.x + 3, bottom);
        ctx.stroke();
      });
    });
    ctx.restore();
  },
};

/** Local SHAP waterfall, read top to bottom: average output -> each feature -> this patient. */
export function waterfall(canvas, explanation) {
  const contributions = explanation.contributions;
  const rows = [];
  let running = explanation.base_value;
  rows.push({ label: "Average model output", range: [0, running], color: COLORS.neutral, text: pct(running, 1), kind: "base" });
  for (const c of contributions) {
    const start = running;
    running += c.attribution;
    rows.push({
      label: `${c.feature} = ${fmtValue(c.value, c.unit)}${c.imputed ? " (imputed)" : ""}`,
      range: [start, running],
      color: c.attribution >= 0 ? COLORS.increase : COLORS.decrease,
      text: pp(c.attribution),
      c,
    });
  }
  rows.push({ label: "This patient's estimate", range: [0, explanation.model_output], color: COLORS.brand, text: pct(explanation.model_output, 1), kind: "output" });

  const ends = rows.flatMap((r) => r.range);
  const max = Math.min(1, Math.max(...ends) + 0.12);
  canvas.parentElement.style.height = `${rows.length * 34 + 50}px`;
  return draw(canvas, {
    type: "bar",
    data: {
      labels: rows.map((r) => r.label),
      datasets: [{
        data: rows.map((r) => r.range),
        backgroundColor: rows.map((r) => r.color),
        borderRadius: 4,
        borderSkipped: false,
        barPercentage: 0.72,
        categoryPercentage: 1,
      }],
    },
    options: {
      indexAxis: "y",
      plugins: {
        legend: { display: false },
        endLabels: { labels: rows.map((r) => r.text) },
        tooltip: {
          callbacks: {
            title: (items) => rows[items[0].dataIndex].label,
            label: (item) => {
              const r = rows[item.dataIndex];
              if (r.kind === "base") return "Average output of the model over the training data";
              if (r.kind === "output") return "Base value + all contributions = the model's estimate";
              return `${r.c.attribution >= 0 ? "Raises" : "Lowers"} the estimate by ${Math.abs(r.c.attribution * 100).toFixed(1)} percentage points`;
            },
          },
        },
      },
      scales: {
        x: { min: 0, max, ticks: { callback: (v) => pct(v) }, title: { display: true, text: "Model-estimated probability" } },
        y: { grid: { display: false }, ticks: { color: COLORS.ink, font: { size: 12 } } },
      },
    },
    plugins: [endLabels],
  });
}

/** Horizontal ranked bars (mean |SHAP|, permutation importance). */
export function rankedBars(canvas, items, { valueKey, label, format, color = COLORS.brand, sdKey }) {
  canvas.parentElement.style.height = `${items.length * 32 + 50}px`;
  return draw(canvas, {
    type: "bar",
    data: {
      labels: items.map((d) => d.feature),
      datasets: [{ data: items.map((d) => d[valueKey]), backgroundColor: color, borderRadius: 4, barPercentage: 0.7 }],
    },
    options: {
      indexAxis: "y",
      plugins: {
        legend: { display: false },
        endLabels: { labels: items.map((d) => format(d[valueKey])) },
        tooltip: {
          callbacks: {
            label: (item) => {
              const d = items[item.dataIndex];
              return `${label}: ${format(d[valueKey])}${sdKey ? ` (SD ${format(d[sdKey])})` : ""}`;
            },
          },
        },
      },
      scales: {
        x: { beginAtZero: true, grace: "15%", title: { display: true, text: label }, ticks: { callback: (v) => format(v) } },
        y: { grid: { display: false }, ticks: { color: COLORS.ink } },
      },
    },
    plugins: [endLabels],
  });
}

function percentileColor(points) {
  const sorted = points.filter((p) => !p.imputed).map((p) => p.value).sort((a, b) => a - b);
  return (p) => {
    if (p.imputed) return COLORS.neutral;
    let lo = 0, hi = sorted.length;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (sorted[mid] < p.value) lo = mid + 1; else hi = mid; }
    return ramp(sorted.length > 1 ? lo / (sorted.length - 1) : 0.5);
  };
}

/** Beeswarm: one row per feature (most important at top); x = SHAP value; colour = feature value. */
export function beeswarm(canvas, global, units) {
  const order = global.mean_abs_shap.map((d) => d.feature);
  const shaps = global.beeswarm.map((p) => p.shap);
  const span = Math.max(...shaps) - Math.min(...shaps) || 1;
  const binWidth = span / 90;
  const datasets = order.map((feature, row) => {
    const pts = global.beeswarm.filter((p) => p.feature === feature).sort((a, b) => a.shap - b.shap);
    const colorOf = percentileColor(pts);
    const bins = new Map();
    const data = pts.map((p) => {
      const bin = Math.round(p.shap / binWidth);
      const k = bins.get(bin) || 0;
      bins.set(bin, k + 1);
      const offset = Math.min(0.42, Math.ceil(k / 2) * 0.055) * (k % 2 ? 1 : -1);
      return { x: p.shap, y: row + offset, raw: p };
    });
    return {
      label: feature,
      data,
      pointRadius: 3.2,
      pointHoverRadius: 6,
      pointBackgroundColor: data.map((d) => colorOf(d.raw)),
      pointBorderColor: "rgba(255,255,255,.9)",
      pointBorderWidth: 0.6,
    };
  });
  canvas.parentElement.style.height = `${order.length * 52 + 70}px`;
  return draw(canvas, {
    type: "scatter",
    data: { datasets },
    options: {
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            title: (items) => items[0].dataset.label,
            label: (item) => {
              const p = item.raw.raw;
              return [`Value: ${fmtValue(p.value, units[p.feature])}${p.imputed ? " (imputed)" : ""}`, `Contribution: ${pp(p.shap)}`];
            },
          },
        },
      },
      scales: {
        x: { title: { display: true, text: "SHAP value (percentage points of estimated probability)" }, ticks: { callback: (v) => axisPp(v), maxRotation: 0 },
          grid: { color: (c) => (c.tick.value === 0 ? "#97a6a3" : COLORS.grid) } },
        y: { reverse: true, min: -0.6, max: order.length - 0.4, grid: { display: false },
          afterBuildTicks: (axis) => { axis.ticks = order.map((_, i) => ({ value: i })); },
          ticks: { color: COLORS.ink, callback: (v) => order[v] ?? "" } },
      },
    },
  });
}

/** Dependence plot: feature value (x) against its SHAP value (y). */
export function dependence(canvas, global, feature, unit) {
  const pts = global.beeswarm.filter((p) => p.feature === feature);
  canvas.parentElement.style.height = "260px";
  return draw(canvas, {
    type: "scatter",
    data: {
      datasets: [{
        data: pts.map((p) => ({ x: p.value, y: p.shap, raw: p })),
        pointRadius: 3.2,
        pointHoverRadius: 6,
        pointBackgroundColor: pts.map((p) => (p.imputed ? COLORS.neutral : "rgba(11,79,74,.72)")),
        pointBorderColor: "rgba(255,255,255,.9)",
        pointBorderWidth: 0.6,
      }],
    },
    options: {
      plugins: {
        legend: { display: false },
        tooltip: { callbacks: { label: (item) => `${fmtValue(item.raw.raw.value, unit)}${item.raw.raw.imputed ? " (imputed)" : ""} → ${pp(item.raw.raw.shap)}` } },
      },
      scales: {
        x: { title: { display: true, text: `${feature} (${unit})` } },
        y: { title: { display: true, text: "SHAP value (pp)" }, ticks: { callback: (v) => axisPp(v), maxRotation: 0 },
          grid: { color: (c) => (c.tick.value === 0 ? "#97a6a3" : COLORS.grid) } },
      },
    },
  });
}

/** Grouped bars: models x metrics, CV mean with SD whiskers. */
export function modelBars(canvas, models, metrics) {
  canvas.parentElement.style.height = "320px";
  return draw(canvas, {
    type: "bar",
    data: {
      labels: metrics.map((m) => m.label),
      datasets: models.map((m) => ({
        label: m.name,
        data: metrics.map((k) => m.cv[k.key].mean),
        sd: metrics.map((k) => m.cv[k.key].sd),
        backgroundColor: COLORS.models[m.algorithm],
        borderColor: "#ffffff",
        borderWidth: 2,
        borderRadius: 4,
      })),
    },
    options: {
      plugins: {
        legend: { position: "top", align: "start", labels: { boxWidth: 12, boxHeight: 12, color: COLORS.ink } },
        tooltip: { callbacks: { label: (item) => `${item.dataset.label}: ${item.raw.toFixed(3)} ± ${item.dataset.sd[item.dataIndex].toFixed(3)}` } },
      },
      scales: { y: { min: 0, max: 1, title: { display: true, text: "Cross-validated mean (± 1 SD)" } }, x: { grid: { display: false } } },
    },
    plugins: [errorBars],
  });
}

/** Highest whisker end (mean + SD), so the axis shows whole whiskers; undefined without SDs. */
function whiskerTop(series) {
  const tops = series.flatMap((s) => (s.sd ? s.data.map((v, i) => v + (s.sd[i] ?? 0)) : []));
  return tops.length ? Math.max(...tops) : undefined;
}

/** Generic grouped vertical bars with optional SD whiskers. series: [{label, data, sd?, color}] */
export function groupedBars(canvas, labels, series, { yTitle, yMin = 0, yMax, height = 300, legend, format = (v) => v.toFixed(3) } = {}) {
  canvas.parentElement.style.height = `${height}px`;
  return draw(canvas, {
    type: "bar",
    data: {
      labels,
      datasets: series.map((s) => ({ label: s.label, data: s.data, sd: s.sd, backgroundColor: s.color, borderColor: "#ffffff", borderWidth: 2, borderRadius: 4 })),
    },
    options: {
      plugins: {
        legend: { display: legend ?? series.length > 1, position: "top", align: "start", labels: { boxWidth: 12, boxHeight: 12, color: COLORS.ink } },
        tooltip: { callbacks: { label: (item) => `${item.dataset.label}: ${format(item.raw)}${item.dataset.sd ? ` ± ${format(item.dataset.sd[item.dataIndex])}` : ""}` } },
      },
      scales: { y: { min: yMin ?? undefined, max: yMax, suggestedMax: whiskerTop(series), title: { display: !!yTitle, text: yTitle }, grid: { color: (c) => (c.tick.value === 0 ? "#97a6a3" : COLORS.grid) } }, x: { grid: { display: false } } },
    },
    plugins: [errorBars],
  });
}

export const METHOD_COLORS = { shap: "#257de0", lime: "#f47230", random: "#b4b4b4" };
export const CLASS_COLORS = { negative: "#257de0", positive: "#f47230" };

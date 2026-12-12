// D:\PHD_NIT\XAI_HEALTHCARE_DATASET\app\static\js\app.js
// Single-page app: hash routes -> views. All numbers shown come from the API; nothing is hard-coded.
import { api, ApiError } from "./api.js";
import { CLASS_COLORS, COLORS, METHOD_COLORS, beeswarm, dependence, destroyAll, fmtValue, groupedBars, modelBars, pct, pp, rankedBars, waterfall } from "./charts.js";

const state = { user: null };
const isResearcher = () => state.user?.role === "researcher";

const view = document.getElementById("view");
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const fmt3 = (v) => (v == null ? "—" : Number(v).toFixed(3));
const ALGO_NAMES = { logistic_regression: "Logistic Regression", decision_tree: "Decision Tree", random_forest: "Random Forest", svm: "SVM" };

// Synthetic example inputs (not records of real people).
const EXAMPLES = {
  "Example A": { Pregnancies: 4, Glucose: 165, BloodPressure: 80, SkinThickness: 32, Insulin: null, BMI: 36.0, DiabetesPedigreeFunction: 0.7, Age: 48 },
  "Example B": { Pregnancies: 1, Glucose: 92, BloodPressure: 68, SkinThickness: 22, Insulin: 70, BMI: 23.5, DiabetesPedigreeFunction: 0.25, Age: 26 },
  "Example C": { Pregnancies: 2, Glucose: 128, BloodPressure: 74, SkinThickness: null, Insulin: null, BMI: 31.2, DiabetesPedigreeFunction: 0.45, Age: 35 },
};

function errorHtml(err) {
  if (err instanceof ApiError && err.code === "model_not_trained") {
    return `<div class="error-box">No trained model yet. Run <code>python -m app.ml.train</code> or use
      <a href="#/models">Model comparison → Train models</a>.</div>`;
  }
  const details = (err.details || []).map((d) => `<li>${esc(d.field ? `${d.field}: ` : "")}${esc(d.message || d)}</li>`).join("");
  return `<div class="error-box"><strong>${esc(err.message)}</strong>${details ? `<ul class="mb-0 mt-1">${details}</ul>` : ""}</div>`;
}

function howToRead(html) {
  return `<div class="how-to-read mt-3"><strong>How to read this:</strong> ${html}</div>`;
}

// --------------------------------------------------------------------------------------------
// Overview
// --------------------------------------------------------------------------------------------
async function overview() {
  const [health, dataset] = await Promise.all([api.get("/health"), api.cached("/dataset/summary")]);
  let selected = null;
  try { selected = await api.cached("/models/selected"); } catch (e) { if (!(e instanceof ApiError && e.code === "model_not_trained")) throw e; }
  const pos = dataset.class_balance;
  const posLabel = Object.keys(pos)[1];
  const testCi = selected ? selected.test_ci95.recall : null;
  view.innerHTML = `
    <h1>Explainable AI for diabetes risk prediction</h1>
    <p class="lead-muted">A research prototype that estimates the probability of a diabetes diagnosis within five years from
      eight routine measurements, and <em>explains</em> each estimate: which inputs pushed it up or down, and by how much.</p>

    <div class="row g-3 my-2">
      <div class="col-6 col-lg-3"><div class="stat"><div class="stat-label">Patients in dataset</div>
        <div class="stat-value">${dataset.n_rows}</div><div class="stat-note">${pos[posLabel]} (${pct(dataset.positive_rate)}) developed diabetes</div></div></div>
      <div class="col-6 col-lg-3"><div class="stat"><div class="stat-label">Selected model</div>
        <div class="stat-value">${selected ? esc(selected.name.replace(/\s*\(.*\)$/, "")) : "Not trained"}</div>
        <div class="stat-note">${selected ? `${esc((selected.name.match(/\((.*)\)$/) || [, ""])[1])}${selected.name.includes("(") ? " · " : ""}decision threshold ${pct(selected.threshold.threshold)}` : "train the models first"}</div></div></div>
      <div class="col-6 col-lg-3"><div class="stat"><div class="stat-label">Cases found (recall), CV</div>
        <div class="stat-value">${selected ? pct(selected.cv.recall.mean) : "—"}</div>
        <div class="stat-note">${selected ? `± ${pct(selected.cv.recall.sd, 1)} over 25 cross-validation folds` : ""}</div></div></div>
      <div class="col-6 col-lg-3"><div class="stat"><div class="stat-label">Recall on unseen test set</div>
        <div class="stat-value">${selected ? pct(selected.test.recall) : "—"}</div>
        <div class="stat-note">${testCi ? `95% CI ${pct(testCi[0])}–${pct(testCi[1])}; precision ${pct(selected.test.precision)}` : ""}</div></div></div>
    </div>

    <div class="row g-3">
      <div class="col-lg-7"><div class="panel h-100">
        <h2>How to use this demo</h2>
        <ol class="steps">
          <li><a href="#/predict"><strong>Try a patient.</strong></a> Enter eight measurements (or load an example). The model gives a
            probability and a chart showing which measurements raised or lowered it.</li>
          <li><a href="#/global"><strong>See what the model learned.</strong></a> Across the held-out test patients, which measurements matter most,
            and in which direction.</li>
          <li><a href="#/models"><strong>Compare the models.</strong></a> Four models, how they were tested, and why one was selected.</li>
          <li><a href="#/history"><strong>Review history.</strong></a> Every prediction and explanation is saved to an Excel workbook.</li>
        </ol>
      </div></div>
      <div class="col-lg-5"><div class="panel h-100">
        <h2>Read this first</h2>
        <ul class="mb-0">
          <li>This is a <strong>research demonstration</strong>, not a diagnostic tool.</li>
          <li>Explanations (SHAP) show how the <em>model</em> uses its inputs. They are associations, <strong>not causes</strong>.</li>
          <li>The data come from ${dataset.n_rows} women of Pima Indian heritage aged 21+. Results do not carry over to other groups.</li>
          <li>The threshold favours finding cases (high recall) at the cost of many false alarms.</li>
        </ul>
      </div></div>
    </div>

    <div class="panel mt-3"><div class="panel-title"><h2 class="mb-0">System status</h2>
      <span class="hint">Workbook: ${esc(health.workbook.path)} · ${health.workbook.readable ? `${health.workbook.rows.predictions} predictions stored` : "not readable"}
      ${health.workbook.open_in_excel ? ' · <strong class="text-danger">open in Excel: close it so results can be saved</strong>' : ""}</span></div>
    </div>`;
}

// --------------------------------------------------------------------------------------------
// Predict
// --------------------------------------------------------------------------------------------
// Short form labels (the full dataset name stays in the tooltip and for screen readers).
const FORM_LABELS = { BloodPressure: "Blood pressure", SkinThickness: "Skin fold", DiabetesPedigreeFunction: "Pedigree (DPF)" };

function featureField(f) {
  const optional = f.zero_as_missing ? " · optional" : "";
  return `
    <div class="col-6 feature-field">
      <label for="f-${f.feature}" class="form-label d-flex justify-content-between gap-1" title="${esc(f.feature)}: ${esc(f.description)}">
        <span>${esc(FORM_LABELS[f.feature] || f.feature)}<span class="visually-hidden"> (${esc(f.feature)})</span></span><span class="unit">${esc(f.unit)}</span></label>
      <input id="f-${f.feature}" name="${f.feature}" class="form-control" type="number" inputmode="decimal" step="any"
             min="${f.min}" max="${f.max}" aria-describedby="h-${f.feature}">
      <div id="h-${f.feature}" class="form-text"><span class="visually-hidden">${esc(f.description)}. </span>${f.min}–${f.max}${optional}</div>
      <div class="invalid-feedback"></div>
    </div>`;
}

const EMPTY_RESULT = `<div class="empty-state">
  <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 20h16M7 16V9M12 16V5M17 16v-4"/></svg>
  <h2>No estimate yet</h2>
  <p class="mb-0">Load an example or enter measurements, then choose <strong>Estimate and explain</strong>.
    The result and its explanation appear here.</p></div>`;

async function predictView() {
  const dataset = await api.cached("/dataset/summary");
  let models = null;
  try { models = await api.cached("/models"); } catch (e) { if (!(e instanceof ApiError && e.code === "model_not_trained")) throw e; }
  const options = models
    ? models.models.map((m) => `<option value="${m.algorithm}" ${m.is_selected ? "selected" : ""}>${esc(ALGO_NAMES[m.algorithm] || m.name)}${m.is_selected ? " (selected)" : ""}</option>`).join("")
    : "";
  view.innerHTML = `
    <h1>Try a patient</h1>
    <p class="lead-muted">Enter measurements for a <strong>made-up</strong> patient; never real patient data.
      Empty optional fields are filled with the training-data median, and the result says so.</p>
    <div class="patient-layout">
      <form id="patient-form" class="panel input-panel" novalidate aria-label="Patient measurements">
        <div class="d-flex flex-wrap gap-2 align-items-center mb-3">
          <span class="section-label me-1">Examples</span>
          ${Object.keys(EXAMPLES).map((k) => `<button type="button" class="btn btn-sm btn-outline-primary" data-example="${k}">${k.replace("Example ", "")}</button>`).join("")}
          <button type="button" class="btn btn-sm btn-link ms-auto px-1" id="clear-form">Clear</button>
        </div>
        <div class="row g-2">${dataset.features.map(featureField).join("")}</div>
        <hr class="my-3">
        <div class="row g-2">
          <div class="col-6"><label class="form-label d-flex justify-content-between gap-1" for="patient-id">Synthetic ID <span class="unit">optional</span></label>
            <input id="patient-id" class="form-control" maxlength="32" pattern="[A-Za-z0-9_\\-]{1,32}" placeholder="P-0001">
            <div class="invalid-feedback">Letters, digits, - and _ only. Never a real name or ID.</div></div>
          <div class="col-6"><label class="form-label" for="algorithm">Model</label>
            <select id="algorithm" class="form-select" ${models ? "" : "disabled"}>${options}</select></div>
        </div>
        <button class="btn btn-primary w-100 mt-3" type="submit" id="submit-btn" ${models ? "" : "disabled"}>Estimate and explain</button>
        <div id="form-error" class="mt-3"></div>
      </form>
      <section id="result" aria-label="Result">${EMPTY_RESULT}</section>
    </div>`;

  const form = document.getElementById("patient-form");
  if (!models) document.getElementById("form-error").innerHTML = errorHtml(new ApiError(409, { error: { code: "model_not_trained" } }));
  form.querySelectorAll("[data-example]").forEach((b) => b.addEventListener("click", () => {
    for (const [k, v] of Object.entries(EXAMPLES[b.dataset.example])) form.elements[k].value = v ?? "";
    form.querySelectorAll(".is-invalid").forEach((el) => el.classList.remove("is-invalid"));
  }));
  document.getElementById("clear-form").addEventListener("click", () => {
    form.reset();
    form.querySelectorAll(".is-invalid").forEach((el) => el.classList.remove("is-invalid"));
    destroyAll();
    document.getElementById("result").innerHTML = EMPTY_RESULT;
  });

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const features = {};
    let valid = true;
    for (const f of dataset.features) {
      const input = form.elements[f.feature];
      const raw = input.value.trim();
      const feedback = input.parentElement.querySelector(".invalid-feedback");
      input.classList.remove("is-invalid");
      if (raw === "") {
        if (!f.zero_as_missing) { valid = false; input.classList.add("is-invalid"); feedback.textContent = "Required."; }
        features[f.feature] = null;
        continue;
      }
      const value = Number(raw);
      if (!Number.isFinite(value) || value < f.min || value > f.max) {
        valid = false;
        input.classList.add("is-invalid");
        feedback.textContent = `Must be ${f.min}–${f.max} ${f.unit}.`;
      }
      features[f.feature] = value;
    }
    const idInput = document.getElementById("patient-id");
    idInput.classList.toggle("is-invalid", !idInput.checkValidity());
    if (!valid || !idInput.checkValidity()) {
      form.querySelector(".is-invalid")?.focus();
      return;
    }
    const button = document.getElementById("submit-btn");
    button.disabled = true;
    button.textContent = "Working…";
    document.getElementById("form-error").innerHTML = "";
    try {
      const result = await api.post("/predictions", {
        synthetic_patient_id: idInput.value.trim() || null,
        features,
        algorithm: document.getElementById("algorithm").value || null,
      });
      renderResult(document.getElementById("result"), {
        probability: result.probability,
        threshold: result.model.threshold,
        predictedClass: result.predicted_class,
        label: result.predicted_label,
        modelName: result.model.name,
        patientId: result.synthetic_patient_id,
        explanation: result.explanation,
        summary: result.explanation?.summary,
        warnings: result.warnings,
        saved: result.saved,
        predictionId: result.prediction_id,
      });
      // Side by side on wide screens; on narrow screens the result is below the form, so bring it into view.
      if (window.innerWidth < 1200) document.getElementById("result").scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (err) {
      if (err instanceof ApiError && err.status === 422) {
        for (const d of err.details) {
          const name = (d.field || "").split(".").pop();
          const input = form.elements[name];
          if (input) { input.classList.add("is-invalid"); input.parentElement.querySelector(".invalid-feedback").textContent = d.message; }
        }
      }
      document.getElementById("form-error").innerHTML = errorHtml(err);
    } finally {
      button.disabled = false;
      button.textContent = "Estimate and explain";
    }
  });
}

function summaryHtml(summary) {
  if (!summary) return "";
  const parts = [["what", "Result"], ["why", "Why"], ["how_to_read", "How to read the chart"], ["limitations", "Limitations"]];
  const strip = (text) => String(text ?? "").replace(/^(How to read this|Limitations):\s*/, "").replace(/^./, (c) => c.toUpperCase());
  return parts.map(([k, t]) => `<p><span class="tag">${t}</span>${esc(strip(summary[k]))}</p>`).join("");
}

function renderResult(container, r) {
  const higher = r.predictedClass === 1;
  const e = r.explanation;
  const warnings = (r.warnings || []).map((w) => `<li>${esc(w)}</li>`).join("");
  const stored = r.predictionId && r.saved !== false;
  const tabs = [
    e && ["shap", "Why (SHAP)"],
    e && ["plain", "In plain language"],
    e && stored && ["lime", "Compare with LIME"],
    stored && ["report", "Report"],
  ].filter(Boolean);
  const reportUrl = (format) => `/api/reports/${encodeURIComponent(r.predictionId)}?format=${format}`;
  container.innerHTML = `
    <div class="panel">
      <div class="panel-title"><h2>Result${r.patientId ? ` for ${esc(r.patientId)}` : ""}</h2>
        <span class="hint">${esc(r.modelName)}${r.saved === false ? "" : r.saved ? " · saved to workbook" : ""}</span></div>
      <div class="result-hero">
        <div><div class="prob">${pct(r.probability)}</div><div class="hint">model-estimated probability</div></div>
        <div>
          <span class="label-pill ${higher ? "higher" : "lower"}">${higher ? "▲" : "▼"} ${esc(r.label)}</span>
          <div class="meter" role="img" aria-label="Estimate ${pct(r.probability)}, threshold ${pct(r.threshold)}">
            <div class="meter-fill" style="width:${(r.probability * 100).toFixed(1)}%"></div>
            <div class="meter-threshold" style="left:${(r.threshold * 100).toFixed(1)}%"><span>threshold ${pct(r.threshold)}</span></div>
          </div>
          <div class="hint">Estimates at or above the threshold are labelled higher risk. The threshold is low on purpose, to miss as few cases as possible.</div>
        </div>
      </div>
      ${warnings ? `<div class="warning-box mt-3"><ul class="mb-0 ps-3">${warnings}</ul></div>` : ""}
      ${tabs.length ? `<div class="result-tabs no-print" role="tablist" aria-label="Result details">
        ${tabs.map(([id, label], i) => `<button type="button" role="tab" id="tab-${id}" aria-controls="pane-${id}" aria-selected="${i === 0}" tabindex="${i === 0 ? 0 : -1}" data-tab="${id}">${label}</button>`).join("")}
      </div>` : ""}
      ${e ? `
      <div role="tabpanel" id="pane-shap" aria-labelledby="tab-shap">
        <div class="legend-inline mb-2"><span><span class="swatch" style="background:${COLORS.increase}"></span>raises (+)</span>
          <span><span class="swatch" style="background:${COLORS.decrease}"></span>lowers (−)</span></div>
        <div class="chart-box"><canvas id="waterfall" role="img" aria-label="SHAP waterfall chart; the table below lists the same values"></canvas></div>
        ${howToRead(`start at the model's average output (grey). Each bar moves the estimate up (red, +) or down (blue, −) by the stated
          percentage points (pp). The last bar is this patient's estimate. Contributions describe the model, not medical causes.`)}
        <details class="mt-3"><summary class="hint">Table view and technical details</summary>
          <table class="table table-sm mt-2"><thead><tr><th>Rank</th><th>Feature</th><th class="num">Value</th><th class="num">Contribution</th></tr></thead>
          <tbody>${e.contributions.map((c) => `<tr><td>${c.rank}</td><td>${esc(c.feature)}</td>
            <td class="num">${esc(fmtValue(c.value, c.unit))}${c.imputed ? " (imputed)" : ""}</td><td class="num">${pp(c.attribution)}</td></tr>`).join("")}</tbody></table>
          <p class="hint mb-0">${esc(e.explainer)}, ${esc(e.output_space)} scale. Base value ${pct(e.base_value, 1)} (above the 35% real rate because
            training weighted the classes equally). Additivity check: base + contributions differs from the model output by
            ${Number(e.additivity_gap).toExponential(1)}.${e.seconds != null ? ` Computed in ${e.seconds} s.` : ""}</p>
        </details>
      </div>
      <div role="tabpanel" id="pane-plain" aria-labelledby="tab-plain" class="summary" hidden>${summaryHtml(r.summary)}</div>` : ""}
      ${e && stored ? `<div role="tabpanel" id="pane-lime" aria-labelledby="tab-lime" hidden></div>` : ""}
      ${stored ? `<div role="tabpanel" id="pane-report" aria-labelledby="tab-report" hidden>
        <p class="hint">A self-contained copy of this result and its explanation, with the disclaimer on every page.
          If you have run the LIME comparison, the report includes it.</p>
        <div class="report-actions">
          <div class="report-card"><strong>HTML report</strong><p class="hint mb-2">Opens in a new tab; works offline and prints well.</p>
            <a class="btn btn-sm btn-outline-primary" target="_blank" rel="noopener" href="${reportUrl("html")}">Open HTML report</a></div>
          <div class="report-card"><strong>PDF report</strong><p class="hint mb-2">Two A4 pages, for sharing or the thesis appendix.</p>
            <a class="btn btn-sm btn-primary" href="${reportUrl("pdf")}">Download PDF</a></div>
        </div></div>` : ""}
    </div>`;
  if (e) waterfall(document.getElementById("waterfall"), e);

  const buttons = [...container.querySelectorAll("[data-tab]")];
  const select = (btn) => {
    buttons.forEach((b) => {
      const on = b === btn;
      b.setAttribute("aria-selected", on);
      b.tabIndex = on ? 0 : -1;
      document.getElementById(`pane-${b.dataset.tab}`).hidden = !on;
    });
    if (btn.dataset.tab === "lime") {
      const pane = document.getElementById("pane-lime");
      if (!pane.dataset.loaded) limeCompare(pane, r.predictionId, e);
    }
  };
  buttons.forEach((b, i) => {
    b.addEventListener("click", () => select(b));
    b.addEventListener("keydown", (ev) => {
      const step = { ArrowRight: 1, ArrowLeft: -1 }[ev.key];
      if (!step) return;
      const next = buttons[(i + step + buttons.length) % buttons.length];
      select(next);
      next.focus();
    });
  });
}

async function limeCompare(pane, predictionId, shap) {
  pane.dataset.loaded = "loading";
  pane.innerHTML = '<div class="loading">Running LIME (5,000 random samples)…</div>';
  try {
    const res = await api.post(`/predictions/${encodeURIComponent(predictionId)}/lime`);
    const lime = Object.fromEntries(res.lime.contributions.map((c) => [c.feature, c.attribution]));
    const rows = shap.contributions;
    const a = res.agreement;
    pane.innerHTML = `
      <p class="hint">LIME: ${res.lime.num_samples} random samples, seed ${res.lime.seed}, ${res.lime.seconds} s</p>
      ${a ? `<p class="answer">The two methods ${a.jaccard_top_k === 1 ? "agree on" : `share ${Math.round(a.jaccard_top_k * a.top_k * 2 / (1 + a.jaccard_top_k))} of`} the top ${a.top_k}
        measurements for this patient. Rank correlation of importance: ${a.spearman.toFixed(2)} (1 = same order). Direction agrees for
        ${Math.round(a.sign_top_k * 100)}% of SHAP's top ${a.top_k}.</p>` : ""}
      <div class="chart-box"><canvas id="lime-chart" role="img" aria-label="SHAP and LIME contributions side by side; the table lists the same values"></canvas></div>
      ${howToRead(`each pair of bars is one measurement: SHAP (blue) and LIME (orange) estimates of how much it moved this patient's result, in percentage points.
        ${esc(res.note)}`)}`;
    groupedBars(document.getElementById("lime-chart"), rows.map((c) => c.feature),
      [{ label: "SHAP", data: rows.map((c) => c.attribution * 100), color: METHOD_COLORS.shap },
       { label: "LIME", data: rows.map((c) => lime[c.feature] * 100), color: METHOD_COLORS.lime }],
      { yTitle: "Contribution (pp)", yMin: null, format: (v) => `${v >= 0 ? "+" : ""}${v.toFixed(1)} pp` });
    pane.dataset.loaded = "yes";
  } catch (err) {
    delete pane.dataset.loaded;
    pane.innerHTML = errorHtml(err);
  }
}

// --------------------------------------------------------------------------------------------
// Global
// --------------------------------------------------------------------------------------------
async function globalView(params) {
  const [dataset, models] = await Promise.all([api.cached("/dataset/summary"), api.cached("/models")]);
  const algorithm = params.get("model") || models.selected_model;
  const units = Object.fromEntries(dataset.features.map((f) => [f.feature, f.unit]));
  view.innerHTML = `
    <div class="d-flex flex-wrap justify-content-between align-items-end gap-2">
      <div><h1>What the model learned</h1>
      <p class="lead-muted mb-0">Explanations for all ${"<span id='n-pat'>…</span>"} patients in the held-out test set, which the model never saw during training.</p></div>
      <div><label for="global-model" class="form-label hint mb-1">Model</label>
        <select id="global-model" class="form-select">${models.models.map((m) =>
          `<option value="${m.algorithm}" ${m.algorithm === algorithm ? "selected" : ""}>${esc(ALGO_NAMES[m.algorithm] || m.name)}${m.is_selected ? " (selected)" : ""}</option>`).join("")}</select></div>
    </div>
    <div id="global-body" class="mt-3"><div class="loading">Loading explanations… (first load of the SVM can take about a minute)</div></div>`;
  document.getElementById("global-model").addEventListener("change", (ev) => { location.hash = `#/global?model=${ev.target.value}`; });

  const g = await api.cached(`/explanations/global?algorithm=${algorithm}`);
  document.getElementById("n-pat").textContent = g.n_patients;
  const top = g.mean_abs_shap[0];
  document.getElementById("global-body").innerHTML = `
    <div class="row g-3">
      <div class="col-lg-5"><div class="panel h-100">
        <h2>Which measurements matter most</h2>
        <div class="chart-box"><canvas id="mean-abs"></canvas></div>
        ${howToRead(`the average size of each measurement's contribution, in percentage points of estimated probability.
          ${esc(top.feature)} moves this model's estimate the most: by ${(top.mean_abs_shap * 100).toFixed(1)} pp on average.`)}
      </div></div>
      <div class="col-lg-7"><div class="panel h-100">
        <div class="panel-title"><h2>Direction of each effect</h2>
          <span class="gradient-legend"><span>low value</span><span class="bar"></span><span>high value</span>
          <span><span class="swatch" style="background:${COLORS.neutral}"></span>imputed</span></span></div>
        <div class="chart-box"><canvas id="beeswarm" role="img" aria-label="SHAP beeswarm plot"></canvas></div>
        ${howToRead(`each dot is one test patient. Dots right of the centre line raised that patient's estimate, dots to the left lowered it.
          Colour shows the measurement's value: if dark dots sit on the right, high values raise the estimate.`)}
      </div></div>
    </div>
    <div class="panel mt-3">
      <h2>How the estimate changes with each top measurement</h2>
      <div class="row g-3">${g.dependence_features.map((f, i) => `<div class="col-lg-4"><h3>${esc(f)}</h3>
        <div class="chart-box"><canvas id="dep-${i}"></canvas></div></div>`).join("")}</div>
      ${howToRead("each dot is a test patient: the measurement (across) against its contribution (up/down). A rising cloud means higher values push the estimate up. Grey dots were imputed.")}
    </div>
    <div class="row g-3 mt-0">
      <div class="col-lg-6"><div class="panel h-100">
        <h2>Cross-check: permutation importance</h2>
        <div class="chart-box"><canvas id="perm"></canvas></div>
        ${howToRead(`a separate method that shuffles one measurement at a time and measures how much ROC-AUC drops.
          If it ranks the measurements like SHAP does, the two methods agree.`)}
      </div></div>
      <div class="col-lg-6"><div class="panel h-100">
        <h2>Technical notes</h2>
        <ul class="hint mb-0">
          <li>Explainer: ${esc(g.explainer)}; values on the ${esc(g.output_space)} scale.</li>
          <li>Average model output (base value): ${pct(g.base_value, 1)}.</li>
          <li>Largest additivity gap over ${g.n_patients} patients: ${Number(g.max_additivity_gap).toExponential(1)}.</li>
          <li>${esc(g.note)}</li>
        </ul>
      </div></div>
    </div>`;
  rankedBars(document.getElementById("mean-abs"), g.mean_abs_shap, { valueKey: "mean_abs_shap", label: "Mean |SHAP|", format: (v) => `${(v * 100).toFixed(1)} pp` });
  beeswarm(document.getElementById("beeswarm"), g, units);
  g.dependence_features.forEach((f, i) => dependence(document.getElementById(`dep-${i}`), g, f, units[f]));
  rankedBars(document.getElementById("perm"), g.permutation_importance,
    { valueKey: "mean_auc_drop", sdKey: "sd", label: "Drop in ROC-AUC", format: (v) => v.toFixed(3), color: "#55625f" });
}

// --------------------------------------------------------------------------------------------
// Models
// --------------------------------------------------------------------------------------------
async function modelsView() {
  let m;
  try { m = await api.cached("/models"); } catch (e) {
    if (!(e instanceof ApiError && e.code === "model_not_trained")) throw e;
    view.innerHTML = `<h1>Model comparison</h1>${errorHtml(e)}${trainPanel()}`;
    bindTrain();
    return;
  }
  const sel = m.models.find((x) => x.is_selected);
  const cm = sel.test.confusion_matrix;
  const metrics = [{ key: "recall", label: "Recall" }, { key: "precision", label: "Precision" }, { key: "roc_auc", label: "ROC-AUC" }, { key: "pr_auc", label: "PR-AUC" }];
  const ci = (x, k) => (x.test_ci95[k] ? `<div class="hint">${fmt3(x.test_ci95[k][0])}–${fmt3(x.test_ci95[k][1])}</div>` : "");
  view.innerHTML = `
    <h1>Model comparison</h1>
    <p class="lead-muted">Four models, each tested with ${m.cv_protocol.cv_repeats}×${m.cv_protocol.cv_folds} repeated stratified cross-validation on
      ${m.dataset.n_train} training patients, then once on ${m.dataset.n_test} held-out test patients.</p>
    <div class="panel">
      <h2>Why ${esc(sel.name)} was selected</h2>
      <p class="mb-2">${m.models.filter((x) => x.threshold.eligible).length} of ${m.models.length} models reached both targets
        (recall ≥ ${m.selection_rule.min_recall}, precision ≥ ${m.selection_rule.min_precision}). ${esc(sel.name)} found the most cases in
        cross-validation: recall ${fmt3(sel.threshold.recall)} with precision ${fmt3(sel.threshold.precision)} at threshold
        ${sel.threshold.threshold.toFixed(2)}${/tie/.test(m.selection_reason) ? " (a near-tie, broken by PR-AUC)" : ""}.</p>
      <p class="hint mb-0">Rule, fixed before looking at the test set: for each model, choose the threshold with the highest recall while recall ≥
        ${m.selection_rule.min_recall} and precision ≥ ${m.selection_rule.min_precision}; then pick the model with the highest recall
        (ties within ${m.selection_rule.tie_tolerance} go to PR-AUC, then Brier score). The differences between models are within one standard
        deviation, so the choice is not statistically decisive.</p>
    </div>
    <div class="panel">
      <h2>Cross-validated performance</h2>
      <div class="chart-box"><canvas id="model-bars" role="img" aria-label="Grouped bar chart; the table below lists the same values"></canvas></div>
      ${howToRead("taller is better for all four measures. Whiskers show ± 1 standard deviation across the 25 folds. Recall = share of real cases found; precision = share of alerts that were real cases.")}
    </div>
    <div class="panel">
      <h2>All metrics</h2>
      <div class="table-responsive"><table class="table align-middle">
        <thead><tr><th>Model</th><th class="num">Threshold</th><th class="num">CV recall</th><th class="num">CV precision</th><th class="num">CV ROC-AUC</th>
          <th class="num">CV Brier</th><th class="num">Test recall</th><th class="num">Test precision</th><th class="num">Test ROC-AUC</th></tr></thead>
        <tbody>${m.models.map((x) => `<tr class="${x.is_selected ? "row-selected" : ""}">
          <td><span class="swatch" style="background:${COLORS.models[x.algorithm]}"></span>${esc(x.name)}${x.is_selected ? " <strong>(selected)</strong>" : ""}
            <div class="hint">${esc(x.explainer)}</div></td>
          <td class="num">${x.threshold.threshold.toFixed(2)}</td>
          ${["recall", "precision", "roc_auc", "brier"].map((k) => `<td class="num">${fmt3(x.cv[k].mean)}<div class="hint">± ${fmt3(x.cv[k].sd)}</div></td>`).join("")}
          ${["recall", "precision", "roc_auc"].map((k) => `<td class="num">${fmt3(x.test[k])}${ci(x, k)}</td>`).join("")}
        </tr>`).join("")}</tbody></table></div>
      <p class="hint mb-0">CV values: mean ± SD. Test values: single held-out set with bootstrap 95% confidence interval. Brier: lower is better.</p>
    </div>
    <div class="row g-3 mt-0">
      <div class="col-lg-6"><div class="panel h-100">
        <h2>${esc(sel.name)} on the test set</h2>
        <table class="table table-bordered text-center mb-2" style="max-width:420px">
          <thead><tr><th></th><th>Alert raised</th><th>No alert</th></tr></thead>
          <tbody><tr><th class="text-start">Developed diabetes</th><td>${cm.tp} found</td><td>${cm.fn} missed</td></tr>
          <tr><th class="text-start">Did not</th><td>${cm.fp} false alarms</td><td>${cm.tn} correctly clear</td></tr></tbody></table>
        <p class="hint mb-0">Out of ${cm.tp + cm.fn} patients who developed diabetes, ${cm.fn} were missed. The price is ${cm.fp} false alarms among ${cm.fp + cm.tn} who did not.</p>
      </div></div>
      <div class="col-lg-6">${isResearcher() ? trainPanel() : ""}</div>
    </div>`;
  modelBars(document.getElementById("model-bars"), m.models, metrics);
  if (isResearcher()) bindTrain();
}

function trainPanel() {
  return `<div class="panel h-100 no-print"><h2>Retrain models</h2>
    <p class="hint">Runs the full experiment again (1–2 minutes). Results are identical because the random seed is fixed. Saved models are replaced.</p>
    <button class="btn btn-outline-primary" id="train-btn">Train models</button>
    <div id="train-status" class="mt-2 hint" aria-live="polite"></div></div>`;
}

function bindTrain() {
  const button = document.getElementById("train-btn");
  const status = document.getElementById("train-status");
  button.addEventListener("click", async () => {
    if (!confirm("Retrain all four models? This takes 1–2 minutes and replaces the saved models.")) return;
    button.disabled = true;
    try {
      const job = await api.post("/models/train", {});
      const started = Date.now();
      for (;;) {
        await new Promise((r) => setTimeout(r, 2000));
        const s = await api.get(`/jobs/${job.job_id}`);
        status.textContent = `Status: ${s.status} (${Math.round((Date.now() - started) / 1000)} s)`;
        if (s.status === "done") { api.clearCache(); status.textContent = "Done. Reloading…"; setTimeout(route, 600); break; }
        if (s.status === "failed") { status.innerHTML = errorHtml(new Error(s.error)); button.disabled = false; break; }
      }
    } catch (err) {
      status.innerHTML = errorHtml(err);
      button.disabled = false;
    }
  });
}

// --------------------------------------------------------------------------------------------
// History and stored explanation
// --------------------------------------------------------------------------------------------
async function historyView() {
  const h = await api.get("/predictions?limit=200");
  view.innerHTML = `
    <div class="d-flex flex-wrap justify-content-between align-items-end gap-2">
      <div><h1>History</h1><p class="lead-muted mb-0">${h.total} predictions stored in the Excel workbook. Select a row to see its explanation.</p></div>
      ${isResearcher() ? '<a class="btn btn-outline-primary" href="/api/workbook/download">Download workbook (.xlsx)</a>' : ""}
    </div>
    <p class="hint mt-2">The workbook is not encrypted. Keep it on this laptop; it contains synthetic records only.</p>
    ${h.items.length ? `<div class="panel"><div class="table-responsive"><table class="table align-middle mb-0">
      <thead><tr><th>When (UTC)</th><th>Synthetic ID</th><th>Model</th><th class="num">Estimate</th><th class="num">Threshold</th><th>Label</th><th>Top factor</th></tr></thead>
      <tbody>${h.items.map((i) => `<tr class="${i.explanation_id ? "clickable-row" : ""}" ${i.explanation_id ? `data-id="${esc(i.explanation_id)}" tabindex="0"` : ""}>
        <td>${esc(i.created_at.replace("T", " ").replace("+00:00", ""))}</td><td>${esc(i.synthetic_patient_id)}</td>
        <td>${esc(ALGO_NAMES[i.algorithm] || i.algorithm)}</td><td class="num">${pct(i.probability, 1)}</td><td class="num">${pct(i.threshold)}</td>
        <td>${i.predicted_class ? "▲" : "▼"} ${esc(i.predicted_label)}</td><td>${esc(i.top_feature || "—")}</td></tr>`).join("")}</tbody>
    </table></div></div>` : `<div class="panel">No predictions yet. <a href="#/predict">Try a patient</a>.</div>`}`;
  view.querySelectorAll("[data-id]").forEach((row) => {
    const open = () => { location.hash = `#/explanation/${row.dataset.id}`; };
    row.addEventListener("click", open);
    row.addEventListener("keydown", (ev) => { if (ev.key === "Enter") open(); });
  });
}

async function storedExplanation(id) {
  const e = await api.get(`/explanations/${encodeURIComponent(id)}`);
  const [what, why, how, limitations] = (e.summary_text || "").split("\n\n");
  view.innerHTML = `<p><a href="#/history">← Back to history</a></p><h1>Saved explanation</h1>
    <p class="lead-muted">Created ${esc(e.created_at)} · stored in the workbook (sheets <code>explanations</code> and <code>explanation_values</code>).</p>
    <div id="result"></div>`;
  renderResult(document.getElementById("result"), {
    probability: e.prediction.probability,
    threshold: e.prediction.threshold,
    predictedClass: e.prediction.predicted_class,
    label: e.prediction.predicted_label,
    modelName: e.model_name || e.model.name,
    patientId: e.synthetic_patient_id,
    explanation: e,
    summary: what ? { what, why, how_to_read: how, limitations } : null,
    warnings: [],
    saved: null,
    predictionId: e.prediction.prediction_id,
  });
}

// --------------------------------------------------------------------------------------------
// Sign in
// --------------------------------------------------------------------------------------------
function renderUserArea() {
  const area = document.getElementById("user-area");
  document.body.classList.toggle("signed-out", !state.user);
  if (!state.user) { area.innerHTML = ""; return; }
  area.innerHTML = `<span class="avatar" aria-hidden="true">${esc(state.user.username.slice(0, 1).toUpperCase())}</span>
    <span class="who"><strong>${esc(state.user.username)}</strong><span>${isResearcher() ? "Researcher" : "Demo user"}</span></span>
    <button class="btn btn-sm btn-outline-secondary" id="logout-btn">Sign out</button>`;
  document.getElementById("logout-btn").addEventListener("click", async () => {
    await api.post("/auth/logout").catch(() => {});
    state.user = null;
    api.clearCache();
    setSidebar(false);
    renderUserArea();
    loginView();
  });
}

/** Off-canvas sidebar on narrow screens. */
function setSidebar(open) {
  document.getElementById("sidebar").classList.toggle("open", open);
  document.getElementById("sidebar-backdrop").hidden = !open;
  document.getElementById("menu-btn").setAttribute("aria-expanded", open);
}
document.getElementById("menu-btn").addEventListener("click", () => setSidebar(!document.getElementById("sidebar").classList.contains("open")));
document.getElementById("sidebar-backdrop").addEventListener("click", () => setSidebar(false));
document.addEventListener("keydown", (ev) => { if (ev.key === "Escape") setSidebar(false); });

function loginView() {
  destroyAll();
  view.innerHTML = `
    <div class="panel login-card">
      <h1 class="h3">Sign in</h1>
      <p class="hint">Use the <strong>demo</strong> account to try the prototype, or <strong>researcher</strong> to train models and run experiments.</p>
      <form id="login-form" novalidate>
        <div class="mb-3"><label class="form-label" for="username">Username</label>
          <input class="form-control" id="username" autocomplete="username" required></div>
        <div class="mb-3"><label class="form-label" for="password">Password</label>
          <input class="form-control" id="password" type="password" autocomplete="current-password" required></div>
        <button class="btn btn-primary w-100" type="submit">Sign in</button>
        <div id="login-error" class="mt-3"></div>
      </form>
      <p class="hint mt-3 mb-0">First run: passwords come from <code>.env</code>, or are generated into <code>data/initial_credentials.txt</code>.</p>
    </div>`;
  document.getElementById("username").focus();
  document.getElementById("login-form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const button = ev.target.querySelector("button");
    button.disabled = true;
    try {
      const res = await api.post("/auth/login", { username: document.getElementById("username").value.trim(), password: document.getElementById("password").value });
      state.user = res.user;
      renderUserArea();
      route();
    } catch (err) {
      document.getElementById("login-error").innerHTML = errorHtml(err);
      button.disabled = false;
    }
  });
}

// --------------------------------------------------------------------------------------------
// Data: EDA and upload
// --------------------------------------------------------------------------------------------
function heatColor(v) {
  if (v == null) return "#eef3f2";
  const t = Math.min(1, Math.abs(v));
  const pole = v >= 0 ? [220, 60, 61] : [35, 112, 205];
  const mixc = pole.map((c) => Math.round(239 + (c - 239) * t));
  return `rgb(${mixc.join(",")})`;
}

async function dataView(params) {
  const datasetId = params.get("dataset") || "";
  const [list, d] = await Promise.all([api.get("/datasets"), api.get(`/dataset/eda${datasetId ? `?dataset_id=${encodeURIComponent(datasetId)}` : ""}`)]);
  const uploads = list.items.filter((x) => x.name.startsWith("Upload"));
  const cols = d.correlation.columns;
  view.innerHTML = `
    <div class="d-flex flex-wrap justify-content-between align-items-end gap-2">
      <div><h1>Data</h1><p class="lead-muted mb-0">${esc(d.name)}: ${d.n_rows} rows. ${Object.entries(d.class_balance).map(([k, v]) => `${esc(k)}: ${v}`).join(" · ")}.</p></div>
      <div><label class="form-label hint mb-1" for="dataset-select">Dataset</label>
        <select class="form-select" id="dataset-select"><option value="">Pima Indians Diabetes (training data)</option>
        ${uploads.map((u) => `<option value="${esc(u.dataset_id)}" ${u.dataset_id === datasetId ? "selected" : ""}>${esc(u.name)} (${u.n_rows} rows)</option>`).join("")}</select></div>
    </div>
    <div class="panel mt-3">
      <h2>Missing values</h2>
      <p class="hint">A value of 0 is physically impossible for ${d.features.filter((f) => f.zero_as_missing).map((f) => esc(f.feature)).join(", ")}, so zeros are treated as missing.
        Missing values are filled with the training median inside the model pipeline.</p>
      <div class="table-responsive"><table class="table table-sm mb-0"><thead><tr><th>Measurement</th><th>Unit</th><th class="num">Missing</th><th class="num">Share</th>
        <th class="num">Median, no diabetes</th><th class="num">Median, diabetes</th></tr></thead><tbody>
        ${d.features.map((f) => `<tr><td>${esc(f.feature)}</td><td>${esc(f.unit)}</td><td class="num">${f.missing}</td><td class="num">${pct(f.missing_share, 1)}</td>
          <td class="num">${fmtValue(f.by_class.negative.median, "")}</td><td class="num">${fmtValue(f.by_class.positive.median, "")}</td></tr>`).join("")}
      </tbody></table></div>
    </div>
    <div class="panel">
      <div class="panel-title"><h2>Distributions by outcome</h2>
        <div class="legend-inline"><span><span class="swatch" style="background:${CLASS_COLORS.negative}"></span>${esc(d.labels.negative)}</span>
        <span><span class="swatch" style="background:${CLASS_COLORS.positive}"></span>${esc(d.labels.positive)}</span></div></div>
      <div class="row g-3">${d.features.map((f, i) => `<div class="col-md-6 col-xl-3 small-multiple"><h3>${esc(f.feature)} <span class="hint">(${esc(f.unit)})</span></h3>
        <div class="chart-box"><canvas id="hist-${i}" role="img" aria-label="Histogram of ${esc(f.feature)} by outcome"></canvas></div></div>`).join("")}</div>
      ${howToRead("each chart counts patients in value ranges, split by whether they developed diabetes. Where the orange bars sit to the right of the blue ones, higher values are more common among people who developed diabetes. This is an association in this dataset, not a cause.")}
    </div>
    <div class="panel">
      <h2>Correlations (Spearman)</h2>
      <div class="table-responsive"><table class="table heatmap mb-1"><thead><tr><th></th>${cols.map((c) => `<th>${esc(c.slice(0, 8))}</th>`).join("")}</tr></thead><tbody>
        ${d.correlation.matrix.map((row, i) => `<tr><th class="rowhead">${esc(cols[i])}</th>${row.map((v) => `<td style="background:${heatColor(v)};color:${v != null && Math.abs(v) > 0.6 ? "#fff" : "#16201f"}">${v == null ? "—" : v.toFixed(2)}</td>`).join("")}</tr>`).join("")}
      </tbody></table></div>
      <p class="hint mb-0">Red = values rise together, blue = one rises as the other falls, grey = no monotonic relationship. ${esc(d.notes[0])}</p>
    </div>
    ${isResearcher() ? `<div class="panel no-print"><h2>Upload a CSV</h2>
      <p class="hint">Columns: ${d.features.map((f) => esc(f.feature)).join(", ")}, Outcome (0/1). Any other column (for example a name) is removed before saving.
        Uploads are for checking and exploring data; the models are trained only on the public dataset. Use de-identified data only.</p>
      <form id="upload-form" class="d-flex flex-wrap gap-2 align-items-center"><input class="form-control" style="max-width:360px" type="file" id="csv-file" accept=".csv,text/csv" required>
        <button class="btn btn-outline-primary" type="submit">Upload and check</button></form><div id="upload-result" class="mt-3"></div></div>` : ""}`;

  document.getElementById("dataset-select").addEventListener("change", (ev) => { location.hash = ev.target.value ? `#/data?dataset=${ev.target.value}` : "#/data"; });
  d.features.forEach((f, i) => {
    const labels = f.bin_edges.slice(0, -1).map((e, j) => `${+e.toFixed(1)}–${+f.bin_edges[j + 1].toFixed(1)}`);
    groupedBars(document.getElementById(`hist-${i}`), labels,
      [{ label: d.labels.negative, data: f.counts.negative, color: CLASS_COLORS.negative }, { label: d.labels.positive, data: f.counts.positive, color: CLASS_COLORS.positive }],
      { height: 190, format: (v) => `${v} patients`, yMin: 0, legend: false });
  });
  document.getElementById("upload-form")?.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const file = document.getElementById("csv-file").files[0];
    const out = document.getElementById("upload-result");
    if (!file) return;
    const form = new FormData();
    form.append("file", file);
    out.innerHTML = '<span class="hint">Checking…</span>';
    try {
      const response = await fetch("/api/datasets/upload", { method: "POST", body: form });
      const body = await response.json();
      if (!response.ok) throw new ApiError(response.status, body);
      const ranges = Object.entries(body.values_outside_valid_range).map(([k, v]) => `${esc(k)}: ${v}`).join(", ");
      out.innerHTML = `<div class="answer">Accepted: ${body.dataset.n_rows} rows, ${body.dataset.n_positive} positive.
        ${body.dropped_columns.length ? `Removed columns: ${body.dropped_columns.map(esc).join(", ")}.` : ""}
        ${ranges ? `Values outside the valid range: ${ranges}.` : "All values are within the valid ranges."}
        <a href="#/data?dataset=${esc(body.dataset.dataset_id)}">Explore it</a>.</div>`;
    } catch (err) { out.innerHTML = errorHtml(err); }
  });
}

// --------------------------------------------------------------------------------------------
// Research: explanation quality (RQ1-RQ3)
// --------------------------------------------------------------------------------------------
const pFmt = (p) => (p == null || Number.isNaN(p) ? "—" : p < 0.001 ? "< 0.001" : p.toFixed(3));
const sig = (t) => (t.significant ? '<span class="sig-yes">yes</span>' : '<span class="sig-no">no</span>');

function rq1Html(r) {
  const models = Object.values(r.models);
  const avgMatch = models.reduce((s, m) => s + m.top_feature_match, 0) / models.length;
  const best = models.reduce((a, b) => (a.metrics.spearman.mean > b.metrics.spearman.mean ? a : b));
  const worst = models.reduce((a, b) => (a.metrics.spearman.mean < b.metrics.spearman.mean ? a : b));
  return `<p class="answer">Across ${r.n_patients} test patients, SHAP and LIME named the same most important measurement for
      ${pct(avgMatch)} of patients on average. Agreement was highest for ${esc(best.name)} (rank correlation ${best.metrics.spearman.mean.toFixed(2)})
      and lowest for ${esc(worst.name)} (${worst.metrics.spearman.mean.toFixed(2)}).
      ${r.test.p != null && !Number.isNaN(r.test.statistic) ? `The difference between models is ${r.test.p < 0.05 ? "" : "not "}statistically significant (Friedman test, p ${r.test.p < 0.001 ? "< 0.001" : `= ${pFmt(r.test.p)}`}).` : ""}</p>
    <div class="chart-box mt-3"><canvas id="rq-chart"></canvas></div>
    ${howToRead("each bar is an average over test patients (whiskers ± 1 SD). 1.0 means SHAP and LIME rank the measurements identically; 0 means no relationship. Top-3 overlap: share of the three most important measurements the methods have in common.")}
    <table class="table table-sm mt-3"><thead><tr><th>Model</th><th class="num">Rank corr. (Spearman)</th><th class="num">Kendall</th>
      <th class="num">Top-${r.top_k} overlap</th><th class="num">Same direction</th><th class="num">Same top feature</th></tr></thead><tbody>
      ${models.map((m) => `<tr><td>${esc(m.name)}</td>${["spearman", "kendall", "jaccard_top_k", "sign_top_k"].map((k) =>
        `<td class="num">${m.metrics[k].mean.toFixed(3)} <span class="hint">± ${m.metrics[k].sd.toFixed(3)}</span></td>`).join("")}<td class="num">${pct(m.top_feature_match)}</td></tr>`).join("")}
    </tbody></table>
    ${r.test.pairwise?.length ? `<h3 class="mt-3">Pairwise comparison of models (Wilcoxon, Holm-corrected)</h3>
    <table class="table table-sm"><thead><tr><th>Pair</th><th class="num">Median difference</th><th class="num">p (Holm)</th><th>Significant</th></tr></thead><tbody>
      ${r.test.pairwise.map((t) => `<tr><td>${esc(t.pair.replaceAll("_", " "))}</td><td class="num">${t.median_difference.toFixed(3)}</td><td class="num">${pFmt(t.p_holm)}</td><td>${sig(t)}</td></tr>`).join("")}
    </tbody></table>` : ""}`;
}

function rq2Html(r) {
  const models = Object.values(r.models);
  const mean = (f) => (models.reduce((s, m) => s + f(m), 0) / models.length).toFixed(2);
  const lip = (dir) => models.filter((m) => m.tests.lipschitz.significant && Math.sign(m.tests.lipschitz.median_difference) === dir).map((m) => esc(m.name));
  const shapMore = lip(1);
  const limeMore = lip(-1);
  const sens = shapMore.length || limeMore.length
    ? [shapMore.length ? `SHAP was significantly more sensitive for ${shapMore.join(", ")}` : "",
       limeMore.length ? `LIME was significantly more sensitive for ${limeMore.join(", ")}` : ""].filter(Boolean).join("; ")
      + `; for the other model${models.length - shapMore.length - limeMore.length === 1 ? "" : "s"} there was no significant difference.`
    : "there was no significant difference between SHAP and LIME for any model.";
  return `<p class="answer">Re-running the analysis, the importance order stayed very similar: mean rank correlation between runs
      ${mean((m) => m.shap.repeatability_spearman.mean)} for SHAP (resampled background data) and ${mean((m) => m.lime.repeatability_spearman.mean)}
      for LIME (new random seed), where 1 = identical. Under tiny input changes, ${sens}</p>
    <div class="row g-3 mt-1"><div class="col-lg-6"><h3>Repeatability (higher = more stable)</h3><div class="chart-box"><canvas id="rq-chart"></canvas></div></div>
      <div class="col-lg-6"><h3>Sensitivity to tiny input changes (lower = more robust)</h3><div class="chart-box"><canvas id="rq-chart-2"></canvas></div></div></div>
    ${howToRead(`repeatability compares ${r.seeds.length} re-runs on ${r.n_patients} test patients (LIME: new random seed; SHAP: resampled background data).
      Sensitivity adds noise of ${pct(r.perturbation.scale_of_feature_sd)} of each measurement's spread and measures how far the explanation moves (median local Lipschitz estimate).`)}
    <table class="table table-sm mt-3"><thead><tr><th>Model</th><th class="num">SHAP repeat.</th><th class="num">LIME repeat.</th><th class="num">p (Holm)</th>
      <th class="num">SHAP sensitivity</th><th class="num">LIME sensitivity</th><th class="num">p (Holm)</th><th>Significant</th></tr></thead><tbody>
      ${models.map((m) => `<tr><td>${esc(m.name)}</td><td class="num">${m.shap.repeatability_spearman.mean.toFixed(3)}</td><td class="num">${m.lime.repeatability_spearman.mean.toFixed(3)}</td>
        <td class="num">${pFmt(m.tests.repeatability_spearman.p_holm)}</td><td class="num">${m.shap.lipschitz.median.toFixed(3)}</td><td class="num">${m.lime.lipschitz.median.toFixed(3)}</td>
        <td class="num">${pFmt(m.tests.lipschitz.p_holm)}</td><td>${sig(m.tests.lipschitz)}</td></tr>`).join("")}
    </tbody></table>`;
}

function rq3Html(r) {
  const models = Object.values(r.models);
  const shapBeats = models.filter((m) => m.tests.shap_vs_random.significant && m.tests.shap_vs_random.median_difference > 0).length;
  const limeBeats = models.filter((m) => m.tests.lime_vs_random.significant && m.tests.lime_vs_random.median_difference > 0).length;
  return `<p class="answer">Removing the measurements an explanation ranked highest changed the model's output more than removing them in random order
      for ${shapBeats} of ${models.length} models with SHAP and ${limeBeats} of ${models.length} with LIME (significant after correction).
      ${(() => {
        const diff = models.filter((m) => m.tests.shap_vs_lime.significant);
        if (!diff.length) return "SHAP and LIME did not differ significantly from each other for any model.";
        return `SHAP and LIME differed significantly for ${diff.map((m) => `${esc(m.name)} (${m.tests.shap_vs_lime.median_difference > 0 ? "SHAP" : "LIME"} higher)`).join(", ")}; the differences are small compared with the gap to random order.`;
      })()}</p>
    <div class="chart-box mt-3"><canvas id="rq-chart"></canvas></div>
    ${howToRead(`for each of ${r.n_patients} test patients, measurements are replaced one by one with the ${esc(r.baseline)}, in the order an explanation says they matter.
      The score is the average change in the estimate along the way (percentage points). Higher = the explanation pointed at what really drives the model. Grey = ${r.random_orders} random orders.`)}
    <table class="table table-sm mt-3"><thead><tr><th>Model</th><th class="num">SHAP</th><th class="num">LIME</th><th class="num">Random</th>
      <th class="num">SHAP vs random p</th><th class="num">LIME vs random p</th><th class="num">SHAP vs LIME p</th></tr></thead><tbody>
      ${models.map((m) => `<tr><td>${esc(m.name)}</td>${["shap", "lime", "random"].map((k) => `<td class="num">${(m.auc[k].mean * 100).toFixed(2)} pp</td>`).join("")}
        ${["shap_vs_random", "lime_vs_random", "shap_vs_lime"].map((k) => `<td class="num">${pFmt(m.tests[k].p_holm)}</td>`).join("")}</tr>`).join("")}
    </tbody></table><p class="hint">p values: paired Wilcoxon signed-rank tests, Holm-corrected across all ${models.length * 3} comparisons.</p>`;
}

async function researchView(params) {
  const tab = params.get("rq") || "rq1";
  const status = await api.get("/experiments");
  view.innerHTML = `
    <h1>Explanation quality</h1>
    <p class="lead-muted">Can the explanations be trusted? Three tests, run on the held-out test patients for every model. This is the research contribution of the project.</p>
    <ul class="nav nav-tabs mt-3">${status.items.map((i) => `<li class="nav-item"><a class="nav-link ${i.rq === tab ? "active" : ""}" href="#/research?rq=${i.rq}">
      ${i.rq.toUpperCase()}: ${esc(i.title)}${i.available ? "" : " (not run)"}</a></li>`).join("")}</ul>
    <div class="panel" style="border-top-left-radius:0" id="rq-body"><div class="loading">Loading…</div></div>
    ${isResearcher() ? `<div class="panel no-print"><h2>Run experiments</h2>
      <p class="hint">All three take roughly 10–20 minutes on a laptop CPU (LIME and the SVM's Kernel SHAP are the slow parts). The page can stay open.</p>
      <div class="d-flex flex-wrap gap-2">${["rq1", "rq2", "rq3", "all"].map((k) => `<button class="btn btn-sm btn-outline-primary" data-run="${k}">Run ${k.toUpperCase()}</button>`).join("")}</div>
      <div id="run-status" class="hint mt-2" aria-live="polite"></div></div>` : ""}`;

  view.querySelectorAll("[data-run]").forEach((b) => b.addEventListener("click", async () => {
    const out = document.getElementById("run-status");
    view.querySelectorAll("[data-run]").forEach((x) => { x.disabled = true; });
    try {
      const job = await api.post(`/experiments/${b.dataset.run}/run`);
      const started = Date.now();
      for (;;) {
        await new Promise((r) => setTimeout(r, 3000));
        const s = await api.get(`/jobs/${job.job_id}`);
        out.textContent = `Status: ${s.status} (${Math.round((Date.now() - started) / 1000)} s)`;
        if (s.status === "done") { route(); break; }
        if (s.status === "failed") { out.innerHTML = errorHtml(new Error(s.error)); break; }
      }
    } catch (err) { out.innerHTML = errorHtml(err); }
    view.querySelectorAll("[data-run]").forEach((x) => { x.disabled = false; });
  }));

  const body = document.getElementById("rq-body");
  let r;
  try { r = await api.get(`/experiments/${tab}`); } catch (err) { body.innerHTML = errorHtml(err); return; }
  const models = Object.values(r.models);
  const names = models.map((m) => m.name.replace(" (RBF, Platt-calibrated)", ""));
  body.innerHTML = `<h2>${esc(r.question)}</h2>${tab === "rq1" ? rq1Html(r) : tab === "rq2" ? rq2Html(r) : rq3Html(r)}
    <details class="mt-2"><summary class="hint">Method notes</summary><ul class="hint mt-2">${r.notes.map((n) => `<li>${esc(n)}</li>`).join("")}
      <li>Run finished ${esc(r.finished_at)} in ${r.seconds} s. Full results: <code>outputs/experiments/${tab}.json</code>.</li></ul></details>`;
  if (tab === "rq1") {
    groupedBars(document.getElementById("rq-chart"), names, [
      { label: "Rank correlation (Spearman)", data: models.map((m) => m.metrics.spearman.mean), sd: models.map((m) => m.metrics.spearman.sd), color: METHOD_COLORS.shap },
      { label: `Top-${r.top_k} overlap (Jaccard)`, data: models.map((m) => m.metrics.jaccard_top_k.mean), sd: models.map((m) => m.metrics.jaccard_top_k.sd), color: METHOD_COLORS.lime },
    ], { yMin: Math.min(0, ...models.map((m) => m.metrics.spearman.mean - m.metrics.spearman.sd)), yMax: 1, yTitle: "Agreement (mean ± SD)" });
  } else if (tab === "rq2") {
    groupedBars(document.getElementById("rq-chart"), names, [
      { label: "SHAP", data: models.map((m) => m.shap.repeatability_spearman.mean), sd: models.map((m) => m.shap.repeatability_spearman.sd), color: METHOD_COLORS.shap },
      { label: "LIME", data: models.map((m) => m.lime.repeatability_spearman.mean), sd: models.map((m) => m.lime.repeatability_spearman.sd), color: METHOD_COLORS.lime },
    ], { yMax: 1, yMin: null, yTitle: "Rank correlation between re-runs" });
    groupedBars(document.getElementById("rq-chart-2"), names, [
      { label: "SHAP", data: models.map((m) => m.shap.lipschitz.median), color: METHOD_COLORS.shap },
      { label: "LIME", data: models.map((m) => m.lime.lipschitz.median), color: METHOD_COLORS.lime },
    ], { yTitle: "Median local Lipschitz estimate" });
  } else {
    groupedBars(document.getElementById("rq-chart"), names, ["shap", "lime", "random"].map((k) => ({
      label: k === "random" ? "Random order" : k.toUpperCase(),
      data: models.map((m) => m.auc[k].mean * 100), sd: models.map((m) => m.auc[k].sd * 100), color: METHOD_COLORS[k],
    })), { yTitle: "Mean change in estimate (pp)", format: (v) => `${v.toFixed(2)} pp` });
  }
}

// --------------------------------------------------------------------------------------------
// Router
// --------------------------------------------------------------------------------------------
const ROUTES = { "": overview, predict: predictView, global: globalView, models: modelsView, history: historyView, data: dataView, research: researchView };

async function route() {
  const hash = location.hash.replace(/^#\/?/, "");
  const [path, query = ""] = hash.split("?");
  const [name, arg] = path.split("/");
  document.querySelectorAll("[data-route]").forEach((a) => {
    const active = a.dataset.route === name || (name === "explanation" && a.dataset.route === "history");
    a.classList.toggle("active", active);
    if (active) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
  });
  destroyAll();
  view.innerHTML = '<div class="loading">Loading…</div>';
  try {
    if (name === "explanation" && arg) await storedExplanation(arg);
    else await (ROUTES[name] || overview)(new URLSearchParams(query));
  } catch (err) {
    if (err instanceof ApiError && err.code === "not_authenticated") { state.user = null; renderUserArea(); loginView(); return; }
    view.innerHTML = errorHtml(err);
  }
  setSidebar(false);
}

api.cached("/health").then((h) => { document.getElementById("disclaimer-text").textContent = h.disclaimer.replace(/^Research demonstration only\.\s*/, ""); }).catch(() => {});
window.addEventListener("hashchange", () => { if (state.user) { route(); view.focus({ preventScroll: true }); } });
api.get("/auth/me")
  .then((res) => { state.user = res.user; renderUserArea(); route(); })
  .catch(() => { renderUserArea(); loginView(); });

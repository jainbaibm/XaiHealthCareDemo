<!-- D:\PHD_NIT\XAI_HEALTHCARE_DATASET\docs\step1_research_brief_and_design.md -->
# Step 1: Research Brief and Design

**Project:** Explainable AI for Diabetes Risk Prediction, a PhD research prototype
**Date:** 12 December 2026 · **Demo:** 18 December 2026
**Status:** design only. No experiments have been run in this project yet, so every result is `[TO BE FILLED AFTER RUNNING]`.

> **Research demonstration, not a diagnostic tool.** Model explanations describe how a trained model uses its inputs. They are not medical cause and effect and must not guide treatment.

---

## 0. Direct feedback on the plan (read first)

1. **Most of the ML/XAI core already exists and is tested. Reuse it.** Your earlier prototype in `D:\PHD_NIT\Healthcare Explainable AI\healthcare-xai-project` already has:
   - a checksummed Pima downloader;
   - a leakage-safe pipeline;
   - CV training of LR, DT, RF, SVM and XGBoost;
   - bootstrap CIs;
   - SHAP Tree/Kernel with an additivity check;
   - LIME plus stability;
   - SHAP-vs-LIME agreement metrics;
   - 65 passing tests.

   Porting that code into the new package layout (`ml`, `xai`) saves about a day and a half of the 6. Do it, rather than rewriting. The genuinely new work is the FastAPI layering, Excel storage, the vanilla-JS frontend, auth, the recall-first selection rule and the faithfulness experiment.
2. **Excel as the database is the weakest technical choice in the plan.** It is acceptable here only because it is single-user, local and small, and because it sits behind a repository interface so SQLite can replace it. Expect examiners to ask "why not SQLite?". The honest answer: inspectability for a non-technical audience, plus a stated migration path (§9.3). Do not present it as an engineering strength.
3. **Mixing SHAP output spaces would invalidate RQ1.** The planned explainers produce different spaces:
   - `LinearExplainer` gives **log-odds**;
   - `TreeExplainer` (default) gives **raw margins/log-odds**;
   - `KernelExplainer` on `predict_proba` gives **probability**.

   Comparing them across model families (or with LIME, which works in probability) compares different quantities. **Decision:** all *cross-method and cross-model research comparisons* use **probability space**. Log-odds values for LR are shown only as a secondary view in the UI, clearly labelled.
4. **Move RQ3 (faithfulness) up.** It is the question examiners ask first ("how do you know the explanation is right?"). The deletion test is computationally cheap and about 60 lines of code on top of SHAP. Plan it as the first "should have" item, not "after the demo". If time runs out, it moves back, but it should not be dropped by default.
5. **Your sample is small. Plan statistics accordingly.** The Pima test set is about 154 patients, with about 54 positive. Model differences on one split will mostly be within noise. Use repeated stratified CV (5×5), report mean ± SD, and use paired non-parametric tests. Do not rank models on single-split differences of 0.01.
6. **Do not choose the threshold or the model on the test set.** Both are chosen from out-of-fold CV predictions on the training data (§5.3). The test set is touched once, at the end.
7. **One of the 4 models is enough for the live demo.** Showing all 4 explanations live risks a slow KernelSHAP call (SVM) during the demo. Pre-compute global explanations at training time and cache them.

---

## 1. Dataset selection

| Criterion | **Pima Indians Diabetes** | Early Stage Diabetes Risk Prediction | CDC BRFSS Diabetes Health Indicators |
|---|---|---|---|
| Source | NIDDK; Smith et al. (1988); OpenML ID 37 | UCI ML Repository (Islam et al., 2020) | Kaggle, derived from CDC BRFSS 2015 survey |
| Size | 768 × 8 numeric | 520 × 16 (mostly yes/no symptoms) | 253,680 × 21 |
| Target | Diabetes diagnosed within 5 years (1/0) | Positive/negative diagnosis | Self-reported diabetes / prediabetes |
| Licence | Public research dataset; exact licence varies by mirror `[VERIFY on OpenML page]` | CC BY 4.0 (UCI) `[VERIFY]` | CC0 on Kaggle `[VERIFY]` |
| Known problems | Zeros used for missing values (Insulin ≈ 49%, SkinThickness ≈ 30%); one population (Pima women aged ≥ 21); collected decades ago | Symptoms such as polyuria and polydipsia are *consequences* of diabetes, so the task is closer to diagnosis than risk prediction; reported accuracy is near-perfect, which leaves little for XAI to explain; hospital sample from Sylhet, Bangladesh | Self-reported labels; survey weights ignored in the Kaggle file; far too large for KernelSHAP/LIME experiments on a laptop without subsampling |
| Fit for this project | **Best**: clinically interpretable features, a real data-quality problem, moderate difficulty, fast enough for every XAI method | Poor: risk of label leakage via symptoms | Good for scale; possible external-validity add-on after the demo |

**Recommendation: Pima Indians Diabetes as the primary dataset.** It is small enough to run KernelSHAP, LIME stability and deletion experiments on a CPU in minutes. Its hidden-missing-value problem tests whether the pipeline avoids leakage. Its features (glucose, BMI, age) can be explained to a non-technical viewer. BRFSS is a candidate for an "after the demo" external-validity study.

**Ethics note.** The Pima data comes from an Indigenous community that has been studied intensively, and the community did not consent to it becoming a generic ML benchmark. Acknowledge this in the thesis and avoid stigmatising framing, for example claims about "ethnic risk".

---

## 2. Title, problem, objectives

**Working title:** *How Faithful, Stable and Consistent Are Post-hoc Explanations? An Empirical Evaluation of SHAP and LIME for Diabetes Risk Prediction across Model Families*

**Problem statement.** Post-hoc explainers such as SHAP and LIME are widely used to justify clinical ML predictions. However:
- they rest on different assumptions;
- they can disagree with each other (Krishna et al., 2022);
- they can be unstable (Alvarez-Melis & Jaakkola, 2018).

An explanation that is unfaithful or unstable can mislead a clinician more than no explanation at all (Ghassemi et al., 2021). There is a need to **measure** explanation quality, not just display explanations, under a reproducible, leakage-safe protocol on clinical tabular data.

**Objectives.**

| # | Objective | Tier |
|---|---|---|
| O1 | Build a leakage-safe pipeline that trains and compares LR, DT, RF and SVM on Pima, with model selection that puts recall first | Must |
| O2 | Produce local and global SHAP explanations in original clinical units, with verified additivity and plain-language summaries | Must |
| O3 | Quantify SHAP–LIME agreement (RQ1) and explanation stability (RQ2) | Should |
| O4 | Quantify explanation faithfulness with deletion tests (RQ3) | Should (promoted, see §0.4) |
| O5 | Deliver a local web application that shows predictions, explanations and their limitations to non-technical viewers | Must |

**What is and is not the contribution.** Training classifiers and running SHAP and LIME through existing libraries is an implementation demonstration, not novel research. Any contribution lies in the **explanation-quality evaluation protocol and its findings** (RQ1–RQ3). Whether that is novel depends on your literature review; no novelty is claimed here.

---

## 3. Research questions, metrics and statistical tests

Shared protocol:
- 5 × 5 repeated stratified CV on the training set for model metrics.
- Explanation experiments on the held-out test patients (n ≈ 154) of a fixed split, repeated over 5 seeds.
- Significance level α = 0.05, with Holm correction for multiple comparisons (Holm, 1979).
- Effect sizes are reported alongside p-values.

### RQ1: agreement

**Question.** How well do SHAP and LIME agree on local feature attributions for the same predictions, and does agreement differ across model families (LR, DT, RF, SVM)?

| Metric (per patient, probability space) | Definition |
|---|---|
| Spearman ρ and Kendall τ | Rank correlation of \|attribution\| over the 8 features |
| Top-k Jaccard (k = 3) | \|top-k(SHAP) ∩ top-k(LIME)\| / \|top-k(SHAP) ∪ top-k(LIME)\| |
| Sign agreement | Share of features whose SHAP and LIME attributions have the same sign |

**Test.** Friedman test across the 4 model families, on per-patient agreement values (patients as blocks, repeated measures). Then pairwise Wilcoxon signed-rank tests with Holm correction, following Demšar (2006). Report the median with a bootstrap 95% CI.

### RQ2: stability

**Question.** How stable are local explanations under (a) a different random seed and (b) small, clinically negligible input changes?

| Metric | Definition |
|---|---|
| Seed stability | Mean pairwise top-3 Jaccard and mean per-feature SD of attributions across 10 seeds. This applies to LIME and KernelSHAP; TreeSHAP and LinearSHAP are deterministic, which is itself a finding. |
| Perturbation sensitivity | For 20 perturbed copies of each patient (Gaussian noise, SD = 1% of each feature's training IQR, clipped to valid ranges and kept on the same side of the decision threshold), the max over copies of ‖φ(x) − φ(x′)‖₂ / ‖x − x′‖₂ on standardised inputs. This is a local Lipschitz estimate (Alvarez-Melis & Jaakkola, 2018). |

**Test.** Wilcoxon signed-rank test, SHAP vs LIME, paired per patient, for each model. Friedman test across models.

### RQ3: faithfulness

**Question.** Do the features an explainer ranks highest actually matter most to the model?

**Metric.** The deletion curve (Samek et al., 2017; Petsiuk et al., 2018):
1. Replace the patient's top-1, top-2, …, top-8 features (by \|attribution\|) with their training-set median.
2. Record the predicted probability of the originally predicted class after each step.
3. Compute the area under that curve (**AUDC**, lower = more faithful).

The baseline is the same procedure with 50 random feature orders. An insertion curve can be added the same way.

**Test.** Wilcoxon signed-rank test of per-patient AUDC, explainer vs random order (one-sided), and SHAP vs LIME (two-sided).

**Caveat to state.** Median replacement creates out-of-distribution inputs. Report this as a known limitation of deletion metrics.

### RQ4 (after the demo): subgroups

Explanation and performance differences by age band (< 30, 30–49, ≥ 50): recall, false-negative rate and mean \|SHAP\| ranking per band. **Test:** Kruskal–Wallis for attribution magnitudes, and bootstrap CIs for the recall differences. With n ≈ 154, subgroup results are exploratory only.

---

## 4. Algorithms and explainer choices

| Model | Why included | SHAP explainer | Background / notes |
|---|---|---|---|
| Logistic Regression (`class_weight="balanced"`) | Transparent baseline; coefficients are an intrinsic explanation to check SHAP against | `LinearExplainer` (interventional) | 100 training rows after imputation and scaling. Output is log-odds; convert to probability space for comparisons by explaining `predict_proba` with `KernelExplainer` (see §0.3), and keep LinearExplainer as the exact log-odds view |
| Decision Tree (depth ≤ 6) | Human-readable rules | `TreeExplainer`, `feature_perturbation="interventional"`, `model_output="probability"` | 100 training rows; exact for trees |
| Random Forest | Strong tabular ensemble (Breiman, 2001) | `TreeExplainer` (as for DT) | as for DT |
| SVM, RBF, Platt-calibrated (`CalibratedClassifierCV`) | Black-box kernel model that motivates model-agnostic methods | `KernelExplainer` on `predict_proba` | k-means summary of the training data (k = 25); 1,000 coalition samples per patient, fixed seed |
| XGBoost (after the demo) | Gradient boosting (Chen & Guestrin, 2016) | `TreeExplainer` | as for DT |

**Explanation space.** Every explainer explains the **whole pipeline** (imputer, scaler, model) as a function of **raw clinical inputs**. Missing values are first filled by the pipeline's own fitted imputer. As a result:
- attributions belong to "Glucose = 148 mg/dL", not to a scaled z-score;
- LIME and the deletion test perturb meaningful quantities.

Pima has no categorical features, so no one-hot aggregation is needed.

**Class imbalance.** About 35% of patients are positive. Use `class_weight="balanced"`. SMOTE is avoided because synthetic patients would enter the SHAP and LIME background data and the explanation experiments.

**Model selection: recall first, chosen without the test set.**
1. For each model, take out-of-fold predicted probabilities from the training-set CV.
2. Choose the **lowest threshold that keeps precision ≥ 0.50** while reaching **recall ≥ 0.80** (both are config values). If no threshold meets both, the model is marked "does not meet the screening target".
3. Among eligible models, select the highest recall at that threshold. Ties within 0.01 are broken by PR-AUC, then by Brier score.
4. Apply the chosen model and threshold to the test set once, and report.

The 0.80 / 0.50 targets are screening-style assumptions to justify in the thesis. They are not clinical standards.

---

## 5. SHAP in short

For a model f, an instance x and the feature set N (|N| = M), the Shapley value of feature i (Shapley, 1953; Lundberg & Lee, 2017) is:

$$\phi_i = \sum_{S \subseteq N \setminus \{i\}} \frac{|S|!\,(M-|S|-1)!}{M!}\,\big[v(S \cup \{i\}) - v(S)\big]$$

Here v(S) is the expected model output when only the features in S are known: v(S) = E[f(X) | X_S = x_S]. The interventional version replaces the conditional expectation with a marginal expectation over a background set.

**The four Shapley axioms.**
1. **Efficiency:** ∑ᵢ φᵢ = f(x) − E[f(X)]. This is the additivity check we test: base value + ∑ SHAP = model output.
2. **Symmetry:** two features that contribute equally to every coalition get equal values.
3. **Dummy (null player):** a feature that never changes v(S) gets φᵢ = 0.
4. **Additivity (linearity):** for f = f₁ + f₂, φᵢ(f) = φᵢ(f₁) + φᵢ(f₂). This is what makes values for tree ensembles the sum of the per-tree values.

Lundberg & Lee (2017) restate these as *local accuracy*, *missingness* and *consistency*.

**What TreeSHAP computes.** TreeSHAP gives *exact* Shapley values for tree models in polynomial time, by pushing all coalitions down each tree at once. The cost is O(TLD²) for T trees, L leaves and depth D, instead of exponential in M (Lundberg et al., 2020). There are two variants:
- **Path-dependent:** uses the cover statistics stored in the training data and approximates the conditional expectation.
- **Interventional:** uses a background set and computes the marginal expectation. It is used here so that the output can be in probability space and match the other explainers.

**What SHAP is not.** φᵢ measures how the *model's output* changes with feature i, relative to a background population. It does not say that changing the feature in a real patient would change their risk. Correlated features (for example BMI and SkinThickness) share and shift credit in ways that are artefacts of the method.

---

## 6. Short SRS: must-have features

| ID | Feature | Acceptance criteria |
|---|---|---|
| F1 | Data loading and cleaning | `python -m app.ml.train` downloads or loads Pima, converts the 5 zero-as-missing columns to NaN, logs counts per column, and writes `datasets` and `dataset_metadata` rows to the workbook. Re-running produces identical counts. |
| F2 | Training and comparison | The same command trains LR, DT, RF and SVM with 5×5 stratified CV and prints a table of mean ± SD for accuracy, precision, recall, F1, ROC-AUC, PR-AUC, Brier and FNR. Models are saved to `models/*.joblib`; `models` and `model_evaluations` rows are written. Seeds come from config. |
| F3 | Model selection | The selection rule (§4) runs on out-of-fold predictions only. The selected model and threshold are stored with a written reason. Changing the targets in config changes the selection with no code change. |
| F4 | Prediction | `POST /api/predictions` with valid features returns probability, class, threshold and model id in < 1 s for LR/DT/RF. Out-of-range input gives HTTP 422 with a per-field message. A missing model gives 409 "Model not trained". |
| F5 | Local SHAP explanation | The response includes the base value, one SHAP value per feature (probability space; plus log-odds for LR), feature values in original units, and `additivity_gap < 1e-3`. Chart.js draws a waterfall-style bar chart. |
| F6 | Plain-language summary | Generated from the actual values: prediction, top 3 contributors with direction and size, how to read it, and limitations including "not causal". No hard-coded text about specific features. |
| F7 | Global importance | Mean \|SHAP\| ranking and beeswarm data are pre-computed at training time, cached in `outputs/`, and served as JSON in < 1 s. |
| F8 | Persistence | Every prediction writes `patient_inputs`, `predictions`, `explanations` and long-format `explanation_values` rows. If the workbook is open in Excel, the API returns 423 "Close xai_store.xlsx in Excel and retry", and the file is unchanged. |
| F9 | History | `GET /api/predictions` lists predictions newest first, read from the workbook, with a link to each stored explanation. |
| F10 | Disclaimer | Every HTML page and every report shows the research-only disclaimer. API responses include a `disclaimer` field. |

---

## 7. Key diagrams

### 7.1 High-level architecture

```mermaid
flowchart LR
    B["Browser: HTML, Bootstrap 5, Chart.js"] -->|HTTP JSON on localhost 8000| A["FastAPI app (Uvicorn)"]
    A --> S["Services"]
    S --> ML["ml: pipeline, training, prediction"]
    S --> X["xai: SHAP, LIME, quality experiments"]
    S --> R["storage: Excel repository"]
    R --> W[("data/xai_store.xlsx")]
    ML --> M[("models/*.joblib")]
    X --> O[("outputs/ plots, reports, cache")]
    A -->|serves static files| B
```

- One process: Uvicorn runs FastAPI, which serves both the static frontend and the JSON API, so the demo needs one command and no CORS setup.
- The browser only renders. All computation is in `ml` and `xai`, reached through services.
- The workbook holds records. Model binaries and images live as files, and only their paths go in the workbook.
- Everything binds to `127.0.0.1`, so the demo works offline.

### 7.2 Package architecture

```mermaid
flowchart TB
    subgraph api["app/api (routers)"]
        R1["auth"] --- R2["models"] --- R3["predictions"] --- R4["explanations"] --- R5["experiments"]
    end
    subgraph services["app/services"]
        S1["TrainingService"] --- S2["PredictionService"] --- S3["ExplanationService"] --- S4["ExperimentService"]
    end
    subgraph core["app/ml and app/xai"]
        C1["ml.pipeline / ml.train / ml.predict"] --- C2["xai.shap_explainer / xai.lime_explainer / xai.quality"]
    end
    subgraph storage["app/storage"]
        P1["BaseRepository interface"] --> P2["ExcelRepository"]
    end
    api -->|Pydantic schemas| services
    services --> core
    services --> storage
    P2 --> WB[("xai_store.xlsx")]
    K["app/core: config, logging, security"] -.-> api
    K -.-> services
```

- Routers only parse and validate HTTP (`app/schemas`) and map errors to status codes.
- Services coordinate a use case, for example "predict, explain, save".
- `ml` and `xai` are pure Python with no FastAPI imports, so they are testable and usable from scripts.
- Only `storage` touches the workbook, through `BaseRepository`. A `SqliteRepository` can replace `ExcelRepository` without changing services.

### 7.3 Prediction and explanation sequence

```mermaid
sequenceDiagram
    actor U as User
    participant FE as Browser JS
    participant API as predictions router
    participant PS as PredictionService
    participant ML as ml.predict
    participant XS as xai.shap_explainer
    participant REPO as ExcelRepository
    U->>FE: fill form, click Predict
    FE->>FE: range check in JavaScript
    FE->>API: POST /api/predictions
    API->>API: Pydantic validation
    API->>PS: predict_and_explain(input)
    PS->>ML: load selected model, predict_proba
    ML-->>PS: probability, class
    PS->>XS: local SHAP for this patient
    XS-->>PS: base value, values, additivity gap
    PS->>PS: build plain-language summary
    PS->>REPO: add input, prediction, explanation rows
    alt workbook locked
        REPO-->>PS: WorkbookLockedError
        PS-->>API: result plus saved false
    else saved
        REPO-->>PS: ids
    end
    API-->>FE: JSON response
    FE-->>U: probability, Chart.js waterfall, summary
```

- Validation happens twice. JavaScript gives instant feedback; Pydantic is the authority, because the API can be called directly.
- A locked workbook does not lose the result: the user still sees the prediction, with a clear "not saved" banner. This is a deliberate choice so that the demo never fails on a storage error.
- SHAP runs in the same request for LR, DT and RF, which takes well under a second. SVM KernelSHAP (seconds) can use the same path or a background task.

### 7.4 Workbook schema

```mermaid
erDiagram
    users ||--o{ predictions : makes
    datasets ||--o{ dataset_metadata : describes
    datasets ||--o{ models : trains
    models ||--o{ model_evaluations : has
    models ||--o{ predictions : produces
    patient_inputs ||--|| predictions : for
    predictions ||--o{ explanations : explained_by
    explanations ||--o{ explanation_values : contains
    models ||--o{ experiments : evaluated_in
    users {
        string user_id PK
        string username
        string password_hash
        string role
        string created_at
    }
    datasets {
        string dataset_id PK
        string name
        string source_url
        string sha256
        int n_rows
        string created_at
    }
    dataset_metadata {
        string dataset_id FK
        string feature
        string unit
        float min_valid
        float max_valid
        int n_missing
    }
    models {
        string model_id PK
        string dataset_id FK
        string algorithm
        string params_json
        float threshold
        bool is_selected
        string file_path
        string created_at
    }
    model_evaluations {
        string evaluation_id PK
        string model_id FK
        string split
        string metric
        float mean
        float sd
    }
    patient_inputs {
        string input_id PK
        string synthetic_patient_id
        float Glucose
        float BMI
        float Age
        string created_at
    }
    predictions {
        string prediction_id PK
        string input_id FK
        string model_id FK
        string user_id FK
        float probability
        int predicted_class
        float threshold
        string created_at
    }
    explanations {
        string explanation_id PK
        string prediction_id FK
        string method
        string output_space
        float base_value
        float additivity_gap
        string summary_text
    }
    explanation_values {
        string explanation_id FK
        string feature
        float feature_value
        float attribution
        int rank
    }
    experiments {
        string experiment_id PK
        string model_id FK
        string rq
        string metric
        float value
        string status
        string result_path
    }
```

- Each sheet is a table with a text primary key (UUID4 string) so that Excel cannot reformat IDs.
- `patient_inputs` stores all 8 Pima features as columns; only 3 are drawn here for space.
- `explanation_values` is long format, one row per feature, so the workbook stays readable and can be filtered or pivoted in Excel. The prompt's `explanations` sheet is split into a header sheet and this values sheet for that reason.
- `model_evaluations` is also long format (one metric per row), so adding a metric needs no schema change.
- Dates are ISO 8601 text, to keep them unambiguous across locales.

---

## 8. API contract

Base URL `http://127.0.0.1:8000`. Swagger UI is at `/docs`. All JSON responses carry `disclaimer`. Errors use a single shape: `{"error": {"code": "...", "message": "...", "details": [...]}}`.

| Method | Path | Role | Purpose |
|---|---|---|---|
| POST | `/api/auth/login` | none | Log in; sets an HttpOnly session cookie |
| POST | `/api/auth/logout` | any | Log out |
| GET | `/api/health` | none | Liveness; whether the workbook and the selected model exist |
| GET | `/api/dataset/summary` | any | Rows, class balance, missing counts |
| POST | `/api/models/train` | researcher | Start training in the background; returns `job_id` |
| GET | `/api/jobs/{job_id}` | any | Job status: `queued`, `running`, `done` or `failed` |
| GET | `/api/models` | any | All models with CV metrics, threshold, selected flag |
| GET | `/api/models/selected` | any | The selected model and its selection reason |
| POST | `/api/predictions` | any | Predict, explain with SHAP, save |
| GET | `/api/predictions` | any | History, newest first |
| GET | `/api/explanations/{explanation_id}` | any | One stored explanation |
| GET | `/api/explanations/global` | any | Cached mean \|SHAP\|, beeswarm and dependence data |
| POST | `/api/experiments/{rq}` | researcher | Run RQ1, RQ2 or RQ3 in the background |
| GET | `/api/workbook/download` | researcher | Download `xai_store.xlsx` |
| GET | `/api/reports/{prediction_id}` | any | HTML report (PDF is after the demo) |

**`POST /api/predictions` request**

```json
{
  "synthetic_patient_id": "P-0001",
  "features": {
    "Pregnancies": 2, "Glucose": 148, "BloodPressure": 72, "SkinThickness": 35,
    "Insulin": null, "BMI": 33.6, "DiabetesPedigreeFunction": 0.627, "Age": 50
  },
  "model_id": null
}
```

`null` means "not measured" and is imputed by the pipeline. `model_id: null` means the selected model is used.

**Response (illustrative structure; numbers are placeholders, not results)**

```json
{
  "prediction_id": "6f1c…",
  "model": {"model_id": "a3b9…", "algorithm": "random_forest", "threshold": "[TO BE FILLED AFTER RUNNING]"},
  "probability": "[TO BE FILLED AFTER RUNNING]",
  "predicted_class": 1,
  "predicted_label": "Higher model-estimated risk",
  "explanation": {
    "explanation_id": "9d2e…",
    "method": "shap_tree",
    "output_space": "probability",
    "base_value": "[TO BE FILLED AFTER RUNNING]",
    "additivity_gap": "[TO BE FILLED AFTER RUNNING]",
    "contributions": [
      {"feature": "Glucose", "value": 148, "unit": "mg/dL", "imputed": false,
       "attribution": "[TO BE FILLED AFTER RUNNING]", "rank": 1}
    ],
    "summary": "[generated from the values above]"
  },
  "warnings": ["Insulin was not provided and was imputed from training data."],
  "saved": true,
  "disclaimer": "Research demonstration only. Not a diagnostic tool. Explanations describe model behaviour, not medical causes."
}
```

**Validation error (HTTP 422)**

```json
{"error": {"code": "validation_error", "message": "Input out of range",
  "details": [{"field": "features.Glucose", "message": "Must be between 40 and 400 mg/dL"}]}}
```

**Status codes:** 401 not logged in · 403 wrong role · 404 not found · 409 model not trained · 422 invalid input · 423 workbook locked · 500 unexpected (logged without patient values).

---

## 9. Design decisions

1. **One FastAPI app serving the static frontend.** One command, one port, no CORS, offline-ready. A modular package layout keeps it maintainable without microservices.
2. **Repository interface over Excel.** `BaseRepository` defines `add`, `get`, `list` and `update`; `ExcelRepository` implements them with openpyxl and pandas. Writes take a process lock, copy to `data/backups/xai_store_<timestamp>.xlsx` (keeping the last 10), write to a temporary file, then `os.replace` it atomically. If Excel has the workbook open, Windows refuses the write; this is caught as `WorkbookLockedError` → HTTP 423, and the original file is never truncated.
3. **When to move to SQLite.** Every write rewrites the whole workbook, so write time grows with file size. Beyond about 10,000 rows in `explanation_values` (about 1,250 predictions), or with more than one simultaneous user, switch to `SqliteRepository`. Services do not change.
4. **Background jobs with FastAPI `BackgroundTasks`** and an in-memory job table, polled at `/api/jobs/{id}`. This is enough for one user, but jobs are lost on restart, which is stated.
5. **Auth:**
   - PBKDF2-SHA256 password hashes from the Python standard library (`hashlib.pbkdf2_hmac`, 200,000 iterations, per-user salt) stored in the `users` sheet. This avoids the bcrypt/passlib version problems on Windows.
   - A signed session cookie from Starlette's `SessionMiddleware`, with the secret in `.env`.
   - Roles are checked by a FastAPI dependency.
6. **Reports:** HTML first, rendered with Jinja2. PDF uses **ReportLab** after the demo: it is pure Python and installs cleanly on Windows, whereas WeasyPrint needs GTK libraries.
7. **Configuration:** `pydantic-settings` reads `.env` (secret key, paths) and `config.yaml` (seeds, CV folds, thresholds, selection targets, feature ranges), so every experimental parameter is recorded.

---

## 10. Folder structure

```
D:\PHD_NIT\XAI_HEALTHCARE_DATASET\
├── app\
│   ├── main.py                 FastAPI app, static files, exception handlers
│   ├── api\                    routers: auth, dataset, models, predictions, explanations, experiments, reports, jobs
│   ├── schemas\                Pydantic v2 request/response models
│   ├── services\               training, prediction, explanation, experiment, report services
│   ├── ml\                     data.py, pipeline.py, train.py, evaluate.py, select.py, predict.py
│   ├── xai\                    shap_explainer.py, lime_explainer.py, summary.py, quality.py (RQ1–RQ3)
│   ├── storage\                base.py (BaseRepository), excel_repository.py, workbook_schema.py
│   └── core\                   config.py, logging.py, security.py, errors.py
├── frontend\
│   ├── index.html  predict.html  models.html  global.html  history.html  login.html
│   ├── css\app.css
│   └── js\api.js  charts.js  predict.js  …
├── data\                       pima_diabetes.csv, dataset_manifest.json, xai_store.xlsx, backups\   (git-ignored)
├── models\                     *.joblib   (git-ignored)
├── outputs\                    global SHAP cache, plots, reports, experiment results   (git-ignored)
├── logs\                       app.log (no patient values)
├── tests\                      unit and API tests
├── docs\                       this brief, later the run guide and demo script
├── config.yaml   .env.example   requirements.txt   .gitignore   README.md
```

---

## 11. Assumptions

- Python 3.11.9 (already installed) and a new `.venv` in this folder. Dependencies are pinned in Step 2 after a real install. The earlier prototype's tested versions are the starting point: scikit-learn 1.9.1, shap 0.51.0, lime 0.2.0.1, xgboost 3.2.0, FastAPI 0.165.2.
- The dataset is downloaded once while online and kept in `data/` (with a checksum) for offline demos.
- Single user, single laptop. Bootstrap 5 and Chart.js are **vendored into `frontend/vendor/`**, not loaded from a CDN, so the demo works offline.
- The selection targets (recall ≥ 0.80, precision ≥ 0.50) and feature ranges are configurable assumptions, to be justified in the thesis.

## 12. References (Step 1 set)

1. Shapley, L. S. (1953). A value for n-person games. In *Contributions to the Theory of Games II* (Annals of Mathematics Studies 28), 307–317. Princeton University Press. DOI 10.1515/9781400881970-018
2. Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS 30*. arXiv:1705.07874
3. Lundberg, S. M., et al. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, 2, 56–67. DOI 10.1038/s42256-019-0138-9
4. Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). "Why should I trust you?" Explaining the predictions of any classifier. *KDD 2016*, 1135–1144. DOI 10.1145/2939672.2939778
5. Smith, J. W., Everhart, J. E., Dickson, W. C., Knowler, W. C., & Johannes, R. S. (1988). Using the ADAP learning algorithm to forecast the onset of diabetes mellitus. *Proc. Annual Symposium on Computer Application in Medical Care*, 261–265. `[VERIFY: PMC2245318]`
6. Islam, M. M. F., Ferdousi, R., Rahman, S., & Bushra, H. Y. (2020). Likelihood prediction of diabetes at early stage using data mining techniques. In *Computer Vision and Machine Intelligence in Medical Image Analysis*, 113–125. Springer. `[VERIFY DOI 10.1007/978-981-13-8798-2_12]`
7. Krishna, S., et al. (2022). The disagreement problem in explainable machine learning: A practitioner's perspective. arXiv:2202.01602
8. Alvarez-Melis, D., & Jaakkola, T. S. (2018). On the robustness of interpretability methods. arXiv:1806.08049
9. Samek, W., Binder, A., Montavon, G., Lapuschkin, S., & Müller, K.-R. (2017). Evaluating the visualization of what a deep neural network has learned. *IEEE TNNLS*, 28(11), 2660–2673. DOI 10.1109/TNNLS.2016.2599820
10. Petsiuk, V., Das, A., & Saenko, K. (2018). RISE: Randomized input sampling for explanation of black-box models. *BMVC 2018*. arXiv:1806.07421
11. Demšar, J. (2006). Statistical comparisons of classifiers over multiple data sets. *JMLR*, 7, 1–30.
12. Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70.
13. Ghassemi, M., Oakden-Rayner, L., & Beam, A. L. (2021). The false hope of current approaches to explainable artificial intelligence in health care. *The Lancet Digital Health*, 3(11), e745–e750. DOI 10.1016/S2589-7500(21)00208-9
14. Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32. DOI 10.1023/A:1010933404324
15. Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *KDD 2016*, 785–794. DOI 10.1145/2939672.2939785
16. Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLoS ONE*, 10(3), e0118432. DOI 10.1371/journal.pone.0118432
17. Platt, J. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. In *Advances in Large Margin Classifiers*, 61–74. MIT Press.
18. Rudin, C. (2019). Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead. *Nature Machine Intelligence*, 1, 206–215. DOI 10.1038/s42256-019-0048-x

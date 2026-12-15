<!-- D:\PHD_NIT\XAI_HEALTHCARE_DATASET\README.md -->
# Explainable AI for Diabetes Risk Prediction

> **Research demonstration, not a diagnostic tool.** It must not be used for medical decisions.
> Explanations (SHAP, LIME) describe how a trained model uses its inputs. They are **not** medical cause and effect.

A PhD research prototype (CS, NIT Trichy). It estimates the probability of a diabetes diagnosis within five years from eight routine measurements, explains every estimate with SHAP and LIME, and tests how far those explanations can be trusted:

- **RQ1, agreement:** do SHAP and LIME pick out the same measurements?
- **RQ2, stability:** do explanations stay the same when re-run, and when the input changes very slightly?
- **RQ3, faithfulness:** does removing the "most important" measurements change the model's output most?

Everything runs **offline on one Windows laptop (CPU, 8 GB RAM)** using public data and free, open-source tools only.

---
<img width="892" height="434" alt="image" src="https://github.com/user-attachments/assets/6ce02e42-727c-4451-9b1e-9a3d45e77351" />


## 1. Demo day: start in one step

Double-click **`run_demo.bat`**. It:
1. runs the readiness check (`python -m app.preflight`), which ends with `READY: 0 fail`;
2. starts the server at <http://127.0.0.1:8000>;
3. opens the browser after about 5 seconds.

To stop the server, press **Ctrl+C** in the console window.

To do the same by hand:

```powershell
.\.venv\Scripts\python.exe -m app.preflight
```

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

> Always use `.\.venv\Scripts\python.exe`. The system `python` on this laptop is 3.13, which does not have the pinned packages. The preflight check fails if it is started with the wrong interpreter.

**Sign in.** There are two accounts:

| Account | Can do |
|---|---|
| `demo` | Try patients, compare with LIME, download reports, view every screen |
| `researcher` | All of the above, plus train models, upload CSVs, run experiments and download the workbook |

Passwords come from `.env` (`XAI_RESEARCHER_PASSWORD`, `XAI_DEMO_PASSWORD`). If those are empty, random passwords are generated on first start and written to `data/initial_credentials.txt`, which is git-ignored. Note them, then delete that file.

**Fallback if the live demo fails:** `docs/demo_backup/` holds HTML and PDF reports for Examples A–C and screenshots of every screen. The 5-minute walkthrough, with a fallback plan, is in [`docs/demo_script.md`](docs/demo_script.md).

---

## 2. Setup from scratch (needs internet once)

Tested on Windows 11 with Python 3.11.9.

```powershell
py -3.11 -m venv .venv
```

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

```powershell
Copy-Item .env.example .env
```

Edit `.env` and set `XAI_SECRET_KEY` to a long random string. Without it, everyone is signed out whenever the server restarts.

```powershell
.\.venv\Scripts\python.exe -m app.ml.train
```

This downloads the dataset from OpenML once, checks its SHA-256, trains the four models and caches the global explanations.

```powershell
.\.venv\Scripts\python.exe -m app.xai.experiments
```

This runs RQ1–RQ3 and writes `outputs/experiments/rq1.json` to `rq3.json`. It took about 10 minutes on this laptop.

```powershell
.\.venv\Scripts\python.exe -m app.preflight --backup
```

This is the readiness check. `--backup` also regenerates the reports in `docs/demo_backup/`.

Tests and lint:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

```powershell
.\.venv\Scripts\ruff.exe check app tests
```

---

## 3. What is inside

| Layer | Technology | Folder |
|---|---|---|
| Frontend | HTML, CSS, vanilla JS, Bootstrap 5.3.3, Chart.js 4.4.4, all served locally with no CDN | `app/static/` |
| API | FastAPI modular monolith, one error format, session cookie sign-in | `app/api/`, `app/schemas/` |
| Services | Training, prediction, LIME comparison, reports, uploads/EDA, experiments, auth | `app/services/` |
| ML | scikit-learn pipelines (imputer, then scaler, then model), 5×5 repeated stratified CV, recall-first threshold | `app/ml/` |
| XAI | SHAP (Tree/Kernel, probability scale), LIME, statistics, RQ1–RQ3 experiments | `app/xai/` |
| Storage | Excel workbook (openpyxl) behind a repository interface; atomic writes and rotating backups | `app/storage/` |
| Reports | HTML (Jinja2) and PDF (ReportLab) | `app/services/report_service.py`, `app/templates/` |
| Core | Settings (`config.yaml` + `.env`), logging without patient values, errors, password hashing | `app/core/` |

All experimental parameters are in `config.yaml`. The design, research questions, API contract and the first four diagrams (architecture, packages, prediction sequence, workbook schema) are in [`docs/step1_research_brief_and_design.md`](docs/step1_research_brief_and_design.md).

### 3.1 Deployment (offline, one laptop)

```mermaid
flowchart LR
  subgraph Laptop["Windows 11 laptop (no network needed)"]
    B["Browser<br/>http://127.0.0.1:8000"] -- "HTTP + session cookie" --> U["uvicorn + FastAPI<br/>(.venv, Python 3.11)"]
    U --> S["app/static<br/>HTML, JS, vendored Bootstrap + Chart.js"]
    U --> M["models/*.joblib<br/>outputs/global, outputs/experiments"]
    U --> W[("data/xai_store.xlsx<br/>unencrypted, git-ignored")]
    U --> D["data/pima_diabetes.csv<br/>SHA-256 checked"]
    U --> L["logs/app.log<br/>no patient values"]
  end
  I(("Internet")) -. "once, at setup only:<br/>dataset download, pip install" .-> Laptop
```

### 3.2 Training and experiment pipeline

```mermaid
flowchart TD
  A["OpenML 37 download<br/>+ SHA-256 manifest"] --> B["Clean: impossible zeros to missing<br/>(Glucose, BP, Skin, Insulin, BMI)"]
  B --> C["Stratified split 80/20<br/>614 train / 154 test, seed 42"]
  C --> D["Pipeline per model: median imputer,<br/>scaler (LR, SVM), model"]
  D --> E["5x5 repeated stratified CV<br/>out-of-fold probabilities"]
  E --> F["Threshold per model: highest recall<br/>with recall ≥ 0.80 and precision ≥ 0.50"]
  F --> G["Select model by CV recall<br/>(test set not used)"]
  G --> H["Refit on all training data;<br/>evaluate once on the test set + bootstrap CIs"]
  H --> I["Global SHAP cache<br/>(154 test patients)"]
  H --> J["Experiments on the test patients"]
  J --> R1["RQ1 agreement<br/>Spearman, Kendall, Jaccard, sign<br/>Friedman test"]
  J --> R2["RQ2 stability<br/>re-run correlation, local Lipschitz<br/>Wilcoxon + Holm"]
  J --> R3["RQ3 faithfulness<br/>deletion curve vs 50 random orders<br/>Wilcoxon + Holm"]
```

### 3.3 Roles and access

```mermaid
flowchart LR
  V(["Not signed in"]) -->|"/api/health only"| H["Health check"]
  V --> LG["Sign-in screen"]
  LG -->|"PBKDF2-SHA256 check"| DM(["demo"])
  LG --> RS(["researcher"])
  DM --> P["Try a patient: SHAP"]
  DM --> LI["Compare with LIME"]
  DM --> RP["HTML / PDF report"]
  DM --> VW["View: what it learned, models,<br/>explanation quality, data, history"]
  RS --> P & LI & RP & VW
  RS --> T["Train models"]
  RS --> UP["Upload CSV"]
  RS --> EX["Run experiments"]
  RS --> WB["Download workbook"]
```

The server enforces these rules. Demo-only users get HTTP 403 on train, upload, run and download, even when calling the API directly, and the tests check this.

---

## 4. Results (actually run on 12 Dec 2026)

**Data:** 768 patients, of whom 268 (35%) developed diabetes. Split 614 for training and 154 for testing. Zeros that are physiologically impossible were treated as missing: Insulin 374, SkinThickness 227, BloodPressure 35, BMI 11, Glucose 5.

**Models.** CV = 5×5 repeated stratified cross-validation on the training set; test = the 154 held-out patients, used once.

| Model | Threshold | CV recall (mean ± SD) | CV precision | CV ROC-AUC | Test recall | Test precision | Test ROC-AUC | Missed cases / false alarms (test) |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.26 | 0.928 ± 0.030 | 0.503 | 0.843 | 0.926 | 0.532 | 0.813 | 4 / 44 |
| Decision Tree | 0.21 | 0.874 ± 0.050 | 0.511 | 0.792 | 0.907 | 0.516 | 0.798 | 5 / 46 |
| Random Forest | 0.31 | 0.909 ± 0.038 | 0.506 | 0.837 | 0.889 | 0.533 | 0.819 | 6 / 42 |
| **SVM (selected)** | 0.15 | **0.945 ± 0.027** | 0.503 | 0.835 | 0.907 [95% CI 0.825–0.982] | 0.510 | 0.814 | 5 / 47 |

The differences between models are within about one SD, so the choice of SVM is **not** statistically decisive.

**RQ1, agreement between SHAP and LIME** (154 test patients; Friedman χ² = 236.0, p = 6.8e-51)

| Model | Spearman (mean ± SD) | Top-3 Jaccard | Sign agreement | Same top feature |
|---|---|---|---|---|
| Logistic Regression | 0.978 ± 0.035 | 0.961 | 0.998 | 92% |
| Decision Tree | 0.747 ± 0.203 | 0.672 | 0.846 | 55% |
| Random Forest | 0.775 ± 0.195 | 0.721 | 0.957 | 76% |
| SVM | 0.833 ± 0.148 | 0.757 | 0.968 | 78% |

**RQ2, stability** (30 patients, 5 re-runs; 5% noise for the Lipschitz estimate)

| Model | Re-run ρ, SHAP / LIME | Lipschitz median, SHAP / LIME | Holm p (Lipschitz) |
|---|---|---|---|
| Logistic Regression | 0.974 / 0.994 | 0.144 / 0.152 | 1.0 |
| Decision Tree | 0.946 / 0.962 | 0.000 / 0.214 | 1.0 |
| Random Forest | 0.928 / 0.992 | 0.203 / 0.111 | 0.00031 (SHAP more sensitive) |
| SVM | 0.954 / 0.983 | 0.135 / 0.141 | 1.0 |

**RQ3, faithfulness by deletion** (154 patients; area under the deletion curve, higher = more faithful)

| Model | SHAP | LIME | Random (50 orders) | SHAP vs LIME, Holm p |
|---|---|---|---|---|
| Logistic Regression | 0.2606 | 0.2588 | 0.1630 | 0.41 |
| Decision Tree | 0.2908 | 0.2797 | 0.1883 | 0.020 |
| Random Forest | 0.2204 | 0.2160 | 0.1412 | 0.027 |
| SVM | 0.2153 | 0.2159 | 0.1439 | 0.53 |

Both methods beat random order for all four models (Holm p < 0.001).

**How to read these results honestly**
- **Agreement:** SHAP and LIME agree almost perfectly on a linear model and much less on tree models. Explanation disagreement grows with model non-linearity.
- **Stability:** SHAP was *not* more stable than LIME here. Under tiny input changes, it was significantly more sensitive for Random Forest.
- **Faithfulness:** both methods are clearly better than chance. The SHAP-over-LIME gaps are small even where significant.

Full results, with settings and timing, are in `outputs/experiments/*.json`.

---

## 5. Dataset and licences

**Dataset: Pima Indians Diabetes**
- National Institute of Diabetes and Digestive and Kidney Diseases (NIDDK), via Smith et al. (1988).
- Obtained from OpenML (dataset ID 37), file `data/pima_diabetes.csv`.
- SHA-256 `123ce738f394095a201da0f65c5e174cdcb19cdf5ec1535aee65e2b0e1e2aae2`, recorded in `data/dataset_manifest.json`.
- **Licence:** OpenML lists this as a public dataset. The exact licence terms differ between mirrors (OpenML, UCI, Kaggle) `[VERIFY on the OpenML dataset page before submission]`.
- The data are de-identified. It contains no names or IDs.
- **Ethics:** the data come from a Pima Indian community that has been studied intensively and did not consent to it becoming a generic ML benchmark. The thesis acknowledges this and avoids claims about "ethnic risk".

**Software.** All licences are open source. They are read from the installed package metadata, except Bootstrap and Chart.js, whose licences come from the headers of the vendored files.

| Package | Licence | Package | Licence |
|---|---|---|---|
| numpy | BSD-3-Clause (+ bundled 0BSD, MIT, Zlib, CC0) | fastapi | MIT |
| pandas | BSD-3-Clause | uvicorn | BSD-3-Clause |
| scipy | BSD | pydantic, pydantic-settings | MIT |
| scikit-learn | BSD-3-Clause | python-multipart | Apache-2.0 |
| joblib | BSD-3-Clause | Jinja2 | BSD |
| shap | MIT | itsdangerous | BSD |
| lime | BSD | PyYAML | MIT |
| matplotlib | PSF-based (Matplotlib licence) | openpyxl | MIT |
| reportlab | BSD | pytest, ruff | MIT |
| httpx | BSD-3-Clause | requests | Apache-2.0 |
| Bootstrap 5.3.3 (vendored) | MIT | Chart.js 4.4.4 (vendored) | MIT |

---

## 6. Responsible AI

**Intended use.** This is a research demonstration of how explanation methods behave, shown to examiners and researchers. It is **not** for screening, diagnosis, triage or treatment. Every screen, report (HTML and PDF, on every page), prediction response, the workbook and the API documentation carry the disclaimer.

**Explanations are not causes.**
- SHAP and LIME describe the *model's* use of its inputs, relative to a background population.
- They do not show that changing a measurement would change a person's risk.
- The UI and reports say "raised the model's estimate", never "causes".
- RQ1–RQ3 exist precisely because explanations can disagree, drift and be unfaithful; the results above show they sometimes do.

**Who the model is valid for.**
- It was trained on 768 women of Pima Indian heritage, aged 21 or over, measured decades ago.
- It does not generalise to men, other populations or current clinical practice, and every report says so.
- No subgroup or fairness analysis has been run yet. RQ4 (subgroups) is planned after the demo.

**Error trade-off.**
- The threshold is set to miss as few cases as possible (recall ≥ 0.80). The cost is many false alarms: on the test set the selected model flagged 47 of 100 people who did not develop diabetes.
- The UI states this trade-off next to every result.

**Missing values.**
- Missing inputs are imputed with the training median, and the result says which values were imputed.
- Explanations of imputed values describe the imputed number, not the patient.

**Privacy and data handling**
- Only synthetic patient IDs (for example `P-808056`) are used. The form never asks for names.
- CSV uploads are limited to 5 MB. Columns outside the expected schema (for example a name or record number) are **removed before saving**. Uploads are used only for exploration, never for training.
- **The Excel workbook `data/xai_store.xlsx` is unencrypted and easy to copy.**
  - It stays on this laptop and is excluded from Git (`.gitignore`), together with `models/`, `outputs/`, `logs/`, uploads, backups, `.env` and the credentials file.
  - Anyone with access to the laptop's file system can read it.
- Logs record events and error types, **never patient feature values**.

**Security, and its limits**
- Passwords are stored as PBKDF2-SHA256 hashes with a random salt and 600,000 iterations (`[VERIFY]` against the current OWASP recommendation).
- Sign-in has constant-time comparison and a delay on failure.
- Sessions use a signed cookie (HttpOnly, SameSite=Strict, 8 hours).
- **Not production security:**
  - The server runs over plain HTTP on 127.0.0.1 only.
  - There is no account lockout, password reset or audit trail of who viewed what.
  - The workbook is not encrypted.
  - Do not expose the server on a network.

**Human oversight.** Any real clinical use would require prospective validation, regulatory approval and clinician oversight. None of these exist for this prototype.

---

## 7. Known limitations (threats to validity)

- **Small sample:** 154 test patients. The model differences are within noise, and the confidence intervals are wide.
- **RQ2 compares different kinds of variation.** LIME varies with its random seed, while SHAP is exact for a given background, so SHAP was varied by resampling the background data.
- **RQ3 deletion is off-manifold.** Replacing a value with the training median can create unusual combinations, and the model's response to them may not reflect realistic data.
- **LIME uses continuous features** (`discretize_continuous=False`). Each weight × the standardised value gives a per-patient contribution on the probability scale, comparable to SHAP. LIME's default binned features would give different numbers.
- **SHAP for the Random Forest** uses interventional TreeSHAP with 100 background rows. The additivity gap is up to 0.004 (tolerance 0.005), which is documented and checked on every explanation.
- **Single dataset.** External validation (for example on BRFSS) is future work.

---

## 8. Troubleshooting

| Symptom | Fix |
|---|---|
| `Close xai_store.xlsx in Excel and retry` (HTTP 423) | The workbook is open in Excel. Close it. Predictions still work meanwhile, but are marked "not saved". |
| Preflight: `Port 8000 already in use` | The server is already running. Use it, or stop the other console with Ctrl+C. |
| Signed out after a restart | `XAI_SECRET_KEY` is missing from `.env`. |
| Preflight: `Python 3.11 interpreter FAIL` | You ran the system Python. Use `.\.venv\Scripts\python.exe`. |
| A screen looks outdated after an edit | Press Ctrl+F5 once. The server tells browsers to re-check files, but copies cached before that change can persist. |
| Forgot a password | Close the workbook in Excel and run `.\.venv\Scripts\python.exe -m app.reset_password demo` (or `researcher`). It asks for the new password twice without echoing it. |

---

## 9. Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

This runs 42 tests on an isolated temporary workspace; the real workbook is not touched. They cover:
- data cleaning and the absence of leakage;
- threshold selection;
- SHAP additivity;
- LIME reproducibility;
- the statistics helpers;
- the experiments on small settings;
- every API endpoint, including roles (401/403);
- that History opens the SHAP explanation even after LIME has run;
- upload column stripping;
- HTML and PDF reports;
- that the frontend is served without any external URL.

*Research demonstration, not a diagnostic tool.*

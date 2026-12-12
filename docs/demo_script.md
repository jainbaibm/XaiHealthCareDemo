<!-- D:\PHD_NIT\XAI_HEALTHCARE_DATASET\docs\demo_script.md -->
# Demo script: 5 minutes, 18 December 2026

> **Research demonstration, not a diagnostic tool.** Say this in the first sentence, and leave the disclaimer bar visible throughout.

All numbers below come from the real run on 12 December 2026 (see README §4). Do not round them differently on the day.

---

## The day before (17 Dec)

- [ ] Run `run_demo.bat` once. It should end with `READY: 0 fail, 0 warning(s)`.
- [ ] Sign in as `demo` and as `researcher` to confirm both passwords work. If one has been lost, run `python -m app.reset_password <user>`.
- [ ] Print or copy `docs/demo_backup/` (3 PDF reports and 10 screenshots) to a USB stick.
- [ ] Laptop setup:
  - charger packed;
  - Windows Update paused;
  - notifications off (Focus);
  - display scaling 100–125%;
  - browser zoom 100% (Ctrl+0).
- [ ] Close Excel. An open workbook does not break the demo, but predictions are then shown as "not saved".
- [ ] Optional: turn Wi-Fi **off** and run `run_demo.bat` again. This proves the offline claim live.

## 10 minutes before

1. Turn off Wi-Fi, then double-click `run_demo.bat`. Wait for `READY` and the browser.
2. Sign in as **researcher**. You can show the role difference later.
3. Open the tabs you will need in order: Overview, Try a patient, Explanation quality.

---

## The 5 minutes

| Time | Screen | Do | Say (key sentence) |
|---|---|---|---|
| 0:00–0:30 | **Overview** | Point at the "Research demonstration · Not a diagnostic tool" label (top right, on every screen) and the four status tiles. | "This is a research prototype that estimates diabetes risk from eight routine measurements and explains each estimate. It is not a diagnostic tool. The question I study is whether these explanations can be trusted." |
| 0:30–1:45 | **Try a patient** | Click **A** (examples, top of the form), then **Estimate and explain**. The result appears beside the form, on the **Why (SHAP)** tab. | "89% estimated probability. The chart starts at the model's average, 37%, and each bar shows how much one measurement moved this estimate. Glucose 165 adds about 30 points. The bars add up exactly to 89%; that is SHAP's additivity property, and the app checks it on every explanation." Point at the yellow note: "Insulin was missing, so it was imputed, and the app says so." |
| 1:45–2:30 | Same result | Click the **Compare with LIME** tab (LIME runs on first open, under a second). | "A second, independent method. For this patient they agree on the top measurements, but the sizes differ. If two explanation methods can disagree, which one do we believe? That is my research question." |
| 2:30–3:45 | **Explanation quality**, RQ1, then RQ3 | Show the RQ1 bars, then switch to the RQ3 tab. | RQ1: "Over 154 test patients, agreement is almost perfect for logistic regression (0.98) but drops to 0.75 for the decision tree. The more non-linear the model, the more the explanations disagree." RQ3: "Faithfulness: removing what an explanation calls important changes the output far more than removing at random. Both methods beat chance for all four models." |
| 3:45–4:15 | RQ2 tab | Point at the right-hand chart. | "The result I did not expect: SHAP was *not* more stable than LIME. For random forest it was significantly more sensitive to tiny input changes. I report that as found." |
| 4:15–4:45 | **Report (PDF)** | Go back to the result (or History, then select the row), open the **Report** tab, download the PDF and open it. | "Every result exports to an HTML or PDF report with the disclaimer on every page." |
| 4:45–5:00 | Close | — | "Everything runs offline on this laptop: public data, open-source tools, synthetic IDs, and no patient values in the logs. The limitations are in the README." |

**If there is extra time**, pick one:
- **What it learned:** the beeswarm (direction of each effect across all test patients).
- **Models:** why SVM was chosen. The rule was fixed before the test set was used, and the differences are within noise.
- **Data:** the hidden-zero problem (Insulin is missing for 374 of 768 patients), and the CSV upload that removes a name column.
- **Roles:** sign out, sign in as `demo`, and show that the train button has gone. The API returns 403 for demo users.

---

## Likely questions and honest answers

| Question | Answer |
|---|---|
| Is SHAP showing what causes diabetes? | No. It shows how *this model* uses its inputs, compared with an average patient. Changing glucose in real life would not necessarily change risk as the bar suggests. |
| Why recall-first, with so many false alarms? | Missing a case is worse than a follow-up test in a screening framing. The cost is visible: 47 of 100 non-diabetic test patients were flagged. The thresholds are configurable in `config.yaml`. |
| Why SVM? Is it really the best model? | It had the highest cross-validated recall (0.945 ± 0.027). The differences between models are within about one SD, so the choice is not statistically decisive, and I say so on the Models screen. |
| How do you know an explanation is right? | That is RQ3: the deletion test. Both SHAP and LIME beat 50 random orders (Holm p < 0.001). The caveat is that median replacement creates unusual inputs (off-manifold). |
| Why is RQ2 not a fair comparison? | Correct, and stated: LIME varies with its random seed, while SHAP is exact for a given background, so I resampled SHAP's background instead. They are different sources of variation. |
| Why Excel, not a database? | It is inspectable by non-technical reviewers, and the app is single-user and local. It sits behind a repository interface, so SQLite can replace it. It is the weakest engineering choice, and I treat it as one. |
| Is the data private? | It is a public, de-identified dataset; inputs use synthetic IDs only. The workbook is unencrypted, stays on this laptop and is excluded from Git. Logs contain no patient values. |
| Does it generalise? | No. 768 Pima women aged 21+, collected decades ago. External validation, for example on BRFSS, and a subgroup analysis (RQ4) are future work. |
| Why only 154 test patients? | That is the dataset's size (768). This is why I use 5×5 repeated CV, report SDs and use non-parametric paired tests with Holm correction. |

---

## Fallback plan

| Problem on the day | Do this |
|---|---|
| Preflight shows FAIL | Read the line; the fix is in README §8. If it can't be fixed in a minute, go to the backup material. |
| Server won't start or port busy | Close other consoles, then run `run_demo.bat` again. If port 8000 is still busy, run `.\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8001` and open `http://127.0.0.1:8001`. |
| Browser shows an old screen | Press Ctrl+F5. |
| "Close xai_store.xlsx in Excel" | Close Excel. The prediction is still shown, marked "not saved". |
| Laptop fails completely | Present from the USB stick: `docs/demo_backup/screens/01…10` in order, then open `report_example_a.pdf`. The narration in the table above still applies. |

*Research demonstration, not a diagnostic tool.*

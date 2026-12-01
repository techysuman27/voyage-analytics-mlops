# Phase 10: Gender-label classification

> **One-line summary for the video:** "The brief asks for a model that classifies a user's gender. The data
> allows only one honest signal, the first name, so the model reads the letters of the first name. It reaches
> 53% accuracy on three labels against 34% for guessing; between male and female alone it is 89%. What caps it
> is the undocumented 'none' label, spread across all names. It runs as an API endpoint that returns
> probabilities and a confidence flag, never logs names, and states its limits in every answer."

---

## 1. Where this sits in the pipeline

```
 users.csv ─▶ [10 classifier: first-name letters → female / male / none] ─▶ MLflow "gender-classifier" (v2, champion)
                                                                              │ export
                                                                              ▼
                     API 1.2.0: POST /api/v1/users/gender/predict ◀── models/gender_classifier/
                     (Docker image → Jenkins build #9 → Kubernetes)
```
It reuses everything built for the regression model: the shared package, MLflow tracking and registry, the quality
gate, the API, the Docker image, the tests and the Jenkins pipeline. Adding a second model to the system was mostly
adding a module and an endpoint. Brief objective covered: **8 (deploy a classification model)**.

## 2. Files

| File | What it does |
|---|---|
| `src/voyage/classification.py` | `first_name()`, `prepare()`, 7 candidates, metrics, repeated CV, unseen-name stress test, coverage curve, quality gate |
| `08_classification/train_classifier.py` | Trains, tracks (MLflow), chooses, gates, registers, exports; draws 5 charts |
| `08_classification/results/` | `cv_results.csv`, `classification_report.json` (metrics, per class, confusion matrix, threshold, limitations) |
| `models/gender_classifier/` | `model.skops` + `model_card.json` (version, classes, threshold, limitations) |
| `03_flask_api/voyage_api.py` | API 1.2.0: `GenderLabelService` and the new endpoint |
| `04_docker/` | Image now includes the gender model; the smoke test checks the endpoint |
| `tests/test_classification.py`, `tests/test_api.py` | 7 + 9 new tests |
| `docs/images/p10_c01…c05_*.png` | The 5 charts |

## 3. Concepts, explained simply

### Classification vs regression
- Regression predicts a **number** (a price). Classification predicts a **category** (female / male / none) and,
  with most models, a **probability** for each category.

### Character n-grams (how the model reads a name)
- A first name is cut into overlapping letter pieces: "maria" → " ma", "mar", "ari", "ria", "ia " (the space marks the
  start or end). **TF-IDF** weighs pieces by how informative they are. The model then learns which pieces push
  towards which label.
- **Why not the whole name?** 384 of 616 first names occur once: a model that memorised names couldn't handle a new
  one. Letter pieces generalise: a new name ending in "-a" still looks like other names ending in "-a".
- **What it learned (chart 4):** ending in "a" or "e" → female; ending in "d", "t" or "n" → male.

### Logistic regression
- A linear model that turns a weighted sum of the features (here: letter pieces) into probabilities that add up to 1.
  Simple, fast, and its weights *are* the explanation (chart 4).

### Metrics for classification
| Metric | Meaning | Ours (test) |
|---|---|---|
| **Accuracy** | share of correct labels | 53.0% (guessing: 33.7%) |
| **Precision** (per label) | when the model says "female", how often is it right? | female 0.63, male 0.59, none 0.33 |
| **Recall** (per label) | of the real "female" users, how many did it find? | female 0.58, male 0.72, none 0.28 |
| **F1** | balance of precision and recall | female 0.60, male 0.65, none 0.31 |
| **Macro F1** | average F1 over the labels, each counting equally (used to choose and for the gate) | **0.519** (best baseline 0.331) |
| **Confusion matrix** | true label × predicted label counts (chart 2) | |

### Baselines for classification
- **Majority:** always answer the most common label: 33.8% accuracy but macro F1 0.17 (it never predicts two labels).
- **Random by share:** guess in the data's proportions: macro F1 ~0.33. A useful model must clearly beat both.

### Confidence threshold (answer only when sure)
- The model gives probabilities. If the top one is ≥ the threshold, the answer is flagged `confident: true`.
- The threshold was chosen on **training** predictions (target: right ≥ 60% of the time) → **0.62**. On the test set it
  flags **19%** of users, who are right **70%** of the time (vs 53% overall). The model is seldom sure: an honest
  property of this data, shown in chart 3.

### Responsible use (why this matters here)
- **Data minimisation:** company and age add nothing (macro F1 0.507 with them, 0.509 without), so the model uses
  the first name only.
- **No logging of names:** the request log records id, path, status and time, never the body.
- **Stated limits in every answer:** the response carries a note: label from the first name, "none" undocumented,
  ~53% accuracy, aggregate use only. The model card lists 5 limitations.
- **Why "aggregate only":** a name-based guess about one person can be wrong and is sensitive; it can be useful for
  statistics (e.g. a share of bookings), never for decisions about an individual.

## 4. Results

### Cross-validation (training 80%; 3 × stratified 5-fold) and the unseen-name stress test

| Candidate | CV accuracy | CV macro F1 | Macro F1, first names never seen |
|---|---|---|---|
| majority (baseline) | 0.338 | 0.168 | 0.168 |
| random_by_share (baseline) | 0.329 | 0.328 | 0.352 |
| company_age_logistic | 0.334 | 0.327 | 0.334 |
| name_naive_bayes | 0.507 | 0.496 | 0.465 |
| **name_logistic (chosen)** | **0.523** | **0.509** | 0.454 |
| name_logistic_wide | 0.511 | 0.500 | 0.457 |
| name_company_age_logistic | 0.520 | 0.507 | 0.465 |

### Test set (268 users: 90 female, 90 male, 88 none)
- **Accuracy 53.0%, macro F1 0.519, balanced accuracy 0.528.**
- Quality gate: passed (needed ≥ 0.431 vs the best baseline; v2 also checked against v1: 0.519 vs 0.519).
- Confusion (chart 2): male found 72%, female 58%, "none" 28% (mostly mistaken for male, 42%).
- **Male vs female alone (cross-validation, 900 users): 89.4%** vs 50.2% guessing. The name is informative; the
  "none" label is what caps 3-label accuracy (chart 5).
- Registry: `gender-classifier` **v2 = champion** (v1 identical, first run); exported file identical to the registry.

### Examples from the API
| Name | Label | Confident? | Probabilities (female / male / none) |
|---|---|---|---|
| Maria Silva | female | yes | 0.66 / 0.04 / 0.30 |
| Robert Jones | male | yes | 0.05 / 0.71 / 0.24 |
| John Smith | male | no (0.60 < 0.62) | 0.05 / 0.60 / 0.35 |
| Christopher Lee | none | no | 0.08 / 0.43 / 0.49 |
| Kim Park | female | no | 0.38 / 0.35 / 0.27 |
The opposite of male/female stays low (4–9%); "none" always takes 24–49%, which is exactly the problem.

### Tests and deployment
- **81 tests pass** (21 new). The image smoke test checks the new endpoint (Robert → male; "123" → 400).
- Committed as `c6987ed`; **Jenkins build #9 deployed it by itself in 137 s** (81 tests, 0 failed, 5 skipped: the
  real-data tests need the CSVs, not in git). Live via Kubernetes: API 1.2.0, price model v3, gender model v2.

## 5. Problems hit (symptom → cause → how found → fix → lesson)

| # | Symptom | Cause | How we found it | Fix | Lesson |
|---|---|---|---|---|---|
| 1 | 3-label accuracy stuck near 53% whatever the model | The "none" users share first names with male/female users; no input separates them | Male-vs-female-only model: 89.4% | Reported honestly; per-class metrics and chart 5 make it visible | Find *why* a ceiling exists before trying to push through it |
| 2 | Confidence target 70% left only 11% of users with an answer | The model is rarely confident on this data | First training run's coverage curve | Target 60% (still chosen on training data) → threshold 0.62; **disclosed** that the target was revised after that run; the gate does not use it | Be open about decisions made after seeing results |
| 3 | Chart 1's legend covered the bottom bars | Default position | Looked at the PNG | Legend below the plot | Look at every chart |
| 4 | (Caught before running) the new gender service used `np.argmax`, but the API module didn't import numpy | Code added to an existing file | Re-read the file's imports after the edit | Added `import numpy as np`; 29 API tests then passed | Review the diff before running it |

## 6. How to run it

MLflow server running (`setup\start_mlflow.ps1`), then from the repo folder:

```powershell
& "$HOME\venvs\voyage\Scripts\python.exe" -I 08_classification\train_classifier.py
```
Call the endpoint (API running locally on 8000, or Kubernetes on 8080):

```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8080/api/v1/users/gender/predict -ContentType "application/json" -Body '{"name": "Maria Silva"}'
```

## 7. What to show in the video (section 4, *Model Development*, ~30 s of it)
The video focuses on the regression model (brief), so keep this short:
1. Chart 5: "the name separates male from female 89% of the time; the undocumented 'none' label caps accuracy at 53%."
2. One API call with probabilities and the confidence flag; one sentence on responsible use (first name only, names
   never logged, limits stated in every answer).

## 8. Check yourself (likely interview questions)
1. **Why only 53% accuracy?** Three labels, and one of them ("none") is spread across the same names as the others; no
   input can separate it. Male vs female alone reaches 89%.
2. **Why character n-grams instead of the full name?** Most first names appear once; letter pieces let the model handle
   names it has never seen.
3. **Why macro F1 instead of accuracy?** It weighs each label equally, so a model can't look good by ignoring one label
   (the majority baseline has 34% accuracy but macro F1 0.17).
4. **Why not use company and age?** They don't help (0.507 vs 0.509) and are extra personal data: data minimisation.
5. **What does the confidence flag mean?** The top probability is ≥ 0.62, a threshold chosen on training data. Flagged
   answers (19% of users) are right 70% of the time.
6. **Is it ethical to infer gender from a name?** It's error-prone and sensitive. Here it predicts a data label, logs no
   names, states its limits, and should be used for aggregate statistics only, never to decide anything about a person.
7. **How is it deployed?** Same path as the price model: MLflow registry → exported file → API endpoint → Docker image →
   Jenkins → Kubernetes.

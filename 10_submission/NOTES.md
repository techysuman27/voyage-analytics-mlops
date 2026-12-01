# Phase 12: The three submission notebooks

> **One-line summary for the video:** "AlmaBetter asks for one notebook per model in their ML template. I generated
> all three from small builder scripts, so they use the same shared code as the deployed system, then ran each one
> top to bottom with the outputs saved. Each has 15 charts with the three template questions, three hypothesis
> tests, the feature-engineering steps, three tuned models against baselines, a final test, an explanation of the
> model, and a save-and-reload check. They open in Colab too: the first cell clones the repository and downloads the data."

---

## 1. Where this sits in the pipeline

```
 AlmaBetter template ─┐
 src/voyage/* ────────┼─▶ build_0N_*.py (builder) ─▶ 0N_*.ipynb (executed, outputs saved) ─▶ Colab / Drive / AlmaBetter
 docs/images/nbN_* ◀──┘                                   (charts saved as PNGs too)
```
These notebooks are the **submission documents** for the three models (brief objectives 1, 8 and 9). They do not
replace the pipeline: training for production still runs through MLflow, Airflow and Jenkins. They explain the
modelling, with the same functions the API uses, so what the notebook shows is what is deployed.

## 2. Files

| File | What it does |
|---|---|
| `AlmaBetter_ML_Submission_Template.ipynb` | AlmaBetter's template, kept for reference (headings copied exactly) |
| `common.py` | Shared pieces: header (name, type, summary, GitHub link, problem, guidelines), chart block with the 3 questions, hypothesis block, imports, data loading, section 1 |
| `build_01_regression.py` → `01_Flight_Price_Regression.ipynb` | Flight price model (the video's main topic) |
| `build_02_classification.py` → `02_Gender_Classification.ipynb` | Gender-label classifier |
| `build_03_recommendation.py` → `03_Hotel_Recommendation.ipynb` | Hotel recommender |
| `../build/nbtools.py` | Builds and executes notebooks (setup cell works locally and in Colab) |
| `../docs/images/nb1_*`, `nb2_*`, `nb3_*` | Every chart as a PNG (22–23 per notebook) |

## 3. Concepts, explained simply

### Why generate notebooks from scripts?
- A notebook edited by hand drifts: cells get run out of order, numbers in the text go stale. A **builder script**
  writes every cell, then `nbconvert` runs the notebook **top to bottom in a fresh kernel** and saves the outputs. If
  any cell fails, the build fails. Re-running the builder always gives a clean, honest notebook.
- After each run I read the printed numbers and looked at every chart, then corrected the text where the data said
  something different from what I expected (see section 5).

### Colab compatibility
- The setup cell checks whether it runs in Colab. If so it clones the public repository (for the `voyage` package)
  and runs `setup/01_get_data.py` to download the data; locally it finds the repository root. The notebook's kernel
  is the plain "Python 3", so it opens in Colab without changes. (Colab check happens after publishing, Phase 14.)

### The template, section by section (what we put where)
| Template section | What we did |
|---|---|
| Summary (500–600 words), GitHub link, problem | Written per model, with real numbers (555 / 578 / 558 words) |
| 1–3 Know your data, variables, wrangling | Shared loader + data contract; the key fact per model (fixed prices; labels; one hotel per city) |
| 4 Charts (≥ 15, UBM) | 15 per notebook: univariate, bivariate, multivariate incl. correlation heatmap + pair plot; each with the 3 questions |
| 5 Hypotheses (3) | Real tests chosen for the data type (Kruskal-Wallis, ANOVA, paired t, chi-square, Spearman, permutation G-test) |
| 6 Feature engineering | Every heading answered; "not needed" is explained, not skipped. Text preprocessing done fully for names (notebook 2) |
| 7 Three ML models | Each: explained, score chart vs baselines, tuned, before/after chart, improvement stated honestly |
| Final choice, explainability | One test-set evaluation; the model's own parameters as explanation |
| 8 Save / load | joblib save to `data/processed/` (not committed), reload, predict unseen inputs |
| Conclusion | Results, limits, link to the MLOps system |

### Fair testing in each notebook (the same idea three times)
- **Regression:** 490 fixed-price combinations → test on **unseen combinations** (group split), weighted by legs sold.
- **Classification:** stratified 80/20, macro F1, 3 × 5-fold CV; the same split as the deployed model.
- **Recommendation:** **leave-last-out in time** (validate on the 2nd-to-last booking, test on the last), exact random
  baseline, paired bootstrap intervals.

## 4. Results (from the executed notebooks)

### Notebook 1: flight price (regression), run time 126 s
| Model (5-fold group CV) | MAE | RMSE | MAPE |
|---|---|---|---|
| mean price (baseline) | 306.7 | 367.0 | 39.7% |
| rate card (baseline) | 220.4 | 260.9 | 25.5% |
| ML Model 1: linear (Ridge) | 87.6 | 111.5 | 11.3% |
| **ML Model 2: log-linear route model** | **33.6** | **41.1** | **3.9%** |
| ML Model 3: gradient boosting (tuned) | 42.8 | 52.4 | 5.0% |
- Test (98 unseen combinations, 50,614 legs): **MAPE 3.87%, R² 0.983** (rate card 22.0%). Same as the deployed v3.
- Tuning: no change for Ridge (111.5 at every alpha), negligible for Model 2 (41.13 → 41.12), real for boosting (65.3 → 52.4).
- Hypotheses: class changes price/km (p = 2e-45); agency doesn't (p = 0.88–1.00); no direction is dearer on average
  (paired t, p = 0.25) even though pairs differ by a median of 147.
- Factors learned: first class × 1.77, premium × 1.39, agency × 1.00.

### Notebook 2: gender label (classification), run time 92 s
| Model (3 × 5-fold CV, tuned) | Accuracy | Macro F1 |
|---|---|---|
| majority (baseline) | 33.8% | 0.168 |
| random by share (baseline) | 32.9% | 0.328 |
| ML Model 1: naive Bayes | 51.5% | 0.507 |
| **ML Model 2: logistic regression** | 52.2% | **0.511** |
| ML Model 3: linear SVM | 52.7% | 0.508 |
- Test (268 users): **accuracy 51.9%, macro F1 0.513**; "none" recall 31%. Female vs male only: **89.2%**.
- The deployed model (default C = 1) scored 53.0% / 0.519 on the same users: 3 users' difference, within noise.
- Hypotheses: company (p = 0.37) and age (p = 0.62) unrelated; ending in "a" strongly linked (p = 6.5e-45).

### Notebook 3: hotel recommendation, run time 91 s
| Model (test: each traveller's last booking, 1,268 travellers) | hit@1 | hit@3 | NDCG@3 | Hotels shown |
|---|---|---|---|---|
| random pick (baseline, exact) | 12.5% | 37.5% | 0.266 | 9 |
| global popularity (baseline) | 12.3% | 35.5% | 0.254 | 4 |
| ML Model 1: origin popularity (m = 0) | 11.5% | 35.9% | 0.253 | 9 |
| **ML Model 2: personal history (w = 1)** | **13.0%** | **39.6%** | **0.279** | 9 |
| ML Model 3: SVD collaborative filtering (k = 8) | 12.6% | 38.1% | 0.270 | 9 |
- Model 2 vs popularity: **+4.1 points [+0.7, +7.6]**; vs random: **+2.1 points [−0.5, +4.7]**, not proven. The same
  numbers as the deployed v2 (Phase 11), so the notebook reproduces the production evaluation.
- Tuning: Model 1 no gain (m = 0 best); Model 2 +0.4 points (w 0.5 → 1); Model 3 best at k = 8, which just rebuilds each
  traveller's history (shared "taste" dimensions only hurt).
- Hypotheses: preferences are real (permutation G-test, p = 1/201); price vs bookings unrelated (Spearman p = 0.77);
  booking rate the same in every destination (chi-square p = 0.76).
- New in the notebook: ML Model 3 (matrix factorisation), not tried in Phase 11. It confirms the conclusion from
  another angle: there are no collaborative patterns to exploit.

## 5. Problems hit (symptom → cause → how found → fix → lesson)

| # | Symptom | Cause | How we found it | Fix | Lesson |
|---|---|---|---|---|---|
| 1 | Direction test gave exactly p = 1.0 and a mean difference of 0.00 | Every route pair was counted twice (A→B and B→A), so the differences cancelled by construction | A "perfect" p-value is suspicious; re-read the pairing code | Keep each pair once (245 pairs) → p = 0.25 | Treat a too-perfect statistic as a bug until explained |
| 2 | My draft said tuning improved Ridge and the log-linear model | Written before running | The printed grid: 111.5 at every alpha; 41.13 → 41.12 | Text now says "no improvement" / "hardly" | Write commentary from the output, not from expectation |
| 3 | Legend covered bars (nb1 chart 2) and a pair-plot panel (nb1 chart 15) | Default legend positions | Contact sheets of every chart | Legends moved outside / above | Look at every chart |
| 4 | Box plots warned that `vert` is deprecated | Matplotlib 3.11 API change | Warnings in the run output | `orientation="horizontal"` | Read warnings in a run that "worked" |
| 5 | Notebook 3 stopped at chart 11: "assignment destination is read-only" | pandas 3 copy-on-write: `to_numpy()` can return a read-only view | Traceback in the build log | `to_numpy(copy=True)` | New library versions change defaults |
| 6 | Notebook 3 failed with "Kernel didn't respond in 60 seconds" | Only 0.7 GB RAM free (Kubernetes, Jenkins, Docker VM, memory compression) | Free-memory check + process list | Stopped the Jenkins and Streamlit containers for the run; kernel start timeout 60 → 180 s | Long builds need headroom; stop what isn't needed |
| 7 | Notebook 3: the dashed "random pick" line crossed the value labels; the explanation chart had an always-empty "popularity" bar | Label placement; with w = 1 the popularity part is zero | Contact sheet | Labels inside the bars; explanation chart shows only what drives the score (past stays) | A chart should show only what matters |
| 8 | Notebook 2 claims (e.g. "about +0.4", "patricia") didn't match the charts | Draft text | Looking at the charts | Exact values (+0.34, mary/linda/lisa) | Every number in the text must come from an output |

## 6. How to run it

From the repository folder (data downloaded by `setup/01_get_data.py`):

```powershell
& "$HOME\venvs\voyage\Scripts\python.exe" 10_submission\build_01_regression.py
```
```powershell
& "$HOME\venvs\voyage\Scripts\python.exe" 10_submission\build_02_classification.py
```
```powershell
& "$HOME\venvs\voyage\Scripts\python.exe" 10_submission\build_03_recommendation.py
```
Each builder writes the notebook, executes it, and prints every output. Or open a notebook in VS Code / Jupyter / Colab
and run all cells.

## 7. What to show in the video
The video covers the regression model (brief), so use notebook 1:
1. Section 3: "490 combinations, one price each": the decision that shaped the whole evaluation.
2. Two or three charts (class × agency price per km, direction, route matrix) with their insights.
3. A hypothesis test result (agency doesn't matter).
4. Section 7: the score charts, then the final test (3.9% vs 22% for the rate card) and the factors chart.
5. The save/reload cell: "the same model the API serves".

## 8. Check yourself (likely interview questions)
1. **Why are the notebooks generated by scripts?** Every cell is written by code and the notebook is run top to bottom in
   a fresh kernel, so outputs and text can't drift apart; any error stops the build.
2. **Why do your notebooks not use a random train/test split?** Regression: identical combinations would sit on both
   sides. Recommendation: the future would leak into training. Classification uses a stratified random split, which is
   fine there.
3. **Tuning didn't help two of your models. Is that a problem?** No: it tells me their limit is their structure, not
   their settings. I report it instead of hiding it.
4. **Why did you choose the log-linear model over gradient boosting?** Lower error on unseen combinations (3.9% vs
   5.0% MAPE), it explains itself (route × class × agency factors), and it is fast to serve.
5. **Why three different hypothesis tests?** The test depends on the data: groups of a number (ANOVA / Kruskal-Wallis),
   two categories (chi-square), paired values (paired t), ranks with few points (Spearman), sparse tables (permutation).
6. **Do the notebooks run in Colab?** Yes, by design: the setup cell clones the repo and downloads the data; this is
   checked after the repo is public.
